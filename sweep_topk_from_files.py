# -*- coding: utf-8 -*-
"""
sweep_topk_from_files.py

功能
----
基于已经“特征化后的表格”(features.xlsx) 与 “特征重要性排序”(feature_importance__tree.csv)，
对 Top-k 特征（k=3..30）的子集进行**全模型**训练/评估（8 个模型 + GridSearchCV），并输出对比与汇总。

使用
----
python sweep_topk_from_files.py \
    --features features.xlsx \
    --rank feature_importance__tree.csv \
    --target melting_point \
    --output_dir ./outputs_fromfiles \
    --cv 5 --test_size 0.2 --seed 42 --n_jobs 1

说明
----
- 默认从 Top-3 跑到 Top-30（含），可用 --k_from / --k_to 改范围；
- 仅使用 rank CSV 中的列名与 features.xlsx 的交集作为候选；
- Windows 下默认 n_jobs=1，并使用 threading 后端以避免多进程导入问题；
- 结果：
  - 每个 k：model_comparison__top{k}_fromfiles.csv、best_model__top{k}_fromfiles__<MODEL>.joblib、pred_vs_true__top{k}_fromfiles.png、feature_columns__top{k}_fromfiles.csv
  - 汇总：sweep_summary_fromfiles.csv
  - 可选：K→(MAE/RMSE/R2) 趋势图：sweep_curves.png

"""

import os, platform
IS_WIN = platform.system().lower().startswith("win")
if IS_WIN:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("JOBLIB_TEMP_FOLDER", os.path.abspath("./_joblib_tmp"))
    os.makedirs(os.environ["JOBLIB_TEMP_FOLDER"], exist_ok=True)

import argparse
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from joblib import parallel_backend, dump
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import ElasticNet, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning

# ---------------- Utils ----------------

COMMON_TARGET_KEYS = ["melting", "melting_point", "meltingpoint", "tm", "t_m", "Tm", "MeltingT", "Melting_T", "MeltingPoint"]

def guess_target_column(df: pd.DataFrame) -> str:
    # 优先常见命名
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in COMMON_TARGET_KEYS):
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
    # 备选：若只有一个数值列以外的全部为特征，则取最后一列数值
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if "melting_point" in df.columns:
        return "melting_point"
    if len(numeric_cols) >= 1:
        # 尝试最后一列是否更可能是目标
        return numeric_cols[-1]
    raise ValueError("未能自动识别目标列，请用 --target 指定。")

def build_model_zoo(random_state: int = 42):
    prep_linear = make_pipeline(
        SimpleImputer(strategy="median"),
        VarianceThreshold(threshold=0.0),
        StandardScaler()
    )
    prep_tree = make_pipeline(SimpleImputer(strategy="median"))

    models = {
        "ElasticNet": (
            Pipeline([("prep", prep_linear), ("model", ElasticNet(max_iter=20000, random_state=random_state))]),
            {"model__alpha": [0.01, 0.1, 1.0, 10.0], "model__l1_ratio": [0.1, 0.5, 0.9]}
        ),
        "Ridge": (
            Pipeline([("prep", prep_linear), ("model", Ridge())]),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
        ),
        "Lasso": (
            Pipeline([("prep", prep_linear), ("model", Lasso(max_iter=20000))]),
            {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}
        ),
        "SVR": (
            Pipeline([("prep", prep_linear), ("model", SVR())]),
            {"model__C": [10, 100], "model__epsilon": [0.1, 0.2], "model__gamma": ["scale", "auto"], "model__kernel": ["rbf"]}
        ),
        "KNN": (
            Pipeline([("prep", prep_linear), ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [3, 5, 7, 11], "model__weights": ["uniform", "distance"]}
        ),
        "RandomForest": (
            Pipeline([("prep", prep_tree), ("model", RandomForestRegressor(random_state=random_state, n_estimators=300, n_jobs=-1))]),
            {"model__max_depth": [None, 10, 20], "model__min_samples_split": [2, 5]}
        ),
        "ExtraTrees": (
            Pipeline([("prep", prep_tree), ("model", ExtraTreesRegressor(random_state=random_state, n_estimators=300, n_jobs=-1))]),
            {"model__max_depth": [None, 10, 20], "model__min_samples_split": [2, 5]}
        ),
        "GradientBoosting": (
            Pipeline([("prep", prep_tree), ("model", GradientBoostingRegressor(random_state=random_state))]),
            {"model__n_estimators": [300], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]}
        ),
    }
    return models

def evaluate_models(X_train, y_train, X_test, y_test, cv: int, n_jobs: int, seed: int, label: str, out_dir: str):
    backend = 'threading' if IS_WIN else 'loky'
    zoo = build_model_zoo(random_state=seed)
    rows = []
    best_name = None
    best_mae = float("inf")
    best_search = None

    for name, (pipe, grid) in zoo.items():
        print(f"===== [{label}] 训练 & 调参：{name} =====")
        search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=n_jobs, verbose=1)
        with parallel_backend(backend, n_jobs=n_jobs):
            search.fit(X_train, y_train)
        y_pred = search.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)

        rows.append({"model": name, "test_MAE": mae, "test_RMSE": rmse, "test_R2": r2,
                     "best_params": json.dumps(search.best_params_, ensure_ascii=False)})

        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_search = search

        print(f"[{label}][{name}] Test MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.6f}")

    results = pd.DataFrame(rows).sort_values("test_MAE")
    # 保存该 K 的结果
    results_path = os.path.join(out_dir, f"model_comparison{label}.csv")
    results.to_csv(results_path, index=False)
    best_model_path = os.path.join(out_dir, f"best_model{label}__{best_name}.joblib")
    dump(best_search.best_estimator_, best_model_path)
    print(f"[{label}] 保存对比表: {results_path}")
    print(f"[{label}] 保存最佳模型: {best_model_path}")
    return results, best_name, best_search, results_path, best_model_path

def plot_pred_vs_true(y_true, y_pred, out_png: str, title: str):
    plt.figure(figsize=(5,5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))]
    plt.plot(lims, lims)
    plt.xlabel("True target")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

# --------------- Main ----------------

def main(args):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # 读入特征表
    if not os.path.exists(args.features):
        raise FileNotFoundError(f"特征文件不存在：{args.features}")
    if args.features.lower().endswith((".xls", ".xlsx")):
        df = pd.read_excel(args.features)
    else:
        df = pd.read_csv(args.features)

    # 读入重要性排序
    if not os.path.exists(args.rank):
        raise FileNotFoundError(f"重要性文件不存在：{args.rank}")
    rank_df = pd.read_csv(args.rank)
    if "feature" not in rank_df.columns:
        raise ValueError("重要性文件必须包含列名 'feature'")

    # 目标列
    target_col = args.target or ( "melting_point" if "melting_point" in df.columns else guess_target_column(df) )
    if target_col not in df.columns:
        raise ValueError(f"目标列 '{target_col}' 不在特征表中，请用 --target 指定正确列名。")

    # 仅保留数值特征；移除 composition 等非数值列
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    # 构造 X / y
    X_full = df[numeric_cols].drop(columns=[target_col], errors="ignore")
    y = df[target_col].astype(float).values

    # 与 rank 的交集
    ranked_feats = [f for f in rank_df["feature"].tolist() if f in X_full.columns]
    if len(ranked_feats) == 0:
        raise ValueError("重要性文件里的特征名与特征表列名没有交集，无法继续。")
    print(f"[INFO] 重要性候选特征数（与表格交集）：{len(ranked_feats)} / {X_full.shape[1]}")

    # 切分
    X_train_full, X_test_full, y_train, y_test = train_test_split(X_full, y, test_size=args.test_size, random_state=args.seed)

    # 输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # Sweep Top-k: 从前三个到前三十个（含）
    k_from = max(3, args.k_from)
    k_to = min(args.k_to, len(ranked_feats))
    ks = list(range(k_from, k_to + 1))
    summary_rows = []

    for k in ks:
        topk = ranked_feats[:k]
        print(f"\n================  Top-{k}  ({len(topk)} features)  ================")
        # 保存当次使用的特征名
        pd.DataFrame({"feature": topk}).to_csv(os.path.join(args.output_dir, f"feature_columns__top{k}_fromfiles.csv"), index=False)

        X_train = X_train_full[topk].copy()
        X_test  = X_test_full[topk].copy()

        label = f"__top{k}_fromfiles"
        results, best_name, best_search, results_path, best_model_path = evaluate_models(
            X_train, y_train, X_test, y_test, cv=args.cv, n_jobs=args.n_jobs, seed=args.seed, label=label, out_dir=args.output_dir
        )

        # 画散点图
        y_pred = best_search.predict(X_test)
        scatter_path = os.path.join(args.output_dir, f"pred_vs_true{label}.png")
        plot_pred_vs_true(y_test, y_pred, scatter_path, title=f"Pred vs True (Top-{k})")
        print(f"[{label}] 保存散点图: {scatter_path}")

        best_row = results.iloc[0]
        summary_rows.append({
            "K": k,
            "best_model": best_name,
            "test_MAE": float(best_row["test_MAE"]),
            "test_RMSE": float(best_row["test_RMSE"]),
            "test_R2": float(best_row["test_R2"]),
            "results_file": os.path.basename(results_path),
            "best_model_file": os.path.basename(best_model_path)
        })

    # 汇总表
    summary = pd.DataFrame(summary_rows).sort_values("K")
    summary_path = os.path.join(args.output_dir, "sweep_summary_fromfiles.csv")
    summary.to_csv(summary_path, index=False)
    print(f"\n[保存成功] Sweep 汇总：{summary_path}")

    # 画趋势图
    try:
        plt.figure(figsize=(7,5))
        plt.plot(summary["K"], summary["test_MAE"], label="MAE")
        plt.plot(summary["K"], summary["test_RMSE"], label="RMSE")
        plt.twinx()
        plt.plot(summary["K"], summary["test_R2"], label="R2")
        plt.title("Top-K sweep: Test metrics vs K")
        plt.tight_layout()
        curve_path = os.path.join(args.output_dir, "sweep_curves.png")
        plt.savefig(curve_path, dpi=150)
        plt.close()
        print(f"[保存成功] 趋势图: {curve_path}")
    except Exception as e:
        print(f"[WARN] 趋势图绘制失败：{e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep Top-K features (from featurized table + importance ranking) across multiple models.")
    parser.add_argument("--features", type=str, default="features.xlsx", help="特征化后的数据表（.xlsx 或 .csv），需包含目标列")
    parser.add_argument("--rank", type=str, default="feature_importance__tree.csv", help="特征重要性排序 CSV（需包含列 'feature'）")
    parser.add_argument("--target", type=str, default=None, help="目标列名，默认自动识别（优先 'melting_point'）")
    parser.add_argument("--test_size", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--cv", type=int, default=5, help="交叉验证折数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    DEFAULT_N_JOBS = 1 if IS_WIN else -1
    parser.add_argument("--n_jobs", type=int, default=DEFAULT_N_JOBS, help="并行线程数（Windows 默认=1）")
    parser.add_argument("--output_dir", type=str, default="./outputs_fromfiles", help="输出目录")
    parser.add_argument("--k_from", type=int, default=3, help="Top-k 的起始（包含），默认=3")
    parser.add_argument("--k_to", type=int, default=30, help="Top-k 的结束（包含），默认=30")
    args = parser.parse_args()
    main(args)
