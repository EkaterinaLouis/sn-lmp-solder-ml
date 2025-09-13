# -*- coding: utf-8 -*-
"""
melting_point_matminer_pipeline (Windows-safe, zero-arg)

- Zero-arg defaults: input="SnMeltingPoint.xlsx", output_dir="./outputs"
- Robust element-fraction detection (valid element symbols; exclude D/T; numeric range check to filter out 'T')
- Normalization of fractions when necessary (sum~100 -> /100; sum>1.5 -> row-normalize)
- Deduplicate feature columns per-featurizer (avoid "exists in input dataframe")
- Suppress AtomicOrbitals truncation warnings (only for that featurizer)
- Windows-safe parallelization for GridSearchCV (threading backend; default n_jobs=1 on Windows)
- Rich matminer features + multi-model comparison
"""

import os, platform
import sys

# ---------------- Windows-safe: limit BLAS threads BEFORE importing numpy/pandas/sklearn ----------------
IS_WIN = platform.system().lower().startswith("win")
if IS_WIN:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # Ensure a short ASCII joblib temp dir to avoid odd path issues
    os.environ.setdefault("JOBLIB_TEMP_FOLDER", os.path.abspath("./_joblib_tmp"))
    os.makedirs(os.environ["JOBLIB_TEMP_FOLDER"], exist_ok=True)

# Use non-interactive backend for matplotlib to avoid GUI/circular import issues in workers
import matplotlib
matplotlib.use("Agg")

import argparse
import json
import re
import warnings
from typing import List, Tuple, Optional, Dict

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import parallel_backend
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

# matminer / pymatgen
from pymatgen.core.composition import Composition
from pymatgen.core.periodic_table import Element as PMGElement
from matminer.featurizers.composition import (
    ElementFraction, Stoichiometry, ValenceOrbital, AtomicOrbitals, IonProperty,
    TMetalFraction, YangSolidSolution, ElementProperty, Meredig
)


def _is_valid_element_symbol(sym: str) -> bool:
    """
    合法元素符号判定：使用 pymatgen 的 Element 进行校验；排除 D/T（同位素）以及常见非元素列名（如 T）。
    """
    if sym in {"D", "T"}:  # 排除氘和氚，以免把温度列 T 误判为元素
        return False
    try:
        PMGElement(sym)
        return True
    except Exception:
        return False


# -------------------
# 1) 数据读入与自动识别
# -------------------

COMMON_COMP_KEYS = ["composition", "formula", "Formula", "Composition", "chemical_formula", "Formula_icsd"]
COMMON_TARGET_KEYS = ["melting", "melting_point", "meltingpoint", "tm", "t_m", "Tm", "MeltingT", "Melting_T", "MeltingPoint"]


def looks_like_formula(s: str) -> bool:
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) == 0:
        return False
    return (re.search(r"[A-Za-z]", s) is not None) and (re.fullmatch(r"[A-Za-z0-9\.\-\(\)]+", s) is not None)


def guess_formula_column(df: pd.DataFrame) -> Optional[str]:
    for k in COMMON_COMP_KEYS:
        if k in df.columns:
            return k
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    best_col, best_ratio = None, 0.0
    for c in obj_cols:
        vals = df[c].dropna().astype(str).head(200)
        if len(vals) == 0:
            continue
        ratio = np.mean([looks_like_formula(v) for v in vals])
        if ratio > best_ratio:
            best_ratio = ratio
            best_col = c
    if best_ratio >= 0.6:
        return best_col
    return None


def guess_target_column(df: pd.DataFrame) -> Optional[str]:
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in COMMON_TARGET_KEYS):
            if np.issubdtype(df[c].dtype, np.number):
                return c
    numeric_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
    if len(numeric_cols) == 1:
        return numeric_cols[0]
    return None


def get_element_fraction_columns(df: pd.DataFrame) -> List[str]:
    """
    识别“元素分数宽表”的列：
    - 列名必须是**合法元素符号**（排除 D/T）；
    - 数值列；
    - 列值的 99 分位数应 <=1.2（原子分数）或 <=100（原子百分比），以排除温度等大数值列（如 T）。
    """
    elem_cols = []
    for c in df.columns:
        if not np.issubdtype(df[c].dtype, np.number):
            continue
        c_str = str(c)
        if not _is_valid_element_symbol(c_str):
            continue
        vals = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(vals) == 0:
            continue
        q99 = float(vals.quantile(0.99))
        if q99 <= 1.2 or q99 <= 100.0:
            elem_cols.append(c)
    return elem_cols if len(elem_cols) >= 2 else []


def fractions_row_to_composition(row: pd.Series, elem_cols: List[str]) -> Composition:
    comp_dict = {el: float(row[el]) for el in elem_cols if float(row[el]) > 1e-12}
    return Composition(comp_dict)


def derive_melting_from_phase_table(df: pd.DataFrame, elem_cols: List[str]) -> pd.DataFrame:
    if not {"T", "Phase"}.issubset(df.columns):
        raise ValueError("未检测到 T + Phase 列，无法从相图表自动推导熔点。")

    work = df.copy()
    fracs = work[elem_cols].fillna(0.0).astype(float)
    row_sum = fracs.sum(axis=1).replace(0, np.nan)
    median_sum = row_sum.median()
    if 95 <= median_sum <= 105:
        fracs = fracs / 100.0
    work[elem_cols] = fracs.values

    work[elem_cols] = work[elem_cols].round(6)
    is_liq = work["Phase"].astype(str).str.contains("LIQUID", case=False, na=False)

    groups = work.groupby(elem_cols)
    records = []
    for comp_vals, sub in groups:
        liq_rows = sub[is_liq.loc[sub.index]]
        if len(liq_rows) > 0:
            mp = float(liq_rows["T"].min())
            records.append(list(comp_vals) + [mp])

    if len(records) == 0:
        raise ValueError("没有任何配分出现 LIQUID 相，无法推导熔点。")

    out = pd.DataFrame(records, columns=elem_cols + ["melting_point"])
    return out


# -------------------
# 2) 特征工程（matminer）
# -------------------

def build_composition_objects(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    df = df.copy()
    elem_cols = get_element_fraction_columns(df)

    if len(elem_cols) >= 2:
        fracs = df[elem_cols].fillna(0).astype(float)
        row_sum = fracs.sum(axis=1).replace(0, np.nan)
        median_sum = row_sum.median()
        if 95 <= median_sum <= 105:
            fracs = fracs / 100.0
        elif median_sum > 1.5:
            fracs = fracs.div(row_sum, axis=0).fillna(0.0)
        df[elem_cols] = fracs.values
        df["composition"] = df.apply(lambda r: fractions_row_to_composition(r, elem_cols), axis=1)
        return df, elem_cols

    fcol = guess_formula_column(df)
    if fcol is None:
        raise ValueError("未找到元素分数列或化学式列，请检查数据。")

    def str_to_comp(s):
        try:
            return Composition(str(s))
        except Exception:
            return np.nan

    df["composition"] = df[fcol].apply(str_to_comp)
    df = df.dropna(subset=["composition"])
    return df, elem_cols


def featurize_with_matminer(df: pd.DataFrame, comp_col: str = "composition") -> pd.DataFrame:
    df = df.copy()

    # 避免与 ElementFraction 产生列名冲突：先删除输入中已存在的元素符号列（如 Ag, Al 等）
    drop_elem_cols = [c for c in df.columns if re.fullmatch(r"[A-Z][a-z]?", str(c)) is not None]
    keep_cols = [c for c in df.columns if c not in drop_elem_cols or c in (comp_col, "melting_point")]
    df = df[keep_cols]

    featurizers = [
        ElementFraction(),
        Stoichiometry(),
        Meredig(),
        ValenceOrbital(),
        AtomicOrbitals(),
        IonProperty(fast=False),
        TMetalFraction(),
        YangSolidSolution(),
        ElementProperty.from_preset("magpie"),
    ]

    for f in featurizers:
        name = f.__class__.__name__
        try:
            # 先删除潜在重名的旧列，避免 "exists in input dataframe"
            try:
                labels = f.feature_labels()
                overlap = [c for c in labels if c in df.columns]
                if overlap:
                    df = df.drop(columns=overlap, errors="ignore")
            except Exception:
                pass

            if name == "AtomicOrbitals":
                import warnings as _warn
                with _warn.catch_warnings():
                    _warn.simplefilter("ignore", UserWarning)
                    df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
            else:
                df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)

            print(f"[OK] {name}")
        except Exception as e:
            print(f"[WARN] {name} 失败，跳过：{e}")

    # 可选 Miedema
    try:
        from matminer.featurizers.composition import Miedema
        f = Miedema()
        try:
            labels = f.feature_labels()
            overlap = [c for c in labels if c in df.columns]
            if overlap:
                df = df.drop(columns=overlap, errors="ignore")
        except Exception:
            pass
        df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
        print("[OK] Miedema")
    except Exception as _e:
        print("[WARN] Miedema 不可用，跳过。")

    before = df.shape[1]
    df = df[[c for c in df.columns if np.issubdtype(df[c].dtype, np.number) or c == comp_col or c == "melting_point"]]
    df = df.dropna(axis=1, how="all")
    after = df.shape[1]
    print(f"[INFO] 特征清理：保留 {after}/{before} 列（含 composition/target）")

    return df


# -------------------
# 3) 建模与评估
# -------------------

def build_model_zoo(random_state: int = 42) -> Dict[str, Tuple[Pipeline, Dict]]:
    prep_linear = make_pipeline(
        SimpleImputer(strategy="median"),
        VarianceThreshold(threshold=0.0),
        StandardScaler()
    )
    prep_tree = make_pipeline(SimpleImputer(strategy="median"))

    models = {
        "ElasticNet": (
            Pipeline([("prep", prep_linear), ("model", ElasticNet(max_iter=10000, random_state=random_state))]),
            {"model__alpha": [0.01, 0.1, 1.0], "model__l1_ratio": [0.1, 0.5, 0.9]}
        ),
        "Ridge": (
            Pipeline([("prep", prep_linear), ("model", Ridge())]),
            {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
        ),
        "Lasso": (
            Pipeline([("prep", prep_linear), ("model", Lasso(max_iter=10000))]),
            {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]}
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


def evaluate_models(X_train, Y_train, X_test, Y_test, cv: int, n_jobs: int):
    backend = 'threading' if IS_WIN else 'loky'
    zoo = build_model_zoo()
    rows = []
    best_name = None
    best_mae = float("inf")
    best_search = None

    for name, (pipe, grid) in zoo.items():
        print(f"\n===== 训练 & 调参：{name} =====")
        search = GridSearchCV(pipe, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=n_jobs, verbose=1)
        # Windows 使用线程后端，避免 spawn 导致的导入风暴
        with parallel_backend(backend, n_jobs=n_jobs):
            search.fit(X_train, Y_train)
        y_pred = search.predict(X_test)

        mae = mean_absolute_error(Y_test, y_pred)
        rmse = mean_squared_error(Y_test, y_pred, squared=False)
        r2 = r2_score(Y_test, y_pred)

        rows.append({"model": name, "test_MAE": mae, "test_RMSE": rmse, "test_R2": r2,
                     "best_params": json.dumps(search.best_params_, ensure_ascii=False)})

        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_search = search

        print(f"[{name}] Test MAE={mae:.3f}, RMSE={rmse:.3f}, R2={r2:.3f}")

    results = pd.DataFrame(rows).sort_values("test_MAE")
    return results, (best_name, best_search)


def plot_pred_vs_true(y_true, y_pred, out_png: str):
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, alpha=0.6)
    lims = [min(min(y_true), min(y_pred)), max(max(y_true), max(y_pred))]
    plt.plot(lims, lims)
    plt.xlabel("True melting point (K)")
    plt.ylabel("Predicted (K)")
    plt.title("Predicted vs. True")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


# -------------------
# 4) 主流程
# -------------------

def main(args):
    warnings.filterwarnings("ignore", category=UserWarning, module=r"matminer\.featurizers\.composition\.orbital")
    # 读入数据（自动识别 Excel/CSV）
    if not os.path.exists(args.input):
        raise FileNotFoundError(f"输入文件不存在：{args.input}")
    if args.input.lower().endswith((".xls", ".xlsx")):
        raw = pd.read_excel(args.input)
    else:
        raw = pd.read_csv(args.input)

    print(f"[INFO] 原始数据：{raw.shape}, 列：{list(raw.columns)}")
    # 把elem_cols里的T和Phase去掉
    elem_cols = get_element_fraction_columns(raw)
    print("elem_cols: ",elem_cols)
    print("[INFO] 检测到 T+Phase，将从相图表推导每个配分的‘近似熔点(液相线)’ ...")
    #每个合金的熔点
    df_for_comp = derive_melting_from_phase_table(raw, elem_cols)
    target_col = "melting_point"

    # 统一获得 composition 对象列
    df_comp, elem_cols_detected = build_composition_objects(df_for_comp)
    print(f"[INFO] 成功生成 composition 列")
    print("elem_cols_detected: ",elem_cols_detected)
    print("df_comp: ",df_comp.shape)
    df_comp.to_excel("含composition被删除T和Phase行4228列14数据.xlsx", index=False)
    # 特征工程
    #df_feat = featurize_with_matminer(df_comp, comp_col="composition")
    #df_feat.to_excel("x.xlsx",index=False)
    df_feat = pd.read_excel("x.xlsx")
    print(f"[INFO] 特征工程完成")
    # 取出目标
    if target_col not in df_feat.columns:
        df_feat[target_col] = df_comp[target_col].values
    y = df_feat[target_col].astype(float).values
    # 特征矩阵
    X = df_feat.drop(columns=[c for c in ["composition", target_col] if c in df_feat.columns], errors="ignore").select_dtypes(include=[np.number])

    print(f"[INFO] 特征矩阵：X={X.shape}, y={y.shape}")

    # 切分训练/测试
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size, random_state=args.seed)

    # 训练 & 对比
    results, (best_name, best_search) = evaluate_models(X_train, y_train, X_test, y_test, cv=args.cv, n_jobs=args.n_jobs)
    print("\n===== 模型对比（按 MAE 升序）=====")
    print(results)

    # 保存输出
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "model_comparison.csv")
    results.to_csv(results_path, index=False)

    best_model_path = os.path.join(args.output_dir, f"best_model__{best_name}.joblib")
    joblib.dump(best_search.best_estimator_, best_model_path)

    feat_cols_path = os.path.join(args.output_dir, "feature_columns.csv")
    pd.DataFrame({"feature": list(X.columns)}).to_csv(feat_cols_path, index=False)

    y_pred_best = best_search.predict(X_test)
    scatter_path = os.path.join(args.output_dir, "pred_vs_true.png")
    plot_pred_vs_true(y_test, y_pred_best, scatter_path)

    print(f"\n[保存成功] 对比表: {results_path}")
    print(f"[保存成功] 最佳模型: {best_model_path}")
    print(f"[保存成功] 特征列: {feat_cols_path}")
    print(f"[保存成功] 预测-真实散点图: {scatter_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Melting point (liquidus) prediction pipeline with matminer features.")
    parser.add_argument("--input", type=str, default="SnMeltingPoint.xlsx",
                        help="数据文件路径（.xlsx/.csv），默认=SnMeltingPoint.xlsx")
    parser.add_argument("--target", type=str, default=None,
                        help="目标列名（若直接有熔点列时可指定）")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="测试集比例")
    parser.add_argument("--cv", type=int, default=5,
                        help="交叉验证折数")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    DEFAULT_N_JOBS = 1 if IS_WIN else -1
    parser.add_argument("--n_jobs", type=int, default=DEFAULT_N_JOBS,
                        help="并行线程数（GridSearchCV）。Windows 默认=1，其他平台默认=-1")
    parser.add_argument("--output_dir", type=str, default="./outputs",
                        help="输出目录")
    args = parser.parse_args()

    main(args)
