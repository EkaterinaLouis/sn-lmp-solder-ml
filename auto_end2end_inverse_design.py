# -*- coding: utf-8 -*-
"""
auto_end2end_inverse_design.py

一键式：逆向设计 → 候选多样化 → 局部精化 → 实验称量计划 → （可选）回灌重训

必需输入：
  --model        已训练好的最佳模型 joblib（含预处理+回归器）
  --feat_cols    训练时的特征列顺序（feature_columns.csv）

可选（用于回灌再训练）：
  --base_features    旧的特征表（features.xlsx / .csv）
  --new_data         新的实验实测（Ag..Zn 原子分数 + 熔点列；支持 *_K 或 *_C 命名）

默认元素集合：Ag, Al, Au, Bi, Cu, Ga, In, Ni, Pb, Sb, Sn, Zn
默认：二元步长5%、三元步长10%、Sn≥40%、输出最终10个候选，每个系统最多2条、同体系差异≥2%（L1）。

用法示例
--------
# 仅生成候选与实验计划（不会重训）
python auto_end2end_inverse_design.py \
  --model outputs/best_model__ExtraTrees.joblib \
  --feat_cols outputs/feature_columns.csv \
  --outdir ./auto_outputs

# 生成候选 & （拿到新实验数据后）同时回灌重训
python auto_end2end_inverse_design.py \
  --model outputs/best_model__ExtraTrees.joblib \
  --feat_cols outputs/feature_columns.csv \
  --base_features features.xlsx \
  --new_data my_new_data.xlsx \
  --outdir ./auto_outputs
"""

import os, sys, argparse, itertools, warnings, json, platform
IS_WIN = platform.system().lower().startswith("win")
if IS_WIN:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("JOBLIB_TEMP_FOLDER", os.path.abspath("./_joblib_tmp"))
    os.makedirs(os.environ["JOBLIB_TEMP_FOLDER"], exist_ok=True)

import numpy as np
import pandas as pd
import joblib

from pymatgen.core.composition import Composition
from matminer.featurizers.composition import (
    ElementFraction, Stoichiometry, Meredig, ValenceOrbital, AtomicOrbitals, IonProperty,
    TMetalFraction, YangSolidSolution, ElementProperty
)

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_ELEMENTS = ["Ag","Al","Au","Bi","Cu","Ga","In","Ni","Pb","Sb","Sn","Zn"]
ATOMIC_MASS = {
    "Ag":107.8682, "Al":26.9815, "Au":196.9666, "Bi":208.9804, "Cu":63.546,
    "Ga":69.723, "In":114.818, "Ni":58.6934, "Pb":207.2, "Sb":121.760, "Sn":118.710, "Zn":65.38
}

# ---------------------- 特征工程 ----------------------
def featurize_with_matminer(df: pd.DataFrame, comp_col: str = "composition") -> pd.DataFrame:
    df = df.copy()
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
        try:
            if f.__class__.__name__ == "AtomicOrbitals":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
            else:
                df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
        except Exception as e:
            print(f"[WARN] {f.__class__.__name__} 跳过：{e}", file=sys.stderr)
    # 可选 Miedema
    try:
        from matminer.featurizers.composition import Miedema
        f = Miedema()
        df = f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
        print("[OK] Miedema")
    except Exception:
        print("[WARN] Miedema 不可用，跳过。")
    # 仅保留数值列 + composition
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    df = df[num_cols + [comp_col]]
    return df

def align_features(df_feat: pd.DataFrame, feature_columns: list, comp_col: str = "composition") -> pd.DataFrame:
    X = df_feat.drop(columns=[comp_col], errors="ignore").copy()
    X = X.reindex(columns=feature_columns, fill_value=np.nan)
    return X

# ---------------------- 逆向设计：候选生成 ----------------------
def parse_elements(s: str):
    if not s:
        return DEFAULT_ELEMENTS
    return [t.strip() for t in s.split(",") if t.strip()]

def generate_binary(elements, step=0.05, min_frac=0.05, sn_min=0.0):
    fracs = np.arange(min_frac, 1.0-min_frac+1e-12, step)
    for a, b in itertools.combinations(elements, 2):
        for fa in fracs:
            fb = 1.0 - fa
            if fb < min_frac - 1e-12:
                continue
            comp = {a: float(fa), b: float(fb)}
            if sn_min > 0 and comp.get("Sn", 0.0) < sn_min:
                continue
            yield comp

def generate_ternary(elements, step=0.1, min_frac=0.1, sn_min=0.0):
    grid = np.arange(min_frac, 1.0 - 2*min_frac + 1e-12, step)
    for a, b, c in itertools.combinations(elements, 3):
        for fa in grid:
            rem1 = 1.0 - fa
            fb_vals = np.arange(min_frac, rem1 - min_frac + 1e-12, step)
            for fb in fb_vals:
                fc = 1.0 - fa - fb
                if fc < min_frac - 1e-12: 
                    continue
                comp = {a: float(fa), b: float(fb), c: float(fc)}
                if sn_min > 0 and comp.get("Sn", 0.0) < sn_min:
                    continue
                yield comp

def dict_to_formula(d: dict):
    return " ".join(f"{k}{v:.3f}" for k, v in sorted(d.items()))

def l1_distance(a: dict, b: dict, keys: list):
    return sum(abs(a.get(k,0.0) - b.get(k,0.0)) for k in keys)

def system_key(d: dict, tol=1e-8):
    els = sorted([k for k, v in d.items() if v > tol])
    return tuple(els)

def inverse_design(model, feature_columns, elements, outdir, bin_step, bin_min, ter_step, ter_min, sn_min,
                   target_total, per_system, min_delta, refine_top, refine_span=0.05, refine_step=0.01, topn_export=100):
    os.makedirs(outdir, exist_ok=True)

    # 枚举候选
    cands = []
    for comp in generate_binary(elements, bin_step, bin_min, sn_min):
        cands.append(comp)
    for comp in generate_ternary(elements, ter_step, ter_min, sn_min):
        cands.append(comp)
    print(f"[INFO] 枚举候选：{len(cands)}")

    # 特征化 + 预测
    df = pd.DataFrame({"composition": [Composition(c) for c in cands]})
    df_feat = featurize_with_matminer(df, comp_col="composition")
    X = align_features(df_feat, feature_columns, comp_col="composition")
    y_pred = model.predict(X.values)

    res = pd.DataFrame({
        "formula": [dict_to_formula(c) for c in cands],
        "prediction_K": y_pred
    })
    for e in elements:
        res[e] = [c.get(e, 0.0) for c in cands]
    res = res.sort_values("prediction_K").reset_index(drop=True)

    res.to_csv(os.path.join(outdir, "candidates_ranked.csv"), index=False)
    res.head(topn_export).to_csv(os.path.join(outdir, "topN_candidates.csv"), index=False)
    print(f"[保存] candidates_ranked.csv / topN_candidates.csv")

    # 多样化选择
    selected = []
    per_sys_count = {}
    for _, row in res.iterrows():
        comp = {e: float(row[e]) for e in elements if row[e] > 1e-9}
        key = system_key(comp)
        if per_sys_count.get(key, 0) >= per_system:
            continue
        too_close = False
        for s in selected:
            if system_key(s["comp"]) == key:
                if l1_distance(s["comp"], comp, elements) < min_delta:
                    too_close = True
                    break
        if too_close:
            continue
        selected.append({"comp": comp, "prediction_K": float(row["prediction_K"])})
        per_sys_count[key] = per_sys_count.get(key, 0) + 1
        if len(selected) >= target_total:
            break

    sel_df = pd.DataFrame([{
        "formula": dict_to_formula(s["comp"]),
        "prediction_K": s["prediction_K"],
        **{e: s["comp"].get(e, 0.0) for e in elements}
    } for s in selected])
    sel_path = os.path.join(outdir, "diverse_top_candidates.csv")
    sel_df.to_csv(sel_path, index=False)
    print(f"[保存] 多样化候选：{sel_path}（共 {len(sel_df)} 条）")

    # 局部精化（围绕前 refine_top 条）
    seeds = selected[:refine_top]
    fine_records = []
    for s in seeds:
        comp = s["comp"]
        keys = list(comp.keys())
        if len(keys) == 2:
            a, b = keys
            center = comp[a]
            grid = np.arange(-refine_span, refine_span + 1e-12, refine_step)
            for da in grid:
                fa = center + da
                fb = 1.0 - fa
                if fa < bin_min or fb < bin_min: continue
                cand = {a: fa, b: fb}
                if sn_min > 0 and cand.get("Sn", 0.0) < sn_min: continue
                fine_records.append(cand)
        elif len(keys) == 3:
            a, b, c = keys
            grid = np.arange(-refine_span, refine_span + 1e-12, refine_step)
            for da in grid:
                for db in grid:
                    fa = comp[a] + da
                    fb = comp[b] + db
                    fc = 1.0 - fa - fb
                    if min(fa, fb, fc) < ter_min - 1e-12: continue
                    cand = {a: fa, b: fb, c: fc}
                    if sn_min > 0 and cand.get("Sn", 0.0) < sn_min: continue
                    fine_records.append(cand)
        # >3 元暂不精化（设计是二/三元）

    out_ref = None
    if fine_records:
        df_ref = pd.DataFrame({"composition": [Composition(c) for c in fine_records]})
        df_ref_feat = featurize_with_matminer(df_ref, comp_col="composition")
        X_ref = align_features(df_ref_feat, feature_columns, comp_col="composition")
        y_ref = model.predict(X_ref.values)
        out_ref = pd.DataFrame({
            "formula": [" ".join(f"{k}{v:.3f}" for k, v in sorted(c.items())) for c in fine_records],
            "prediction_K": y_ref
        })
        for e in elements:
            out_ref[e] = [c.get(e, 0.0) for c in fine_records]
        out_ref = out_ref.drop_duplicates().sort_values("prediction_K").reset_index(drop=True)
        out_ref.to_csv(os.path.join(outdir, "refine_candidates_ranked.csv"), index=False)
        print(f"[保存] refine_candidates_ranked.csv（{len(out_ref)} 条）")

    return res, sel_df, out_ref

# ---------------------- 实验称量计划 ----------------------
def atomic_to_mass_fractions(comp: dict):
    num = {e: comp.get(e, 0.0) * ATOMIC_MASS[e] for e in ATOMIC_MASS}
    total = sum(num.values())
    if total <= 0: return {e: 0.0 for e in ATOMIC_MASS}
    return {e: num[e] / total for e in ATOMIC_MASS}

def make_weighing_plan(df_candidates: pd.DataFrame, elements, outdir, batch_mass_g=10.0, replicates=2):
    rows = []
    sid = 1
    for _, r in df_candidates.iterrows():
        comp = {e: float(r[e]) for e in elements if r[e] > 1e-9}
        wfrac = atomic_to_mass_fractions(comp)
        for rep in range(1, replicates+1):
            grams = {e: wfrac[e] * batch_mass_g for e in elements}
            rows.append({
                "sample_id": f"S{sid:03d}R{rep}",
                "formula": " ".join(f"{k}{v:.3f}" for k, v in sorted(comp.items())),
                "prediction_K": float(r["prediction_K"]),
                "batch_mass_g": batch_mass_g,
                **{f"g_{e}": grams[e] for e in elements},
                **{f"w_{e}": wfrac[e] for e in elements},
                **{f"x_{e}": comp.get(e,0.0) for e in elements},
            })
        sid += 1
    plan = pd.DataFrame(rows)
    plan_path = os.path.join(outdir, "Experiment_WeighingPlan.csv")
    plan.to_csv(plan_path, index=False)
    print(f"[保存] 实验称量计划：{plan_path}")
    return plan

def write_dsc_protocol(outdir, ramp_rate=10.0, t_start=25.0, t_end=350.0, gas="N2/Ar 20–50 mL/min", pan="Al/Al2O3 sealed"):
    txt = f"""DSC 实验建议（可按仪器与材料特性微调）
- 校准：用 In/Tin 标样校准温度与热流；做空盘基线
- 样品：5–15 mg 颗粒/薄片；清洁干燥；尽量减少氧化
- 坩埚：{pan}
- 保护气氛：{gas}
- 升温程序：
  1) {t_start} °C → {t_end} °C ，升温速率 {ramp_rate} °C/min
  2) 可做两轮（升温-降温-再升温），通常取第二次升温曲线
- 数据读取：
  * Solidus(固相线) ≈ 吸热峰起始（onset）
  * Liquidus(液相线) ≈ 吸热峰结束（endset/offset） ← 本项目用作“熔点”
- 单位：若以 °C 读数，存档时请 +273.15 转为 K
"""
    path = os.path.join(outdir, "DSC_protocol.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[保存] DSC 实验建议：{path}")

# ---------------------- 回灌再训练（可选） ----------------------
COMMON_TARGET_KEYS = ["melting", "melting_point", "meltingpoint", "tm", "t_m", "Tm", "MeltingT", "Melting_T", "MeltingPoint"]

def guess_target_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        lc = str(c).lower()
        if any(k in lc for k in COMMON_TARGET_KEYS):
            if pd.api.types.is_numeric_dtype(df[c]):
                return c
    if "melting_point" in df.columns:
        return "melting_point"
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        return numeric_cols[-1]
    raise ValueError("无法识别目标列，请检查或显式指定。")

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

def select_topk_by_tree(X_train: pd.DataFrame, y_train: np.ndarray, seed: int, n_jobs: int):
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("model", ExtraTreesRegressor(n_estimators=400, random_state=seed, n_jobs=n_jobs))])
    pipe.fit(X_train, y_train)
    importances = pipe.named_steps["model"].feature_importances_
    order = np.argsort(importances)[::-1]
    feats = np.array(X_train.columns)[order]
    imps = importances[order]
    df_rank = pd.DataFrame({"feature": feats, "importance": imps, "rank": np.arange(1, len(feats)+1)})
    return df_rank

def retrain_with_new_data(base_features_path, new_data_path, outdir, seed=42, cv=5, n_jobs=1, k_from=3, k_to=30):
    # 读旧特征
    if base_features_path.lower().endswith((".xls",".xlsx")):
        base_df = pd.read_excel(base_features_path)
    else:
        base_df = pd.read_csv(base_features_path)
    target_col = guess_target_column(base_df)
    y_base = base_df[target_col].astype(float).values
    X_base = base_df.drop(columns=[c for c in ["composition", target_col] if c in base_df.columns], errors="ignore").select_dtypes(include=[np.number])

    # 读新数据（支持 *_K 或 *_C；若只有 *_C 自动 +273.15）
    if new_data_path.lower().endswith((".xls",".xlsx")):
        new_df_raw = pd.read_excel(new_data_path)
    else:
        new_df_raw = pd.read_csv(new_data_path)
    # 归一化原子分数，生成 composition
    def normalize_row(row):
        vals = np.array([row.get(e, 0.0) for e in DEFAULT_ELEMENTS], dtype=float)
        s = vals.sum()
        if s <= 0: return {e: 0.0 for e in DEFAULT_ELEMENTS}
        vals = vals / s
        return {e: float(v) for e, v in zip(DEFAULT_ELEMENTS, vals)}
    rows = []
    # 自动找熔点列
    mp_col = None
    for cand in ["melting_point_K", "melting_point", "Liquidus_K", "T_K", "T"]:
        if cand in new_df_raw.columns:
            mp_col = cand; c_in_K=True; break
    if mp_col is None:
        for cand in ["melting_point_C", "Liquidus_C"]:
            if cand in new_df_raw.columns:
                mp_col = cand; c_in_K=False; break
    if mp_col is None:
        raise ValueError("在新数据里找不到熔点列。支持列名：melting_point_K/melting_point 或 melting_point_C。")
    for _, r in new_df_raw.iterrows():
        fracs = normalize_row(r)
        comp = Composition({e: fracs[e] for e in DEFAULT_ELEMENTS if fracs[e] > 1e-12})
        mp_val = float(r[mp_col])
        if not c_in_K: mp_val = mp_val + 273.15
        d = dict(fracs); d["composition"] = comp; d[target_col] = mp_val
        rows.append(d)
    new_feat_df = pd.DataFrame(rows)
    # 特征工程
    new_feat_df = featurize_with_matminer(new_feat_df, comp_col="composition")
    if target_col not in new_feat_df.columns:
        new_feat_df[target_col] = [d[target_col] for d in rows]
    # 合并
    union_cols = sorted(set(base_df.columns) | set(new_feat_df.columns))
    base_u = base_df.reindex(columns=union_cols)
    new_u  = new_feat_df.reindex(columns=union_cols)
    merged = pd.concat([base_u, new_u], ignore_index=True)
    os.makedirs(outdir, exist_ok=True)
    merged_path = os.path.join(outdir, "features_merged.xlsx")
    merged.to_excel(merged_path, index=False)
    print(f"[保存] 合并后的特征表：{merged_path}")

    # 训练/评估（Top-K 扫描）
    y = merged[target_col].astype(float).values
    X_all = merged.drop(columns=[c for c in ["composition", target_col] if c in merged.columns], errors="ignore").select_dtypes(include=[np.number])
    X_train, X_test, y_train, y_test = train_test_split(X_all, y, test_size=0.2, random_state=seed)
    # 排名一次
    rank_df = select_topk_by_tree(X_train, y_train, seed=seed, n_jobs=n_jobs)
    rank_path = os.path.join(outdir, "feature_importance__tree_retrain.csv")
    rank_df.to_csv(rank_path, index=False)
    print(f"[保存] 新的特征重要性排名：{rank_path}")

    summary_rows = []
    for K in range(k_from, min(k_to, X_train.shape[1]) + 1):
        topk = rank_df["feature"].head(K).tolist()
        X_tr = X_train[topk].copy(); X_te = X_test[topk].copy()
        label = f"__top{K}_retrain"
        results, best_name, best_search, results_path, best_model_path = evaluate_models(
            X_tr, y_train, X_te, y_test, cv=cv, n_jobs=n_jobs, seed=seed, label=label, out_dir=outdir
        )
        best_row = results.iloc[0]
        summary_rows.append({
            "K": K, "best_model": best_name,
            "test_MAE": float(best_row["test_MAE"]),
            "test_RMSE": float(best_row["test_RMSE"]),
            "test_R2": float(best_row["test_R2"]),
            "results_file": os.path.basename(results_path),
            "best_model_file": os.path.basename(best_model_path)
        })
    summary = pd.DataFrame(summary_rows).sort_values("K")
    summary_path = os.path.join(outdir, "retrain_sweep_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"[保存] 重训汇总：{summary_path}")

    # 画趋势图
    try:
        plt.figure(figsize=(7,5))
        plt.plot(summary["K"], summary["test_MAE"], label="MAE")
        plt.plot(summary["K"], summary["test_RMSE"], label="RMSE")
        plt.twinx()
        plt.plot(summary["K"], summary["test_R2"], label="R2")
        plt.title("Retrain: Test metrics vs K")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "retrain_curves.png"), dpi=150)
        plt.close()
    except Exception as e:
        print(f"[WARN] 无法绘制趋势图：{e}")

# ---------------------- 主流程 ----------------------
def main(args):
    os.makedirs(args.outdir, exist_ok=True)

    # 读取模型与特征列顺序
    model = joblib.load(args.model)
    feat_cols_df = pd.read_csv(args.feat_cols)
    feature_columns = feat_cols_df["feature"].tolist() if "feature" in feat_cols_df.columns else feat_cols_df.columns.tolist()

    # A) 逆向设计 + 多样化 + 精化
    res_all, res_diverse, res_refine = inverse_design(
        model=model, feature_columns=feature_columns, elements=parse_elements(args.elements),
        outdir=args.outdir, bin_step=args.bin_step, bin_min=args.bin_min, ter_step=args.ter_step, ter_min=args.ter_min, sn_min=args.sn_min,
        target_total=args.target_total, per_system=args.per_system, min_delta=args.min_delta,
        refine_top=args.refine_top, refine_span=args.refine_span, refine_step=args.refine_step, topn_export=args.topn
    )

    # B) 实验称量计划 + DSC 说明
    # 选择用于实验的最终候选：优先使用精化结果（若有），否则用多样化结果；截取 target_total 条
    final_df = (res_refine if res_refine is not None and len(res_refine)>0 else res_diverse).head(args.target_total).copy()
    plan = make_weighing_plan(final_df, parse_elements(args.elements), args.outdir, batch_mass_g=args.batch_mass_g, replicates=args.replicates)
    write_dsc_protocol(args.outdir, ramp_rate=args.ramp_rate, t_start=args.t_start, t_end=args_t_end, gas=args.gas, pan=args.pan)

    # C) （可选）回灌再训练
    if args.base_features and args.new_data:
        retrain_with_new_data(
            base_features_path=args.base_features,
            new_data_path=args.new_data,
            outdir=os.path.join(args.outdir, "retrain_outputs"),
            seed=args.seed, cv=args.cv, n_jobs=args.n_jobs, k_from=args.k_from, k_to=args.k_to
        )
    else:
        print("[INFO] 未提供 --base_features 与 --new_data，跳过回灌重训。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-click inverse design → diverse selection → refine → weighing plan → (optional) retrain.")
    parser.add_argument("--model", type=str, required=True, help="最佳模型 joblib 文件")
    parser.add_argument("--feat_cols", type=str, required=True, help="训练时的特征列（feature_columns.csv）")
    parser.add_argument("--elements", type=str, default=",".join(DEFAULT_ELEMENTS), help="参与设计的元素集合，逗号分隔")
    parser.add_argument("--outdir", type=str, default="./auto_outputs", help="输出目录")

    # inverse design controls
    parser.add_argument("--bin_step", type=float, default=0.05, help="二元步长（默认 5%）")
    parser.add_argument("--bin_min", type=float, default=0.05, help="二元最小分数（默认 5%）")
    parser.add_argument("--ter_step", type=float, default=0.1, help="三元步长（默认 10%）")
    parser.add_argument("--ter_min", type=float, default=0.1, help="三元最小分数（默认 10%）")
    parser.add_argument("--sn_min", type=float, default=0.40, help="锡的最小原子分数（默认 0.40）")
    parser.add_argument("--topn", type=int, default=100, help="导出 topN 候选用于人工浏览（默认 100）")

    # diversity & refine
    parser.add_argument("--target_total", type=int, default=10, help="最终希望给实验的候选数量（默认 10 条）")
    parser.add_argument("--per_system", type=int, default=2, help="同一体系（同一元素集合）最多选几条（默认 2）")
    parser.add_argument("--min_delta", type=float, default=0.02, help="同体系内配比分差下限（L1，默认 0.02≈2%）")
    parser.add_argument("--refine_top", type=int, default=20, help="对前多少条做局部精化（默认 20）")
    parser.add_argument("--refine_span", type=float, default=0.05, help="局部精化范围（±，默认 0.05=5%）")
    parser.add_argument("--refine_step", type=float, default=0.01, help="局部精化步长（默认 0.01=1%）")

    # weighing & DSC
    parser.add_argument("--batch_mass_g", type=float, default=10.0, help="每个样品称量总质量（g）")
    parser.add_argument("--replicates", type=int, default=2, help="每个配方重复次数（默认 2）")
    parser.add_argument("--ramp_rate", type=float, default=10.0, help="DSC 升温速率（°C/min）")
    parser.add_argument("--t_start", type=float, default=25.0, help="DSC 起始温度（°C）")
    parser.add_argument("--t_end", type=float, default=350.0, help="DSC 终止温度（°C）")
    parser.add_argument("--gas", type=str, default="N2/Ar 20–50 mL/min", help="保护气氛")
    parser.add_argument("--pan", type=str, default="Al/Al2O3 sealed", help="坩埚类型")

    # retrain (optional)
    parser.add_argument("--base_features", type=str, default="", help="已有特征表（features.xlsx 或 .csv）")
    parser.add_argument("--new_data", type=str, default="", help="新实验数据（原子分数 + 熔点，支持 *_K 或 *_C 列）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--cv", type=int, default=5, help="交叉验证折数")
    DEFAULT_N_JOBS = 1 if IS_WIN else -1
    parser.add_argument("--n_jobs", type=int, default=DEFAULT_N_JOBS, help="并行（Win 默认 1，其他平台 -1）")
    parser.add_argument("--k_from", type=int, default=3, help="重训：Top-K 起点")
    parser.add_argument("--k_to", type=int, default=30, help="重训：Top-K 终点")

    args = parser.parse_args()
    # fix small typo in write_dsc_protocol argument name
    args_t_end = args.t_end
    main(args)
