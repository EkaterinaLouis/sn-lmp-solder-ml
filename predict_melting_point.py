
# -*- coding: utf-8 -*-
"""
predict_melting_point.py

功能：
- 批量预测新数据的熔点（K）。支持两类输入：
  A) 直接有化学式列（如 "composition"/"formula"）；
  B) 元素分数宽表（列名为元素符号，行为配分；无需 T/Phase）。
- 自动复用训练时的特征工程（matminer 组合特征），再对齐到训练时保存的 feature_columns.csv，
  加载 best_model__*.joblib 执行预测。
- 输出 predictions.csv（含输入关键列 + predicted_melting_point）。

使用：
python predict_melting_point.py --input new_data.xlsx --model_path best_model__ExtraTrees.joblib --feature_cols feature_columns.csv --output_csv predictions.csv
"""

import os, argparse, re, warnings
import numpy as np
import pandas as pd
from joblib import load
from pymatgen.core.composition import Composition
from pymatgen.core.periodic_table import Element as PMGElement
from matminer.featurizers.composition import (
    ElementFraction, Stoichiometry, ValenceOrbital, AtomicOrbitals, IonProperty,
    TMetalFraction, YangSolidSolution, ElementProperty, Meredig
)

warnings.filterwarnings("ignore", category=UserWarning, module=r"matminer\.featurizers\.composition\.orbital")

def _is_valid_element_symbol(sym: str) -> bool:
    if sym in {"D","T"}: return False
    try: PMGElement(sym); return True
    except Exception: return False

def get_element_fraction_columns(df: pd.DataFrame):
    elem_cols=[]
    for c in df.columns:
        if not np.issubdtype(df[c].dtype, np.number): continue
        c_str=str(c)
        if not _is_valid_element_symbol(c_str): continue
        vals=pd.to_numeric(df[c], errors="coerce").dropna()
        if len(vals)==0: continue
        q99=float(vals.quantile(0.99))
        if q99 <= 1.2 or q99 <= 100.0:
            elem_cols.append(c)
    return elem_cols

def fractions_row_to_composition(row: pd.Series, elem_cols):
    comp_dict={el: float(row[el]) for el in elem_cols if float(row[el]) > 1e-12}
    return Composition(comp_dict)

def guess_formula_column(df: pd.DataFrame):
    CANDS=["composition","formula","Formula","Composition","chemical_formula","Formula_icsd"]
    for k in CANDS:
        if k in df.columns: return k
    obj=[c for c in df.columns if df[c].dtype=="object"]
    import re as _re
    def looks_like_formula(s: str):
        if not isinstance(s,str): return False
        s=s.strip()
        return (len(s)>0) and (_re.search(r"[A-Za-z]", s) is not None) and (_re.fullmatch(r"[A-Za-z0-9\.\-\(\)]+", s) is not None)
    best,ratio=None,0.0
    for c in obj:
        vals=df[c].dropna().astype(str).head(200)
        if len(vals)==0: continue
        r=np.mean([looks_like_formula(v) for v in vals])
        if r>ratio: ratio,best=r,c
    return best if ratio>=0.6 else None

def build_composition_objects(df: pd.DataFrame):
    df=df.copy()
    elem_cols=get_element_fraction_columns(df)
    if len(elem_cols)>=2:
        fracs=df[elem_cols].fillna(0).astype(float)
        row_sum=fracs.sum(axis=1).replace(0, np.nan)
        med=row_sum.median()
        if 95<=med<=105: fracs=fracs/100.0
        elif med>1.5: fracs=fracs.div(row_sum, axis=0).fillna(0.0)
        df[elem_cols]=fracs.values
        df["composition"]=df.apply(lambda r: fractions_row_to_composition(r, elem_cols), axis=1)
        return df, elem_cols
    fcol=guess_formula_column(df)
    if fcol is None:
        raise ValueError("未找到元素分数列或化学式列。")
    def str_to_comp(s):
        try: return Composition(str(s))
        except Exception: return np.nan
    df["composition"]=df[fcol].apply(str_to_comp)
    df=df.dropna(subset=["composition"])
    return df, []

def featurize_with_matminer(df: pd.DataFrame, comp_col="composition"):
    df=df.copy()
    drop_elem_cols=[c for c in df.columns if re.fullmatch(r"[A-Z][a-z]?", str(c)) is not None]
    keep=[c for c in df.columns if c not in drop_elem_cols or c in (comp_col,)]
    df=df[keep]
    feats=[ElementFraction(), Stoichiometry(), Meredig(), ValenceOrbital(), AtomicOrbitals(),
           IonProperty(fast=False), TMetalFraction(), YangSolidSolution(), ElementProperty.from_preset("magpie")]
    for f in feats:
        name=f.__class__.__name__
        try:
            try:
                labels=f.feature_labels()
                overlap=[c for c in labels if c in df.columns]
                if overlap: df=df.drop(columns=overlap, errors="ignore")
            except Exception: pass
            if name=="AtomicOrbitals":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    df=f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
            else:
                df=f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
        except Exception as e:
            print(f"[WARN] {name} 跳过：{e}")
    try:
        from matminer.featurizers.composition import Miedema
        f=Miedema()
        try:
            labels=f.feature_labels(); overlap=[c for c in labels if c in df.columns]
            if overlap: df=df.drop(columns=overlap, errors="ignore")
        except Exception: pass
        df=f.featurize_dataframe(df, comp_col, ignore_errors=True, pbar=False)
    except Exception:
        pass
    df=df[[c for c in df.columns if np.issubdtype(df[c].dtype, np.number) or c==comp_col]]
    df=df.dropna(axis=1, how="all")
    return df

def main(args):
    if not os.path.exists(args.input):
        raise FileNotFoundError(args.input)
    if args.input.lower().endswith((".xls",".xlsx")):
        raw=pd.read_excel(args.input)
    else:
        raw=pd.read_csv(args.input)
    print(f"[INFO] 输入数据: {raw.shape}")

    # 构建 composition + 特征
    df_comp,_=build_composition_objects(raw)
    df_feat=featurize_with_matminer(df_comp, comp_col="composition")

    # 加载训练时的特征列与模型
    feat_cols = pd.read_csv(args.feature_cols)["feature"].tolist()
    model = load(args.model_path)

    # 对齐特征列
    X = df_feat.drop(columns=[c for c in ["composition"] if c in df_feat.columns], errors="ignore").select_dtypes(include=[np.number])
    for c in feat_cols:
        if c not in X.columns:
            X[c]=np.nan
    X=X[feat_cols]

    # 预测
    y_pred = model.predict(X)

    # 组织输出
    out = pd.DataFrame({"predicted_melting_point_K": y_pred})
    # 尽量携带输入中对用户有用的信息列
    carry_cols = [c for c in raw.columns if c not in {"T","Phase"}]
    for c in carry_cols:
        out[c]=raw[c].values[:len(out)] if len(raw[c])>=len(out) else raw[c].tolist()+[np.nan]*(len(out)-len(raw[c]))

    out.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] 已保存预测结果：{args.output_csv}")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Batch prediction for melting point using trained pipeline.")
    p.add_argument("--input", type=str, required=True, help="新数据文件（.xlsx/.csv），含化学式或元素分数列。")
    p.add_argument("--model_path", type=str, default="best_model__ExtraTrees.joblib", help="最佳模型路径（.joblib）。")
    p.add_argument("--feature_cols", type=str, default="feature_columns.csv", help="训练时保存的特征列清单 CSV。")
    p.add_argument("--output_csv", type=str, default="predictions.csv", help="输出CSV。")
    args=p.parse_args()
    main(args)
