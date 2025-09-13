# sn-lmp-solder-ml

> **Sn 基低熔点钎料**：matminer 特征、多模型 GridSearchCV 网格寻优、Top‑K 特征筛选与逆向设计（含回灌重训闭环）

---

## 🔎 模型评估与可视化

### 1) 预测 vs 真实随 Top‑K 变化（视频）

<video src="outputs_fromfiles/pred_vs_true_video.mp4" controls preload="metadata" width="720" style="max-width:100%; border:1px solid #e5e5e5; border-radius:6px;">
  你的浏览器不支持 HTML5 Video。请点击下面的链接查看视频。
</video>

**备用链接**：[▶ 点击播放：pred_vs_true_video.mp4](outputs_fromfiles/pred_vs_true_video.mp4)

说明：展示了当 **Top‑K 特征数量** 从 3 增到 30 时，**预测值 vs 真实值** 的散点逐渐贴近对角线（越贴近越好）。

---

### 2) Top‑K 扫描评估曲线

![Top-K 扫描曲线（MAE / RMSE / R²）](outputs_fromfiles/sweep_curves.png)

说明：在相同训练/测试切分下，对 **Top‑3 → Top‑30** 的特征子集，分别对 8 个模型做 **GridSearchCV(5-fold, MAE)**，并在测试集评估 **MAE / RMSE / R²**。

---

## 🧰 方法概览

- **特征工程**：matminer 组合类（Magpie、ElementFraction、Stoichiometry、ValenceOrbital、AtomicOrbitals、IonProperty、TMetalFraction、YangSolidSolution、Meredig；可选 Miedema）。
- **模型与网格寻优**：ElasticNet、Ridge、Lasso、SVR、KNN、RandomForest、ExtraTrees、GradientBoosting → `GridSearchCV(5-fold, scoring=MAE)`。
- **特征筛选**：用 ExtraTrees 计算重要性，对 **Top‑K（3..30）** 子集分别做全模型网格寻优。
- **逆向设计**：  
  1) 在 Sn 基二元（步长 5%）/ 三元（步长 10%）配比空间枚举候选；  
  2) 用最佳模型预测液相线 → 排序；  
  3) 自动多样化筛选（同体系限额、差异 ≥ 2%）；  
  4) 局部精化（±5%、步长 1%）；  
  5) 自动导出 **称量清单** + **DSC 测试协议**。
- **闭环优化**：将 DSC 实测数据并入旧特征表 → 自动重训（Top‑K 扫描 + 最优模型更新）。

---

## 📁 目录结构（核心）

```text
.
├─ outputs/                       # 训练/评估输出
├─ outputs_fromfiles/             # Top-3..30 扫描结果（含曲线与视频）
├─ inverse_outputs/               # 逆向设计输出
├─ auto_outputs/                  # 一键端到端（候选+多样化+精化+称量+DSC+可选重训）
├─ features.xlsx                  # 已特征化的数据表
├─ feature_columns.csv            # 特征列顺序
├─ feature_importance__tree.csv   # 特征重要性排名
├─ best_model__ExtraTrees.joblib  # 示例最佳模型
├─ SnMeltingPoint.xlsx            # 原始相图数据
├─ melting_point_matminer_pipeline_featureselect.py
├─ melting_point_matminer_pipeline_featureselect_sweep.py
├─ sweep_topk_from_files.py
├─ inverse_design_solder.py
└─ auto_end2end_inverse_design.py
```

---

## 🚀 使用说明

### A) 训练 / 评估

```bash
# 全特征训练（零参数可跑）
python melting_point_matminer_pipeline_featureselect.py

# Top-K 特征训练（示例：使用 Top-55 特征）
python melting_point_matminer_pipeline_featureselect.py --feature_select 55

# Top-3..30 扫描
python melting_point_matminer_pipeline_featureselect_sweep.py --sweep_k 3:30
```

### B) 逆向设计

```bash
python inverse_design_solder.py \
  --model outputs/best_model__ExtraTrees.joblib \
  --feat_cols outputs/feature_columns.csv \
  --systems both --bin_step 0.05 --bin_min 0.05 --ter_step 0.1 --ter_min 0.1 \
  --sn_min 0.40 --topn 100 \
  --output ./inverse_outputs \
  --refine 20
```

**会生成：**

- `candidates_ranked.csv`（粗扫完整榜单）
- `refine_candidates_ranked.csv`（±5% / 1% 局部精化）
- `Experiment_WeighingPlan.csv`（称量克数清单）
- `DSC_protocol.txt`（一页 DSC 测试说明）

### C) 仅候选 + 实验计划（不重训）

```bash
python auto_end2end_inverse_design.py \
  --model outputs/best_model__ExtraTrees.joblib \
  --feat_cols outputs/feature_columns.csv \
  --outdir ./auto_outputs
```

### D) 候选 + 实验计划 + （有新实验数据时）回灌重训

```bash
python auto_end2end_inverse_design.py \
  --model outputs/best_model__ExtraTrees.joblib \
  --feat_cols outputs/feature_columns.csv \
  --base_features features.xlsx \
  --new_data my_new_data.xlsx \
  --outdir ./auto_outputs
```

**会生成：**

- `diverse_top_candidates.csv`：自动多样化候选（避免体系重复）
- `refine_candidates_ranked.csv`：精化后结果
- `Experiment_WeighingPlan.csv`：称量计划（每个元素多少克）
- `DSC_protocol.txt`：一页 DSC 操作说明
- `auto_outputs/retrain_outputs/*`：当传入 `my_new_data.xlsx` 时，自动合并旧数据再训练（Top‑K 扫描）

---

## 📖 结果解读

- **模型对比**：查看 `model_comparison*.csv` 的 `test_MAE / test_RMSE / test_R2`。
- **散点图 / 视频**：`pred_vs_true*.png`、`outputs_fromfiles/pred_vs_true_video.mp4`。
- **Top‑K 曲线**：`sweep_curves.png`。
- **逆向候选**：`diverse_top_candidates.csv`、`refine_candidates_ranked.csv`。
- **实验文件**：`Experiment_WeighingPlan.csv`、`DSC_protocol.txt`。
