# PLM5ACE-v2

PLM5ACE v2：面向 ACE 抑制肽预测的数据集更新、防泄漏重划分、GA-BP 优化与现代模型对比框架。
本仓库为私有备份仓库，用于及时保存数据集 v2、特征与训练代码。

## 1. 数据集 v2 概览

| 集合 | 阳性 | 阴性 | 合计 | 说明 |
|---|---:|---:|---:|---|
| 协议 A（内部簇级 8:2）训练集 | 433 | 496 | 929 | 同类内 ≥3 aa 子串关系连成簇，按簇整体划分，seed=42 |
| 协议 A 测试集（全程封存） | 108 | 124 | 232 | 训练/测试无精确重复、无整条子串跨集泄漏 |
| 协议 B（时间外外部验证）训练集 | 443 | 567 | 1010 | 旧基准数据，剔除与新增肽同簇的 45 条旧阳性 |
| 协议 B 外部测试集 | 53 | 53 | 106 | 阳性为 2025–2026 新文献肽（平均长度 5.08 aa），阴性长度匹配（5.02 aa） |

合计：阳性 541 条（旧 488 + 新增 53），阴性 620 条（旧 626 剔除 6 条冲突）。
6 条从负样本剔除的冲突序列：`AHEPVK`、`GPSMR`、`LNVPGEIVE`、`SLPQ`（原有冲突）、`SY`、`YP`（2026 实测 IC50 = 11.70 / 16.24 μM）。

## 2. 特征口径（已实测核对）

- 模型：`facebook/esm2_t6_8M_UR50D`（`last_hidden_state` 维度 320）。
- 池化：去掉 BOS / EOS 后对氨基酸位置做 mean pooling。
- 一致性核验：全量重算后与旧 4 个 Excel 特征文件（1114 条）逐条对比，最大绝对误差 `4.768e-6`（float32 精度）。
- 本地特征文件：`features/esm2_features.npz`（含 `X` 均值池化特征、`T` token 级表征、`M` 掩码）与 `features/esm2_features.csv`。

## 3. 模型对比分层（避免“只有 LR/MLP 显得过时”）

1. **经典机器学习层**：LR、SVM(RBF)、RF、ExtraTrees、GradientBoosting、AdaBoost、KNN、GaussianNB、DecisionTree、sklearn MLP（10 个，见 `src/train_baselines.py`）。
2. **PLM5ACE 方法核心层**：
   - `BP-MLP`：旧结构固定超参 BP 神经网络（320→128→32→1）；
   - `Random-Search-BP`：与 GA 相同搜索空间、相同评估预算的随机搜索对照；
   - `GA-BP`（主模型）：遗传算法搜索网络结构与超参数（7 维实数染色体），BP/Adam 负责全部权重更新，适应度为内层 3 折分组交叉验证 AUC。
3. **现代深度对比层**（`src/train_modern_baselines.py`）：
   - `CNN-Attention`：基于 ESM2 token 序列的一维卷积 + 掩码注意力池化；
   - `BiLSTM-Attention`：双向 LSTM + 掩码注意力池化；
   - `ESM2-Finetune`：端到端微调 ESM2-8M（原始短序列输入，CPU 可跑）。

## 4. 统一评估口径

- 主表**统一阈值 0.5**；`BACC = (TPR + TNR) / 2`（不再误写为 Accuracy）；`AUC` 独立计算；同时记录 `MCC`、`F1`、`Spec`、`Precision` 和原始 `TP/TN/FP/FN`。
- 所有 sklearn 模型放入 `Pipeline(StandardScaler, clf)`，scaler 只在训练折内 `fit`。
- 交叉验证使用 `StratifiedGroupKFold`（按簇分组，同一簇不跨折）。
- 测试集只在外层超参数冻结后评估，不做测试集调阈值。

## 5. 目录结构与复现

```text
data/
  pos_train.csv, pos_test.csv    # 协议 A 阳性划分（含 IC50、PMID、DOI 溯源列）
  neg_train.csv, neg_test.csv    # 协议 A 阴性划分
  new_pos_candidates.tsv         # 新增阳性候选原始记录（IC50、PMID/PMCID/DOI、期刊）
  external_temporal/             # 协议 B 划分 CSV（train/test_pos.csv、train/test_neg.csv）与 summary.json
features/
  esm2_features.npz / .csv       # 已提取的 1161 条 ESM2 特征（本地生成，约 30 秒可确定性复现，默认留本地）
src/
  data_loader.py                 # 统一数据与特征加载接口（模型直接读取上述 4 个划分 CSV）
  extract_esm2_features.py       # ESM2-8M 特征提取与旧特征一致性核对
  build_external_temporal_split.py # 构建协议 B
  metrics_utils.py               # 统一指标计算
  train_baselines.py             # 10 个经典基线
  train_ga_bp.py                 # BP-MLP / GA-BP / Random-Search-BP
  train_modern_baselines.py      # CNN-Attn / BiLSTM-Attn / ESM2 微调
docs/
  MODEL_FRAMEWORK.md             # 完整模型框架与实验矩阵设计
results/                         # 训练结果输出（已包含首轮 10 个经典基线 A/B 结果 CSV）
```

复现命令（Windows / Python 3.13，已实测环境 torch 2.8.0+cpu、transformers、scikit-learn、tensorflow 2.20）：

```bash
python -m pip install -r requirements.txt
python src/extract_esm2_features.py
python src/build_external_temporal_split.py
python src/train_baselines.py --protocol both
python src/train_modern_baselines.py --protocol A --model all
python src/train_ga_bp.py --protocol A --method all --seed 42
```

连通性测试（小预算验证代码可跑）：`python src/train_ga_bp.py --smoke`、`python src/train_modern_baselines.py --smoke`。
