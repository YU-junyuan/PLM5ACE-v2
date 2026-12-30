# PLM5ACE-v2 从零复现测试记录

> 测试时间：2026-12-30 夜间至 2026-12-31 凌晨（UTC+8）
> 测试目的：在**只使用仓库内文件**的干净目录中，从数据构建到最终结果表完整运行一遍，核对论文主结果能否复现。

## 1. 结论

**主结果可以复现。** 修复数据构建脚本的路径/依赖问题后：

- 数据集 v2 重划分结果与仓库 `data/` 内容一致（CSV 逐字节一致；Excel 9 个工作表单元格逐格一致，仅文件序列化字节数差 1–3 B）。
- ESM2 特征重算在本地 Windows 上与原 `features/` 逐字节一致；在云 CPU（Linux）上存在 float32 级数值差异（特征最大绝对误差 `9.54e-6`，token 表征 `1.43e-5`），序列与 mask 完全一致。
- 经典基线协议 A 的 10 个模型结果与仓库 CSV **逐字节一致**；协议 B 的 LR/SVM/AdaBoost/KNN/GaussianNB/DecisionTree/MLP 完全一致，RF/ExtraTrees/GradientBoosting 有轻微差异（与 sklearn 版本/平台有关，最大 Test AUC 变化 0.0112）。
- BP-MLP、GA-BP、Random-Search-BP 在协议 A 与协议 B 的**最优超参数、内层 3 折适应度、测试集 AUC/MCC/BACC/Acc/F1 与仓库结果完全一致**（Random-BP 协议 B 的 inner CV AUC 仅差 `2.19e-4`，测试指标完全一致）。
- CNN-Attention、BiLSTM-Attention 两协议指标完全一致；ESM2-8M Finetune 存在轻微非确定性（AUC：A 0.8594→0.8599，B 0.7658→0.7686）。
- `src/make_figures_and_tables.py` 可完整重生成 16 个模型的 `main_comparison_protocol_A/B.csv`、`docs/TABLE_MAIN_RESULTS.md` 及 ROC/收敛/泛化图；重生成表格内容与仓库一致。

## 2. 测试环境

| 项目 | 配置 |
|---|---|
| 平台 A（本地 Windows） | AMD Ryzen 7 5700U，16 GB；Python 3.13.5；numpy 2.1.3、pandas 2.2.3、scikit-learn 1.6.1、scipy 1.15.3、torch 2.8.0+cpu、transformers 4.48.1、tensorflow 2.20.0 |
| 平台 B（云 Linux，用于完整训练） | 2 vCPU，4 GB；Python 3.12.11；numpy 1.26.4、pandas 2.2.3、scikit-learn 1.4.0、scipy 1.17.1、torch 2.8.0+cpu、transformers 4.48.1、matplotlib |

## 3. 干净仓库首次运行发现并修复的问题

在只包含 GitHub 仓库文件的干净目录直接执行 README 第一条命令即失败：

1. `src/dsv2_common.py` 把原始输入路径写死为 `D:\项目与论文\ACE肽序列原始数据`，且从 `src/new_pos_candidates.tsv` 读取候选表——该文件未入库，干净克隆必报 `FileNotFoundError`。
2. `src/build_dataset_v2.py` 把输出路径写死为仓库外的 `PLM5ACE_数据集v2`，且读取未入库的 `src/pmcid_to_pmid.json`。
3. `build_dataset_v2.py` 只写出合并总表，未生成训练脚本使用的 `pos_train.csv / pos_test.csv / neg_train.csv / neg_test.csv`。
4. `train_ga_bp.py` 未写出 `bp_mlp_protocol_*.json`，且搜索历史固定写为 `*_history_seed42.json`，协议 B 会覆盖 A 的历史文件。
5. `requirements.txt` 缺少 `matplotlib`；README 复现命令未包含 `export_fasta.py`、协议 B 的现代模型/GA 训练及 `make_figures_and_tables.py`。

已在仓库中修复：新增 `data/raw_sources/`（4 个旧正/负样本原始序列列表与 PMCID→PMID 映射）；脚本全部改为仓库相对路径；`build_dataset_v2.py` 同步导出 4 个划分 CSV；`train_ga_bp.py` 写出 BP-MLP JSON 与协议专属历史文件；README 与 requirements 已同步更新。

## 4. 分阶段复现结果

### 4.1 数据构建

```text
total rows 1161 pos 541 neg 620
pos clusters 369 train 433 test 108
neg clusters 405 train 496 test 124
new pos in train 44 / test 9
split_validation: overlap_pos_neg=0, exact_dup_across_sets=0,
                  substring_leak_pos=0, substring_leak_neg=0
```

| 对比项 | 结果 |
|---|---|
| `PLM5ACE_dataset_v2_split.csv`、4 个划分 CSV | 与仓库原文件逐字节一致 |
| `PLM5ACE_数据集_v2.xlsx` | 9 个工作表 2,500+ 单元格逐格一致；Linux 重建文件 118,542 B（原 118,545 B，差异来自压缩/时间戳元数据） |
| FASTA | 序列内容、条数、顺序一致（Linux 输出为 LF，Windows 原文件为 CRLF，字节数差为换行符） |
| `external_temporal/` CSV / `summary.json` | 数值与内容一致（同样仅 LF/CRLF 差异） |

### 4.2 特征提取

- 本地 Windows 重算：`features/esm2_features.csv` MD5 `71d0a65b74f9ab295d4ed946d7178e30`，`esm2_features.npz` MD5 `9e52e933a4ca937f4aa8f3f90b30520b`，与仓库**逐字节一致**。
- 云 Linux 重算：`X` 最大绝对误差 `9.536743e-6`，`T` 最大绝对误差 `1.4305115e-5`，`M` 与 `sequences` 完全一致（CPU/BLAS 浮点舍入差异，不影响后续指标）。

### 4.3 模型训练（主结果）

| 协议 / 模型 | 仓库原值 AUC / MCC | 复现值 AUC / MCC | 结论 |
|---|---|---|---|
| A / BP-MLP | 0.9241 / 0.6984 | 0.9241 / 0.6984 | 完全一致 |
| A / GA-BP | 0.9171 / 0.6926（最佳 CV 0.889298） | 0.9171 / 0.6926（最佳 CV 0.889298） | 超参数、CV、测试指标全部一致 |
| A / Random-Search-BP | 0.9161 / 0.6847（最佳 CV 0.884921） | 0.9161 / 0.6847（最佳 CV 0.884921） | 超参数、CV、测试指标全部一致 |
| B / BP-MLP | 0.7576 / 0.5290 | 0.7576 / 0.5290 | 完全一致 |
| B / GA-BP | 0.7476 / 0.4867（最佳 CV 0.922424） | 0.7476 / 0.4867（最佳 CV 0.922424） | 超参数、CV、测试指标全部一致 |
| B / Random-Search-BP | 0.7515 / 0.5026（最佳 CV 0.920704） | 0.7515 / 0.5026（最佳 CV 0.920485） | 测试指标一致；CV 差 0.00022 |
| A / CNN-Attention | 0.8982 / 0.6222 | 0.8982 / 0.6222 | 完全一致 |
| A / BiLSTM-Attention | 0.8901 / 0.6374 | 0.8901 / 0.6374 | 完全一致 |
| A / ESM2-Finetune | 0.8594 / 0.5688 | 0.8599 / 0.5611 | 轻微非确定性（AUC +0.0005） |
| B / CNN-Attention | 0.7871 / 0.4748 | 0.7871 / 0.4748 | 完全一致 |
| B / BiLSTM-Attention | 0.7658 / 0.3699 | 0.7658 / 0.3699 | 完全一致 |
| B / ESM2-Finetune | 0.7658 / 0.3770 | 0.7686 / 0.3699 | 轻微非确定性（AUC +0.0028） |

经典基线：协议 A 的 10 个模型 CSV **逐字节一致**。协议 B 差异仅出现在随机性与版本敏感的树模型：RandomForest Test AUC 0.7246→0.7264、ExtraTrees 0.7239→0.7351、GradientBoosting 0.7348→0.7312；其余 7 个模型完全一致。原因判断为 scikit-learn 版本差异（原结果环境版本未锁定），建议复现时固定为 `scikit-learn==1.6.1`、`numpy==2.1.3`、`pandas==2.2.3`、`scipy==1.15.3`、`torch==2.8.0+cpu`、`transformers==4.48.1`。

### 4.4 表格与图件汇总

- `make_figures_and_tables.py` 在云 Linux 上完整运行成功，输出 16 个模型两协议汇总表。
- 重生成的 `main_comparison_protocol_A/B.csv` 与 `docs/TABLE_MAIN_RESULTS.md` **数值和文本内容与仓库一致**（仅 CSV 的 UTF-8 BOM 与末尾换行存在平台差异）。
- ROC、GA/Random 收敛曲线、A/B 泛化对比图均可重新生成。
- `src/make_origin_plots.py` 需要 Windows 版 OriginPro 2024 与 `originpro` 包，本次 Linux 云主机未重跑该脚本；仓库内已保存 `.opju` 工程与导出 PNG。

## 5. 复现命令与耗时

见 README 第 5 节。云 Linux 2 vCPU 实测耗时：现代基线协议 A 约 7 分钟、协议 B 约 5 分钟；BP-MLP + GA-BP + Random-BP 协议 A 约 48 分钟、协议 B 约 68 分钟；表格与图件汇总约 5 分钟。合计约 2 小时 15 分钟。
