# 作图坐标数据（curve_coordinates）

由 `results/probs_cache_protocol_*.json` 与 `results/ga_history_protocol_*_seed42.json` 整理得到的绘图中间表，可直接读入 Origin / R(ggplot2) / Python 重绘：

| 文件 | 内容 |
|---|---|
| `history_A.csv` / `history_B.csv` | GA-BP 与 Random-BP 每代最优/平均适应度（协议 A / B，gen 0–25） |
| `metrics_A.csv` / `metrics_B.csv` | 各模型测试集指标整理表（协议 A / B） |
| `roc_curve_A.csv` / `roc_curve_B.csv` | 各代表模型 ROC 曲线坐标（FPR, TPR） |
| `roc_legend_A.csv` / `roc_legend_B.csv` | ROC 图例标注（模型名 + AUC） |
| `pr_curve_A.csv` / `pr_curve_B.csv` | 各代表模型 PR 曲线坐标（Recall, Precision） |
| `pr_legend_A.csv` / `pr_legend_B.csv` | PR 图例标注（模型名 + AUC） |
