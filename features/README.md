# ESM2 特征文件说明

本目录存放由 `src/extract_esm2_features.py` 预计算得到的 1161 条序列的 ESM2 特征（`facebook/esm2_t6_8M_UR50D`，320 维 mean pooling）：

- `esm2_features.csv`：ID + 320 维特征，文本可读
- `esm2_features.npz`：numpy 压缩包，训练脚本直接读取，速度更快

若不使用本目录缓存，也可运行 `python src/extract_esm2_features.py` 从序列重新生成（需联网下载 HuggingFace 模型）。
