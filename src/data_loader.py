# -*- coding: utf-8 -*-
"""统一数据读取接口：直接读取仓库内 4 个划分 CSV 与预提取的 ESM2 特征。"""
import os
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load_features_map():
    npz = os.path.join(ROOT, "features", "esm2_features.npz")
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)
        return {s: x for s, x in zip(z["sequences"].tolist(), z["X"])}, z["sequences"].tolist()
    csv = os.path.join(ROOT, "features", "esm2_features.csv")
    fdf = pd.read_csv(csv)
    fcols = [c for c in fdf.columns if c.startswith("f")]
    return {s: row.to_numpy(dtype=np.float32) for s, row in zip(fdf["sequence"], fdf[fcols].to_numpy())}, fdf["sequence"].tolist()


def load_split(protocol="A"):
    """返回 (train_df, test_df)，列含 sequence, label, cluster。
    排列顺序：阳性（按序列排序）在前、阴性（按序列排序）在后。"""
    if protocol == "A":
        d = os.path.join(ROOT, "data")
        tr = pd.concat([pd.read_csv(f"{d}/pos_train.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/neg_train.csv", encoding="utf-8-sig")], ignore_index=True)
        te = pd.concat([pd.read_csv(f"{d}/pos_test.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/neg_test.csv", encoding="utf-8-sig")], ignore_index=True)
    else:
        d = os.path.join(ROOT, "data", "external_temporal")
        tr = pd.concat([pd.read_csv(f"{d}/train_pos.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/train_neg.csv", encoding="utf-8-sig")], ignore_index=True)
        te = pd.concat([pd.read_csv(f"{d}/test_pos.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/test_neg.csv", encoding="utf-8-sig")], ignore_index=True)
    return tr, te


def load_xy(protocol="A"):
    tr, te = load_split(protocol)
    fmap, _ = load_features_map()
    Xtr = np.stack([fmap[s] for s in tr["sequence"]])
    Xte = np.stack([fmap[s] for s in te["sequence"]])
    return tr, te, Xtr, tr["label"].to_numpy(dtype=int), tr["cluster"].astype(str).to_numpy(), \
        Xte, te["label"].to_numpy(dtype=int)