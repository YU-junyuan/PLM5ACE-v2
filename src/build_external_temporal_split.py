# -*- coding: utf-8 -*-
"""构建协议 B（时间外外部验证）数据划分。

规则：
- 外部测试阳性 = 全部 53 条新增阳性（2025–2026 文献来源 + 冲突改判的 SY/YP）。
- 从训练阳性中剔除与外部阳性同簇（≥3 aa 整条子串连通）的旧阳性，避免变相泄漏。
- 外部测试阴性 = 从旧负样本（已剔除 6 条冲突）中，按簇选取平均长度接近外部阳性的簇，
  凑至约 53 条（1:1），并从训练负样本中剔除其同簇序列。
"""
import collections
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def cluster_map(seqs, min_len=3):
    n = len(seqs)
    ds = DSU(n)
    for i in range(n):
        if len(seqs[i]) < min_len:
            continue
        for j in range(i + 1, n):
            if len(seqs[j]) < min_len:
                continue
            if seqs[i] in seqs[j] or seqs[j] in seqs[i]:
                ds.union(i, j)
    g = collections.defaultdict(list)
    for i, s in enumerate(seqs):
        g[ds.find(i)].append(s)
    m = {}
    for k, v in g.items():
        for s in v:
            m[s] = list(v)
    return m, list(g.values())


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "PLM5ACE_dataset_v2_split.csv"), encoding="utf-8-sig")
    pos_df = df[df["label"] == 1].copy()
    neg_df = df[df["label"] == 0].copy()
    new_pos = pos_df[pos_df["source_group"] == "新增阳性"]["sequence"].tolist()
    ext_p = set(new_pos)

    pm, _ = cluster_map(pos_df["sequence"].tolist())
    # 训练集中所有与外部阳性同簇的旧阳性都剔除（从训练集去掉，也不放进测试集，避免外部集混入旧序列）
    pos_same_cluster_old = set()
    for s in new_pos:
        pos_same_cluster_old |= (set(pm[s]) - ext_p)

    # 阴性：按簇选择平均长度接近外部阳性的簇
    neg_seqs = neg_df["sequence"].tolist()
    nm, nclusters = cluster_map(neg_seqs)
    target_len = np.mean([len(s) for s in new_pos])
    nclusters.sort(key=lambda c: (abs(np.mean([len(x) for x in c]) - target_len), len(c)))
    ext_n = set()
    for c in nclusters:
        if len(ext_n) + len(c) <= 58:
            ext_n |= set(c)
        if len(ext_n) >= 53:
            break

    train_pos_df = pos_df[~pos_df["sequence"].isin(ext_p) & ~pos_df["sequence"].isin(pos_same_cluster_old)].copy()
    train_neg_df = neg_df[~neg_df["sequence"].isin(ext_n)].copy()
    # 再兜底剔除任何与外部测试存在同簇的训练负样本
    nm2, _ = cluster_map(train_neg_df["sequence"].tolist() + list(ext_n))
    extra_neg_drop = set()
    for s in ext_n:
        extra_neg_drop |= (set(nm2.get(s, [])) - ext_n)
    train_neg_df = train_neg_df[~train_neg_df["sequence"].isin(extra_neg_drop)].copy()

    train_df = pd.concat([train_pos_df, train_neg_df]).sort_values("sequence").reset_index(drop=True)
    test_pos_df = pos_df[pos_df["sequence"].isin(ext_p)].copy()
    test_neg_df = neg_df[neg_df["sequence"].isin(ext_n)].copy()
    test_df = pd.concat([test_pos_df, test_neg_df]).sort_values("sequence").reset_index(drop=True)

    outdir = os.path.join(ROOT, "data", "external_temporal")
    os.makedirs(outdir, exist_ok=True)
    train_df.to_csv(os.path.join(outdir, "train.csv"), index=False, encoding="utf-8-sig")
    test_df.to_csv(os.path.join(outdir, "test.csv"), index=False, encoding="utf-8-sig")

    def write_fasta(sub, name):
        with open(os.path.join(outdir, name), "w", encoding="utf-8") as f:
            for i, s in enumerate(sub["sequence"], 1):
                f.write(f">{'pos' if sub.iloc[0]['label']==1 else 'neg'}_{i}\n{s}\n")
    for lab, tag in ((1, "pos"), (0, "neg")):
        write_fasta(train_df[train_df["label"] == lab], f"train_{tag}.fasta")
        write_fasta(test_df[test_df["label"] == lab], f"test_{tag}.fasta")

    info = {
        "train_pos": int(len(train_pos_df)), "train_neg": int(len(train_neg_df)),
        "test_pos": int(len(test_pos_df)), "test_neg": int(len(test_neg_df)),
        "old_pos_removed_same_cluster_as_new": len(pos_same_cluster_old & set(pos_df["sequence"])),
        "train_neg_extra_cluster_removed": len(extra_neg_drop),
        "test_pos_mean_len": round(float(test_pos_df["length"].mean()), 3),
        "test_neg_mean_len": round(float(test_neg_df["length"].mean()), 3),
    }
    print(info)
    import json
    json.dump(info, open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()