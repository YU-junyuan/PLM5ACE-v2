# -*- coding: utf-8 -*-
"""构建协议 B（时间外外部验证）数据划分（43/56 由代码自动计算，无需总表也可运行）。"""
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
    n = len(seqs); ds = DSU(n)
    for i in range(n):
        if len(seqs[i]) < min_len: continue
        for j in range(i + 1, n):
            if len(seqs[j]) < min_len: continue
            if seqs[i] in seqs[j] or seqs[j] in seqs[i]: ds.union(i, j)
    g = collections.defaultdict(list)
    for i, s in enumerate(seqs): g[ds.find(i)].append(s)
    m = {}
    for v in g.values():
        for s in v: m[s] = list(v)
    return m, list(g.values())


def main():
    d = os.path.join(ROOT, "data")
    pos_df = pd.concat([pd.read_csv(f"{d}/pos_train.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/pos_test.csv", encoding="utf-8-sig")], ignore_index=True)
    neg_df = pd.concat([pd.read_csv(f"{d}/neg_train.csv", encoding="utf-8-sig"),
                        pd.read_csv(f"{d}/neg_test.csv", encoding="utf-8-sig")], ignore_index=True)
    pos_df["length"] = pos_df["sequence"].str.len()
    neg_df["length"] = neg_df["sequence"].str.len()
    new_pos = pos_df[pos_df["source_group"] == "新增阳性"]["sequence"].tolist()
    ext_p = set(new_pos)
    pm, _ = cluster_map(pos_df["sequence"].tolist())
    pos_same_cluster_old = set()
    for s in new_pos:
        pos_same_cluster_old |= (set(pm[s]) - ext_p)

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
    nm2, _ = cluster_map(train_neg_df["sequence"].tolist() + list(ext_n))
    extra_neg_drop = set()
    for s in ext_n:
        extra_neg_drop |= (set(nm2.get(s, [])) - ext_n)
    train_neg_df = train_neg_df[~train_neg_df["sequence"].isin(extra_neg_drop)].copy()

    test_pos_df = pos_df[pos_df["sequence"].isin(ext_p)].copy()
    test_neg_df = neg_df[neg_df["sequence"].isin(ext_n)].copy()

    outdir = os.path.join(d, "external_temporal")
    os.makedirs(outdir, exist_ok=True)
    train_pos_df.sort_values("sequence").to_csv(os.path.join(outdir, "train_pos.csv"), index=False, encoding="utf-8-sig")
    train_neg_df.sort_values("sequence").to_csv(os.path.join(outdir, "train_neg.csv"), index=False, encoding="utf-8-sig")
    test_pos_df.sort_values("sequence").to_csv(os.path.join(outdir, "test_pos.csv"), index=False, encoding="utf-8-sig")
    test_neg_df.sort_values("sequence").to_csv(os.path.join(outdir, "test_neg.csv"), index=False, encoding="utf-8-sig")

    import json
    info = {
        "train_pos": int(len(train_pos_df)), "train_neg": int(len(train_neg_df)),
        "test_pos": int(len(test_pos_df)), "test_neg": int(len(test_neg_df)),
        "old_pos_removed_same_cluster_as_new": len(pos_same_cluster_old & set(pos_df["sequence"])),
        "train_neg_extra_cluster_removed": len(extra_neg_drop),
        "test_pos_mean_len": round(float(test_pos_df["length"].mean()), 3),
        "test_neg_mean_len": round(float(test_neg_df["length"].mean()), 3),
    }
    json.dump(info, open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(info)


if __name__ == "__main__":
    main()