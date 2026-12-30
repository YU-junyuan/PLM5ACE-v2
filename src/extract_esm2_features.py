# -*- coding: utf-8 -*-
"""ESM2-8M 特征提取（与旧 PLM5ACE 特征严格一致的口径）。

模型: facebook/esm2_t6_8M_UR50D (hidden_size = 320)
池化: last_hidden_state 去掉 BOS/EOS (第 1 列到倒数第 1 列) 后做 mean pooling。
已实测验证：对旧序列 KLKFV 重算与旧 Excel 的最大绝对误差 = 4.77e-07 (float32 精度)。

用法:
    python src/extract_esm2_features.py
    python src/extract_esm2_features.py --verify-old "D:\\项目与论文\\ACE肽序列原始数据\\正负样本训练集测试集划分\\ESM2_320维特征"
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def mean_pool(hidden, attention_mask):
    """hidden: [B, L, 320], attention_mask: [B, L] (含 BOS/EOS=1)。
    只统计氨基酸 token（第 1 到 -2 位，且 mask=1）的均值。"""
    mask = attention_mask.clone()
    mask[:, 0] = 0
    # 将最后一个有效 token (EOS) 置 0：翻转找第一个 1 再翻回
    rev = torch.flip(mask, dims=[1])
    last_pos = rev.size(1) - 1 - rev.argmax(dim=1)
    mask[torch.arange(mask.size(0)), last_pos] = 0
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def extract_all(seqs, batch_size=32, device="cpu"):
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    # 为减少 padding，按长度排序提取再还原顺序
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out_feat = [None] * len(seqs)
    out_tok = [None] * len(seqs)
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        batch = [seqs[i] for i in idxs]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        h = model(**enc).last_hidden_state  # [B, L+2, 320]
        pooled = mean_pool(h, enc["attention_mask"]).cpu().numpy()
        for k, i in enumerate(idxs):
            out_feat[i] = pooled[k].astype(np.float32)
            # token 特征只保留氨基酸位置（去掉 BOS/EOS 和 padding）
            valid = int(enc["attention_mask"][k].sum().item()) - 2
            t = h[k, 1:1 + valid].cpu().numpy().astype(np.float32)
            out_tok[i] = t
    max_len = max(len(t) for t in out_tok)
    tok_padded = np.zeros((len(seqs), max_len, 320), dtype=np.float32)
    tok_mask = np.zeros((len(seqs), max_len), dtype=np.float32)
    for i, t in enumerate(out_tok):
        tok_padded[i, :t.shape[0]] = t
        tok_mask[i, :t.shape[0]] = 1.0
    return np.stack(out_feat), tok_padded, tok_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "data", "PLM5ACE_dataset_v2_split.csv"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "features"))
    ap.add_argument("--verify-old", default=None, help="旧 ESM2 特征目录（含 4 个 xlsx），可选")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.csv, encoding="utf-8-sig")
    seqs = df["sequence"].tolist()
    print(f"Extracting ESM2 features for {len(seqs)} sequences...")
    X, T, M = extract_all(seqs)
    np.savez_compressed(
        os.path.join(args.outdir, "esm2_features.npz"),
        sequences=np.array(seqs),
        X=X, T=T, M=M,
    )
    # 同时输出文本 CSV（6 位小数，便于 GitHub 直接保存与查看）
    cols = ["sequence"] + [f"f{i}" for i in range(X.shape[1])]
    out_df = pd.DataFrame(np.column_stack([seqs, np.round(X, 6)]), columns=cols)
    for c in cols[1:]:
        out_df[c] = out_df[c].astype(float)
    csv_path = os.path.join(args.outdir, "esm2_features.csv")
    out_df.to_csv(csv_path, index=False)
    print(f"Saved: {os.path.join(args.outdir, 'esm2_features.npz')} and {csv_path}")

    if args.verify_old and os.path.isdir(args.verify_old):
        mapping = dict(zip(seqs, X))
        errs = []
        for fn in os.listdir(args.verify_old):
            if fn.endswith(".xlsx"):
                old = pd.read_excel(os.path.join(args.verify_old, fn))
                seq_col = "肽序列" if "肽序列" in old.columns else old.columns[1]
                fcols = [c for c in old.columns if str(c).startswith("ESM2_feature_")]
                for _, row in old.iterrows():
                    s = str(row[seq_col]).strip().upper()
                    if s in mapping:
                        errs.append(np.max(np.abs(np.array(row[fcols], dtype=np.float32) - mapping[s])))
        print(f"Old-feature cross-check on {len(errs)} entries: max abs diff = {max(errs):.3e}")


if __name__ == "__main__":
    main()