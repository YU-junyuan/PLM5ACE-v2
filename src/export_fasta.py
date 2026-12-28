# -*- coding: utf-8 -*-
"""从划分 CSV 一键导出标准 FASTA 文件（协议 A 与协议 B）。
用法: python src/export_fasta.py
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def write_fasta(df, path, prefix):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(df["sequence"], 1):
            f.write(f">{prefix}_{i:04d} | cluster={df.iloc[i-1]['cluster']}\n{s}\n")


def main():
    d = os.path.join(ROOT, "data")
    for name in ["pos_train", "pos_test", "neg_train", "neg_test"]:
        df = pd.read_csv(os.path.join(d, f"{name}.csv"), encoding="utf-8-sig")
        write_fasta(df, os.path.join(d, f"{name}.fasta"), name)
    pos_all = pd.concat([pd.read_csv(os.path.join(d, "pos_train.csv"), encoding="utf-8-sig"),
                         pd.read_csv(os.path.join(d, "pos_test.csv"), encoding="utf-8-sig")], ignore_index=True)
    neg_all = pd.concat([pd.read_csv(os.path.join(d, "neg_train.csv"), encoding="utf-8-sig"),
                         pd.read_csv(os.path.join(d, "neg_test.csv"), encoding="utf-8-sig")], ignore_index=True)
    write_fasta(pos_all, os.path.join(d, "pos_all.fasta"), "pos_all")
    write_fasta(neg_all, os.path.join(d, "neg_all.fasta"), "neg_all")

    ext = os.path.join(d, "external_temporal")
    for name in ["train_pos", "train_neg", "test_pos", "test_neg"]:
        df = pd.read_csv(os.path.join(ext, f"{name}.csv"), encoding="utf-8-sig")
        write_fasta(df, os.path.join(ext, f"{name}.fasta"), f"ext_{name}")
    print("FASTA files exported to data/ and data/external_temporal/")


if __name__ == "__main__":
    main()
