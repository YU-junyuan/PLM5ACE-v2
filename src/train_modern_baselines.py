# -*- coding: utf-8 -*-
"""现代模型对比（回应“旧模型是否过时”的新增对比组）：
1. CNN-Attention：在冻结 ESM2 token 表征（[N, L, 320]）上做 1D 卷积 + 掩码注意力池化。
2. BiLSTM-Attention：在冻结 ESM2 token 表征上做双向 LSTM + 掩码注意力池化。
3. ESM2-Finetune：端到端微调 ESM2-8M（输入原始序列字符串，mean pooling + 分类头）。

以上模型均只在训练集内部做早停与调参，测试集只评估一次，主指标统一阈值 0.5。
用法:
    python src/train_modern_baselines.py --protocol A --model all
    python src/train_modern_baselines.py --smoke   # 连通性测试
"""
import argparse
import copy
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from metrics_utils import compute_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class TokenDataset(Dataset):
    def __init__(self, T, M, y):
        self.T, self.M, self.y = T, M, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.T[i], self.M[i], self.y[i]


class CNNAttn(nn.Module):
    def __init__(self, dim=320, channels=64, dropout=0.2):
        super().__init__()
        self.conv = nn.Conv1d(dim, channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(channels)
        self.score = nn.Linear(channels, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(channels, 1)

    def forward(self, x, mask):
        # x: [B, L, 320] -> conv -> [B, C, L]
        h = torch.relu(self.bn(self.conv(x.transpose(1, 2)))).transpose(1, 2)
        s = self.score(h).squeeze(-1)
        s = s.masked_fill(mask == 0, -1e9)
        w = torch.softmax(s, dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return self.fc(self.drop(pooled)).squeeze(-1)


class BiLSTMAttn(nn.Module):
    def __init__(self, dim=320, hidden=32, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.score = nn.Linear(hidden * 2, 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x, mask):
        h, _ = self.lstm(x)
        s = self.score(h).squeeze(-1).masked_fill(mask == 0, -1e9)
        w = torch.softmax(s, dim=1).unsqueeze(-1)
        pooled = (h * w).sum(dim=1)
        return self.fc(self.drop(pooled)).squeeze(-1)


class ESMMediumFT(nn.Module):
    def __init__(self, model_name="facebook/esm2_t6_8M_UR50D", freeze_layers=0):
        super().__init__()
        from transformers import AutoModel
        self.esm = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        if freeze_layers > 0:
            for p in self.esm.embeddings.parameters():
                p.requires_grad = False
            for layer in self.esm.encoder.layer[:freeze_layers]:
                for p in layer.parameters():
                    p.requires_grad = False
        self.drop = nn.Dropout(0.1)
        self.fc = nn.Linear(self.esm.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.clone().to(h.dtype)
        mask[:, 0] = 0
        rev = torch.flip(mask, dims=[1])
        last_pos = rev.size(1) - 1 - rev.argmax(dim=1)
        mask[torch.arange(mask.size(0)), last_pos] = 0
        m = mask.unsqueeze(-1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.fc(self.drop(pooled)).squeeze(-1)


def train_token_model(model_cls, T, M, y, train_idx, val_idx, epochs=60, patience=10, lr=1e-3, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model_cls()
    # 只在训练折 fit scaler（逐维特征标准化，保持序列长度维）
    Ttr = T[train_idx]
    flat = Ttr.reshape(-1, T.shape[-1])
    sc = StandardScaler().fit(flat)

    def scale(arr):
        n, l, d = arr.shape
        out = sc.transform(arr.reshape(-1, d)).reshape(n, l, d).astype(np.float32)
        return torch.tensor(out)

    ds = TokenDataset(scale(T[train_idx]), torch.tensor(M[train_idx]), torch.tensor(y[train_idx], dtype=torch.float32))
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    Tv = torch.tensor(sc.transform(T[val_idx].reshape(-1, T.shape[-1])).reshape(len(val_idx), -1, T.shape[-1]).astype(np.float32))
    Mv = torch.tensor(M[val_idx])
    yv = y[val_idx]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    from sklearn.metrics import roc_auc_score
    best_auc, best_state, bad = -1, None, 0
    for _ in range(epochs):
        model.train()
        for xb, mb, yb in dl:
            opt.zero_grad(); loss = bce(model(xb, mb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yv, torch.sigmoid(model(Tv, Mv)).numpy())
        if auc > best_auc + 1e-4:
            best_auc, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, sc, best_auc


def pred_token(model, sc, T, M):
    Ts = torch.tensor(sc.transform(T.reshape(-1, T.shape[-1])).reshape(len(T), -1, T.shape[-1]).astype(np.float32))
    with torch.no_grad():
        return torch.sigmoid(model(Ts, torch.tensor(M))).numpy()


def run(protocol="A", which="all", smoke=False):
    z = np.load(os.path.join(ROOT, "features", "esm2_features.npz"), allow_pickle=True)
    seqs_all = z["sequences"].tolist()
    sidx = {s: i for i, s in enumerate(seqs_all)}
    T_all, M_all = z["T"], z["M"]

    from data_loader import load_split
    tr, te = load_split(protocol)

    i_tr = [sidx[s] for s in tr["sequence"]]
    i_te = [sidx[s] for s in te["sequence"]]
    Ttr, Mtr, ytr = T_all[i_tr], M_all[i_tr], tr["label"].to_numpy().astype(int)
    Tte, Mte, yte = T_all[i_te], M_all[i_te], te["label"].to_numpy().astype(int)
    out = {}
    ep, pat = (3, 2) if smoke else (60, 10)

    for name, cls in (("CNN_Attn", CNNAttn), ("BiLSTM_Attn", BiLSTMAttn)):
        if which not in ("all", name):
            continue
        Xa, Xv_idx, ya, yv_idx = train_test_split(np.arange(len(ytr)), ytr, test_size=0.1, stratify=ytr, random_state=42)
        model, sc, cv_auc = train_token_model(cls, Ttr, Mtr, ytr, Xa, Xv_idx, epochs=ep, patience=pat)
        prob = pred_token(model, sc, Tte, Mte)
        m = compute_metrics(yte, prob, threshold=0.5)
        out[name] = m
        print(f"{name} Test AUC={m['AUC']:.4f} MCC={m['MCC']:.4f} BACC={m['BACC']:.4f}")

    if which in ("all", "ESM2_Finetune"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
        ep_ft, pat_ft = (1, 1) if smoke else (8, 3)

        def ft_run(train_seqs, y_tr, eval_seqs, freeze=0, epochs=8, seed=42):
            torch.manual_seed(seed)
            model = ESMMediumFT(freeze_layers=freeze)
            Xa_ids = [tok(s, return_tensors="pt") for s in train_seqs]
            max_l = max(x["input_ids"].shape[1] for x in Xa_ids)
            ids = torch.zeros((len(train_seqs), max_l), dtype=torch.long)
            att = torch.zeros((len(train_seqs), max_l), dtype=torch.long)
            for i, x in enumerate(Xa_ids):
                l = x["input_ids"].shape[1]
                ids[i, :l] = x["input_ids"][0]; att[i, :l] = x["attention_mask"][0]
            ds = torch.utils.data.TensorDataset(ids, att, torch.tensor(y_tr, dtype=torch.float32))
            dl = DataLoader(ds, batch_size=16, shuffle=True)
            opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=3e-5, weight_decay=0.01)
            bce = nn.BCEWithLogitsLoss()
            for _ in range(epochs):
                model.train()
                for xb, ab, yb in dl:
                    opt.zero_grad(); loss = bce(model(xb, ab), yb); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                xe = tok(eval_seqs, return_tensors="pt", padding=True)
                pr = torch.sigmoid(model(xe["input_ids"], xe["attention_mask"])).numpy()
            return pr

        probs = ft_run(tr["sequence"].tolist(), ytr, te["sequence"].tolist(), freeze=0, epochs=ep_ft)
        m_ft = compute_metrics(yte, probs, threshold=0.5)
        out["ESM2_Finetune"] = m_ft
        print(f"ESM2_Finetune Test AUC={m_ft['AUC']:.4f} MCC={m_ft['MCC']:.4f}")

    tag = "smoke_" if smoke else ""
    json.dump(out, open(os.path.join(ROOT, "results", f"{tag}modern_models_protocol_{protocol}.json"), "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["A", "B"], default="A")
    ap.add_argument("--model", choices=["all", "CNN_Attn", "BiLSTM_Attn", "ESM2_Finetune"], default="all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(protocol=args.protocol, which=args.model, smoke=args.smoke)