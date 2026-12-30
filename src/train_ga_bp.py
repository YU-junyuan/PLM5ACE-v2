# -*- coding: utf-8 -*-
"""BP-MLP、GA-BP（主模型）与同预算 Random Search-BP（对照）。

GA-BP 说明（与论文方法口径一致）：
- 染色体为 7 维实数向量，编码网络结构与超参数：
  [h1, h2, log10(lr), log10(l2), dropout1, dropout2, batch_size_idx]
- GA 负责搜索结构与超参数，BP（反向传播 + Adam weight_decay）负责权重更新；
  个体适应度 = 内层 3 折 StratifiedGroupKFold 验证 AUC 均值（早停）。
- 提供 --smoke 仅做代码连通性测试（极小预算），正式跑请去掉 --smoke。

用法:
    python src/train_ga_bp.py --protocol A --mode all --seed 42
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from metrics_utils import compute_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BOUNDS = np.array([
    [64, 256],       # h1 -> {64,128,256}
    [16, 64],        # h2 -> {16,32,64}
    [-4.0, -2.30103],# log10(lr)
    [-5.0, -2.0],    # log10(l2)
    [0.0, 0.4],      # dropout1
    [0.0, 0.4],      # dropout2
    [0, 2],          # batch idx -> {16,32,64}
], dtype=float)


def decode(ind):
    x = np.clip(np.array(ind, dtype=float), BOUNDS[:, 0], BOUNDS[:, 1])
    h1 = min([64, 128, 256], key=lambda v: abs(v - x[0]))
    h2 = min([16, 32, 64], key=lambda v: abs(v - x[1]))
    lr = float(10 ** x[2])
    l2 = float(10 ** x[3])
    d1, d2 = float(x[4]), float(x[5])
    bs = {0: 16, 1: 32, 2: 64}[int(round(x[6]))]
    return dict(h1=h1, h2=h2, lr=lr, l2=l2, dropout1=d1, dropout2=d2, batch_size=bs)


def default_params():
    return dict(h1=128, h2=32, lr=1e-3, l2=0.01, dropout1=0.3, dropout2=0.3, batch_size=32)


class MLPDropout(nn.Module):
    def __init__(self, input_dim=320, h1=128, h2=32, d1=0.3, d2=0.3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.drop1 = nn.Dropout(d1)
        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.drop2 = nn.Dropout(d2)
        self.fc3 = nn.Linear(h2, 1)
        self.act = nn.Tanh()

    def forward(self, x):
        x = self.drop1(self.act(self.bn1(self.fc1(x))))
        x = self.drop2(self.act(self.bn2(self.fc2(x))))
        return self.fc3(x).squeeze(-1)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_model(p, Xtr, ytr, Xva, yva, epochs=100, patience=12, seed=42, device="cpu"):
    set_seed(seed)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = torch.tensor(scaler.transform(Xtr), dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(scaler.transform(Xva), dtype=torch.float32)
    model = MLPDropout(320, p["h1"], p["h2"], p["dropout1"], p["dropout2"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["l2"])
    bce = nn.BCEWithLogitsLoss()
    ds = TensorDataset(Xtr_s, ytr_t)
    gen = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=p["batch_size"], shuffle=True, generator=gen, drop_last=True)
    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = bce(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            prob = torch.sigmoid(model(Xva_t.to(device))).cpu().numpy()
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(yva, prob))
        if auc > best_auc + 1e-4:
            best_auc, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best_auc


def predict_prob(model, scaler, X, device="cpu"):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(scaler.transform(X), dtype=torch.float32).to(device))).cpu().numpy()


def inner_cv_auc(params, X, y, groups, epochs=100, patience=12, seed=42):
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    aucs = []
    for tr_idx, va_idx in cv.split(X, y, groups):
        _, _, auc = fit_model(params, X[tr_idx], y[tr_idx], X[va_idx], y[va_idx],
                              epochs=epochs, patience=patience, seed=seed)
        aucs.append(auc)
    return float(np.mean(aucs))


def tournament(pop, fits, k=3, rng=None):
    rng = rng or np.random
    idx = rng.choice(len(pop), size=k, replace=False)
    best = idx[np.argmax([fits[i] for i in idx])]
    return np.array(pop[best], dtype=float)


def sbx_cross(p1, p2, eta=20.0, pc=0.9, rng=None):
    rng = rng or np.random
    c1, c2 = p1.copy(), p2.copy()
    if rng.rand() > pc:
        return c1, c2
    for j in range(len(p1)):
        if rng.rand() < 0.5:
            u = rng.rand()
            beta = (2 * u) ** (1 / (eta + 1)) if u <= 0.5 else (1 / (2 * (1 - u))) ** (1 / (eta + 1))
            lo, hi = BOUNDS[j]
            a = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])
            b = 0.5 * ((1 - beta) * p1[j] + (1 + beta) * p2[j])
            c1[j], c2[j] = a, b
    return np.clip(c1, BOUNDS[:, 0], BOUNDS[:, 1]), np.clip(c2, BOUNDS[:, 0], BOUNDS[:, 1])


def poly_mutate(p, eta=20.0, pm=None, rng=None):
    rng = rng or np.random
    pm = pm or (1.0 / len(p))
    c = p.copy()
    for j in range(len(p)):
        if rng.rand() < pm:
            lo, hi = BOUNDS[j]
            u = rng.rand()
            delta = (2 * u) ** (1 / (eta + 1)) - 1 if u < 0.5 else 1 - (2 * (1 - u)) ** (1 / (eta + 1))
            c[j] = c[j] + delta * (hi - lo)
    return np.clip(c, BOUNDS[:, 0], BOUNDS[:, 1])


def search(X, y, groups, method="ga", pop_size=20, n_gen=25, epochs=100, patience=12, seed=42, protocol="A"):
    rng = np.random.RandomState(seed)
    history = []
    cache = {}

    def eval_ind(ind):
        key = tuple(np.round(np.clip(ind, BOUNDS[:, 0], BOUNDS[:, 1]), 6))
        if key not in cache:
            cache[key] = inner_cv_auc(decode(key), X, y, groups, epochs=epochs, patience=patience, seed=seed)
        return cache[key]

    pop = []
    for _ in range(pop_size):
        pop.append(BOUNDS[:, 0] + rng.rand(len(BOUNDS)) * (BOUNDS[:, 1] - BOUNDS[:, 0]))
    pop[0] = np.array([128, 32, np.log10(1e-3), np.log10(0.01), 0.3, 0.3, 1])  # 种子个体 = 旧默认超参
    fits = [eval_ind(ind) for ind in pop]
    history.append({"gen": 0, "best_auc": max(fits), "mean_auc": float(np.mean(fits))})
    t0 = time.time()
    for g in range(1, n_gen + 1):
        order = np.argsort(fits)[::-1]
        elites = [np.array(pop[i]) for i in order[:2]]
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            p1 = tournament(pop, fits, rng=rng)
            p2 = tournament(pop, fits, rng=rng)
            c1, c2 = sbx_cross(p1, p2, rng=rng) if method == "ga" else (rng.rand(len(BOUNDS)), rng.rand(len(BOUNDS)))
            if method != "ga":
                c1 = BOUNDS[:, 0] + c1 * (BOUNDS[:, 1] - BOUNDS[:, 0])
            new_pop.append(poly_mutate(c1, rng=rng) if method == "ga" else c1)
        pop = [np.array(x) for x in new_pop]
        fits = [eval_ind(ind) for ind in pop]
        history.append({"gen": g, "best_auc": max(fits), "mean_auc": float(np.mean(fits)),
                        "elapsed_min": round((time.time() - t0) / 60, 2)})
        print(f"[{method}] gen {g}/{n_gen} best AUC={max(fits):.4f} mean AUC={np.mean(fits):.4f}")
        json.dump(history, open(os.path.join(ROOT, "results", f"{method}_history_protocol_{protocol}_seed{seed}.json"), "w"), indent=2)
    best_ind = pop[int(np.argmax(fits))]
    return decode(best_ind), max(fits), history


def load_protocol_data(protocol):
    from data_loader import load_xy
    tr, te, Xtr, ytr, gtr, Xte, yte = load_xy(protocol)
    return Xtr, ytr, gtr, Xte, yte


def run(protocol="A", method="all", seed=42, smoke=False):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    Xtr, ytr, gtr, Xte, yte = load_protocol_data(protocol)
    pop_size, n_gen, epochs, patience = (4, 2, 15, 4) if smoke else (20, 25, 100, 12)

    # 1) BP-MLP 固定超参对照（5 个 seed 测试集）
    base_p = default_params()
    bp_probs = []
    for s in range(5):
        Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=s)
        m, sc, _ = fit_model(base_p, Xa, ya, Xv, yv, epochs=epochs, patience=patience, seed=s)
        bp_probs.append(predict_prob(m, sc, Xte))
    m_bp = compute_metrics(yte, np.mean(bp_probs, axis=0), threshold=0.5)

    results = {"protocol": protocol, "BP_MLP": {k: float(v) for k, v in m_bp.items()}}
    tag = "smoke_" if smoke else ""
    json.dump(results, open(os.path.join(ROOT, "results", f"{tag}bp_mlp_protocol_{protocol}.json"), "w"), indent=2)
    print("BP-MLP Test:", {k: round(v, 4) for k, v in m_bp.items() if k not in ("TP", "TN", "FP", "FN")})

    methods = ["ga", "random"] if method == "all" else [method]
    for meth in methods:
        best_p, best_cv_auc, _ = search(Xtr, ytr, gtr, method=meth, pop_size=pop_size, n_gen=n_gen,
                                        epochs=epochs, patience=patience, seed=seed, protocol=protocol)
        # 用最优超参在完整训练集上按 5 个 seed 重训（内切 10% 早停），测试集报均值
        probs = []
        cv_aucs = []
        from sklearn.model_selection import StratifiedKFold
        for s in range(5):
            Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=s)
            m, sc, auc_v = fit_model(best_p, Xa, ya, Xv, yv, epochs=epochs, patience=patience, seed=s)
            probs.append(predict_prob(m, sc, Xte))
        mean_p = np.mean(probs, axis=0)
        m_te = compute_metrics(yte, mean_p, threshold=0.5)
        results[meth] = {"best_params": best_p, "inner_cv_auc": best_cv_auc,
                         "test": {k: float(v) for k, v in m_te.items()}}
        tag = "smoke_" if smoke else ""
        json.dump(results, open(os.path.join(ROOT, "results", f"{tag}{meth}_bp_protocol_{protocol}.json"), "w"), indent=2)
        print(f"{meth.upper()}-BP Test AUC={m_te['AUC']:.4f} MCC={m_te['MCC']:.4f} params={best_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["A", "B"], default="A")
    ap.add_argument("--method", choices=["all", "ga", "random"], default="all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run(protocol=args.protocol, method=args.method, seed=args.seed, smoke=args.smoke)
