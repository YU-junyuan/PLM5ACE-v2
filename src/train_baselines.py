# -*- coding: utf-8 -*-
"""经典基线（10 个 sklearn 模型）：全部走 sklearn Pipeline（StandardScaler 折内 fit），
5 折 StratifiedGroupKFold（按簇分组，组不跨折），主表统一阈值 0.5。
支持协议 A（内部 8:2 划分）与协议 B（时间外外部验证）。

用法:
    python src/train_baselines.py --protocol A
    python src/train_baselines.py --protocol B
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from metrics_utils import compute_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def get_models(seed=42):
    return {
        "LR": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, class_weight="balanced", random_state=seed),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=200, random_state=seed),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "GaussianNB": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "MLP_sklearn": MLPClassifier(hidden_layer_sizes=(128, 32), activation="tanh", alpha=0.01,
                                     max_iter=500, early_stopping=True, random_state=seed),
    }


def load_features(csv_path):
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    npz_path = os.path.join(ROOT, "features", "esm2_features.npz")
    if os.path.exists(npz_path):
        z = np.load(npz_path, allow_pickle=True)
        fmap = {s: x for s, x in zip(z["sequences"].tolist(), z["X"])}
        X = np.stack([fmap[s] for s in df["sequence"]])
    else:
        raise FileNotFoundError("未找到 features/esm2_features.npz，请先运行 src/extract_esm2_features.py")
    y = df["label"].to_numpy().astype(int)
    groups = df["cluster"].astype(str).to_numpy()
    return df, X, y, groups


def run_protocol(protocol):
    from data_loader import load_xy
    tr_df, te_df, Xtr, ytr, gtr, Xte, yte = load_xy(protocol)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    outdir = os.path.join(ROOT, "results")
    os.makedirs(outdir, exist_ok=True)
    for name, clf in get_models().items():
        cv_probs = np.zeros_like(ytr, dtype=float)
        for tr_idx, va_idx in cv.split(Xtr, ytr, gtr):
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
            pipe.fit(Xtr[tr_idx], ytr[tr_idx])
            cv_probs[va_idx] = pipe.predict_proba(Xtr[va_idx])[:, 1]
        cv_m = compute_metrics(ytr, cv_probs, threshold=0.5)
        final_pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        final_pipe.fit(Xtr, ytr)
        te_prob = final_pipe.predict_proba(Xte)[:, 1]
        te_m = compute_metrics(yte, te_prob, threshold=0.5)
        row = {"protocol": protocol, "model": name}
        for k, v in cv_m.items():
            row[f"CV_{k}"] = round(float(v), 4) if k not in ("TP", "TN", "FP", "FN") else v
        for k, v in te_m.items():
            row[f"Test_{k}"] = round(float(v), 4) if k not in ("TP", "TN", "FP", "FN") else v
        results.append(row)
        print(f"[{protocol}] {name:15s} CV-AUC={cv_m['AUC']:.4f} Test-AUC={te_m['AUC']:.4f} Test-MCC={te_m['MCC']:.4f}")
        pd.DataFrame(results).to_csv(os.path.join(outdir, f"baselines_protocol_{protocol}.csv"), index=False)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["A", "B", "both"], default="both")
    args = ap.parse_args()
    if args.protocol in ("A", "both"):
        run_protocol("A")
    if args.protocol in ("B", "both"):
        run_protocol("B")