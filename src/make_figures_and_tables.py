# -*- coding: utf-8 -*-
"""汇总 PLM5ACE-v2 全部对比实验结果并生成论文级表格与图件（Overleaf 友好：300dpi PNG + PDF 矢量图）。

已完成的模型自动纳入；尚未产出 JSON 的模型（如仍在搜索的 GA）自动跳过，可随时重复运行增量更新。

用法:
    python src/make_figures_and_tables.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_loader import load_xy, load_split
from metrics_utils import compute_metrics
from train_baselines import get_models
import train_ga_bp as gb

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")

DISPLAY_MAP = {
    "LR": "Logistic Regression (LR)",
    "SVM_RBF": "SVM (RBF)",
    "RandomForest": "Random Forest",
    "ExtraTrees": "Extra Trees",
    "GradientBoosting": "Gradient Boosting",
    "AdaBoost": "AdaBoost",
    "KNN": "KNN",
    "GaussianNB": "Gaussian NB",
    "DecisionTree": "Decision Tree",
    "MLP_sklearn": "MLP (sklearn)",
    "BP_MLP": "BP-MLP (default)",
    "ga": "GA-BP (proposed)",
    "random": "Random-Search-BP",
    "CNN_Attn": "CNN-Attention",
    "BiLSTM_Attn": "BiLSTM-Attention",
    "ESM2_Finetune": "ESM2-8M Finetune",
}


def save_fig(fig, stem):
    fig.savefig(os.path.join(RES, stem + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(RES, stem + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {stem}.png / .pdf")


def build_summary_table(protocol):
    rows = []
    base_csv = os.path.join(RES, f"baselines_protocol_{protocol}.csv")
    if os.path.exists(base_csv):
        bdf = pd.read_csv(base_csv)
        for _, r in bdf.iterrows():
            row = {"model_key": r["model"], "group": "Classical ML",
                   "CV_AUC": round(float(r["CV_AUC"]), 4)}
            for k in ["Acc", "Precision", "Recall", "Spec", "F1", "BACC", "MCC", "AUC"]:
                row[k] = round(float(r[f"Test_{k}"]), 4)
            rows.append(row)

    # BP-MLP + GA-BP / Random-BP
    bp_file = os.path.join(RES, f"bp_mlp_protocol_{protocol}.json")
    bp_recorded = False
    if os.path.exists(bp_file):
        data_bp = json.load(open(bp_file, encoding="utf-8"))
        row = {"model_key": "BP_MLP", "group": "Core (Ours)", "CV_AUC": None}
        for k in ["Acc", "Precision", "Recall", "Spec", "F1", "BACC", "MCC", "AUC"]:
            row[k] = round(float(data_bp["BP_MLP"][k]), 4)
        rows.append(row)
        bp_recorded = True
    for meth, disp, grp in [("ga", "GA-BP (proposed)", "Core (Ours)"),
                            ("random", "Random-Search-BP", "Core (Ours)")]:
        p = os.path.join(RES, f"{meth}_bp_protocol_{protocol}.json")
        if not os.path.exists(p):
            continue
        data = json.load(open(p, encoding="utf-8"))
        if not bp_recorded and "BP_MLP" in data:
            row = {"model_key": "BP_MLP", "group": "Core (Ours)", "CV_AUC": None}
            for k in ["Acc", "Precision", "Recall", "Spec", "F1", "BACC", "MCC", "AUC"]:
                row[k] = round(float(data["BP_MLP"][k]), 4)
            rows.append(row)
            bp_recorded = True
        if meth in data:
            row = {"model_key": meth, "group": "Core (Ours)",
                   "CV_AUC": round(float(data[meth]["inner_cv_auc"]), 4)}
            for k in ["Acc", "Precision", "Recall", "Spec", "F1", "BACC", "MCC", "AUC"]:
                row[k] = round(float(data[meth]["test"][k]), 4)
            rows.append(row)

    mod_json = os.path.join(RES, f"modern_models_protocol_{protocol}.json")
    if os.path.exists(mod_json):
        mdata = json.load(open(mod_json, encoding="utf-8"))
        for k in ["CNN_Attn", "BiLSTM_Attn", "ESM2_Finetune"]:
            if k in mdata:
                row = {"model_key": k, "group": "Modern DL", "CV_AUC": None}
                for m in ["Acc", "Precision", "Recall", "Spec", "F1", "BACC", "MCC", "AUC"]:
                    row[m] = round(float(mdata[k][m]), 4)
                rows.append(row)

    df = pd.DataFrame(rows)
    # 排序：组内按 AUC 降序，GA-BP 置顶核心组
    grp_order = {"Core (Ours)": 0, "Classical ML": 1, "Modern DL": 2}
    df["_g"] = df["group"].map(grp_order)
    df = df.sort_values(["_g", "AUC"], ascending=[True, False]).drop(columns=["_g"]).reset_index(drop=True)
    out_csv = os.path.join(RES, f"main_comparison_protocol_{protocol}.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return df


def get_classical_probs(protocol, model_names):
    tr, te, Xtr, ytr, gtr, Xte, yte = load_xy(protocol)
    base_csv = os.path.join(RES, f"baselines_protocol_{protocol}.csv")
    bdf = pd.read_csv(base_csv)
    out = {}
    for name in model_names:
        clf = get_models()[name]
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        pipe.fit(Xtr, ytr)
        prob = pipe.predict_proba(Xte)[:, 1]
        auc_now = roc_auc_score_safe(yte, prob)
        expected = float(bdf.loc[bdf["model"] == name, "Test_AUC"].iloc[0])
        if abs(auc_now - expected) > 0.005:
            print(f"[WARN] {name} recomputed AUC {auc_now:.4f} != CSV {expected:.4f}, skip in ROC")
            continue
        out[name] = prob
    return out, yte


def roc_auc_score_safe(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def get_bp_probs(protocol, kind):
    """用已搜出的最优参数按原 5-seed 协议重训推理测试集，复现预测概率（几秒完成）。"""
    from sklearn.model_selection import train_test_split
    _, _, Xtr, ytr, _, Xte, yte = load_xy(protocol)
    if kind == "bp":
        bp_file = os.path.join(RES, f"bp_mlp_protocol_{protocol}.json")
        if os.path.exists(bp_file):
            data = json.load(open(bp_file, encoding="utf-8"))
            params = gb.default_params()
            expected_auc = float(data["BP_MLP"]["AUC"])
        else:
            p_json = os.path.join(RES, f"ga_bp_protocol_{protocol}.json")
            if not os.path.exists(p_json):
                p_json = os.path.join(RES, f"random_bp_protocol_{protocol}.json")
            if not os.path.exists(p_json):
                return None, yte, None
            params = gb.default_params()
            data = json.load(open(p_json, encoding="utf-8"))
            expected_auc = float(data["BP_MLP"]["AUC"])
    else:
        fname = os.path.join(RES, f"{kind}_bp_protocol_{protocol}.json")
        if not os.path.exists(fname):
            return None, yte, None
        data = json.load(open(fname, encoding="utf-8"))
        params = data[kind]["best_params"]
        expected_auc = float(data[kind]["test"]["AUC"])
    probs = []
    for s in range(5):
        Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=s)
        m, sc, _ = gb.fit_model(params, Xa, ya, Xv, yv, epochs=100, patience=12, seed=s)
        probs.append(gb.predict_prob(m, sc, Xte))
    mean_p = np.mean(probs, axis=0)
    auc_now = roc_auc_score_safe(yte, mean_p)
    if abs(auc_now - expected_auc) > 0.002:
        print(f"[WARN] {kind} protocol {protocol} reproduced AUC {auc_now:.4f} != json {expected_auc:.4f}")
    return mean_p, yte, auc_now


def get_cnn_prob(protocol):
    import torch
    from train_modern_baselines import CNNAttn, train_token_model, pred_token
    jpath = os.path.join(RES, f"modern_models_protocol_{protocol}.json")
    if not os.path.exists(jpath):
        return None, None, None
    expected = float(json.load(open(jpath, encoding="utf-8"))["CNN_Attn"]["AUC"])
    z = np.load(os.path.join(ROOT, "features", "esm2_features.npz"), allow_pickle=True)
    seqs_all = z["sequences"].tolist()
    sidx = {s: i for i, s in enumerate(seqs_all)}
    T_all, M_all = z["T"], z["M"]
    tr, te = load_split(protocol)
    i_tr = [sidx[s] for s in tr["sequence"]]
    i_te = [sidx[s] for s in te["sequence"]]
    Ttr, Mtr, ytr = T_all[i_tr], M_all[i_tr], tr["label"].to_numpy().astype(int)
    Tte, yte = T_all[i_te], te["label"].to_numpy().astype(int)
    torch.set_num_threads(2)
    from sklearn.model_selection import train_test_split
    Xa, Xv_idx, _, _ = train_test_split(np.arange(len(ytr)), ytr, test_size=0.1, stratify=ytr, random_state=42)
    model, sc, _ = train_token_model(CNNAttn, Ttr, Mtr, ytr, Xa, Xv_idx, epochs=60, patience=10, lr=1e-3, seed=42)
    prob = pred_token(model, sc, Tte, M_all[i_te])
    auc_now = roc_auc_score_safe(yte, prob)
    if abs(auc_now - expected) > 0.005:
        print(f"[WARN] CNN reproduced AUC {auc_now:.4f} != json {expected:.4f}, skip")
        return None, yte, None
    return prob, yte, auc_now


def plot_roc(protocol):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.4, 5.6))

    curves = []
    # 1. 经典代表基线
    cprobs, yte = get_classical_probs(protocol, ["LR", "MLP_sklearn"])
    curves.append(("LR", "Logistic Regression (LR)", cprobs.get("LR"), "#4C78A8", "--", 1.6))
    curves.append(("MLP_sklearn", "MLP (sklearn)", cprobs.get("MLP_sklearn"), "#72B7B2", "--", 1.6))

    # 2. 核心模型
    p_bp, _, _ = get_bp_probs(protocol, "bp")
    p_rd, _, _ = get_bp_probs(protocol, "random")
    p_ga, _, _ = get_bp_probs(protocol, "ga")
    curves.append(("BP_MLP", "BP-MLP (default)", p_bp, "#B279A2", "-", 1.8))
    curves.append(("random", "Random-Search-BP", p_rd, "#F58518", "-", 2.0))
    curves.append(("ga", "GA-BP (proposed)", p_ga, "#D62728", "-", 2.8))

    # 3. 现代深度代表
    p_cnn, _, _ = get_cnn_prob(protocol)
    curves.append(("CNN", "CNN-Attention", p_cnn, "#54A24B", "-", 1.8))

    for _, label, prob, color, ls, lw in curves:
        if prob is None:
            continue
        fpr, tpr, _ = roc_curve(yte, prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {roc_auc:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", linewidth=1.2, label="Random (AUC = 0.5000)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    title = "ROC Curves on Protocol A Test Set (Cluster-aware Split)" if protocol == "A" \
        else "ROC Curves on Protocol B External Test Set (Temporal Split)"
    ax.set_title(title, fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.3)
    save_fig(fig, f"fig_roc_protocol_{protocol}")


def resolve_history_path(kind, protocol):
    """只读按协议备份的完整 history（或协议 A 已完整结束时的现场备份），严格避免 A/B 同名覆盖。"""
    import shutil
    bak = os.path.join(RES, f"{kind}_history_protocol_{protocol}_seed42.json")
    if os.path.exists(bak):
        return bak
    final_json = os.path.join(RES, f"{kind}_bp_protocol_{protocol}.json")
    raw = os.path.join(RES, f"{kind}_history_seed42.json")
    if protocol == "A" and os.path.exists(final_json) and os.path.exists(raw):
        try:
            data = json.load(open(raw, encoding="utf-8"))
            if data and max(d["gen"] for d in data) >= 24:
                shutil.copy2(raw, bak)
                return bak
        except Exception:
            pass
    return None


def plot_convergence(protocol):
    ga_p = resolve_history_path("ga", protocol)
    rd_p = resolve_history_path("random", protocol)
    if not ga_p and not rd_p:
        return
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for p, label, color in [(ga_p, "GA-BP", "#D62728"), (rd_p, "Random-Search-BP", "#1F77B4")]:
        if not p:
            continue
        h = json.load(open(p, encoding="utf-8"))
        gens = [d["gen"] for d in h]
        best = [d["best_auc"] for d in h]
        mean = [d["mean_auc"] for d in h]
        ax.plot(gens, best, label=f"{label} (best)", color=color, linewidth=2.2)
        ax.plot(gens, mean, label=f"{label} (population mean)", color=color, linestyle="--", alpha=0.55, linewidth=1.3)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Inner 3-fold CV AUC (Fitness)")
    ax.set_title(f"Hyperparameter Search Convergence (Protocol {protocol})", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.3)
    save_fig(fig, f"fig_convergence_protocol_{protocol}")


def plot_generalization():
    """画 Protocol A Test AUC vs Protocol B External AUC 泛化衰减对比（两协议核心模型齐全后生成）。"""
    fa = os.path.join(RES, "main_comparison_protocol_A.csv")
    fb = os.path.join(RES, "main_comparison_protocol_B.csv")
    if not (os.path.exists(fa) and os.path.exists(fb)):
        return
    a = pd.read_csv(fa).set_index("model_key")
    b = pd.read_csv(fb).set_index("model_key")
    keys = [k for k in ["ga", "random", "BP_MLP", "CNN_Attn", "LR", "MLP_sklearn"] if k in a.index and k in b.index]
    if "ga" not in keys:
        return
    labels = [DISPLAY_MAP[k] for k in keys]
    va = [a.loc[k, "AUC"] for k in keys]
    vb = [b.loc[k, "AUC"] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    b1 = ax.bar(x - w / 2, va, w, label="Protocol A Test AUC (in-domain)", color="#4C78A8")
    b2 = ax.bar(x + w / 2, vb, w, label="Protocol B External AUC (temporal)", color="#F58518")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0.4, 1.03)
    ax.set_ylabel("AUC")
    ax.set_title("Generalization Comparison: In-domain vs Temporal External Validation", fontsize=11)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.3)
    save_fig(fig, "fig_generalization_A_vs_B")


def write_markdown_tables():
    lines = ["# PLM5ACE-v2 主结果对比表（统一阈值 0.5，BACC = (TPR+TNR)/2）",
             "",
             "> 说明：经典 ML 的 CV_AUC 为训练集内层 5 折 StratifiedGroupKFold AUC；GA-BP 与 Random-Search-BP 的 CV_AUC 为搜索得到的内层 3 折最优适应度（口径不同，已在正文注明）；GA-BP / Random-BP 测试指标为最优超参在 5 个随机种子下重训并取预测概率均值的评估结果（当前 seed=42 搜索结果，多 seed 搜索结果待补）。",
             ""]
    for p, name in [("A", "协议 A（簇级防泄漏 8:2 内部划分）"), ("B", "协议 B（时间外新文献外部验证）")]:
        fcsv = os.path.join(RES, f"main_comparison_protocol_{p}.csv")
        if not os.path.exists(fcsv):
            continue
        df = pd.read_csv(fcsv)
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| 模型 | 分组 | 内层 CV AUC | Test AUC | MCC | BACC | Acc | Precision | Recall | Specificity | F1 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, r in df.iterrows():
            disp = DISPLAY_MAP.get(r["model_key"], r["model_key"])
            if r["model_key"] == "ga":
                disp = f"**{disp}**"
            cv = f"{r['CV_AUC']:.4f}" if pd.notna(r["CV_AUC"]) else "—"
            lines.append(f"| {disp} | {r['group']} | {cv} | {r['AUC']:.4f} | {r['MCC']:.4f} | {r['BACC']:.4f} | {r['Acc']:.4f} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['Spec']:.4f} | {r['F1']:.4f} |")
        lines.append("")
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "TABLE_MAIN_RESULTS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    os.makedirs(DOCS, exist_ok=True)
    for p in ["A", "B"]:
        df = build_summary_table(p)
        print(f"Summary table {p}: {len(df)} models -> results/main_comparison_protocol_{p}.csv")
        plot_roc(p)
        plot_convergence(p)
    write_markdown_tables()
    plot_generalization()
    print("All available tables and figures generated.")


if __name__ == "__main__":
    main()
