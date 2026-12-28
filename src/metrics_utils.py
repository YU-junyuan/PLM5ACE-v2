# -*- coding: utf-8 -*-
"""统一指标口径：所有模型主表统一阈值 0.5，BACC=(TPR+TNR)/2，AUC 独立计算。"""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, roc_auc_score,
                             average_precision_score)


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "Acc": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "Spec": tnr,
        "F1": f1_score(y_true, pred, zero_division=0),
        "BACC": (tpr + tnr) / 2.0,
        "MCC": matthews_corrcoef(y_true, pred) if len(np.unique(pred)) > 1 else 0.0,
        "AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "PR_AUC": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "threshold": threshold,
    }