"""Metrics from the proposal: macro-F1, per-class recall, detection rate and false-alarm rate."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import config as C

NORMAL_IDX = C.CLASSES.index(C.NORMAL)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(C.CLASSES)))
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    is_attack, flagged = y_true != NORMAL_IDX, y_pred != NORMAL_IDX
    n_attack, n_normal = int(is_attack.sum()), int((~is_attack).sum())
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        # Binary view: any attack category counts as "attack"
        "detection_rate": float((is_attack & flagged).sum() / max(n_attack, 1)),
        "false_alarm_rate": float((~is_attack & flagged).sum() / max(n_normal, 1)),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for name, p, r, f, s in zip(C.CLASSES, prec, rec, f1, support)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
