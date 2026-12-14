"""Turning model probabilities into alerts, with an adjustable alert threshold.

Without a threshold, a flow gets whichever class has the highest probability.
With a threshold t, a flow raises an alert only if P(attack) = 1 - P(Normal) >= t;
it is then labeled with its most likely attack type. Raising t means fewer false
alarms and more missed attacks.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .metrics import evaluate

NORMAL_IDX = C.CLASSES.index(C.NORMAL)


def decide(proba: np.ndarray, threshold: float | None = None) -> np.ndarray:
    if threshold is None:
        return proba.argmax(1)
    p_attack = 1.0 - proba[:, NORMAL_IDX]
    attack_only = proba.copy()
    attack_only[:, NORMAL_IDX] = -1.0
    return np.where(p_attack >= threshold, attack_only.argmax(1), NORMAL_IDX)


def sweep(proba: np.ndarray, y: np.ndarray, grid=C.THRESHOLD_GRID) -> list[dict]:
    rows = []
    for t in grid:
        m = evaluate(y, decide(proba, t))
        rows.append({"threshold": t, "detection_rate": m["detection_rate"],
                     "false_alarm_rate": m["false_alarm_rate"], "macro_f1": m["macro_f1"]})
    return rows


def pick_threshold(val_rows: list[dict], target: float = C.TARGET_DETECTION) -> float:
    """Highest threshold whose validation detection rate is still >= target."""
    ok = [r["threshold"] for r in val_rows if r["detection_rate"] >= target]
    return max(ok) if ok else min(r["threshold"] for r in val_rows)
