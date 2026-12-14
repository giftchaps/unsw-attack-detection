"""Alert-threshold trade-off for the trained models (no retraining needed).

    python -m src.threshold

For each model: sweeps the threshold on validation and test data, picks the recommended
threshold on VALIDATION data only, then reports what that threshold does on the test set.
Writes results/thresholds.json, which the dashboard reads.
"""
from __future__ import annotations

import json

import joblib

from . import config as C
from .data import prepare
from .decision import decide, pick_threshold, sweep
from .metrics import evaluate
from .models import TorchClassifier


def load_trained():
    models = {}
    if (C.ARTIFACTS_DIR / "logreg.joblib").exists():
        models["logreg"] = joblib.load(C.ARTIFACTS_DIR / "logreg.joblib")
    if (C.ARTIFACTS_DIR / "mlp.pt").exists():
        models["mlp"] = TorchClassifier.load(C.ARTIFACTS_DIR / "mlp.pt")
    if (C.ARTIFACTS_DIR / "rf.joblib").exists():
        models["rf"] = joblib.load(C.ARTIFACTS_DIR / "rf.joblib")
    return models


def run(d=None, models=None) -> dict:
    d = d or prepare()
    models = models or load_trained()
    if not models:
        raise SystemExit("No trained models in artifacts/. Run `python -m src.train` first.")
    out = {"target_detection": C.TARGET_DETECTION, "models": {}}
    for key, model in models.items():
        p_val, p_test = model.predict_proba(d["X_val"]), model.predict_proba(d["X_test"])
        val_curve, test_curve = sweep(p_val, d["y_val"]), sweep(p_test, d["y_test"])
        t = pick_threshold(val_curve)
        at_t = evaluate(d["y_test"], decide(p_test, t))
        default = evaluate(d["y_test"], decide(p_test, None))
        out["models"][key] = {
            "chosen_threshold": t,
            "val_curve": val_curve,
            "test_curve": test_curve,
            "test_default": {k: default[k] for k in ("macro_f1", "detection_rate", "false_alarm_rate", "accuracy")},
            "test_at_chosen": {k: at_t[k] for k in ("macro_f1", "detection_rate", "false_alarm_rate", "accuracy")},
        }
        print(f"{C.MODEL_NAMES[key]:<20} threshold {t:.2f} (picked on validation) | test: "
              f"detection {default['detection_rate']:.1%} -> {at_t['detection_rate']:.1%}, "
              f"false alarms {default['false_alarm_rate']:.1%} -> {at_t['false_alarm_rate']:.1%}, "
              f"macro-F1 {default['macro_f1']:.3f} -> {at_t['macro_f1']:.3f}")
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "thresholds.json").write_text(json.dumps(out, indent=2))
    print("Saved results/thresholds.json")
    return out


if __name__ == "__main__":
    run()
