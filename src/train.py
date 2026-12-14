"""Train the models and evaluate them once on the official test set.

    python -m src.train                    # all models: baseline, logistic regression, neural network, random forest
    python -m src.train --models logreg    # quick first run: baseline + logistic regression only
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np

from . import config as C
from .data import class_weights, prepare
from .metrics import evaluate
from .models import MajorityClass, train_logreg, train_mlp, train_rf


def timed_predict(model, X):
    start = time.perf_counter()
    pred = model.predict_proba(X).argmax(1)
    ms_per_1k = (time.perf_counter() - start) / max(len(X), 1) * 1000 * 1000
    return pred, ms_per_1k


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="logreg,mlp,rf", help="comma list of: logreg, mlp, rf")
    parser.add_argument("--epochs", type=int, default=C.MLP_MAX_EPOCHS)
    args = parser.parse_args()
    wanted = {m.strip() for m in args.models.split(",") if m.strip()}

    C.ARTIFACTS_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading the official UNSW-NB15 split...")
    d = prepare()
    print(f"  train {len(d['y_train']):,} | validation {len(d['y_val']):,} | test {len(d['y_test']):,} "
          f"| {d['X_train'].shape[1]} features after encoding")
    weights = class_weights(d["y_train"])
    joblib.dump(d["pre"], C.ARTIFACTS_DIR / "preprocessor.joblib")

    metrics_path = C.RESULTS_DIR / "metrics.json"
    results = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    results["train_class_counts"] = {k: int(v) for k, v in d["train_counts"].items()}
    results["test_size"] = int(len(d["y_test"]))
    results["n_features"] = int(d["X_train"].shape[1])
    results.setdefault("models", {})

    def record(key, model, train_seconds, extra=None):
        pred, ms_per_1k = timed_predict(model, d["X_test"])
        m = evaluate(d["y_test"], pred)
        m.update({"train_seconds": train_seconds, "predict_ms_per_1000_flows": ms_per_1k, **(extra or {})})
        results["models"][key] = m
        print(f"  {C.MODEL_NAMES[key]:<20} macro-F1 {m['macro_f1']:.3f} | accuracy {m['accuracy']:.3f} | "
              f"detection {m['detection_rate']:.3f} | false alarms {m['false_alarm_rate']:.3f}")

    print("Majority-class floor...")
    majority = MajorityClass().fit(d["X_train"], d["y_train"])
    joblib.dump(majority, C.ARTIFACTS_DIR / "majority.joblib")
    record("majority", majority, 0.0)

    if "logreg" in wanted:
        print("Training logistic regression...")
        start = time.perf_counter()
        logreg = train_logreg(d["X_train"], d["y_train"], weights)
        seconds = time.perf_counter() - start
        joblib.dump(logreg, C.ARTIFACTS_DIR / "logreg.joblib")
        val_pred = logreg.predict_proba(d["X_val"]).argmax(1)
        record("logreg", logreg, seconds, {"val_macro_f1": evaluate(d["y_val"], val_pred)["macro_f1"]})

    if "mlp" in wanted:
        print("Training the neural network...")
        start = time.perf_counter()
        mlp, history, best_epoch = train_mlp(
            d["X_train"], d["y_train"], d["X_val"], d["y_val"], weights, max_epochs=args.epochs,
            on_epoch=lambda r: print(f"    epoch {r['epoch']:>2}  train loss {r['train_loss']:.4f}  "
                                     f"val loss {r['val_loss']:.4f}  val macro-F1 {r['val_macro_f1']:.3f}"),
        )
        seconds = time.perf_counter() - start
        mlp.save(C.ARTIFACTS_DIR / "mlp.pt")
        (C.ARTIFACTS_DIR / "mlp_history.json").write_text(json.dumps(history, indent=2))
        record("mlp", mlp, seconds, {"best_epoch": best_epoch, "epochs_run": len(history)})

    if "rf" in wanted:
        print("Training the random forest...")
        start = time.perf_counter()
        rf = train_rf(d["X_train"], d["y_train"], weights)
        seconds = time.perf_counter() - start
        joblib.dump(rf, C.ARTIFACTS_DIR / "rf.joblib", compress=3)
        val_pred = rf.predict_proba(d["X_val"]).argmax(1)
        record("rf", rf, seconds, {"val_macro_f1": evaluate(d["y_val"], val_pred)["macro_f1"]})

    metrics_path.write_text(json.dumps(results, indent=2))
    print(f"Saved models to {C.ARTIFACTS_DIR.name}/ and results to {metrics_path.relative_to(C.ROOT)}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":
    main()
