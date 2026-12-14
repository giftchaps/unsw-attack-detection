"""Repeatability check: retrain all three models with several seeds and report mean and spread.

    python -m src.seeds              # 5 runs, about 10-15 minutes on a laptop CPU
    python -m src.seeds --runs 3

Each seed changes the validation split, the neural network's starting weights and batch
order, and the random forest's bootstrap samples. The test set never changes. Writes results/seeds.json (the dashboard reads it).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import config as C
from .data import class_weights, prepare
from .decision import decide
from .metrics import evaluate
from .models import train_logreg, train_mlp, train_rf

KEYS = ("macro_f1", "accuracy", "detection_rate", "false_alarm_rate")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=len(C.REPEAT_SEEDS))
    args = parser.parse_args()
    seeds = C.REPEAT_SEEDS[: args.runs] if args.runs <= len(C.REPEAT_SEEDS) else list(range(42, 42 + args.runs))

    runs = []
    for n, seed in enumerate(seeds, 1):
        start = time.perf_counter()
        d = prepare(seed)
        w = class_weights(d["y_train"])
        row = {"seed": seed}
        trained = {
            "logreg": train_logreg(d["X_train"], d["y_train"], w, seed=seed),
            "mlp": train_mlp(d["X_train"], d["y_train"], d["X_val"], d["y_val"], w, seed=seed)[0],
            "rf": train_rf(d["X_train"], d["y_train"], w, seed=seed),
        }
        for key, model in trained.items():
            m = evaluate(d["y_test"], decide(model.predict_proba(d["X_test"])))
            row[key] = {**{k: m[k] for k in KEYS},
                        "recall": {c: m["per_class"][c]["recall"] for c in C.CLASSES}}
        runs.append(row)
        row["best"] = max(C.TRAINED_MODELS, key=lambda k: row[k]["macro_f1"])
        print(f"run {n}/{len(seeds)} (seed {seed}, {time.perf_counter() - start:.0f}s): macro-F1 "
              + " | ".join(f"{C.MODEL_NAMES[k]} {row[k]['macro_f1']:.3f}" for k in C.TRAINED_MODELS))

    summary = {}
    for key in C.TRAINED_MODELS:
        summary[key] = {k: {"mean": float(np.mean([r[key][k] for r in runs])),
                            "std": float(np.std([r[key][k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
                        for k in KEYS}
        summary[key]["recall_mean"] = {c: float(np.mean([r[key]["recall"][c] for r in runs])) for c in C.CLASSES}
    wins = {k: sum(r["best"] == k for r in runs) for k in C.TRAINED_MODELS}
    out = {"seeds": seeds, "runs": runs, "summary": summary, "wins": wins,
           "mlp_beats_logreg": sum(r["mlp"]["macro_f1"] > r["logreg"]["macro_f1"] for r in runs)}
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "seeds.json").write_text(json.dumps(out, indent=2))
    for key in C.TRAINED_MODELS:
        s = summary[key]["macro_f1"]
        print(f"{C.MODEL_NAMES[key]:<20} macro-F1 {s['mean']:.3f} ± {s['std']:.3f}  (best in {wins[key]} of {len(runs)} runs)")
    print("Saved results/seeds.json")


if __name__ == "__main__":
    main()
