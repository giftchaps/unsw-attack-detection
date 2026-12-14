"""Dashboard for the CSCI 6660 term project: watch the models classify network traffic.

    streamlit run app.py
"""
from __future__ import annotations

import json
import time
from collections import deque

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src.data import load_csv
from src.decision import decide
from src.models import TorchClassifier

st.set_page_config(page_title="Network attack detection · UNSW-NB15", layout="wide")

NORMAL_IDX = C.CLASSES.index(C.NORMAL)
TICK_SECONDS = 0.5
FEED_ROWS = 12


# ---------- loading ----------

@st.cache_resource
def load_models():
    pre = joblib.load(C.ARTIFACTS_DIR / "preprocessor.joblib")
    models = {}
    if (C.ARTIFACTS_DIR / "mlp.pt").exists():
        models["mlp"] = TorchClassifier.load(C.ARTIFACTS_DIR / "mlp.pt")
    if (C.ARTIFACTS_DIR / "logreg.joblib").exists():
        models["logreg"] = joblib.load(C.ARTIFACTS_DIR / "logreg.joblib")
    if (C.ARTIFACTS_DIR / "rf.joblib").exists():
        models["rf"] = joblib.load(C.ARTIFACTS_DIR / "rf.joblib")
    return pre, models


@st.cache_data
def load_test_set():
    df = load_csv(C.TEST_CSV)
    pre, _ = load_models()
    X = pre.transform(df)
    y = df[C.CLASS_COL].map({n: i for i, n in enumerate(C.CLASSES)}).to_numpy()
    show = df[["proto", "service", "state", "dur", "sbytes", "dbytes"]].reset_index(drop=True)
    return X, y, show


def load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


if not (C.ARTIFACTS_DIR / "preprocessor.joblib").exists():
    st.title("Network attack detection")
    st.error("No trained models yet. Run `python -m src.train` first, then reload this page.")
    st.stop()

pre, MODELS = load_models()
if not MODELS:
    st.error("No trained models found in artifacts/. Run `python -m src.train`.")
    st.stop()
X_TEST, Y_TEST, SHOW = load_test_set()
METRICS = load_json(C.RESULTS_DIR / "metrics.json") or {"models": {}}
HISTORY = load_json(C.ARTIFACTS_DIR / "mlp_history.json")
THRESH = load_json(C.RESULTS_DIR / "thresholds.json")
SEEDS = load_json(C.RESULTS_DIR / "seeds.json")


# ---------- replay state ----------

def stream_order(mode: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(Y_TEST))
    if mode == "Rare-attack spotlight":
        # Every 4th flow is one of the rare attack types, so they show up on screen
        rare_ids = [C.CLASSES.index(c) for c in C.RARE_CLASSES]
        rare = rng.permutation(np.flatnonzero(np.isin(Y_TEST, rare_ids)))
        common = order[~np.isin(Y_TEST[order], rare_ids)]
        mixed = []
        for i in range(max(len(rare), 1)):
            mixed.extend(common[i * 3:(i + 1) * 3])
            if i < len(rare):
                mixed.append(rare[i])
        mixed.extend(common[len(rare) * 3:])
        order = np.array(mixed, dtype=int)
    return order


def new_stats():
    return {
        "seen": 0, "correct": 0, "caught": 0, "missed": 0, "false_alarms": 0, "normal_ok": 0,
        "per_class_seen": np.zeros(len(C.CLASSES), int), "per_class_right": np.zeros(len(C.CLASSES), int),
    }


def reset(mode: str):
    st.session_state.order = stream_order(mode, seed=int(time.time()))
    st.session_state.pos = 0
    st.session_state.mode = mode
    st.session_state.stats = {k: new_stats() for k in MODELS}
    st.session_state.feed = deque(maxlen=FEED_ROWS * 3)
    st.session_state.disagree = deque(maxlen=8)
    st.session_state.running = False


def reset_counters():
    st.session_state.stats = {k: new_stats() for k in MODELS}
    st.session_state.feed = deque(maxlen=FEED_ROWS * 3)
    st.session_state.disagree = deque(maxlen=8)


def outcome(true_i: int, pred_i: int) -> str:
    if true_i == NORMAL_IDX:
        return "Normal OK" if pred_i == NORMAL_IDX else "False alarm"
    if pred_i == NORMAL_IDX:
        return "MISSED"
    return "Caught" if pred_i == true_i else "Wrong type"


def step(n: int, threshold):
    order, pos = st.session_state.order, st.session_state.pos
    if pos >= len(order):
        st.session_state.running = False
        return
    idx = order[pos:pos + n]
    st.session_state.pos = pos + len(idx)
    probs = {k: m.predict_proba(X_TEST[idx]) for k, m in MODELS.items()}
    calls = {k: decide(p, threshold) for k, p in probs.items()}
    for j, i in enumerate(idx):
        t = int(Y_TEST[i])
        row_preds = {}
        for k, p in probs.items():
            pi = int(calls[k][j])
            row_preds[k] = (pi, float(p[j, pi]), float(1.0 - p[j, NORMAL_IDX]))
            s = st.session_state.stats[k]
            s["seen"] += 1
            s["correct"] += pi == t
            s["per_class_seen"][t] += 1
            s["per_class_right"][t] += pi == t
            if t == NORMAL_IDX:
                s["false_alarms"] += pi != NORMAL_IDX
                s["normal_ok"] += pi == NORMAL_IDX
            else:
                s["caught"] += pi != NORMAL_IDX
                s["missed"] += pi == NORMAL_IDX
        st.session_state.feed.appendleft((int(i), t, row_preds))
        if len(row_preds) >= 2:
            if len({v[0] for v in row_preds.values()}) > 1:
                st.session_state.disagree.appendleft((int(i), t, row_preds))


if "order" not in st.session_state:
    reset("Realistic mix")


# ---------- sidebar ----------

with st.sidebar:
    st.header("Controls")
    available = [k for k in ("rf", "mlp", "logreg") if k in MODELS]
    model_key = st.radio("Model on screen", available, format_func=lambda k: C.MODEL_NAMES[k])
    mode = st.radio("Traffic stream", ["Realistic mix", "Rare-attack spotlight"],
                    help="Spotlight puts a rare attack (Analysis, Backdoor, Shellcode, Worms) in every 4th flow.")
    speed = st.select_slider("Flows per second", options=[2, 5, 10, 25, 50, 100, 250], value=10)
    rec = (THRESH or {}).get("models", {}).get(model_key, {}).get("chosen_threshold")
    use_t = st.toggle("Use alert threshold",
                      help="Only raise an alert when the model's probability of 'attack' (1 − P(Normal)) "
                           "is at least the threshold. Higher = fewer false alarms, more missed attacks.")
    t_val = st.slider("Alert when P(attack) ≥", 0.50, 0.99, value=float(rec or 0.77), step=0.01, disabled=not use_t)
    if rec:
        st.caption(f"Recommended: {rec:.2f}, picked on validation data as the highest threshold that still "
                   f"catches {C.TARGET_DETECTION:.0%} of attacks.")
    threshold = t_val if use_t else None
    if st.session_state.get("threshold_used", threshold) != threshold:
        reset_counters()
    st.session_state.threshold_used = threshold
    c1, c2, c3 = st.columns(3)
    if c1.button("Start", use_container_width=True, type="primary"):
        if mode != st.session_state.mode:
            reset(mode)
        st.session_state.running = True
    if c2.button("Pause", use_container_width=True):
        st.session_state.running = False
    if c3.button("Reset", use_container_width=True):
        reset(mode)
    st.caption(f"Test set: {len(Y_TEST):,} flows the models never saw during training.")
    st.caption(f"Streamed so far: {st.session_state.pos:,}")


# ---------- page ----------

st.title("Network attack detection on UNSW-NB15")
st.caption("Logistic regression vs. a neural network vs. a random forest · CSCI 6660 term project · Gift Chapfuradombo")

tab_live, tab_train, tab_results = st.tabs(["Live traffic replay", "Training", "Results"])

RESULT_COLORS = {
    "Caught": "#1f7a4d", "Wrong type": "#8a6d1f", "MISSED": "#b0402a",
    "False alarm": "#b0402a", "Normal OK": "#6b6960",
}
MODEL_COLORS = alt.Scale(domain=[C.MODEL_NAMES["rf"], C.MODEL_NAMES["mlp"], C.MODEL_NAMES["logreg"]],
                         range=["#3d6b8f", "#1c1c1a", "#a8a59b"])
SHOWN = [k for k in ("rf", "mlp", "logreg") if k in MODELS]

with tab_live:
    s = st.session_state.stats[model_key]
    attacks_seen = s["caught"] + s["missed"]
    normals_seen = s["normal_ok"] + s["false_alarms"]
    m = st.columns(5)
    m[0].metric("Flows analyzed", f"{s['seen']:,}")
    m[1].metric("Attacks caught", f"{s['caught']:,}")
    m[2].metric("Attacks missed", f"{s['missed']:,}")
    m[3].metric("False alarms", f"{s['false_alarms']:,}")
    m[4].metric("Exact class right", f"{s['correct'] / s['seen']:.1%}" if s["seen"] else "–")
    if s["seen"]:
        st.caption(
            f"Detection rate so far: {s['caught'] / max(attacks_seen, 1):.1%} of attacks flagged · "
            f"false-alarm rate: {s['false_alarms'] / max(normals_seen, 1):.1%} of normal flows · "
            "'Wrong type' = flagged as an attack, but the wrong category"
        )

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"Live decisions: {C.MODEL_NAMES[model_key]}")
        st.caption("Decision rule: " + (f"alert only when P(attack) ≥ {threshold:.2f}" if threshold is not None
                                        else "most likely class (no threshold)"))
        rows = []
        for i, t, rp in list(st.session_state.feed)[:FEED_ROWS]:
            pi, conf, p_att = rp[model_key]
            f = SHOW.iloc[i]
            rows.append({
                "Flow": f"#{i}", "Traffic": f"{f['proto']} / {f['service']}",
                "Actually": C.CLASSES[t], "Model says": C.CLASSES[pi],
                "Confidence": f"{conf:.0%}", "P(attack)": f"{p_att:.0%}", "Result": outcome(t, pi),
            })
        if rows:
            feed = pd.DataFrame(rows)
            st.dataframe(
                feed.style.map(lambda v: f"color: {RESULT_COLORS.get(v, '')}; font-weight: 600", subset=["Result"]),
                hide_index=True, use_container_width=True, height=36 * FEED_ROWS + 40,
            )
        else:
            st.info("Press Start in the sidebar to stream test traffic through the model.")

    with right:
        st.subheader("Recall by class so far")
        seen, right_n = s["per_class_seen"], s["per_class_right"]
        bars = pd.DataFrame({
            "Class": C.CLASSES,
            "Recall": np.divide(right_n, seen, out=np.zeros(len(seen), float), where=seen > 0),
            "Seen": seen,
            "Group": ["Rare" if c in C.RARE_CLASSES else ("Normal" if c == C.NORMAL else "Common")
                      for c in C.CLASSES],
        })
        chart = alt.Chart(bars).mark_bar().encode(
            y=alt.Y("Class:N", sort=C.CLASSES, title=None),
            x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            color=alt.Color("Group:N", scale=alt.Scale(domain=["Normal", "Common", "Rare"],
                                                       range=["#a8a59b", "#1c1c1a", "#b0402a"]), legend=None),
            tooltip=["Class", alt.Tooltip("Recall:Q", format=".1%"), "Seen"],
        ).properties(height=330)
        st.altair_chart(chart, use_container_width=True)
        st.caption("Red = the four rare attack types. Recall = share of that class the model labeled correctly.")

    if len(MODELS) >= 2:
        st.subheader("Where the models disagree")
        drows = []
        for i, t, rp in st.session_state.disagree:
            row = {"Flow": f"#{i}", "Actually": C.CLASSES[t]}
            for k in SHOWN:
                pk, ck, _ = rp[k]
                row[C.MODEL_NAMES[k]] = f"{C.CLASSES[pk]} ({ck:.0%})"
            right = [C.MODEL_NAMES[k] for k in SHOWN if rp[k][0] == t]
            row["Right"] = ", ".join(right) if right else "None"
            drows.append(row)
        if drows:
            st.dataframe(pd.DataFrame(drows), hide_index=True, use_container_width=True)
        else:
            st.caption("No disagreements yet.")


with tab_train:
    if HISTORY:
        hist = pd.DataFrame(HISTORY)
        lr_val = METRICS["models"].get("logreg", {}).get("val_macro_f1")
        rf_val = METRICS["models"].get("rf", {}).get("val_macro_f1")
        best = METRICS["models"].get("mlp", {}).get("best_epoch")
        a, b = st.columns(2)
        with a:
            st.subheader("Validation macro-F1 by epoch")
            line = alt.Chart(hist).mark_line(point={"color": "#1c1c1a"}, color="#1c1c1a").encode(
                x=alt.X("epoch:Q", title="Epoch"), y=alt.Y("val_macro_f1:Q", title="Macro-F1"),
                tooltip=["epoch", alt.Tooltip("val_macro_f1:Q", format=".3f")])
            layers = [line]
            if lr_val is not None:
                layers.append(alt.Chart(pd.DataFrame({"y": [lr_val]})).mark_rule(
                    color="#a8a59b", strokeDash=[6, 4], size=2).encode(y="y:Q"))
            if rf_val is not None:
                layers.append(alt.Chart(pd.DataFrame({"y": [rf_val]})).mark_rule(
                    color="#3d6b8f", strokeDash=[6, 4], size=2).encode(y="y:Q"))
            st.altair_chart(alt.layer(*layers), use_container_width=True)
            st.caption("Black: neural network by epoch. Dashed lines: the models that don't train in epochs, on the "
                       "same validation set (grey = logistic regression, blue = random forest)."
                       + (f" Weights kept from epoch {best} (early stopping)." if best else ""))
        with b:
            st.subheader("Loss by epoch")
            long = hist.melt("epoch", ["train_loss", "val_loss"], var_name="Set", value_name="Loss")
            long["Set"] = long["Set"].map({"train_loss": "Training", "val_loss": "Validation"})
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("epoch:Q", title="Epoch"), y="Loss:Q",
                color=alt.Color("Set:N", scale=alt.Scale(range=["#1c1c1a", "#b0402a"]))),
                use_container_width=True)
        st.caption(f"Network: {C.MLP_HIDDEN[0]} → {C.MLP_HIDDEN[1]} hidden units, ReLU, dropout {C.MLP_DROPOUT}, "
                   f"Adam (lr {C.MLP_LR}), batch {C.MLP_BATCH}, class-weighted cross-entropy.")
    else:
        st.info("The neural network hasn't been trained yet. Run `python -m src.train` (without `--models logreg`).")


with tab_results:
    models = METRICS.get("models", {})
    if not models:
        st.info("No results yet.")
    else:
        st.subheader("Test-set results")
        table = pd.DataFrame([{
            "Model": C.MODEL_NAMES[k], "Macro-F1": v["macro_f1"], "Accuracy": v["accuracy"],
            "Detection rate": v["detection_rate"], "False-alarm rate": v["false_alarm_rate"],
            "Train time (s)": v.get("train_seconds", 0.0), "ms per 1,000 flows": v.get("predict_ms_per_1000_flows", 0.0),
        } for k, v in models.items()])
        st.dataframe(table.style.format({
            "Macro-F1": "{:.3f}", "Accuracy": "{:.1%}", "Detection rate": "{:.1%}", "False-alarm rate": "{:.1%}",
            "Train time (s)": "{:.1f}", "ms per 1,000 flows": "{:.1f}"}), hide_index=True, use_container_width=True)
        st.caption(f"Official test set, {METRICS.get('test_size', 0):,} flows, used once after training. "
                   "Macro-F1 weights all 10 classes equally; detection and false-alarm rates treat every attack type as 'attack'.")

        st.subheader("Recall per class")
        rec = pd.DataFrame([{"Model": C.MODEL_NAMES[k], "Class": c, "Recall": v["per_class"][c]["recall"]}
                            for k, v in models.items() if k != "majority" for c in C.CLASSES])
        if not rec.empty:
            st.altair_chart(alt.Chart(rec).mark_bar().encode(
                x=alt.X("Class:N", sort=C.CLASSES, title=None, axis=alt.Axis(labelAngle=0)),
                xOffset="Model:N",
                y=alt.Y("Recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("Model:N", scale=MODEL_COLORS),
                tooltip=["Model", "Class", alt.Tooltip("Recall:Q", format=".1%")],
            ).properties(height=320), use_container_width=True)

        st.subheader("Confusion matrix")
        cm_key = st.selectbox("Model", [k for k in ("rf", "mlp", "logreg") if k in models] or list(models),
                              format_func=lambda k: C.MODEL_NAMES[k])
        cm = np.array(models[cm_key]["confusion_matrix"], dtype=float)
        share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        cells = pd.DataFrame([{"Actual": C.CLASSES[i], "Predicted": C.CLASSES[j], "Share": share[i, j],
                               "Count": int(cm[i, j])} for i in range(len(C.CLASSES)) for j in range(len(C.CLASSES))])
        base = alt.Chart(cells).encode(
            x=alt.X("Predicted:N", sort=C.CLASSES, axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("Actual:N", sort=C.CLASSES))
        heat = base.mark_rect().encode(
            color=alt.Color("Share:Q", scale=alt.Scale(scheme="greys", domain=[0, 1]), legend=None),
            tooltip=["Actual", "Predicted", "Count", alt.Tooltip("Share:Q", format=".1%")])
        text = base.mark_text(fontSize=11).encode(
            text=alt.Text("Share:Q", format=".0%"),
            color=alt.condition("datum.Share > 0.5", alt.value("white"), alt.value("#1c1c1a")))
        st.altair_chart((heat + text).properties(height=420), use_container_width=True)
        st.caption("Each row shows where that class's test flows ended up. The diagonal is correct.")

    st.subheader("Alert threshold trade-off")
    if THRESH:
        curve_rows, summary_rows = [], []
        for k, v in THRESH["models"].items():
            for r in v["test_curve"]:
                curve_rows.append({"Model": C.MODEL_NAMES[k], "Threshold": r["threshold"],
                                   "Attacks caught": r["detection_rate"], "False alarms": r["false_alarm_rate"]})
            d0, d1 = v["test_default"], v["test_at_chosen"]
            summary_rows.append({
                "Model": C.MODEL_NAMES[k], "Threshold (from validation)": v["chosen_threshold"],
                "Attacks caught": f"{d0['detection_rate']:.1%} → {d1['detection_rate']:.1%}",
                "False alarms": f"{d0['false_alarm_rate']:.1%} → {d1['false_alarm_rate']:.1%}",
                "Macro-F1": f"{d0['macro_f1']:.3f} → {d1['macro_f1']:.3f}",
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
        st.caption("Left of each arrow: most-likely-class rule. Right: alert only when P(attack) reaches the threshold. "
                   f"The threshold is the highest one that still caught {THRESH['target_detection']:.0%} of attacks "
                   "on validation data, so the test set played no part in choosing it.")
        curves = pd.DataFrame(curve_rows).melt(["Model", "Threshold"], var_name="Rate", value_name="Value")
        lines = alt.Chart(curves).mark_line().encode(
            x=alt.X("Threshold:Q", scale=alt.Scale(domain=[0.05, 1.0])),
            y=alt.Y("Value:Q", title="Share of test flows", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Rate:N", scale=alt.Scale(domain=["Attacks caught", "False alarms"],
                                                      range=["#1c1c1a", "#b0402a"])),
            strokeDash=alt.StrokeDash("Model:N"),
            tooltip=["Model", "Rate", alt.Tooltip("Threshold:Q", format=".2f"), alt.Tooltip("Value:Q", format=".1%")])
        marks = alt.Chart(pd.DataFrame({"t": sorted({v["chosen_threshold"] for v in THRESH["models"].values()})})
                          ).mark_rule(color="#6b6960", strokeDash=[2, 3]).encode(x="t:Q")
        st.altair_chart((lines + marks).properties(height=340), use_container_width=True)
        st.caption("Moving right raises the bar for an alert: false alarms (red) fall faster than detection (black) "
                   "until about the dotted line, then missed attacks climb quickly.")
    else:
        st.info("Run `python -m src.threshold` to add this section.")

    st.subheader("Repeatability across random seeds")
    if SEEDS:
        sm, n = SEEDS["summary"], len(SEEDS["runs"])
        rows = [{"Model": C.MODEL_NAMES[k],
                 **{label: f"{sm[k][key]['mean']:.3f} ± {sm[k][key]['std']:.3f}" if key == "macro_f1"
                    else f"{sm[k][key]['mean']:.1%} ± {sm[k][key]['std']:.1%}"
                    for key, label in (("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"),
                                       ("detection_rate", "Attacks caught"), ("false_alarm_rate", "False alarms"))}}
                for k in C.TRAINED_MODELS if k in sm]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Mean ± standard deviation over {n} training runs (seeds {', '.join(map(str, SEEDS['seeds']))}). "
                   + "Best macro-F1 per run: " + ", ".join(
                       f"{C.MODEL_NAMES[k]} {v} of {n}" for k, v in SEEDS.get("wins", {}).items()) + ".")
        pts = pd.DataFrame([{"Run": i + 1, "Model": C.MODEL_NAMES[k], "Macro-F1": r[k]["macro_f1"]}
                            for i, r in enumerate(SEEDS["runs"]) for k in C.TRAINED_MODELS if k in r])
        st.altair_chart(alt.Chart(pts).mark_line(point=True).encode(
            x=alt.X("Run:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("Macro-F1:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Model:N", scale=MODEL_COLORS),
            tooltip=["Run", "Model", alt.Tooltip("Macro-F1:Q", format=".3f")]).properties(height=260),
            use_container_width=True)
    else:
        st.info("Run `python -m src.seeds` to add this section.")


# ---------- keep streaming ----------

if st.session_state.running:
    step(max(1, int(speed * TICK_SECONDS)), threshold)
    time.sleep(TICK_SECONDS)
    st.rerun()
