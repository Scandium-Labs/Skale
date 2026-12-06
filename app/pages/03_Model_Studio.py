"""Model Studio: configure, train and inspect a small MLP."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "pages":
    APP_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from services.workbench_facade import (
    architecture_figure,
    parameter_count,
    run_training,
    training_history_figure,
)

st.set_page_config(page_title="Model Studio", layout="wide")
st.title("Model Studio")
st.caption(
    "Configure a constrained MLP, inspect its parameter count before training, "
    "then train and examine the recorded run."
)

controls = st.columns(3)
with controls[0]:
    dataset = st.selectbox("Dataset", ["moons", "xor", "blobs"])
    activation = st.selectbox("Activation", ["relu", "tanh"])
with controls[1]:
    hidden_text = st.text_input("Hidden layers (comma-separated)", "16, 16")
    learning_rate = st.number_input("Learning rate", value=0.01, min_value=1e-6, format="%.5f")
with controls[2]:
    epochs = st.number_input("Epochs", value=80, min_value=1, max_value=500, step=10)
    batch_size = st.number_input("Batch size", value=32, min_value=1, max_value=256, step=8)
    seed = st.number_input("Seed", value=42, min_value=0, step=1)

try:
    hidden_layers = [int(part.strip()) for part in hidden_text.split(",") if part.strip()]
except ValueError:
    st.error("Hidden layers must be comma-separated integers.")
    hidden_layers = []

if hidden_layers:
    if any(size < 1 for size in hidden_layers):
        st.error("Every hidden layer size must be positive.")
    else:
        st.info(
            f"Architecture: 2 → {' → '.join(map(str, hidden_layers))} → 1 · "
            f"**{parameter_count(2, hidden_layers)} parameters**"
        )
        st.caption(
            "The model is validated before training. Output is always one logit, "
            "trained with binary cross-entropy."
        )

if st.button("Train model", type="primary", disabled=not hidden_layers):
    config = {
        "dataset": dataset,
        "hidden_layers": hidden_layers,
        "activation": activation,
        "learning_rate": float(learning_rate),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "seed": int(seed),
    }
    try:
        with st.spinner("Training and recording the run…"):
            view = run_training(config)
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["studio_view"] = view
        st.success(f"Run {view.run_id} finished with status **{view.status}**.")

view = st.session_state.get("studio_view")
if view is not None:
    columns = st.columns(4)
    columns[0].metric("Test accuracy", f"{view.metrics['test_accuracy']:.3f}")
    columns[1].metric("Test ROC AUC", f"{view.metrics['test_roc_auc']:.3f}")
    columns[2].metric("Final val loss", f"{view.metrics['val_loss']:.4f}")
    columns[3].metric("Events recorded", view.n_events)

    st.subheader("Architecture")
    st.code(view.model_summary, language="text")
    try:
        st.pyplot(architecture_figure(view.model, 2))
    except Exception as exc:
        st.caption(f"Architecture diagram unavailable: {exc}")

    st.subheader("Training curves")
    st.pyplot(training_history_figure(view.history))

    st.subheader("Recorded instrumentation")
    st.caption(
        f"Snapshots: {view.snapshot_summary['n_snapshots']} · "
        f"{view.snapshot_summary['total_bytes']} bytes · "
        f"skipped: {view.snapshot_summary['skipped']}"
    )
    st.markdown("**Diagnostics**")
    st.code(view.analysis.show(), language="text")
    st.caption(f"Report: `{view.report_path}` · Experiment: `{view.experiment.id}`")
    st.caption(
        "The report is generated from the same structured record; the dashboard does not "
        "recompute metrics."
    )
