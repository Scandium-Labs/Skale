"""Research Lab home page."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from services.workbench_facade import list_experiments, run_training

st.set_page_config(page_title="AI Research Workbench", layout="wide")
st.title("AI Research Workbench")
st.caption(
    "A transparent environment for mathematics, optimisation, neural networks, "
    "evaluation and evidence-based diagnosis."
)

st.markdown(
    """
**The loop:** ask a mathematical question → inspect the equations → run a transparent
implementation → observe internal behaviour → evaluate on a declared protocol →
diagnose with evidence → propose one controlled experiment → measure whether it helped.
"""
)

left, right = st.columns([3, 2])
with left:
    st.subheader("Recent experiments")
    experiments = list_experiments(limit=12)
    if experiments:
        rows = []
        for experiment in experiments:
            rows.append(
                {
                    "id": experiment.id,
                    "name": experiment.name,
                    "status": experiment.status,
                    "seed": experiment.seed,
                    "dataset": experiment.dataset_name,
                    "accuracy": experiment.metrics.get("test_accuracy"),
                    "created": experiment.created_at,
                }
            )
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info(
            "No experiments yet. Run the small demo below or train a model in **Model Studio**."
        )

    if st.button("Run a small demo experiment", type="primary"):
        with st.spinner("Training a small MLP on synthetic moons data…"):
            view = run_training(
                {
                    "dataset": "moons",
                    "hidden_layers": [16, 16],
                    "activation": "relu",
                    "learning_rate": 0.01,
                    "epochs": 60,
                    "batch_size": 32,
                    "seed": 42,
                }
            )
        st.session_state["home_demo"] = view
        st.rerun()

    demo = st.session_state.get("home_demo")
    if demo is not None:
        st.success(f"Run {demo.run_id} completed with status **{demo.status}**.")
        columns = st.columns(3)
        columns[0].metric("Test accuracy", f"{demo.metrics['test_accuracy']:.3f}")
        columns[1].metric("Test ROC AUC", f"{demo.metrics['test_roc_auc']:.3f}")
        columns[2].metric("Validation loss", f"{demo.metrics['val_loss']:.3f}")
        st.caption("This is a synthetic demonstration. It is not a benchmark of generalisation.")
        st.code(demo.analysis.show(), language="text")

with right:
    st.subheader("Workflows")
    st.markdown(
        """
1. **Math Explorer** — function, derivative, tangent and numerical values.
2. **Optimisation Lab** — compare optimisers on one objective and inspect trajectories.
3. **Model Studio** — configure, train and inspect a small MLP.
4. **Diagnostics** — inject a failure and inspect evidence-backed findings.
5. **Experiment Compare** — compare saved runs on the same protocol.
6. **Assistant** — offline explanations and proposal-only suggestions.
"""
    )
    st.subheader("Principles")
    st.markdown(
        "- Numbers come from the deterministic engines.\n"
        "- Visualisations are read-only.\n"
        "- Recommendations are proposals, not automatic changes.\n"
        "- AI is optional and offline by default.\n"
    )
    st.caption("Use the sidebar to open a workflow.")
