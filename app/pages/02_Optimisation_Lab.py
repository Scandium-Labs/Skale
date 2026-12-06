"""Optimisation Lab: compare optimisers on one objective."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "pages":
    APP_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from services.workbench_facade import OBJECTIVES, OPTIMIZERS, optimisation_view

st.set_page_config(page_title="Optimisation Lab", layout="wide")
st.title("Optimisation Lab")
st.caption(
    "Run an optimiser on a known surface. The trajectory is recorded, then rendered — "
    "the plot does not step the optimiser."
)

UPDATE_RULES = {
    "gd": "θ ← θ − η·g",
    "momentum": "v ← μv + g; θ ← θ − η·v",
    "nesterov": "look ahead by μv, then update",
    "adagrad": "η scaled by accumulated g²",
    "rmsprop": "η scaled by an EMA of g²",
    "adam": "bias-corrected first/second moments",
    "adamw": "Adam with decoupled weight decay",
}

controls = st.columns(4)
with controls[0]:
    objective = st.selectbox("Objective", OBJECTIVES)
    optimizer = st.selectbox("Optimiser", OPTIMIZERS)
with controls[1]:
    learning_rate = st.number_input("Learning rate", value=0.01, min_value=1e-6, format="%.5f")
    iterations = st.number_input("Iterations", value=400, min_value=1, max_value=5000, step=50)
with controls[2]:
    initial_x = st.number_input("Initial x", value=-1.5, step=0.1)
    initial_y = st.number_input("Initial y", value=1.5, step=0.1)
with controls[3]:
    seed = st.number_input("Seed", value=42, min_value=0, step=1)
    st.caption(f"Update rule: `{UPDATE_RULES[optimizer]}`")

if st.button("Run optimiser", type="primary"):
    try:
        with st.spinner("Optimising…"):
            view = optimisation_view(
                objective,
                optimizer,
                float(learning_rate),
                int(iterations),
                float(initial_x),
                float(initial_y),
                int(seed),
            )
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.session_state["optimisation_view"] = view

view = st.session_state.get("optimisation_view")
if view is not None:
    columns = st.columns(4)
    columns[0].metric("Final loss", f"{view.final_loss:.6f}")
    columns[1].metric("Final x", f"{view.final_point[0]:.4f}")
    columns[2].metric("Final y", f"{view.final_point[1]:.4f}")
    columns[3].metric("Converged", "yes" if view.converged else "no")
    st.plotly_chart(view.figure, width="stretch")
    st.subheader("Recorded trajectory (sampled)")
    st.dataframe(view.table, width="stretch", hide_index=True)
    st.caption(
        "Fair comparison requires the same objective, initial point and evaluation budget. "
        "Different optimisers may need different learning rates; a single shared rate is a "
        "demonstration, not a ranking."
    )
