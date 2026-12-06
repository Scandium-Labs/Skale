"""Experiment Compare: compare saved runs on a controlled protocol."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "pages":
    APP_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd
import streamlit as st
from services.workbench_facade import compare_experiments, list_experiments, run_training

st.set_page_config(page_title="Experiment Compare", layout="wide")
st.title("Experiment Compare")
st.caption(
    "Compare recorded experiments. Incompatible datasets or protocols are flagged rather "
    "than silently placed in one leaderboard."
)

experiments = list_experiments(limit=50)
if not experiments:
    st.info("No experiments recorded yet.")
    if st.button("Create a baseline experiment", type="primary"):
        with st.spinner("Running a small baseline…"):
            run_training(
                {
                    "dataset": "moons",
                    "hidden_layers": [16, 16],
                    "activation": "relu",
                    "learning_rate": 0.01,
                    "epochs": 50,
                    "batch_size": 32,
                    "seed": 42,
                }
            )
        st.rerun()
    st.stop()

labels = {f"{experiment.id} · {experiment.name}": experiment for experiment in experiments}
selected_labels = st.multiselect(
    "Experiments",
    list(labels),
    default=list(labels)[: min(3, len(labels))],
)
selected = [labels[label] for label in selected_labels]

all_metrics = sorted({name for experiment in selected for name in experiment.metrics})
metric_names = st.multiselect(
    "Metrics",
    all_metrics,
    default=[name for name in ("test_accuracy", "accuracy", "macro_f1") if name in all_metrics]
    or all_metrics[:2],
)

if selected:
    dataset_hashes = {experiment.dataset_hash for experiment in selected}
    if len(dataset_hashes) > 1:
        st.warning(
            "Selected runs use different datasets. Metrics are not directly comparable. "
            "Check the dataset hashes and split protocol before drawing conclusions."
        )

    seeds = {experiment.seed for experiment in selected}
    if len(seeds) > 1:
        st.caption(
            "Seeds differ across runs; variation may reflect seed noise as well as configuration."
        )

if st.button("Compare", type="primary", disabled=not selected):
    comparison = compare_experiments(
        [experiment.id for experiment in selected], metric_names or None
    )
    rows = []
    for experiment_id, values in comparison["table"].items():
        row = {
            "experiment": comparison["names"][experiment_id],
            "id": experiment_id,
        }
        row.update({name: values.get(name) for name in comparison["metrics"]})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Aggregate")
    aggregate_rows = [
        {
            "metric": name,
            "mean": stats["mean"],
            "std": stats["std"],
            "n": stats["n"],
        }
        for name, stats in comparison["aggregate"].items()
    ]
    st.dataframe(pd.DataFrame(aggregate_rows), width="stretch", hide_index=True)
    st.caption(
        "Mean and standard deviation are descriptive. With few runs they do not establish "
        "statistical significance. Test data must not be reused for model selection."
    )
