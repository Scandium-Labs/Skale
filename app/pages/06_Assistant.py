"""Assistant: offline explanations and proposal-only suggestions."""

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
    assistant_concepts,
    assistant_explanation,
    list_experiments,
)

st.set_page_config(page_title="AI Assistant", layout="wide")
st.title("AI Assistant")
st.caption(
    "Offline by default. The assistant explains recorded evidence and proposes experiments; "
    "it never executes training, edits experiments or invents metrics."
)

concept = st.selectbox("Explain a concept", assistant_concepts())
st.code(assistant_explanation(concept), language="text")

st.divider()
experiments = list_experiments(limit=20)
if experiments:
    labels = {f"{experiment.id} · {experiment.name}": experiment for experiment in experiments}
    selected_label = st.selectbox("Explain a recorded experiment", list(labels))
    experiment = labels[selected_label]

    use_provider = st.checkbox(
        "Use a configured AI provider (network optional)",
        value=False,
        help=(
            "When disabled, explanations are generated from the offline library and recorded "
            "metrics only. Enabling this may contact a local Ollama server or a remote "
            "OpenAI-compatible endpoint if configured in the environment."
        ),
    )
    if st.button("Explain experiment"):
        try:
            from research_workbench.assistant import ResearchAssistant

            assistant = ResearchAssistant(use_provider=use_provider)
            st.code(assistant.explain_experiment(experiment), language="text")
        except Exception as exc:
            st.error(f"Assistant unavailable: {exc}")
else:
    st.info("Train an experiment in Model Studio to enable experiment explanations.")

st.divider()
st.warning(
    "Diagnostic confidence is not prediction confidence. Only a controlled follow-up run "
    "can show that a proposed change improved the result. Nothing on this page executes code."
)
