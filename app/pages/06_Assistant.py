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
    experiment_proposals,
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

    st.subheader("Proposed next experiments")
    proposals = experiment_proposals(experiment)
    if not proposals:
        st.info("No diagnostic recommendations were recorded for this experiment.")
    else:
        st.dataframe(
            [
                {
                    "issue": proposal.issue,
                    "experiment": proposal.experiment,
                    "expected observation": proposal.expected_observation,
                    "evaluate on": proposal.evaluation_split,
                    "metric": proposal.evaluation_metric or "unspecified",
                    "status": proposal.status,
                    "approval": "required" if proposal.approval_required else "missing",
                }
                for proposal in proposals
            ],
            width="stretch",
            hide_index=True,
        )
        selected_proposal = st.selectbox(
            "Review one proposal",
            [proposal.experiment for proposal in proposals],
        )
        proposal = next(item for item in proposals if item.experiment == selected_proposal)
        with st.expander("Full proposal", expanded=True):
            st.markdown(f"**Baseline:** `{proposal.baseline_experiment_id}`")
            st.markdown(f"**Hypothesis:** {proposal.reason}")
            st.markdown(f"**Expected observation:** {proposal.expected_observation}")
            st.markdown(
                f"**Evaluation:** `{proposal.evaluation_metric}` on `{proposal.evaluation_split}`"
            )
            st.markdown(
                f"**Configuration diff:** `{proposal.config_change or 'user must define it'}`"
            )
        reviewed = st.checkbox("I have reviewed this proposal")
        if reviewed:
            st.success(
                "Reviewed. No training has been started and the experiment record is unchanged. "
                "Open Model Studio to configure and run the agreed change."
            )
            st.page_link("pages/03_Model_Studio.py", label="Open Model Studio")
else:
    st.info("Train an experiment in Model Studio to enable experiment explanations.")

st.divider()
st.warning(
    "Diagnostic confidence is not prediction confidence. Only a controlled follow-up run "
    "can show that a proposed change improved the result. Nothing on this page executes code."
)
