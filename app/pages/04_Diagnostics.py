"""Diagnosis Lab: evidence-backed findings and proposal-only recommendations."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "pages":
    APP_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from services.workbench_facade import DIAGNOSTIC_SCENARIOS, diagnose_scenario

st.set_page_config(page_title="Diagnosis Lab", layout="wide")
st.title("Diagnosis Lab")
st.caption(
    "Inject a deterministic failure pattern, then inspect the measured evidence, "
    "possible causes and proposed experiments."
)

scenario = st.selectbox("Scenario", list(DIAGNOSTIC_SCENARIOS))
analysis, figure, train_loss, val_loss = diagnose_scenario(scenario)

left, right = st.columns([2, 1])
with left:
    st.pyplot(figure)
with right:
    st.metric("Findings", len(analysis.report.results))
    if analysis.report.results:
        top = analysis.report.results[0]
        st.metric("Top issue", top.issue)
        st.caption(
            f"Severity **{top.severity.value}** · diagnostic confidence **{top.confidence:.0%}**"
        )
    else:
        st.success("No issues detected in this synthetic scenario.")

st.subheader("Findings")
if not analysis.report.results:
    st.info("No rules fired. The curves are consistent with stable training.")
else:
    for result in analysis.report.results:
        with st.expander(
            f"{result.issue} — {result.severity.value} ({result.confidence:.0%})",
            expanded=result is analysis.report.results[0],
        ):
            st.markdown("**Measured evidence**")
            st.json(result.evidence)
            st.markdown("**Possible causes**")
            for cause in result.possible_causes:
                st.markdown(f"- {cause}")
            st.markdown("**Proposed experiments**")
            for experiment in result.suggested_experiments:
                st.markdown(f"- {experiment}")

st.subheader("Ranked recommendations")
if analysis.recommendations:
    st.dataframe(
        [
            {
                "experiment": recommendation.experiment,
                "issue": recommendation.issue,
                "score": round(recommendation.score, 3),
                "expected observation": recommendation.expected_observation,
                "approval": "required",
            }
            for recommendation in analysis.recommendations
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Nothing has been executed or applied. A recommendation is validated only by a new "
        "run measured under the same protocol."
    )

st.subheader("Raw interpretation")
st.code(analysis.show(), language="text")
