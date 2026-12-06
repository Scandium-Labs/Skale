"""Math Explorer: function, derivative, tangent and sampled values."""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if APP_DIR.name == "pages":
    APP_DIR = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import streamlit as st
from services.workbench_facade import MATH_FUNCTIONS, function_table, math_view

st.set_page_config(page_title="Math Explorer", layout="wide")
st.title("Math Explorer")
st.caption("Inspect a function, its numerical derivative at a point, and the tangent line.")

function_name = st.selectbox("Function", list(MATH_FUNCTIONS))
x_min, x_max = st.slider("x range", -10.0, 10.0, (-5.0, 5.0), step=0.5)
point = st.number_input("Point", value=1.0, step=0.1)

try:
    view = math_view(function_name, x_min, x_max, point)
except ValueError as exc:
    st.error(str(exc))
else:
    left, right = st.columns([2, 1])
    with left:
        st.pyplot(view.figure)
    with right:
        st.metric("f'(point)", f"{view.derivative_value:.6f}")
        st.metric("Tangent slope", f"{view.tangent_slope:.6f}")
        st.markdown(
            f"The tangent at **x = {view.point:.3f}** has slope **{view.tangent_slope:.4f}**."
        )
        st.caption(
            "The derivative is computed with a central finite difference; the exact value "
            "depends on the function."
        )
        st.dataframe(
            function_table(function_name, x_min, x_max, samples=9),
            width="stretch",
            hide_index=True,
        )
