"""Streamlit page smoke tests using AppTest.

Skipped when the optional UI extra is not installed.
"""

from __future__ import annotations

import pytest

streamlit = pytest.importorskip("streamlit")
from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[2] / "app"

PAGES = [
    APP / "Home.py",
    APP / "pages" / "01_Math_Explorer.py",
    APP / "pages" / "02_Optimisation_Lab.py",
    APP / "pages" / "03_Model_Studio.py",
    APP / "pages" / "04_Diagnostics.py",
    APP / "pages" / "05_Experiment_Compare.py",
    APP / "pages" / "06_Assistant.py",
]


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.name)
def test_page_loads_without_exception(path):
    app = AppTest.from_file(str(path), default_timeout=60)
    app.run()
    assert not app.exception, app.exception


def test_math_explorer_interaction():
    app = AppTest.from_file(str(APP / "pages" / "01_Math_Explorer.py"), default_timeout=60)
    app.run()
    app.selectbox[0].select("x³ − 3x").run()
    assert not app.exception
    assert len(app.metric) >= 2


def test_diagnostics_scenario_switch():
    app = AppTest.from_file(str(APP / "pages" / "04_Diagnostics.py"), default_timeout=60)
    app.run()
    app.selectbox[0].select("learning-rate-too-high").run()
    assert not app.exception
    assert app.selectbox[0].value == "learning-rate-too-high"
    assert len(app.expander) >= 1


def test_model_studio_trains_and_displays_metrics():
    app = AppTest.from_file(str(APP / "pages" / "03_Model_Studio.py"), default_timeout=120)
    app.run()
    app.button[0].click().run(timeout=120)
    assert not app.exception, app.exception
    labels = {metric.label for metric in app.metric}
    assert {"Test accuracy", "Test ROC AUC", "Events recorded"} <= labels
