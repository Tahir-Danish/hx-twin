"""Smoke test of the dashboard. Needs the test replay (scripts/evaluate_test.py)."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from hxtwin.params import Params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (ROOT / "results" / "test" / "replay_A.parquet").exists(),
                                reason="run scripts/evaluate_test.py first")


def _text(at: AppTest) -> str:
    return " ".join(str(m.value) for m in at.markdown)


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def test_app_runs_with_the_technical_tabs(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Outlet temperature", "Conductance", "Data", "Sources"]


def test_moving_the_replay_clock(app):
    app.slider(key="i").set_value(9000).run()
    assert not app.exception
    assert "1999" in _text(app)


def test_hiding_the_truth_hides_the_test_log(app):
    app.toggle[1].set_value(False).run()
    assert not app.exception
    assert "tubes blocked (" not in _text(app)
    assert "What the lab did (test log)" not in app.dataframe[0].value.columns
    app.toggle[1].set_value(True).run()


def test_other_replays_load(app):
    for label in ("Clean condenser, other conditions changed", "A different fault: gas in the refrigerant"):
        app.radio(key="replay").set_value(label).run()
        assert not app.exception


def test_sources_tab_lists_every_parameter(app):
    frame = app.dataframe[-1].value
    register = Params().register()
    assert frame["parameter"].tolist() == [r["parameter"] for r in register]
