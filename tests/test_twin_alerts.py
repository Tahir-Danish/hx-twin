"""Alerts (non-latching, persistence) and the twin (trailing only, labels never used). Twin tests need the data."""
import numpy as np
import pandas as pd
import pytest

from hxtwin import alerts, rp1043, twin

needs_data = pytest.mark.skipif(not rp1043.RAW_ROOT.exists(), reason="RP-1043 data not downloaded")


def test_level_needs_persistence_to_rise_and_to_clear():
    below = np.array([0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)
    state = alerts.hysteresis_level(below, persistence=3)
    #                     raised at the 3rd consecutive "below" (index 6), cleared after 3 "above" (index 12)
    assert state.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0]


def test_alerts_clear_after_recovery_no_latching():
    h = pd.Series([1.0] * 5 + [0.80] * 10 + [1.0] * 10)
    a = alerts.evaluate_alerts(h, h_warn=0.9, h_alarm=0.85, persistence=3)
    assert a["alarm"].iloc[14] and a["warning"].iloc[14]
    assert a["state"].iloc[-1] == "ok"
    assert not a["alarm"].iloc[:7].any()


def test_nan_health_holds_no_level():
    a = alerts.evaluate_alerts(pd.Series([np.nan] * 10), 0.9, 0.85, 2)
    assert (a["state"] == "ok").all()


def test_trailing_median_is_trailing():
    x = pd.Series(np.arange(10, dtype=float))
    m = alerts.trailing_median(x, 3, 3)
    assert np.isnan(m.iloc[1]) and m.iloc[2] == 1.0 and m.iloc[9] == 8.0


@pytest.fixture(scope="module")
def dev_twin():
    return twin.CondenserTwin(twin.fitted_reference("M1"))


@needs_data
def test_twin_estimates_ignore_future_samples(dev_twin, monkeypatch):
    """Corrupting the second half of a day must not change any estimate in the first half."""
    day = "normal1"
    clean = dev_twin.day_estimates(day)
    original = rp1043.load_day

    def corrupted(d):
        df = original(d)
        half = len(df) // 2
        df.loc[half:, ["T_co", "T_sat"]] += 3.0
        return df

    monkeypatch.setattr(rp1043, "load_day", corrupted)
    broken = dev_twin.day_estimates(day)
    half = len(clean) // 2
    pd.testing.assert_series_equal(clean["H"].iloc[:half], broken["H"].iloc[:half])


@needs_data
def test_twin_never_reads_the_truth_label(dev_twin, monkeypatch):
    original = rp1043.load_day
    monkeypatch.setattr(rp1043, "load_day", lambda d: original(d).assign(p_true=0.99))
    a = dev_twin.run(["normal1"])
    monkeypatch.setattr(rp1043, "load_day", lambda d: original(d).assign(p_true=0.0))
    b = dev_twin.run(["normal1"])
    pd.testing.assert_series_equal(a["H_smooth"], b["H_smooth"])


@needs_data
def test_twin_output_on_a_development_day(dev_twin):
    out = dev_twin.run(["normal1"])
    assert list(out.columns) == twin.OUTPUT_COLUMNS
    assert out["usable"].sum() > 300
    assert (out.loc[out["usable"], "UA_meas"] > 0).all()
    assert out["state"].isin(["ok", "warning", "alarm"]).all()
