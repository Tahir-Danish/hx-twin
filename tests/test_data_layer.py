"""Data layer: manifest, loader and quality flags. Tests that need the RP-1043 files are skipped when the data has
not been downloaded (README, 'Get the data')."""
import numpy as np
import pandas as pd
import pytest

from hxtwin import quality, rp1043, units

HAVE_DATA = rp1043.RAW_ROOT.exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="RP-1043 data not downloaded")


def test_manifest_matches_the_frozen_day_roles():
    m = rp1043.manifest()
    counts = m["role"].value_counts().to_dict()
    assert counts["development"] == 11 and counts["calibration"] == 1
    assert counts["test_a"] == 11 and counts["test_b"] == 4 and counts["drift"] == 4
    assert m.loc[m["role"] == "calibration", "day"].item() == "normal_cf"
    plugged = m.set_index("day")["plugged"]
    assert [plugged[d] for d in ("cf6", "cf12", "cf20", "cf30", "cf45")] == [10, 20, 33, 49, 74]
    assert m["date"].is_monotonic_increasing


def _frame(**overrides):
    base = {"T_ci": [25.0], "T_co": [31.0], "T_sat": [34.0], "T_ci_2": [24.95], "T_co_2": [30.9],
            "m_w": [16.9], "Q_e": [250e3], "T_eo": [7.0], "W_comp": [60e3], "unit_status": [20]}
    base.update(overrides)
    return pd.DataFrame(base)


def test_quality_accepts_a_normal_sample():
    assert quality.flag(_frame())["valid"].item()


@pytest.mark.parametrize("bad, column", [
    ({"T_co": [34.5]}, "physical"),            # outlet above the condensing temperature (10-14 test 23)
    ({"T_ci_2": [20.0]}, "sensors_agree"),     # the two inlet sensors disagree by 5 K (10-21 glitch)
    ({"unit_status": [6]}, "running"),
    ({"W_comp": [2e3]}, "running"),
    ({"m_w": [np.nan]}, "finite"),
])
def test_quality_rejects_each_known_problem(bad, column):
    f = quality.flag(_frame(**bad))
    assert not f[column].item() and not f["valid"].item()


@needs_data
def test_loader_reproduces_a_raw_value_in_si():
    raw = rp1043.read_raw_sheet("normal_cf", rp1043.SHEET_STREAM)
    day = rp1043.load_day("normal_cf")
    row = 1000
    assert day["T_ci"].iloc[row] == pytest.approx(units.f_to_c(raw["TCI"].iloc[row]))
    assert day["V_w"].iloc[row] == pytest.approx(units.gpm_to_m3_s(raw["FWC"].iloc[row]))
    assert day["W_comp"].iloc[row] == pytest.approx(raw["kW"].iloc[row] * 1000.0)
    assert day["day"].iloc[0] == "normal_cf" and day["role"].iloc[0] == "calibration"


@needs_data
def test_known_bad_samples_are_flagged():
    # 10-14 test 23: TCO above TRC in the steady-state sheet
    ss = quality.flag(rp1043.load_steady_states("normal_cf"))
    assert not ss.loc[ss["test"] == 23, "physical"].item()
    # 10-21: a TCI/TWCI disagreement of several °F during one test
    stream = quality.flag(rp1043.load_day("normal_cf2"))
    assert (stream["running"] & ~stream["sensors_agree"]).sum() > 0
