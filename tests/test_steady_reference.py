"""Steady-state detection (trailing only) and the clean-condenser models. Constructed inputs, not data."""
import numpy as np
import pandas as pd
import pytest

from hxtwin import reference, steady


def _stream(n=200, ramp=0.0):
    t = np.arange(n) * 10.0
    return pd.DataFrame({
        "t_s": t, "valid": True, "T_eo": 7.0, "T_ci": 25.0 + ramp * t / 60.0, "T_co": 31.0, "T_sat": 34.0,
        "Q_e": 250e3, "W_comp": 60e3, "m_w": 16.9, "T_ci_2": 25.0, "T_co_2": 31.0, "dT_sub": 2.0})


def test_trailing_slope_of_a_line():
    t = pd.Series(np.arange(100) * 10.0)
    x = 3.0 + 0.5 * t / 60.0                       # 0.5 per minute
    s = steady.trailing_slope(t, x, 30)
    assert s.iloc[:29].isna().all()
    assert s.iloc[29:].to_numpy() == pytest.approx(0.5)


def test_trailing_slope_ignores_the_future():
    t = pd.Series(np.arange(100) * 10.0)
    x = pd.Series(np.sin(np.arange(100) / 7.0))
    before = steady.trailing_slope(t, x, 30)
    x2 = x.copy()
    x2.iloc[60:] += 100.0                          # change only samples after row 59
    after = steady.trailing_slope(t, x2, 30)
    assert after.iloc[:60].equals(before.iloc[:60])


def test_constant_operation_is_steady_after_one_window_and_a_ramp_is_not():
    n = steady.window_samples(600.0)
    flat = steady.steady_mask(_stream())
    assert not flat.iloc[: n - 1].any() and flat.iloc[n:].all()
    assert not steady.steady_mask(_stream(ramp=0.2)).any()         # 0.2 K/min: far above the limit


def test_an_invalid_sample_breaks_steadiness_for_one_window():
    s = _stream()
    s.loc[100, "valid"] = False
    m = steady.steady_mask(s)
    n = steady.window_samples(600.0)
    assert not m.iloc[100: 100 + n].any() and m.iloc[100 + n]


def test_episodes_one_row_per_run():
    s = _stream(n=20)
    mask = pd.Series([False] * 5 + [True] * 5 + [False] * 3 + [True] * 7)
    ep = steady.episodes(s, mask, s[steady.AVERAGED])
    assert len(ep) == 2 and ep["n_steady"].tolist() == [5, 7]


def _episodes(a=2e-6, b=6e-6, c=1.5e-8, n_days=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        for _ in range(25):
            rows.append({"day": f"d{d}", "m_w": rng.uniform(10.0, 17.0), "T_ci": rng.uniform(17.0, 30.0),
                         "Q_e": rng.uniform(100e3, 400e3), "T_eo": rng.uniform(4.0, 10.0)})
    ep = pd.DataFrame(rows)
    inv = a * reference.tube_feature(ep) + b + c * reference.film_feature(ep)
    ep["UA_meas"] = 1.0 / inv
    ep["T_sat"] = ep["T_ci"] + 9.0
    cp = 4180.0
    ep["T_co"] = ep["T_sat"] - (ep["T_sat"] - ep["T_ci"]) * np.exp(-ep["UA_meas"] / (ep["m_w"] * cp))
    return ep


def test_wilson_fit_recovers_known_coefficients():
    ep = _episodes()
    m = reference.WilsonModel(film=True).fit(ep)
    assert (m.a, m.b, m.c) == pytest.approx((2e-6, 6e-6, 1.5e-8), rel=1e-6)
    assert m.predict(ep) == pytest.approx(ep["UA_meas"].to_numpy(), rel=1e-9)
    share = m.tube_share(ep)
    assert np.all((share > 0) & (share < 1))


def test_ml_inputs_obey_the_input_rule():
    assert not reference.FORBIDDEN_INPUTS.intersection(reference.ML_INPUTS)


def test_leave_one_day_out_never_trains_on_the_held_day():
    ep = _episodes()
    seen = []

    class Spy(reference.ConstantUA):
        def fit(self, train):
            seen.append(set(train["day"]))
            return super().fit(train)

    out = reference.loo_day_predictions(Spy, ep)
    assert len(out) == len(ep)
    for held, train_days in zip(ep["day"].unique(), seen):
        assert held not in train_days
