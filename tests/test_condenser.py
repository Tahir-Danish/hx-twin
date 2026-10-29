"""Condenser physics (C_r = 0). Written before the code; Example 11-3 is an independent check from the textbook."""
import math

import numpy as np
import pytest

from hxtwin import condenser

# Çengel & Ghajar 5th ed., Example 11-3 (pp. 667–668): steam condenses at 30 °C; cooling water 14 -> 22 °C;
# A = 45 m², U = 2100 W/(m²·K); results: LMTD 11.5 °C, Q = 1087 kW, cooling water 32.5 kg/s (cp 4184 J/(kg·K)).
EX_TSAT, EX_TCI, EX_TCO, EX_UA, EX_CP = 30.0, 14.0, 22.0, 2100.0 * 45.0, 4184.0


def test_example_11_3_lmtd_and_duty():
    lmtd = condenser.lmtd_condenser(EX_TCI, EX_TCO, EX_TSAT)
    assert lmtd == pytest.approx(11.5, abs=0.05)
    assert EX_UA * lmtd == pytest.approx(1087e3, rel=5e-3)


def test_example_11_3_mass_flow_and_ua_inversion():
    q = 1087e3
    m_w = q / (EX_CP * (EX_TCO - EX_TCI))
    assert m_w == pytest.approx(32.5, abs=0.05)
    assert condenser.ua_from_measurements(EX_TCI, EX_TCO, EX_TSAT, m_w, EX_CP) == pytest.approx(EX_UA, rel=5e-3)


def test_effectiveness_is_one_minus_exp_minus_ntu():
    assert condenser.effectiveness(0.0) == 0.0
    assert condenser.effectiveness(1.0) == pytest.approx(1.0 - math.exp(-1.0))
    assert condenser.effectiveness(50.0) == pytest.approx(1.0)


def test_forward_and_inverse_models_are_inverses():
    m_w, cp, t_ci, t_sat = 16.9, 4180.0, 25.0, 37.0
    for ua in (40e3, 72e3, 120e3):
        t_co = condenser.outlet_temperature(t_ci, t_sat, ua, m_w, cp)
        assert t_ci < t_co < t_sat
        assert condenser.ua_from_measurements(t_ci, t_co, t_sat, m_w, cp) == pytest.approx(ua, rel=1e-9)


def test_log_form_equals_duty_over_lmtd():
    t_ci, t_co, t_sat, m_w, cp = 25.0, 31.0, 34.0, 16.9, 4180.0
    ua = condenser.ua_from_measurements(t_ci, t_co, t_sat, m_w, cp)
    q = m_w * cp * (t_co - t_ci)
    assert ua == pytest.approx(q / condenser.lmtd_condenser(t_ci, t_co, t_sat), rel=1e-12)


def test_invalid_temperatures_give_nan():
    assert math.isnan(condenser.ua_from_measurements(25.0, 34.0, 34.0, 16.9, 4180.0))   # T_co = T_sat
    assert math.isnan(condenser.ua_from_measurements(25.0, 24.0, 34.0, 16.9, 4180.0))   # T_co < T_ci
    out = condenser.ua_from_measurements(np.array([25.0, 25.0]), np.array([31.0, 35.0]), 34.0, 16.9, 4180.0)
    assert np.isfinite(out[0]) and np.isnan(out[1])


def test_equivalent_resistance():
    assert condenser.equivalent_resistance(50e3, 50e3) == pytest.approx(0.0)
    assert condenser.equivalent_resistance(40e3, 50e3) == pytest.approx(1 / 40e3 - 1 / 50e3)


# --- plugging model: N -> N(1-p) in each resistance term (README, Plugging model) ---------------------------------------

def test_plugging_factors():
    p = 0.3
    f = condenser.plugging_factors(p)
    assert f["tube"] == pytest.approx((1 - p) ** -0.2)
    assert f["constant"] == pytest.approx((1 - p) ** -1.0)
    assert f["film"] == pytest.approx((1 - p) ** (-4.0 / 3.0))


def test_plugged_health_limits_and_monotonic():
    terms = {"tube": 0.6, "constant": 0.4, "film": 0.0}
    assert condenser.plugged_health(0.0, terms) == pytest.approx(1.0)
    hs = [condenser.plugged_health(p, terms) for p in (0.0, 0.1, 0.2, 0.3, 0.45)]
    assert all(a > b for a, b in zip(hs, hs[1:]))
    # tube resistance only: UA ∝ N^0.2 (fewer, faster tubes almost compensate); constant only: UA ∝ N
    assert condenser.plugged_health(0.5, {"tube": 1.0, "constant": 0.0, "film": 0.0}) == pytest.approx(0.5 ** 0.2)
    assert condenser.plugged_health(0.5, {"tube": 0.0, "constant": 1.0, "film": 0.0}) == pytest.approx(0.5)


def test_plugged_health_drops_less_than_area():
    terms = {"tube": 0.5, "constant": 0.5, "film": 0.0}
    for p in (0.06, 0.2, 0.45):
        assert condenser.plugged_health(p, terms) > 1 - p


def test_tube_loss_inverts_health():
    terms = {"tube": 0.55, "constant": 0.3, "film": 0.15}
    for p in (0.0, 0.061, 0.2, 0.45):
        h = condenser.plugged_health(p, terms)
        assert condenser.tube_loss_from_health(h, terms) == pytest.approx(p, abs=1e-6)
    assert condenser.tube_loss_from_health(1.05, terms) == 0.0      # healthier than reference: no loss
    assert math.isnan(condenser.tube_loss_from_health(float("nan"), terms))
