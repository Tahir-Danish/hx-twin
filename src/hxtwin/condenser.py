"""Condenser physics with a condensing (isothermal) refrigerant: capacity ratio C_r = 0.

SI units: temperatures in °C (differences in K), mass flow in kg/s, cp in J/(kg·K), UA in W/K, resistance in K/W.
Sources: Çengel & Ghajar 5th ed., Eq. 11-41 (eps = 1 − exp(−NTU)), Eqs. 11-24/11-25 (LMTD), p. 667 (F = 1), Eq. 11-8
(resistances in series). The plugging model is derived in README, Plugging model.
"""
from __future__ import annotations

import numpy as np

from hxtwin.params import get_params

ArrayLike = float | np.ndarray

# Bisection for the inverse plugging model. The upper bound 0.95 leaves at least 5 % of the tubes: beyond that the
# model (and the data) say nothing. 60 halvings of [0, 0.95] give a resolution far below 1e-12.
P_MAX = 0.95
BISECTION_STEPS = 60


def _scalar_or_array(x: np.ndarray, like: ArrayLike) -> ArrayLike:
    return float(x) if np.ndim(like) == 0 and np.ndim(x) == 0 else x


def effectiveness(ntu: ArrayLike) -> ArrayLike:
    """Effectiveness for C_r = 0 (any exchanger type): eps = 1 − exp(−NTU)."""
    eps = 1.0 - np.exp(-np.asarray(ntu, dtype=float))
    return _scalar_or_array(eps, ntu)


def ua_from_measurements(t_ci: ArrayLike, t_co: ArrayLike, t_sat: ArrayLike, m_w: ArrayLike,
                         cp: ArrayLike) -> ArrayLike:
    """Measured conductance UA = m_w cp ln[(T_sat − T_ci)/(T_sat − T_co)] (W/K).

    NaN where the temperatures are not physical for a condenser (T_co ≤ T_ci or T_co ≥ T_sat): those samples carry
    no information about UA and must not be turned into a number.
    """
    t_ci, t_co, t_sat = (np.asarray(v, dtype=float) for v in (t_ci, t_co, t_sat))
    ok = (t_co > t_ci) & (t_sat > t_co)
    with np.errstate(divide="ignore", invalid="ignore"):
        ua = np.asarray(m_w, dtype=float) * np.asarray(cp, dtype=float) * np.log((t_sat - t_ci) / (t_sat - t_co))
    ua = np.where(ok, ua, np.nan)
    return _scalar_or_array(ua, t_co)


def outlet_temperature(t_ci: ArrayLike, t_sat: ArrayLike, ua: ArrayLike, m_w: ArrayLike, cp: ArrayLike) -> ArrayLike:
    """Forward model: T_co = T_sat − (T_sat − T_ci) exp(−UA/(m_w cp)) (°C)."""
    ntu = np.asarray(ua, dtype=float) / (np.asarray(m_w, dtype=float) * np.asarray(cp, dtype=float))
    t_co = np.asarray(t_sat, dtype=float) - (np.asarray(t_sat, dtype=float) - np.asarray(t_ci, dtype=float)) * np.exp(-ntu)
    return _scalar_or_array(t_co, ua)


def lmtd_condenser(t_ci: ArrayLike, t_co: ArrayLike, t_sat: ArrayLike) -> ArrayLike:
    """Log-mean temperature difference of a condenser (K): (ΔT1 − ΔT2)/ln(ΔT1/ΔT2), ΔT1 = T_sat − T_ci,
    ΔT2 = T_sat − T_co. The same for parallel and counter flow because the refrigerant temperature is constant."""
    dt1 = np.asarray(t_sat, dtype=float) - np.asarray(t_ci, dtype=float)
    dt2 = np.asarray(t_sat, dtype=float) - np.asarray(t_co, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lmtd = (dt1 - dt2) / np.log(dt1 / dt2)
    return _scalar_or_array(lmtd, t_co)


def equivalent_resistance(ua_meas: ArrayLike, ua_clean: ArrayLike) -> ArrayLike:
    """R_eq = 1/UA_meas − 1/UA_clean (K/W): the extra resistance of the whole condenser (Çengel Eq. 11-8 as R_f/A)."""
    r_eq = 1.0 / np.asarray(ua_meas, dtype=float) - 1.0 / np.asarray(ua_clean, dtype=float)
    return _scalar_or_array(r_eq, ua_meas)


# --- plugging model ---------------------------------------------------------------------------------------------

def plugging_factors(p: float) -> dict:
    """Factor by which each resistance term of the whole bundle grows when a fraction p of the tubes is plugged.

    With N_act = N(1 − p) tubes and the same total water flow:
    - tube side: per-tube resistance ∝ (m/N_act)^(−0.8); bundle resistance = that / N_act ∝ N_act^(−0.2);
    - wall and constant shell-side part: ∝ 1/N_act;
    - condensing film: h ∝ q^(−1/3) with q = Q/(N_act A_tube), bundle resistance ∝ q^(1/3)/N_act ∝ N_act^(−4/3).
    Exponents from params (condenser.reynolds_exponent, condenser.film_exponent).
    """
    pr = get_params()
    n_re, n_film = pr["condenser.reynolds_exponent"], pr["condenser.film_exponent"]
    active = 1.0 - p
    return {"tube": active ** (n_re - 1.0), "constant": active ** -1.0, "film": active ** (-1.0 - n_film)}


def plugged_health(p: float, terms: dict) -> float:
    """Predicted health H(p) = UA(p)/UA(0) for clean resistance terms {"tube", "constant", "film"} (K/W, or any
    common scale: only their ratios matter) at the same operating point."""
    f = plugging_factors(p)
    clean = terms["tube"] + terms["constant"] + terms["film"]
    plugged = terms["tube"] * f["tube"] + terms["constant"] * f["constant"] + terms["film"] * f["film"]
    return clean / plugged


def tube_loss_from_health(h: float, terms: dict) -> float:
    """Equivalent fraction of tubes lost: the p in [0, P_MAX] with plugged_health(p, terms) = h (bisection).

    Returns 0 when h ≥ 1 (no loss to explain), P_MAX when h is below what P_MAX would give, NaN for NaN input.
    """
    if not np.isfinite(h):
        return float("nan")
    if h >= 1.0:
        return 0.0
    if h <= plugged_health(P_MAX, terms):
        return P_MAX
    lo, hi = 0.0, P_MAX
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        if plugged_health(mid, terms) > h:
            lo = mid            # still too healthy: more tubes must be lost
        else:
            hi = mid
    return 0.5 * (lo + hi)
