"""Water properties (Çengel Table A-9) and R-134a saturation (Table A-10E), by linear interpolation of the table
rows stored in params.yaml. SI units: °C, kg/m³, J/(kg·K), W/(m·K), Pa·s, Pa.
"""
from __future__ import annotations

import numpy as np

from hxtwin import units
from hxtwin.params import get_params

ArrayLike = float | np.ndarray


def _interp_in_table(x: ArrayLike, xs: list[float], ys: list[float], what: str) -> ArrayLike:
    """Linear interpolation that refuses to extrapolate (a silent extrapolation would hide a unit error)."""
    x_arr = np.asarray(x, dtype=float)
    finite = x_arr[np.isfinite(x_arr)]
    if finite.size and (finite.min() < xs[0] or finite.max() > xs[-1]):
        raise ValueError(f"{what}: value outside the table range [{xs[0]}, {xs[-1]}]")
    out = np.interp(x_arr, xs, ys)
    out = np.where(np.isfinite(x_arr), out, np.nan)
    return float(out) if np.ndim(x) == 0 else out


def water(t_c: ArrayLike) -> dict:
    """Liquid water properties at temperature t_c (°C): rho (kg/m³), cp (J/(kg·K)), k (W/(m·K)), mu (Pa·s)."""
    p = get_params()
    ts = p["water_table.T_C"]
    return {
        "rho": _interp_in_table(t_c, ts, p["water_table.rho_kg_m3"], "water rho"),
        "cp": _interp_in_table(t_c, ts, p["water_table.cp_J_kgK"], "water cp"),
        "k": _interp_in_table(t_c, ts, p["water_table.k_W_mK"], "water k"),
        "mu": _interp_in_table(t_c, ts, p["water_table.mu_Pa_s"], "water mu"),
    }


def dittus_boelter_factor(t_c: ArrayLike) -> ArrayLike:
    """Water-property factor of the tube-side coefficient, psi = k^0.6 cp^0.4 mu^−0.4 (SI combination), at t_c (°C).

    From Nu = 0.023 Re^0.8 Pr^0.4 (Çengel Eq. 8-68) for a fixed tube: h = 0.023 (k/D) (4 m_tube/(π D mu))^0.8
    (cp mu/k)^0.4 = const · k^0.6 cp^0.4 mu^(0.4−0.8) · m_tube^0.8. The tube diameter only changes the constant,
    which the Wilson-plot fit absorbs. Exponents come from params (condenser.*_exponent).
    """
    p = get_params()
    n_re, n_pr = p["condenser.reynolds_exponent"], p["condenser.prandtl_exponent"]
    w = water(t_c)
    return w["k"] ** (1.0 - n_pr) * w["cp"] ** n_pr * w["mu"] ** (n_pr - n_re)


def r134a_tsat_C(p_pa: ArrayLike) -> ArrayLike:
    """Saturation temperature of R-134a (°C) at absolute pressure p_pa (Pa), from Table A-10E (psia, °F).

    Interpolates T linearly in ln(p), which follows the Clausius–Clapeyron shape of the saturation curve far better
    than linear-in-p over 10 °F steps.
    """
    pr = get_params()
    p_psia = np.asarray(p_pa, dtype=float) / pr["units.pascal_per_psi"]
    ln_ps = list(np.log(pr["r134a_table.psat_psia"]))
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_p = np.log(p_psia)
    t_f = _interp_in_table(ln_p, ln_ps, pr["r134a_table.T_F"], "R-134a pressure")
    return units.f_to_c(t_f)
