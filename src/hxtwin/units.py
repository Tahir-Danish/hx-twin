"""Unit conversions from the RP-1043 units (°F, psig, US gpm) to SI. Factors from params.yaml (NIST SP 811).

Only the data loader uses this module: everything after it works in SI.
"""
from __future__ import annotations

import numpy as np

from hxtwin.params import get_params

ArrayLike = float | np.ndarray


def f_to_c(t_f: ArrayLike) -> ArrayLike:
    """Temperature in °F -> °C."""
    p = get_params()
    return (t_f - p["units.fahrenheit_offset"]) / p["units.fahrenheit_per_kelvin"]


def delta_f_to_k(dt_f: ArrayLike) -> ArrayLike:
    """Temperature DIFFERENCE in °F -> K (no offset)."""
    return dt_f / get_params()["units.fahrenheit_per_kelvin"]


def gpm_to_m3_s(gpm: ArrayLike) -> ArrayLike:
    """Volume flow in US gallons per minute -> m³/s."""
    return gpm * get_params()["units.cubic_metre_per_us_gallon"] / 60.0


def psig_to_pa_abs(psig: ArrayLike) -> ArrayLike:
    """Gauge pressure in psi -> absolute pressure in Pa, assuming a standard atmosphere (params note)."""
    p = get_params()
    return psig * p["units.pascal_per_psi"] + p["units.atmosphere_pa"]
