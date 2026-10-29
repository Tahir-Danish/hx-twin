"""Steady-state detection and trailing-window averages (trailing information only).

Method: moving-slope estimation (Rossi 1995, as applied to the RP-1043 data by Wang & Cui 2006): over the trailing
window, a least-squares straight line is fitted to each indicator; operation is steady when every slope is below its
limit, the chiller is running and every sample in the window is valid (README, Real-time twin).
"""
from __future__ import annotations

import pandas as pd

from hxtwin.params import get_params

# Indicator columns and the params entry holding the limit on the magnitude of their slope (per minute).
INDICATORS = {"T_eo": "steady.max_slope_T_K_per_min", "T_ci": "steady.max_slope_T_K_per_min",
              "T_co": "steady.max_slope_T_K_per_min", "T_sat": "steady.max_slope_T_K_per_min",
              "Q_e": "steady.max_slope_power_W_per_min", "W_comp": "steady.max_slope_power_W_per_min"}
# Columns averaged over the trailing window for every estimate.
AVERAGED = ["T_ci", "T_co", "T_sat", "m_w", "Q_e", "T_eo", "W_comp", "T_ci_2", "T_co_2", "dT_sub"]


def window_samples(window_s: float) -> int:
    """Number of samples in a window of window_s seconds at the nominal 10 s step (params steady.sample_step_s)."""
    return max(2, int(round(window_s / get_params()["steady.sample_step_s"])))


def trailing_slope(t_s: pd.Series, x: pd.Series, n: int) -> pd.Series:
    """Least-squares slope of x against t over the last n samples, per minute (NaN until n samples exist).

    Uses rolling sums, so the value at a row depends only on that row and the n − 1 rows before it.
    """
    t = t_s.astype(float) - float(t_s.iloc[0])          # shift for numerical precision; slope is unchanged
    xv = x.astype(float)
    s_t = t.rolling(n, min_periods=n).sum()
    s_x = xv.rolling(n, min_periods=n).sum()
    s_tt = (t * t).rolling(n, min_periods=n).sum()
    s_tx = (t * xv).rolling(n, min_periods=n).sum()
    denominator = n * s_tt - s_t * s_t
    slope_per_s = (n * s_tx - s_t * s_x) / denominator
    return slope_per_s * 60.0


def steady_mask(day: pd.DataFrame, window_s: float | None = None) -> pd.Series:
    """True where the trailing window ending at this sample is steady. `day` must be ONE day's flagged stream
    (quality.flag), in time order: windows never span two days."""
    p = get_params()
    n = window_samples(p["steady.window_s"] if window_s is None else window_s)
    all_valid = day["valid"].astype(float).rolling(n, min_periods=n).min() == 1.0
    steady = all_valid.copy()
    for column, limit_name in INDICATORS.items():
        slope = trailing_slope(day["t_s"], day[column], n)
        steady &= slope.abs() <= p[limit_name]
    return steady.fillna(False).astype(bool)


def window_means(day: pd.DataFrame, window_s: float | None = None) -> pd.DataFrame:
    """Trailing-window means of the AVERAGED columns (one day, time order)."""
    n = window_samples(get_params()["steady.window_s"] if window_s is None else window_s)
    return day[AVERAGED].rolling(n, min_periods=n).mean()


def episodes(day: pd.DataFrame, steady: pd.Series, means: pd.DataFrame) -> pd.DataFrame:
    """One row per steady episode (a run of consecutive steady samples): the trailing-window means at the episode's
    LAST sample, i.e. the final window of stable operation, like the end-of-test averages of RP-1043."""
    run_id = (steady != steady.shift()).cumsum()
    rows = []
    for _, idx in steady[steady].groupby(run_id[steady]).groups.items():
        last = idx[-1]
        row = means.loc[last].to_dict()
        row.update({"t_s": float(day.loc[last, "t_s"]), "t_start_s": float(day.loc[idx[0], "t_s"]),
                    "n_steady": len(idx)})
        rows.append(row)
    out = pd.DataFrame(rows)
    for label in ("day", "date", "role", "p_true"):
        if label in day:
            out[label] = day[label].iloc[0]
    return out
