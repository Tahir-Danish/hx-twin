"""Smoothing and alerts on the health estimates (README, Real-time twin).

Everything here works on the sequence of steady, usable estimates only (time advances in steady operation): a level
is raised after `persistence` consecutive estimates below its threshold and cleared after `persistence` consecutive
estimates at or above it. Not latching: the data contain real unplugging, so the twin must be able to recover.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def trailing_median(values: pd.Series, n: int, min_periods: int) -> pd.Series:
    """Median of the last n values (trailing only)."""
    return values.rolling(n, min_periods=min_periods).median()


def hysteresis_level(below: np.ndarray, persistence: int) -> np.ndarray:
    """Boolean state that switches on after `persistence` consecutive True values of `below` and off after
    `persistence` consecutive False values; NaN-free input, evaluated in order."""
    state = np.zeros(below.size, dtype=bool)
    on, run_below, run_above = False, 0, 0
    for i, b in enumerate(below):
        if b:
            run_below, run_above = run_below + 1, 0
        else:
            run_above, run_below = run_above + 1, 0
        if not on and run_below >= persistence:
            on = True
        elif on and run_above >= persistence:
            on = False
        state[i] = on
    return state


def evaluate_alerts(h_smooth: pd.Series, h_warn: float, h_alarm: float, persistence: int) -> pd.DataFrame:
    """warning / alarm flags and a text state per estimate. Estimates whose smoothed health is NaN (not enough
    history yet) count as 'not below' and hold no level."""
    h = h_smooth.to_numpy(dtype=float)
    warning = hysteresis_level(np.nan_to_num(h, nan=np.inf) < h_warn, persistence)
    alarm = hysteresis_level(np.nan_to_num(h, nan=np.inf) < h_alarm, persistence)
    state = np.where(alarm, "alarm", np.where(warning, "warning", "ok"))
    return pd.DataFrame({"warning": warning | alarm, "alarm": alarm, "state": state}, index=h_smooth.index)
