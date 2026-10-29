"""Error metrics and bootstrap intervals (resampling days or tests).

Groups (days, or tests within a day), not single rows, are resampled: samples from one group are strongly correlated
and are not independent evidence.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd


def bootstrap_ci(n_items: int, statistic: Callable[[np.ndarray], float], n_boot: int, level: float,
                 seed: int) -> tuple[float, float]:
    """Percentile bootstrap interval of statistic(positions) over n_items independent groups."""
    rng = np.random.default_rng(seed)
    stats = np.array([statistic(rng.integers(0, n_items, n_items)) for _ in range(n_boot)])
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0
    return float(np.quantile(stats, tail)), float(np.quantile(stats, 1.0 - tail))


def squared_errors_by_group(groups: np.ndarray, error: np.ndarray) -> pd.DataFrame:
    """Per group: sum of squared errors (sse), sum of errors (se) and count (n), NaNs ignored."""
    df = pd.DataFrame({"g": groups, "e": np.asarray(error, dtype=float)}).dropna()
    out = df.groupby("g", sort=False)["e"].agg(sse=lambda e: float(np.sum(e ** 2)), se="sum", n="count")
    return out.reset_index()


def pooled_rmse(per_group: pd.DataFrame, idx: np.ndarray) -> float:
    """RMSE over the groups at positions idx (repeats allowed) of a squared_errors_by_group table."""
    part = per_group.iloc[idx]
    n = part["n"].sum()
    return float(np.sqrt(part["sse"].sum() / n)) if n else math.nan


def pooled_bias(per_group: pd.DataFrame, idx: np.ndarray) -> float:
    part = per_group.iloc[idx]
    n = part["n"].sum()
    return float(part["se"].sum() / n) if n else math.nan


def median_ci(values: np.ndarray, n_boot: int, level: float, seed: int) -> tuple[float, float, float]:
    """Median of values and its bootstrap interval (resampling the values, e.g. the tests of one day)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return math.nan, math.nan, math.nan
    low, high = bootstrap_ci(v.size, lambda idx: float(np.median(v[idx])), n_boot, level, seed)
    return float(np.median(v)), low, high
