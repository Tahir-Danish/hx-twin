"""Quality flags: written rules for which samples carry information (README, Data).

Nothing is deleted or corrected: each rule adds a boolean column, and `valid` is the AND of all of them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hxtwin.params import get_params

INPUT_COLUMNS = ["T_ci", "T_co", "T_sat", "m_w", "Q_e", "T_eo", "W_comp"]


def flag(df: pd.DataFrame) -> pd.DataFrame:
    """Add the quality columns: running, physical, sensors_agree, finite, valid."""
    p = get_params()
    out = df.copy()
    out["running"] = (out["unit_status"] == p["quality.unit_status_running"]) & \
                     (out["W_comp"] >= p["quality.min_compressor_power_kW"] * 1000.0)
    # A condenser can only heat the water, and only up to the condensing temperature.
    out["physical"] = (out["T_co"] > out["T_ci"]) & (out["T_sat"] > out["T_co"])
    limit = p["quality.max_sensor_pair_difference_K"]
    out["sensors_agree"] = ((out["T_ci"] - out["T_ci_2"]).abs() <= limit) & \
                           ((out["T_co"] - out["T_co_2"]).abs() <= limit)
    out["finite"] = np.isfinite(out[INPUT_COLUMNS].to_numpy(dtype=float)).all(axis=1) & (out["m_w"] > 0)
    out["valid"] = out["running"] & out["physical"] & out["sensors_agree"] & out["finite"]
    return out


def audit_counts(flagged: pd.DataFrame) -> dict:
    """How many samples fail each rule (a sample can fail several), and how many are valid."""
    n = len(flagged)
    running = flagged["running"]
    return {"samples": n, "running": int(running.sum()),
            "not_physical_while_running": int((running & ~flagged["physical"]).sum()),
            "sensor_disagreement_while_running": int((running & ~flagged["sensors_agree"]).sum()),
            "not_finite_while_running": int((running & ~flagged["finite"]).sum()),
            "valid": int(flagged["valid"].sum())}
