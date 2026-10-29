"""ASHRAE RP-1043 data: the day manifest (from params.yaml) and the loader that turns one day's workbook into a tidy
SI table. Raw files are read, never written. README, Data describes the data and its columns.

Standard columns of a day's stream (one row per 10 s sample):
    t_s, T_ci, T_co, T_ci_2, T_co_2, T_sat, p_c, dT_sub, V_w, m_w, T_ei, T_eo, V_e, m_e, Q_e, W_comp, unit_status
    plus the labels day, date, role, p_true (labels are never model inputs).
Steady-state tables (the workbook's own 'Steady States' sheet) have the same columns with `test` instead of `t_s`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from hxtwin import properties, units
from hxtwin.params import get_params

REPO = Path(__file__).resolve().parents[2]
RAW_ROOT = REPO / "data" / "raw" / "rp1043_figshare" / "extracted" / "Chiller Data"
PROCESSED = REPO / "data" / "processed"
RESULTS = REPO / "results"

# Sheet names inside every RP-1043 workbook (README, Data).
SHEET_STREAM = "Complete Data Set"
SHEET_STEADY = "Steady States"

# RP-1043 column -> how it is converted. Temperatures in °F, pressure in psig, flows in US gpm, power in kW.
TEMPERATURE_COLUMNS = {"TCI": "T_ci", "TCO": "T_co", "TWCI": "T_ci_2", "TWCO": "T_co_2", "TRC": "T_sat",
                       "TEI": "T_ei", "TEO": "T_eo"}
LABEL_COLUMNS = ["day", "date", "role", "p_true"]


def manifest() -> pd.DataFrame:
    """One row per day used by the project: day, file, date, role, plugged, p_true (fraction of tubes plugged)."""
    p = get_params()
    n_tubes = p["condenser.n_tubes"]
    rows = []
    for r in p.register():
        if r["parameter"].startswith("days."):
            spec = r["value"]
            rows.append({"day": r["parameter"].split(".", 1)[1], "file": spec["file"], "date": spec["date"],
                         "role": spec["role"], "plugged": spec["plugged"], "p_true": spec["plugged"] / n_tubes})
    return pd.DataFrame(rows).sort_values("date", kind="stable").reset_index(drop=True)


def days_with_role(*roles: str) -> list[str]:
    """Day names with any of the given roles, in date order."""
    m = manifest()
    return m.loc[m["role"].isin(roles), "day"].tolist()


def _day_spec(day: str) -> pd.Series:
    m = manifest().set_index("day")
    if day not in m.index:
        raise KeyError(f"unknown day {day!r}; see params.yaml days.*")
    return m.loc[day]


def read_raw_sheet(day: str, sheet: str) -> pd.DataFrame:
    """One sheet of a day's workbook exactly as recorded (raw RP-1043 units)."""
    path = RAW_ROOT / _day_spec(day)["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: download the RP-1043 data (README, 'Get the data')")
    df = pd.read_excel(path, sheet_name=sheet, header=0, engine="xlrd")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _property(t_c: pd.Series, name: str) -> np.ndarray:
    """Water property at each temperature; NaN where the temperature is outside Table A-9 (such rows are invalid
    anyway, e.g. a failed sensor, and must not stop the whole day from loading)."""
    t = t_c.to_numpy(dtype=float)
    ts = get_params()["water_table.T_C"]
    inside = np.isfinite(t) & (t >= ts[0]) & (t <= ts[-1])
    out = np.full(t.shape, np.nan)
    if inside.any():
        out[inside] = properties.water(t[inside])[name]
    return out


def to_si(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert RP-1043 columns (°F, psig, gpm, kW) to the standard SI columns (°C, Pa, m³/s, kg/s, W)."""
    out = pd.DataFrame(index=raw.index)
    for src, dst in TEMPERATURE_COLUMNS.items():
        out[dst] = units.f_to_c(raw[src].astype(float))
    out["p_c"] = units.psig_to_pa_abs(raw["PRC"].astype(float))
    out["dT_sub"] = units.delta_f_to_k(raw["TRC_sub"].astype(float))
    out["V_w"] = units.gpm_to_m3_s(raw["FWC"].astype(float))
    out["V_e"] = units.gpm_to_m3_s(raw["FWE"].astype(float))
    # Mass flow: volume flow × density at the inlet temperature (meter location undocumented: params note).
    out["m_w"] = out["V_w"] * _property(out["T_ci"], "rho")
    out["m_e"] = out["V_e"] * _property(out["T_ei"], "rho")
    cp_e = _property((out["T_ei"] + out["T_eo"]) / 2.0, "cp")
    out["Q_e"] = out["m_e"] * cp_e * (out["T_ei"] - out["T_eo"])       # evaporator duty = load, W
    out["W_comp"] = raw["kW"].astype(float) * 1000.0                    # compressor power, W
    out["unit_status"] = raw["Unit Status"] if "Unit Status" in raw else np.nan
    return out


def _with_labels(df: pd.DataFrame, day: str) -> pd.DataFrame:
    spec = _day_spec(day)
    df.insert(0, "day", day)
    df.insert(1, "date", spec["date"])
    df.insert(2, "role", spec["role"])
    df.insert(3, "p_true", spec["p_true"])
    return df


def stream_from_raw(day: str) -> pd.DataFrame:
    """The day's 10 s stream in SI with labels (reads the workbook)."""
    raw = read_raw_sheet(day, SHEET_STREAM)
    df = to_si(raw)
    df.insert(0, "t_s", raw["Time"].astype(float))
    return _with_labels(df, day)


def steady_states_from_raw(day: str) -> pd.DataFrame:
    """The workbook's own 27 steady-state averages in SI with labels (reads the workbook)."""
    raw = read_raw_sheet(day, SHEET_STEADY)
    raw = raw[pd.to_numeric(raw["Test"], errors="coerce").notna()].reset_index(drop=True)
    df = to_si(raw)
    df.insert(0, "test", raw["Test"].astype(int))
    return _with_labels(df, day)


def processed_path(day: str, kind: str) -> Path:
    return PROCESSED / f"{day}__{kind}.parquet"


def build_processed(days: list[str] | None = None) -> pd.DataFrame:
    """Write data/processed/<day>__stream.parquet and <day>__steady.parquet for every day; returns a summary."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in days or manifest()["day"].tolist():
        stream, steady = stream_from_raw(day), steady_states_from_raw(day)
        stream.to_parquet(processed_path(day, "stream"), index=False)
        steady.to_parquet(processed_path(day, "steady"), index=False)
        rows.append({"day": day, "rows": len(stream), "hours": stream["t_s"].iloc[-1] / 3600.0,
                     "steady_states": len(steady)})
    return pd.DataFrame(rows)


def load_day(day: str) -> pd.DataFrame:
    """The day's processed stream (builds it from the raw workbook on first use)."""
    path = processed_path(day, "stream")
    if not path.exists():
        build_processed([day])
    return pd.read_parquet(path)


def load_steady_states(day: str) -> pd.DataFrame:
    """The day's processed RP-1043 steady-state table (builds it on first use)."""
    path = processed_path(day, "steady")
    if not path.exists():
        build_processed([day])
    return pd.read_parquet(path)
