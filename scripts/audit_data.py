"""Data audit on Development, Calibration and Drift days ONLY.

Test A, Test B and Confounder days are not audited here: they are first looked at by scripts/evaluate_test.py after
the design freeze (README, Data). Writes results/audit/audit_days.csv and two figures.
Run:  python scripts/audit_data.py      (after build_dataset.py)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hxtwin import condenser, properties, quality, rp1043
from hxtwin.params import get_params

OUT = rp1043.RESULTS / "audit"
ROLES = ("development", "calibration", "drift")
ROLE_COLOURS = {"development": "tab:blue", "calibration": "tab:green", "drift": "tab:orange"}


def tsat_from_pressure(p_c: pd.Series) -> np.ndarray:
    """R-134a saturation temperature where the pressure is inside Table A-10E, NaN elsewhere."""
    p = get_params()
    psia = p_c.to_numpy(dtype=float) / p["units.pascal_per_psi"]
    table = p["r134a_table.psat_psia"]
    inside = np.isfinite(psia) & (psia >= table[0]) & (psia <= table[-1])
    out = np.full(psia.shape, np.nan)
    out[inside] = properties.r134a_tsat_C(p_c.to_numpy(dtype=float)[inside])
    return out


def steady_state_ua(ss: pd.DataFrame) -> pd.Series:
    """UA (W/K) of each valid RP-1043 steady state, indexed by test number."""
    f = quality.flag(ss)
    cp = properties.water(((f["T_ci"] + f["T_co"]) / 2.0).clip(0.01, 40.0))["cp"]
    ua = condenser.ua_from_measurements(f["T_ci"], f["T_co"], f["T_sat"], f["m_w"], cp)
    return pd.Series(np.where(f["valid"], ua, np.nan), index=f["test"])


def audit_day(day: str) -> dict:
    stream = quality.flag(rp1043.load_day(day))
    ok = stream[stream["valid"]]
    cp = properties.water(((ok["T_ci"] + ok["T_co"]) / 2.0))["cp"]
    q_c = ok["m_w"] * cp * (ok["T_co"] - ok["T_ci"])
    balance = (q_c - (ok["Q_e"] + ok["W_comp"])) / q_c
    tsat_err = ok["T_sat"].to_numpy() - tsat_from_pressure(ok["p_c"])
    ss = rp1043.load_steady_states(day)
    ua = steady_state_ua(ss)
    others = ua.drop(index=1, errors="ignore")
    row = {"day": day, "date": stream["date"].iloc[0], "role": stream["role"].iloc[0]}
    row.update(quality.audit_counts(stream))
    row.update({
        "dT_ci_pair_K": float((ok["T_ci"] - ok["T_ci_2"]).mean()),
        "dT_co_pair_K": float((ok["T_co"] - ok["T_co_2"]).mean()),
        "energy_balance_median": float(balance.median()),
        "tsat_minus_table_median_K": float(np.nanmedian(tsat_err)),
        "tsat_abs_error_median_K": float(np.nanmedian(np.abs(tsat_err))),
        "flow_kg_s_median": float(ok["m_w"].median()),
        "UA_steady_median_kW_K": float(others.median() / 1000.0),
        "UA_test1_over_median": float(ua.get(1, np.nan) / others.median()),
        "subcooling_steady_median_K": float(ss["dT_sub"].median()),
    })
    return row


def plot_drift(table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for role, part in table.groupby("role"):
        axes[0].scatter(pd.to_datetime(part["date"]), part["UA_steady_median_kW_K"], label=role,
                        color=ROLE_COLOURS[role])
        axes[1].scatter(part["subcooling_steady_median_K"], part["UA_steady_median_kW_K"], color=ROLE_COLOURS[role])
    axes[0].set_xlabel("date (1999)")
    axes[0].set_ylabel(r"median steady-state $UA$ (kW/K)")
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].set_xlabel(r"median subcooling $\Delta T_\mathrm{sub}$ (K)")
    axes[1].set_ylabel(r"median steady-state $UA$ (kW/K)")
    axes[0].set_title("Clean-condenser $UA$ by day (reduced-flow days are lower)")
    axes[1].set_title("$UA$ vs subcooling (refrigerant charge)")
    fig.tight_layout()
    fig.savefig(OUT / "ua_by_day.png", dpi=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([audit_day(d) for d in rp1043.days_with_role(*ROLES)])
    table.to_csv(OUT / "audit_days.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))
    dev = table[table["role"] == "development"]
    tol = get_params()["r134a_table.tsat_check_tolerance_K"]
    worst = dev["tsat_abs_error_median_K"].max()
    print(f"\nT_sat check: largest day-median |TRC - T_sat,R-134a(PRC)| on Development days = {worst:.3f} K "
          f"(tolerance {tol} K) -> {'PASS' if worst < tol else 'FAIL'}")
    plot_drift(table)
    print(f"wrote {OUT / 'audit_days.csv'} and ua_by_day.png")


if __name__ == "__main__":
    main()
