"""What happens when the operating point lies outside the data a model was fitted on? (added after the test run)

Development days only, no change to the twin. Each split fits M0, M1, M2 and M3 on one part of the Development
episodes and predicts the other part, which lies outside the fitted range in one input:
- flow: fit on the full-flow days, predict the reduced-flow days; and hold out the lowest-flow day (fwc40) alone;
- inlet water temperature: fit on the coolest 2/3 of episodes, predict the warmest 1/3, and the reverse;
- load: fit on the lower half, predict the upper half.
Also: the in-sample error of each model (fitted and scored on all episodes), next to its leave-one-day-out error, and
the response of M1 and M2 to the water flow when both are fitted on full-flow days only (model output, not data).
Writes results/reference/{extrapolation.csv, extrapolation_flow.png}.
Run:  python scripts/extrapolation_check.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hxtwin import reference, rp1043

OUT = rp1043.RESULTS / "reference"
FACTORIES = {"M0": lambda: reference.make_model("M0"), "M1": lambda: reference.make_model("M1"),
             "M2": lambda: reference.make_model("M2"), "M3": lambda: reference.make_hybrid("M1")}
# A day counts as full flow if its median flow is within 5 % of the highest day median (the five reduced-flow days
# and 08-25, whose flow "was not corrected", fall below it).
FULL_FLOW_FRACTION = 0.95


def rmse_bias(fit: pd.DataFrame, held: pd.DataFrame, name: str) -> tuple[float, float]:
    pred = FACTORIES[name]().fit(fit).predict(held)
    err = 100.0 * (pred / held["UA_meas"].to_numpy() - 1.0)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(err))


def splits(ep: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """(label, mask of the held-out episodes)."""
    flow = ep.groupby("day")["m_w"].median()
    full = flow[flow > FULL_FLOW_FRACTION * flow.max()].index
    lowest = flow.idxmin()
    t_hi, t_lo, q_mid = ep["T_ci"].quantile(2 / 3), ep["T_ci"].quantile(1 / 3), ep["Q_e"].median()
    return [("flow: fit full-flow days, predict reduced-flow days", ~ep["day"].isin(full)),
            (f"flow: predict the lowest-flow day ({lowest}) from the others", ep["day"] == lowest),
            ("inlet temperature: fit coolest 2/3, predict warmest 1/3", ep["T_ci"] >= t_hi),
            ("inlet temperature: fit warmest 2/3, predict coolest 1/3", ep["T_ci"] <= t_lo),
            ("load: fit lower half, predict upper half", ep["Q_e"] >= q_mid)]


def flow_response(ep: pd.DataFrame, path) -> None:
    flow = ep.groupby("day")["m_w"].median()
    fit = ep[ep["day"].isin(flow[flow > FULL_FLOW_FRACTION * flow.max()].index)]
    m1, m2 = FACTORIES["M1"]().fit(fit), FACTORIES["M2"]().fit(fit)
    sweep = pd.DataFrame({"m_w": np.linspace(ep["m_w"].min(), ep["m_w"].max(), 60)})
    for col in ("T_ci", "Q_e", "T_eo"):
        sweep[col] = ep[col].median()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    held = ep[~ep["day"].isin(fit["day"].unique())]
    ax.scatter(fit["m_w"], fit["UA_meas"] / 1e3, s=10, c="grey", label="measured, used for fitting")
    ax.scatter(held["m_w"], held["UA_meas"] / 1e3, s=10, c="tab:orange", label="measured, not used (reduced flow)")
    ax.plot(sweep["m_w"], m1.predict(sweep) / 1e3, "k-", lw=2, label="M1 physics (Wilson)")
    ax.plot(sweep["m_w"], m2.predict(sweep) / 1e3, "b--", lw=2, label="M2 gradient boosting")
    ax.set_xlabel(r"condenser water flow $\dot m_\mathrm{w}$ (kg/s)")
    ax.set_ylabel(r"$UA$ (kW/K)")
    ax.set_title("Both models fitted on full-flow days only; other inputs at their median")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ep = reference.episode_table(rp1043.days_with_role("development"))
    rows = []
    for label, held in splits(ep):
        row = {"split": label, "fit_episodes": int((~held).sum()), "held_episodes": int(held.sum())}
        for name in FACTORIES:
            row[f"{name}_rmse_pct"], row[f"{name}_bias_pct"] = rmse_bias(ep[~held], ep[held], name)
        rows.append(row)
    row = {"split": "in-sample: fit and score on all Development episodes", "fit_episodes": len(ep),
           "held_episodes": len(ep)}
    for name in FACTORIES:
        row[f"{name}_rmse_pct"], row[f"{name}_bias_pct"] = rmse_bias(ep, ep, name)
    rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "extrapolation.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(2).to_string(index=False))
    flow_response(ep, OUT / "extrapolation_flow.png")


if __name__ == "__main__":
    main()
