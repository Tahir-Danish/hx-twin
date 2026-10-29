"""The single test run, made once after the design was frozen.

Replays (README, Evaluation):
  A  October sequence: Calibration day 10-14, then the 11 Test A days, model re-anchored on 10-14;
     also without re-anchoring, and the naive twin (constant UA, re-anchored the same way).
  B  Test B (evaporator-flow days, condenser untouched) with the September model, no re-anchoring.
  D  Drift-check days with the September model, no re-anchoring.
  C  Confounder (non-condensable days), re-anchored on 10-27.
Metrics E1–E5 with 95 % bootstrap intervals. Writes results/test/*.csv, *.parquet and figures.
Run ONCE after the freeze:  python scripts/evaluate_test.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hxtwin import condenser, evaluate, quality, reference, rp1043, twin
from hxtwin.params import get_params

OUT = rp1043.RESULTS / "test"
OCT_CLEAN = ["normal_cf", "normal_cf2", "normal_cf3", "normal_cf4", "normal_cf5", "normal_cf6", "normal_nc"]
PLUGGED = ["cf6", "cf12", "cf20", "cf30", "cf45"]


def boot():
    p = get_params()
    return p["evaluation.n_bootstrap"], p["evaluation.ci_level"], p["meta.seed"]


# --- E1: clean-condenser model on clean test days -----------------------------------------------------------------

def e1_clean_model(ref, k_cal: float, days: list[str], label: str) -> tuple[dict, pd.DataFrame]:
    ep = reference.episode_table(days)
    pred = k_cal * ref.predict(ep)
    err = pd.DataFrame({"day": ep["day"], "err_pct": 100 * (pred / ep["UA_meas"] - 1),
                        "err_Tco_K": reference.predicted_outlet(ep, pred) - ep["T_co"]})
    n_boot, level, seed = boot()
    per = evaluate.squared_errors_by_group(err["day"].to_numpy(), err["err_pct"].to_numpy())
    per_k = evaluate.squared_errors_by_group(err["day"].to_numpy(), err["err_Tco_K"].to_numpy())
    idx = np.arange(len(per))
    lo, hi = evaluate.bootstrap_ci(len(per), lambda i: evaluate.pooled_rmse(per, i), n_boot, level, seed)
    return ({"set": label, "days": len(per), "episodes": int(per["n"].sum()),
             "rmse_UA_pct": evaluate.pooled_rmse(per, idx), "rmse_low": lo, "rmse_high": hi,
             "bias_UA_pct": evaluate.pooled_bias(per, idx), "rmse_Tco_K": evaluate.pooled_rmse(per_k, idx),
             "bias_Tco_K": evaluate.pooled_bias(per_k, idx)}, err)


# --- paired reference health and the physics prediction (offline, from the workbooks' steady states) -------------

def steady_table(day: str) -> pd.DataFrame:
    ss = quality.flag(rp1043.load_steady_states(day))
    ss = ss[ss["valid"] & (ss["test"] > 1) & reference.usable(ss)].copy()      # test 1 is the warm-up
    ss["UA"] = reference.measured_ua(ss)
    return ss.set_index("test")


def paired_reference(ref) -> pd.DataFrame:
    """Per plugging-day test: H_ref = UA / mean UA of the clean October days at the same test number, and the
    physics prediction H(p) at that test's operating point (Development coefficients only)."""
    clean = pd.concat({d: steady_table(d)["UA"] for d in OCT_CLEAN}, axis=1)
    clean_mean = clean.mean(axis=1)
    rows = []
    p_true = rp1043.manifest().set_index("day")["p_true"]
    for day in PLUGGED:
        ss = steady_table(day)
        terms = ref.resistance_terms(ss)
        for i, test in enumerate(ss.index):
            if test not in clean_mean.index or not np.isfinite(clean_mean[test]):
                continue
            t = {k: float(v[i]) for k, v in terms.items()}
            rows.append({"day": day, "test": test, "p_true": p_true[day], "H_ref": ss.loc[test, "UA"] / clean_mean[test],
                         "H_model": condenser.plugged_health(p_true[day], t)})
    return pd.DataFrame(rows)


# --- E2–E5 from a replay ------------------------------------------------------------------------------------------

def day_summary(run: pd.DataFrame) -> pd.DataFrame:
    """Per day of a replay: health medians, tube-loss estimate, alerts."""
    rows = []
    # Rising edges over the whole replay, so an alert carried over from the previous day is not counted as new.
    rise_w = run["warning"] & ~run["warning"].shift(fill_value=False)
    rise_a = run["alarm"] & ~run["alarm"].shift(fill_value=False)
    for day, d in run.groupby("day", sort=False):
        est = d[d["H"].notna()]
        hours = d["t_s"] / 3600.0
        state = d["state"].to_numpy()
        first = lambda mask: float(hours[mask].iloc[0]) if mask.any() else np.nan
        warn_on = d["warning"].to_numpy()
        alarm_on = d["alarm"].to_numpy()
        rows.append({
            "day": day, "date": d["date"].iloc[0], "role": d["role"].iloc[0], "p_true": d["p_true"].iloc[0],
            "usable_samples": len(est), "H_median": float(est["H"].median()) if len(est) else np.nan,
            "H_smooth_end": float(est["H_smooth"].dropna().iloc[-1]) if est["H_smooth"].notna().any() else np.nan,
            "p_hat_median": float(est["p_hat"].median()) if est["p_hat"].notna().any() else np.nan,
            "R_eq_median_K_per_kW": float(est["R_eq"].median() * 1000.0) if len(est) else np.nan,
            "state_start": state[0], "state_end": state[-1],
            "first_warning_h": first(pd.Series(warn_on, index=d.index)),
            "first_alarm_h": first(pd.Series(alarm_on, index=d.index)),
            "new_warnings": int(rise_w.loc[d.index].sum()), "new_alarms": int(rise_a.loc[d.index].sum()),
            "cleared_h": first(pd.Series(state == "ok", index=d.index)) if state[0] != "ok" else 0.0,
            "fraction_in_alarm": float(alarm_on.mean())})
    return pd.DataFrame(rows)


def plot_sequence(run: pd.DataFrame, title: str, path) -> None:
    p = get_params()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(run))
    est = run["H"].notna()
    ax.plot(x[est], run.loc[est, "H"], ".", ms=1, alpha=0.3, color="tab:blue", label="$H$ (each steady sample)")
    ax.plot(x[est], run.loc[est, "H_smooth"], "-", lw=1.5, color="tab:blue", label=r"$\tilde H$ (1 h median)")
    ax.axhline(p["alerts.H_warn"], ls="--", color="orange", label="warning")
    ax.axhline(p["alerts.H_alarm"], ls="--", color="red", label="alarm")
    starts = run.groupby("day", sort=False).head(1)
    for i, (_, r) in zip(starts.index, starts.iterrows()):
        ax.axvline(i, color="grey", lw=0.5)
        ax.text(i, 1.12, f"{r['day']}\np={r['p_true']:.2f}", fontsize=7, va="top")
    ax.set_ylim(0.6, 1.15)
    ax.set_xlabel("samples in replay order (days separated by grey lines)")
    ax.set_ylabel("condenser health $H = UA/UA_\\mathrm{clean}$")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def plot_physics(pair: pd.DataFrame, summary: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    g = pair.groupby("day", sort=False).agg(p=("p_true", "first"), ref=("H_ref", "median"), model=("H_model", "median"))
    ax.plot(g["p"], g["ref"], "ko", label=r"measured $H_\mathrm{ref}$ (paired, offline)")
    ax.plot(g["p"], g["model"], "s-", color="tab:green", label=r"physics $H(p)$, Development coefficients")
    tw = summary.set_index("day").loc[g.index]
    ax.plot(g["p"], tw["H_median"], "^", color="tab:blue", label="twin, day median (real time)")
    ps = np.linspace(0, 0.5, 50)
    ax.plot(ps, 1 - ps, ":", color="grey", label="$1-p$ (area only)")
    ax.set_xlabel("fraction of tubes plugged $p$ (test log)")
    ax.set_ylabel("condenser health $H$")
    ax.legend(fontsize=8)
    ax.set_title("Plugged tubes: measured vs predicted health")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = get_params()
    m = rp1043.manifest()
    ref = twin.fitted_reference(p["twin.reference_model"])
    naive = twin.fitted_reference("M0")
    cal_day = rp1043.days_with_role("calibration")[0]
    seq_a = [cal_day] + rp1043.days_with_role("test_a")

    twin_a = twin.CondenserTwin(ref)
    k_cal = twin_a.calibrate(cal_day)
    naive_a = twin.CondenserTwin(naive)
    k_naive = naive_a.calibrate(cal_day)
    runs = {"A": twin_a.run(seq_a), "A_no_anchor": twin.CondenserTwin(ref, 1.0).run(seq_a),
            "A_naive": naive_a.run(seq_a),
            "B": twin.CondenserTwin(ref, 1.0).run(["normal1"] + rp1043.days_with_role("test_b")),
            "D": twin.CondenserTwin(ref, 1.0).run(rp1043.days_with_role("drift"))}
    twin_c = twin.CondenserTwin(ref)
    k_nc = twin_c.calibrate("normal_nc")
    runs["C"] = twin_c.run(["normal_nc"] + rp1043.days_with_role("confounder"))
    for name, run in runs.items():
        run.to_parquet(OUT / f"replay_{name}.parquet", index=False)

    summaries = []
    for name, run in runs.items():
        s = day_summary(run)
        s.insert(0, "replay", name)
        summaries.append(s)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(OUT / "day_summary.csv", index=False)

    test_clean_a = [d for d in rp1043.days_with_role("test_a") if m.set_index("day").loc[d, "plugged"] == 0]
    e1_rows, e1_err = [], []
    for label, k, days in [("Test A clean days (re-anchored)", k_cal, test_clean_a),
                           ("Test A clean days (no re-anchoring)", 1.0, test_clean_a),
                           ("Test B (September model)", 1.0, rp1043.days_with_role("test_b")),
                           ("Drift check (September model)", 1.0, rp1043.days_with_role("drift"))]:
        row, err = e1_clean_model(ref, k, days, label)
        e1_rows.append(row)
        e1_err.append(err.assign(set=label))
    e1 = pd.DataFrame(e1_rows)
    e1.to_csv(OUT / "e1_clean_model.csv", index=False)

    pair = paired_reference(ref)
    pair.to_csv(OUT / "paired_reference_by_test.csv", index=False)
    n_boot, level, seed = boot()
    sa = summary[summary["replay"] == "A"].set_index("day")
    rows = []
    for day, g in pair.groupby("day", sort=False):
        ref_med, ref_lo, ref_hi = evaluate.median_ci(g["H_ref"].to_numpy(), n_boot, level, seed)
        mod_med, mod_lo, mod_hi = evaluate.median_ci(g["H_model"].to_numpy(), n_boot, level, seed)
        rows.append({"day": day, "p_true": g["p_true"].iloc[0], "tests": len(g),
                     "H_ref": ref_med, "H_ref_low": ref_lo, "H_ref_high": ref_hi,
                     "H_model": mod_med, "H_model_low": mod_lo, "H_model_high": mod_hi,
                     "E4_model_minus_ref": mod_med - ref_med,
                     "H_twin": sa.loc[day, "H_median"], "E2_twin_minus_ref": sa.loc[day, "H_median"] - ref_med,
                     "p_hat": sa.loc[day, "p_hat_median"],
                     "E3_p_hat_minus_p_pct_points": 100 * (sa.loc[day, "p_hat_median"] - g["p_true"].iloc[0]),
                     "state_end": sa.loc[day, "state_end"], "first_warning_h": sa.loc[day, "first_warning_h"],
                     "first_alarm_h": sa.loc[day, "first_alarm_h"]})
    e2_e5 = pd.DataFrame(rows)
    e2_e5.to_csv(OUT / "e2_e5_plugged_days.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"k_cal (10-14) = {k_cal:.4f}; naive k_cal = {k_naive:.4f}; k_cal (10-27, confounder) = {k_nc:.4f}")
    print("\nE1 clean-condenser model on clean test days:\n", e1.round(3).to_string(index=False))
    print("\nE2-E5 plugging days (replay A):\n", e2_e5.round(3).to_string(index=False))
    print("\nDay summary:\n", summary.drop(columns=["date"]).round(3).to_string(index=False))
    plot_sequence(runs["A"], "October sequence (Test A), re-anchored on 10-14", OUT / "sequence_A.png")
    plot_sequence(runs["A_naive"], "October sequence, naive twin (constant UA)", OUT / "sequence_A_naive.png")
    plot_sequence(runs["B"], "Test B: evaporator-flow days, September model", OUT / "sequence_B.png")
    plot_sequence(runs["C"], "Confounder: non-condensable gas, re-anchored on 10-27", OUT / "sequence_C.png")
    plot_physics(pair, summary[summary["replay"] == "A"], OUT / "plugging_physics.png")
    pd.DataFrame([{"k_cal": k_cal, "k_cal_naive": k_naive, "k_cal_confounder": k_nc}]).to_csv(OUT / "calibration.csv",
                                                                                                index=False)


if __name__ == "__main__":
    main()
