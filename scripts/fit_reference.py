"""Clean-condenser models on Development days only.

Leave-one-day-out scores of M0, M1, M1c, M2 and M3 with 95 % bootstrap intervals over days, the selection rule of
README, Clean-condenser model, the Wilson plot, and the fitted coefficients of the physics models on all Development
days. No Test, Drift or Confounder day is read.
Writes results/reference/{episodes_dev.csv, loo_predictions.csv, comparison.csv, coefficients.csv, wilson_plot.png}.
Run:  python scripts/fit_reference.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hxtwin import evaluate, reference, rp1043
from hxtwin.params import get_params

OUT = rp1043.RESULTS / "reference"
FACTORIES = {"M0": lambda: reference.make_model("M0"), "M1": lambda: reference.make_model("M1"),
             "M1c": lambda: reference.make_model("M1c"), "M2": lambda: reference.make_model("M2")}


def score(name: str, loo: pd.DataFrame, base: pd.DataFrame | None) -> dict:
    p = get_params()
    n_boot, level, seed = p["evaluation.n_bootstrap"], p["evaluation.ci_level"], p["meta.seed"]
    per = evaluate.squared_errors_by_group(loo["day"].to_numpy(), loo["err_pct"].to_numpy())
    per_k = evaluate.squared_errors_by_group(loo["day"].to_numpy(), loo["err_Tco_K"].to_numpy())
    n = len(per)
    low, high = evaluate.bootstrap_ci(n, lambda i: evaluate.pooled_rmse(per, i), n_boot, level, seed)
    row = {"model": name, "rmse_UA_pct": evaluate.pooled_rmse(per, np.arange(n)), "rmse_low": low, "rmse_high": high,
           "bias_UA_pct": evaluate.pooled_bias(per, np.arange(n)),
           "rmse_Tco_K": evaluate.pooled_rmse(per_k, np.arange(n)), "bias_Tco_K": evaluate.pooled_bias(per_k, np.arange(n)),
           "episodes": int(per["n"].sum()), "days": n}
    if base is not None:
        b = evaluate.squared_errors_by_group(base["day"].to_numpy(), base["err_pct"].to_numpy())
        diff = lambda i: evaluate.pooled_rmse(per, i) - evaluate.pooled_rmse(b, i)   # paired: same resampled days
        row["vs_M1"] = diff(np.arange(n))
        row["vs_M1_low"], row["vs_M1_high"] = evaluate.bootstrap_ci(n, diff, n_boot, level, seed)
    return row


def select(comp: pd.DataFrame) -> str:
    """Selection rule (fixed before fitting): M1 by default; M1c replaces it only if its paired interval vs M1 is entirely
    below 0; then M2 / M3 replace the chosen physics model only if their interval against it is entirely below 0."""
    by = comp.set_index("model")
    chosen = "M1c" if by.loc["M1c", "vs_M1_high"] < 0 else "M1"
    return chosen


def wilson_plot(ep: pd.DataFrame, m1: reference.WilsonModel, path) -> None:
    """1/UA against X_t with the chosen model M1 (a straight line: 1/UA = a X_t + b)."""
    x_t = reference.tube_feature(ep)
    y = 1.0 / ep["UA_meas"].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, (day, part) in enumerate(ep.assign(x=x_t, y=y).groupby("day", sort=False)):
        ax.scatter(part["x"], part["y"] * 1e6, s=12, label=day, color=plt.cm.tab20(i))   # one colour per day
    xs = np.linspace(x_t.min() * 0.97, x_t.max() * 1.03, 50)
    ax.plot(xs, (m1.a * xs + m1.b) * 1e6, "k-", lw=1.5, label="fit (M1)")
    ax.set_xlabel(r"$X_\mathrm{t} = \psi^{-1}(\dot m_\mathrm{w}/N)^{-0.8}$ (SI)")
    ax.set_ylabel(r"$1/UA$ ($10^{-6}$ K/W)")
    ax.set_title("Wilson plot, Development days (reduced-flow days on the right)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dev_days = rp1043.days_with_role("development")
    ep = reference.episode_table(dev_days)
    ep.to_csv(OUT / "episodes_dev.csv", index=False)
    print(f"{len(ep)} steady episodes on {len(dev_days)} Development days")

    loo = {name: reference.loo_day_predictions(f, ep) for name, f in FACTORIES.items()}
    physics_for_hybrid = "M1c" if score("M1c", loo["M1c"], loo["M1"])["vs_M1_high"] < 0 else "M1"
    loo["M3"] = reference.loo_day_predictions(lambda: reference.make_hybrid(physics_for_hybrid), ep)
    pd.concat([df.assign(model=k) for k, df in loo.items()]).to_csv(OUT / "loo_predictions.csv", index=False)

    rows = [score(name, df, None if name == "M1" else loo["M1"]) for name, df in loo.items()]
    comp = pd.DataFrame(rows)
    chosen = select(comp)
    # ML / hybrid replace the chosen physics model only if better against IT (paired)
    for ml in ("M2", "M3"):
        if chosen in ("M1", "M1c"):
            r = score(ml, loo[ml], loo[chosen])
            if r["vs_M1_high"] < 0:
                chosen = ml
    comp.to_csv(OUT / "comparison.csv", index=False)
    pd.set_option("display.width", 220)
    print(comp.round(3).to_string(index=False))
    print(f"\nhybrid built on {physics_for_hybrid}; chosen by the selection rule: {chosen}")

    m1 = reference.WilsonModel(False).fit(ep)
    m1c = reference.WilsonModel(True).fit(ep)
    coef = pd.DataFrame([{"model": "M1", "a": m1.a, "b": m1.b, "c": 0.0,
                          "tube_share_median": float(np.median(m1.tube_share(ep)))},
                         {"model": "M1c", "a": m1c.a, "b": m1c.b, "c": m1c.c,
                          "tube_share_median": float(np.median(m1c.tube_share(ep)))}])
    coef.to_csv(OUT / "coefficients.csv", index=False)
    print(coef.to_string(index=False))
    wilson_plot(ep, m1, OUT / "wilson_plot.png")
    (OUT / "chosen_model.txt").write_text(f"{chosen}\nhybrid_physics={physics_for_hybrid}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
