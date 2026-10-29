"""Tune and check the real-time twin on Development days only.

1. Leave-one-day-out replay: for every Development day, the reference model is fitted on the OTHER Development days
   and the twin replays the held-out day (k_cal = 1). The root-mean-square deviation s of the smoothed health from 1
   over all these samples sets the thresholds: H_warn = 1 − 3 s, H_alarm = 1 − 5 s (params alerts.threshold_sigmas_*).
2. With those thresholds, the same replay must raise no alarm.
3. Calibration: the model fitted on all Development days is re-anchored on the Calibration day (k_cal).
Writes results/dev/{loo_replay.parquet, thresholds.csv, calibration.csv}. Paste the printed H_warn / H_alarm into
params.yaml before the freeze.
Run:  python scripts/run_twin.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hxtwin import rp1043, twin
from hxtwin.params import get_params

OUT = rp1043.RESULTS / "dev"


def loo_replay(model_name: str) -> pd.DataFrame:
    dev = rp1043.days_with_role("development")
    parts = []
    for day in dev:
        ref = twin.fitted_reference(model_name, [d for d in dev if d != day])
        parts.append(twin.CondenserTwin(ref, k_cal=1.0).run([day]))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = get_params()
    model_name = p["twin.reference_model"]
    replay = loo_replay(model_name)
    replay.to_parquet(OUT / "loo_replay.parquet", index=False)
    h = replay["H_smooth"].dropna()
    s = float(np.sqrt(np.mean((h - 1.0) ** 2)))
    h_warn = 1.0 - p["alerts.threshold_sigmas_warn"] * s
    h_alarm = 1.0 - p["alerts.threshold_sigmas_alarm"] * s
    per_day = replay.groupby("day", sort=False).agg(
        usable_samples=("H", lambda x: int(x.notna().sum())), H_median=("H", "median"),
        H_smooth_min=("H_smooth", "min"), H_smooth_max=("H_smooth", "max"))
    per_day["below_warn"] = replay.groupby("day", sort=False)["H_smooth"].apply(lambda x: int((x < h_warn).sum()))
    per_day["below_alarm"] = replay.groupby("day", sort=False)["H_smooth"].apply(lambda x: int((x < h_alarm).sum()))
    pd.set_option("display.width", 200)
    print(per_day.round(4).to_string())
    print(f"\nRMS deviation of the smoothed health from 1 on Development days (leave-one-day-out): s = {s:.4f}")
    print(f"H_warn  = 1 - {p['alerts.threshold_sigmas_warn']} s = {h_warn:.4f}")
    print(f"H_alarm = 1 - {p['alerts.threshold_sigmas_alarm']} s = {h_alarm:.4f}")
    pd.DataFrame([{"model": model_name, "s": s, "H_warn": h_warn, "H_alarm": h_alarm,
                   "samples": int(h.size)}]).to_csv(OUT / "thresholds.csv", index=False)
    per_day.to_csv(OUT / "loo_replay_by_day.csv")

    ref = twin.fitted_reference(model_name)
    cal_day = rp1043.days_with_role("calibration")[0]
    k_cal = twin.CondenserTwin(ref).calibrate(cal_day)
    print(f"\nCalibration on {cal_day}: k_cal = {k_cal:.4f}")
    pd.DataFrame([{"day": cal_day, "k_cal": k_cal}]).to_csv(OUT / "calibration.csv", index=False)


if __name__ == "__main__":
    main()
