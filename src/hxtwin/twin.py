"""The real-time condenser twin (README, Real-time twin). Trailing information only.

For every 10 s sample of the replayed days: steady? -> trailing-window means -> measured UA, predicted clean UA
(reference model × k_cal), health H, equivalent resistance R_eq; then, over the sequence of steady usable estimates,
smoothed health, equivalent tube loss p_hat and the alert state. Labels (p_true, role) are carried along for scoring
and are never used by the twin.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hxtwin import alerts, condenser, quality, reference, rp1043, steady
from hxtwin.params import get_params

OUTPUT_COLUMNS = ["day", "date", "role", "p_true", "t_s", "steady", "usable", "T_ci", "T_co", "T_sat", "m_w", "Q_e",
                  "UA_meas", "UA_clean_pred", "T_co_clean_pred", "H", "H_smooth", "R_eq", "p_hat", "warning",
                  "alarm", "state"]


def _steps(seconds: float) -> int:
    return max(1, int(round(seconds / get_params()["steady.sample_step_s"])))


class CondenserTwin:
    """reference: a fitted clean-condenser model (reference.WilsonModel for the physics twin). Physics models also
    supply the resistance terms for the plugging model; for other models p_hat is not computed."""

    def __init__(self, ref, k_cal: float = 1.0) -> None:
        self.ref, self.k_cal = ref, k_cal

    # -- per day: estimates at every steady, usable sample --------------------------------------------------------
    def day_estimates(self, day: str) -> pd.DataFrame:
        stream = quality.flag(rp1043.load_day(day))
        is_steady = steady.steady_mask(stream)
        means = steady.window_means(stream)
        out = stream[["day", "date", "role", "p_true", "t_s"]].copy()
        out["steady"] = is_steady
        out["usable"] = is_steady & reference.usable(means.fillna(0.0))
        for col in ("T_ci", "T_co", "T_sat", "m_w", "Q_e", "T_eo"):
            out[col] = means[col]
        est = out["usable"]
        out["UA_meas"] = np.nan
        out["UA_clean_pred"] = np.nan
        out["T_co_clean_pred"] = np.nan
        if est.any():
            m = means[est]
            out.loc[est, "UA_meas"] = reference.measured_ua(m)
            ua_clean = self.k_cal * self.ref.predict(m)
            out.loc[est, "UA_clean_pred"] = ua_clean
            out.loc[est, "T_co_clean_pred"] = reference.predicted_outlet(m, ua_clean)
        out["H"] = out["UA_meas"] / out["UA_clean_pred"]
        out["R_eq"] = condenser.equivalent_resistance(out["UA_meas"].to_numpy(), out["UA_clean_pred"].to_numpy())
        return out

    def calibrate(self, day: str) -> float:
        """Re-anchor on a clean day: k_cal = median(UA_meas / UA_model) over its steady usable samples."""
        self.k_cal = 1.0
        d = self.day_estimates(day)
        self.k_cal = float(np.nanmedian(d["H"]))
        return self.k_cal

    # -- over the replayed sequence of days -----------------------------------------------------------------------
    def run(self, days: list[str]) -> pd.DataFrame:
        """Replay the days in the given (date) order; returns one row per sample with OUTPUT_COLUMNS."""
        p = get_params()
        frames = [self.day_estimates(d) for d in days]
        out = pd.concat(frames, ignore_index=True)
        est = out["H"].notna()
        h = out.loc[est, "H"]
        n_smooth = _steps(p["twin.smooth_steady_s"])
        h_smooth = alerts.trailing_median(h, n_smooth, max(1, n_smooth // 2))
        out["H_smooth"] = np.nan
        out.loc[est, "H_smooth"] = h_smooth
        flags = alerts.evaluate_alerts(h_smooth, p["alerts.H_warn"], p["alerts.H_alarm"],
                                       _steps(p["alerts.persistence_steady_s"]))
        # The alert state holds between estimates (non-steady samples carry no new evidence).
        for col in ("warning", "alarm"):
            out[col] = pd.Series(np.nan, index=out.index, dtype=object)
            out.loc[est, col] = flags[col]
            out[col] = out[col].ffill().fillna(False).astype(bool)
        out["state"] = np.where(out["alarm"], "alarm", np.where(out["warning"], "warning", "ok"))
        out["p_hat"] = np.nan
        if hasattr(self.ref, "resistance_terms"):
            smooth_rows = out.index[est & out["H_smooth"].notna()]
            out.loc[smooth_rows, "p_hat"] = self._tube_loss(out.loc[smooth_rows])
        return out[OUTPUT_COLUMNS]

    def _tube_loss(self, rows: pd.DataFrame) -> np.ndarray:
        """p_hat from the smoothed health at each row's operating point (plugging model, README, Plugging model)."""
        terms = self.ref.resistance_terms(rows)
        return np.array([condenser.tube_loss_from_health(h, {k: float(v[i]) for k, v in terms.items()})
                         for i, h in enumerate(rows["H_smooth"].to_numpy())])


def fitted_reference(name: str, days: list[str] | None = None):
    """The named reference model fitted on the given days (default: all Development days)."""
    ep = reference.episode_table(days or rp1043.days_with_role("development"))
    model = reference.make_model(name) if name != "M3" else reference.make_hybrid("M1")
    return model.fit(ep)
