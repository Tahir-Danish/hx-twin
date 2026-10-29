"""Clean-condenser reference models: predict UA_clean (W/K) at an operating point.

Candidates (README, Clean-condenser model): M0 constant, M1 Wilson physics, M1c Wilson + condensing-film term,
M2 gradient boosting, M3 hybrid (physics × learned correction). All are fitted on steady episodes of Development
days only. Inputs follow the input rule: water mass flow m_w, inlet temperature T_ci, evaporator duty Q_e (load),
chilled water outlet T_eo. Never T_co, T_sat, p_c, compressor power, condenser duty, subcooling or the date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from hxtwin import condenser, properties, quality, rp1043, steady
from hxtwin.params import get_params

ML_INPUTS = ["m_w", "T_ci", "Q_e", "T_eo"]
FORBIDDEN_INPUTS = {"T_co", "T_sat", "p_c", "W_comp", "Q_c", "dT_sub", "date", "day", "t_s", "UA_meas", "p_true"}


# --- measured UA on steady episodes ------------------------------------------------------------------------------

def measured_ua(df: pd.DataFrame) -> np.ndarray:
    """UA (W/K) from window-mean temperatures and flow; cp at the mean water temperature (Table A-9)."""
    t_mean = ((df["T_ci"] + df["T_co"]) / 2.0).to_numpy(dtype=float)
    cp = properties.water(np.clip(t_mean, 0.01, 40.0))["cp"]
    return np.asarray(condenser.ua_from_measurements(df["T_ci"], df["T_co"], df["T_sat"], df["m_w"], cp))


def day_episodes(day: str) -> pd.DataFrame:
    """Steady episodes of one day (steady.episodes) at least steady.min_episode_s long, with UA_meas."""
    stream = quality.flag(rp1043.load_day(day))
    mask = steady.steady_mask(stream)
    ep = steady.episodes(stream, mask, steady.window_means(stream))
    if ep.empty:
        return ep
    min_n = get_params()["steady.min_episode_s"] / get_params()["steady.sample_step_s"]
    ep = ep[ep["n_steady"] >= min_n].reset_index(drop=True)
    ep["UA_meas"] = measured_ua(ep)
    return ep[np.isfinite(ep["UA_meas"])].reset_index(drop=True)


def usable(df: pd.DataFrame) -> pd.Series:
    """Operating points where UA is well conditioned enough to estimate health: load Q_e ≥ twin.min_load_W.
    (At the lowest load level T_sat − T_co is often below 1 K and UA = C ln(ΔT1/ΔT2) amplifies sensor error.)"""
    return df["Q_e"] >= get_params()["twin.min_load_W"]


def episode_table(days: list[str], usable_only: bool = True) -> pd.DataFrame:
    """Steady episodes of several days, concatenated (by default only the usable ones)."""
    ep = pd.concat([day_episodes(d) for d in days], ignore_index=True)
    return ep[usable(ep)].reset_index(drop=True) if usable_only else ep


# --- physics features ---------------------------------------------------------------------------------------------

def tube_feature(df: pd.DataFrame) -> np.ndarray:
    """X_t = psi(T_ci)^−1 (m_w/N)^−0.8: proportional to the tube-side resistance of the whole bundle (K/W up to the
    Wilson constant a). Properties at the INLET temperature, so that only operating-point inputs are used."""
    p = get_params()
    per_tube = df["m_w"].to_numpy(dtype=float) / p["condenser.n_tubes"]
    psi = properties.dittus_boelter_factor(df["T_ci"].to_numpy(dtype=float))
    return per_tube ** (-p["condenser.reynolds_exponent"]) / psi


def film_feature(df: pd.DataFrame) -> np.ndarray:
    """X_f = Q_e^(1/3) (W^(1/3)): proportional to the condensing-film resistance (Nusselt, film_exponent)."""
    return np.clip(df["Q_e"].to_numpy(dtype=float), 0.0, None) ** get_params()["condenser.film_exponent"]


def _check_inputs(columns) -> None:
    bad = FORBIDDEN_INPUTS.intersection(columns)
    if bad:
        raise ValueError(f"forbidden model inputs {sorted(bad)} (input rule, README, Clean-condenser model)")


# --- models -------------------------------------------------------------------------------------------------------

class ConstantUA:
    """M0: the median UA of the training episodes, everywhere (the naive twin)."""
    name = "M0 constant"

    def fit(self, ep: pd.DataFrame) -> "ConstantUA":
        self.ua = float(np.median(ep["UA_meas"]))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.ua)


class WilsonModel:
    """M1 (film=False): 1/UA = a·X_t + b.   M1c (film=True): 1/UA = a·X_t + b + c·X_f.

    Linear least squares in 1/UA (a generalised Wilson plot, Fernández-Seara et al. 2007). b lumps the wall and the
    constant part of the shell-side resistance.
    """

    def __init__(self, film: bool = False) -> None:
        self.film = film
        self.name = "M1c physics + film" if film else "M1 physics"

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        columns = [tube_feature(df), np.ones(len(df))]
        if self.film:
            columns.append(film_feature(df))
        return np.column_stack(columns)

    def fit(self, ep: pd.DataFrame) -> "WilsonModel":
        coef, *_ = np.linalg.lstsq(self._design(ep), 1.0 / ep["UA_meas"].to_numpy(dtype=float), rcond=None)
        self.a, self.b = float(coef[0]), float(coef[1])
        self.c = float(coef[2]) if self.film else 0.0
        return self

    def resistance_terms(self, df: pd.DataFrame) -> dict:
        """Clean resistance terms of the whole bundle at each operating point (K/W): tube, constant, film."""
        return {"tube": self.a * tube_feature(df), "constant": np.full(len(df), self.b),
                "film": self.c * film_feature(df) if self.film else np.zeros(len(df))}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        t = self.resistance_terms(df)
        return 1.0 / (t["tube"] + t["constant"] + t["film"])

    def tube_share(self, df: pd.DataFrame) -> np.ndarray:
        """x = R_t / (1/UA_clean): the tube-side share of the clean resistance."""
        return self.resistance_terms(df)["tube"] * self.predict(df)


class MLReference:
    """M2 (kind="ml"): gradient boosting on ML_INPUTS -> UA.  M3 (kind="hybrid"): physics × exp(gradient boosting on
    ML_INPUTS -> ln(UA/UA_physics)), so the physics carries the shape and the trees only learn a correction."""

    def __init__(self, kind: str = "ml", physics: WilsonModel | None = None) -> None:
        if kind not in ("ml", "hybrid"):
            raise ValueError("kind must be 'ml' or 'hybrid'")
        if kind == "hybrid" and physics is None:
            raise ValueError("the hybrid needs a physics model")
        self.kind, self.physics = kind, physics
        self.name = "M3 hybrid" if kind == "hybrid" else "M2 ML"

    def _model(self) -> GradientBoostingRegressor:
        p = get_params()
        return GradientBoostingRegressor(n_estimators=p["ml.n_estimators"], learning_rate=p["ml.learning_rate"],
                                         max_depth=p["ml.max_depth"], min_samples_leaf=p["ml.min_samples_leaf"],
                                         random_state=p["meta.seed"])

    def fit(self, ep: pd.DataFrame) -> "MLReference":
        _check_inputs(ML_INPUTS)
        x = ep[ML_INPUTS].to_numpy(dtype=float)
        ua = ep["UA_meas"].to_numpy(dtype=float)
        self.model = self._model()
        if self.kind == "ml":
            self.model.fit(x, ua / 1000.0)                      # kW/K: target of order 50–80
        else:
            self.physics.fit(ep)
            self.model.fit(x, np.log(ua / self.physics.predict(ep)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        x = df[ML_INPUTS].to_numpy(dtype=float)
        if self.kind == "ml":
            return self.model.predict(x) * 1000.0
        return self.physics.predict(df) * np.exp(self.model.predict(x))


def make_model(name: str):
    """Fresh, unfitted model by short name: M0, M1, M1c, M2, M3 (M3 is built on M1c or M1 via make_hybrid)."""
    if name == "M0":
        return ConstantUA()
    if name == "M1":
        return WilsonModel(film=False)
    if name == "M1c":
        return WilsonModel(film=True)
    if name == "M2":
        return MLReference("ml")
    raise ValueError(f"unknown model {name!r}")


def make_hybrid(physics_name: str) -> MLReference:
    return MLReference("hybrid", make_model(physics_name))


# --- leave-one-day-out scoring ------------------------------------------------------------------------------------

def predicted_outlet(df: pd.DataFrame, ua_pred: np.ndarray) -> np.ndarray:
    """T_co a sensor would show if the condenser had UA = ua_pred at this operating point (°C)."""
    t_mean = ((df["T_ci"] + df["T_co"]) / 2.0).to_numpy(dtype=float)
    cp = properties.water(np.clip(t_mean, 0.01, 40.0))["cp"]
    return np.asarray(condenser.outlet_temperature(df["T_ci"], df["T_sat"], ua_pred, df["m_w"], cp))


def loo_day_predictions(factory, ep: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-day-out: for every day, fit factory() on the other days and predict that day's episodes.
    Returns day, UA_meas, UA_pred, err_pct (UA_pred/UA_meas − 1, %), err_Tco_K (predicted − measured T_co)."""
    parts = []
    for day in ep["day"].unique():
        train, held = ep[ep["day"] != day], ep[ep["day"] == day]
        pred = factory().fit(train).predict(held)
        parts.append(pd.DataFrame({"day": day, "UA_meas": held["UA_meas"].to_numpy(), "UA_pred": pred,
                                   "err_pct": 100.0 * (pred / held["UA_meas"].to_numpy() - 1.0),
                                   "err_Tco_K": predicted_outlet(held, pred) - held["T_co"].to_numpy()}))
    return pd.concat(parts, ignore_index=True)
