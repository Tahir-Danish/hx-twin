# hx-twin: a digital twin of a condenser

A digital twin of one real heat exchanger: the water-cooled shell-and-tube condenser (164 tubes) of the 316 kW
centrifugal chiller tested in ASHRAE Research Project 1043 (1999). The twin replays the recorded 10 s sensor stream in
time order, using past samples only. At every steady moment it

1. measures the condenser conductance $UA$ from the cooling-water temperatures and flow,
2. predicts the $UA$ a **clean** condenser would have at the same operating point (a Wilson-plot physics model),
3. reports the health $H = UA_\mathrm{meas}/UA_\mathrm{clean}$, an equivalent fraction of lost tubes $\hat p$, and
   warning / alarm states.

In the tests, fouling was emulated by plugging 6–45 % of the tubes on known days; the test log is the ground truth
every estimate is scored against. Nothing in the data is simulated.

**Headline results** (on days the model was never fitted to; design frozen before the single test run):

| | |
|---|---|
| Clean-condenser prediction | 5.9–6.5 % RMSE in $UA$, about 0.15 K in outlet temperature |
| Physics prediction of the fault | measured health matched within 0.011 at all five plugging levels |
| Real-time tube-loss estimate | within 5 percentage points on every plugging day |
| Alerts | alarm at 30 % and 45 % plugged, warning at 20 %; no false alert on 14 clean test days |
| Physics vs machine learning | gradient boosting and a hybrid did not beat the two-coefficient physics model |

Course project, Heat and Mass Transfer.

---

## Quick start (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
.venv\Scripts\python -m pytest -q
```

**Get the data.** The measured data are not in the repository. Download `ASHRAE RP-1043.zip` from figshare
(DOI [10.6084/m9.figshare.28435232](https://doi.org/10.6084/m9.figshare.28435232)) into `data/raw/rp1043_figshare/`
and extract it to `data/raw/rp1043_figshare/extracted/` (layout: [data/README.md](data/README.md)).

**Run the pipeline** (in this order):

```powershell
.venv\Scripts\python scripts\build_dataset.py      # raw .xls -> data/processed/ (SI units, quality flags)
.venv\Scripts\python scripts\audit_data.py         # data audit, T_sat check
.venv\Scripts\python scripts\fit_reference.py      # clean-condenser models, leave-one-day-out comparison
.venv\Scripts\python scripts\run_twin.py           # steady-state and threshold tuning, calibration
.venv\Scripts\python scripts\evaluate_test.py      # the test run: Test A, Test B, drift check, confounder
.venv\Scripts\python scripts\extrapolation_check.py  # models outside their fitted range (development days only)
```

**Dashboard.** Double-click `run_dashboard.bat`, or run `.venv\Scripts\streamlit.exe run app\streamlit_app.py`. It
replays the test sequences: choose a sequence, move the time slider or press Play, and compare the twin's health,
tube estimate and alerts with the test log (which can be hidden).

---

## Data

**Source.** ASHRAE RP-1043 laboratory tests of a 90-ton (316 kW) water-cooled centrifugal chiller at the Ray W. Herrick
Laboratories, Purdue University, 1999, with faults introduced on purpose [1]. Copy used: the original workbooks
published on figshare [2] (file `ASHRAE RP-1043.zip`, md5 `390f7619c61c43b05f425f10c249aba8`). The 61 workbooks carry
file dates of December 1999 and include the lab's test log (`read me first.xls`). One file in the archive
(`11000.xlsx`, a 2025 feature table) is not original and is excluded.

**The condenser.** Shell-and-tube, cooling water inside 164 tubes, refrigerant (R-134a, confirmed by the $T_\mathrm{sat}$
check) condensing on the shell. Tube diameter, length and passes are not available, so the area $A$ is unknown and the
twin works with $UA$, never $U$.

**Test matrix.** Data every 10 s; each test day runs 27 steady operating points (three chilled-water set points ×
three condenser-water inlet temperatures × three load levels) [1, 6].

**Plugging days** (from the test log; $p$ = plugged tubes / 164):

| Date (1999) | Tubes plugged | $p$ |
|---|---|---|
| 15 Oct | 10 | 0.061 |
| 16 Oct | 20 | 0.122 |
| 19 Oct | 33 | 0.201 |
| 20 Oct | 49 | 0.299 |
| 26 Oct | 74 | 0.451 |

**Columns used.** `TCI`, `TCO` (cooling water in/out), `FWC` (cooling-water flow), `TRC` (saturation temperature in
the condenser, computed by the chiller from the condenser pressure `PRC`), `TEI`, `TEO`, `FWE` (evaporator water, for
the load), `kW` and `Unit Status` (only to judge steady operation). Units are converted to SI once, in the loader;
water properties come from Çengel & Ghajar Table A-9 [3].

**Day roles** (fixed before any model was fitted; split by day, never by rows):

| Role | Days (1999) | Used for |
|---|---|---|
| Development | 11 clean days, 25 Aug – 21 Sep, including 5 reduced-flow days | fitting and choosing the model, steady-state rule, thresholds |
| Calibration | 14 Oct | re-anchoring the clean model before the October series |
| Test A | 15–27 Oct: 5 plugging days and 6 clean days | detection, health and tube-loss estimates, false alerts |
| Test B | 17–21 Sep, evaporator-flow tests (condenser untouched) | false alerts on days never examined before the test |
| Drift check | 29 Sep – 7 Oct | how far clean $UA$ moves after refrigerant / oil work |
| Confounder | 3–9 Nov, nitrogen in the refrigerant | a different fault that also lowers $UA$ |

**Data rules** (raw files are never edited; every rule is applied by code, `quality.py`, `steady.py`, `reference.py`):

- Samples with $T_\mathrm{co} \ge T_\mathrm{sat}$ or $T_\mathrm{co} \le T_\mathrm{ci}$ are invalid (logarithm undefined).
- A sample is invalid when the rig's two sensor pairs disagree by more than 1 K (they normally differ by 0.07–0.12 K).
- The warm-up of the first test of each day is not steady and is rejected by the steady-state detector.
- Only operating points with load $\dot Q_\mathrm{e} \ge 120$ kW are used: at the lowest load level
  $T_\mathrm{sat} - T_\mathrm{co}$ is often below 1 K and the logarithm amplifies sensor error. The rule uses the load,
  which the fault cannot change, not the approach temperature, which depends on $UA$ itself.
- `near normal1.xls` (10 Sep) cannot be read and is not used.

**Rejected datasets.** A Kaggle "Chiller Fault Detection Diagnostics Dataset" labelled as RP-1043 experimental data is
generated: rows are tagged `synthetic_normal`, the condenser inlet temperature is an exact daily cosine (residual
0.003 °F), the chilled-water temperature is constant in all two million rows, and the condenser flow is missing. A
district-heating "fouling" set (Kaggle) is a noise-free Modelica simulation whose fouling is a linear $UA$ multiplier.
Neither is used.

---

## Method

### Measured conductance
The refrigerant condenses at a nearly constant temperature, so $C_\mathrm{r} = 0$ and for any exchanger type
([3], Eq. 11-41)

$$\varepsilon = 1 - e^{-\mathrm{NTU}}, \qquad \mathrm{NTU} = \frac{UA}{\dot m_\mathrm{w} c_p}
\quad\Longrightarrow\quad UA = \dot m_\mathrm{w} c_p \ln\frac{T_\mathrm{sat} - T_\mathrm{ci}}{T_\mathrm{sat} - T_\mathrm{co}} .$$

This equals $\dot Q_\mathrm{c}/\Delta T_\mathrm{lm}$ with $F = 1$ for a condenser. The code reproduces Çengel's
Example 11-3 as a unit test. Desuperheating and subcooling zones are lumped into the one $UA$.

### Clean-condenser model
Resistances in series ([3], Eq. 11-8 without fouling): $1/UA_\mathrm{clean} = R_\mathrm{t} + R_\mathrm{w} + R_\mathrm{s}$.
The tube side follows Dittus–Boelter ([3], Eq. 8-68), so for fixed geometry

$$\frac{1}{UA_\mathrm{clean}} = a\,X_\mathrm{t} + b, \qquad X_\mathrm{t} = \psi(T_\mathrm{ci})^{-1}\left(\frac{\dot m_\mathrm{w}}{N}\right)^{-0.8},
\qquad \psi = k^{0.6} c_p^{0.4} \mu^{-0.4},$$

with water properties at the inlet temperature (operating-point inputs only) and $b$ lumping the wall and shell side.
This is a Wilson plot, the method devised for shell-and-tube condensers with cooling water inside [4]; the
reduced-flow development days make $a$ identifiable. Fitted on all development days: $a = 5.02 \times 10^{-4}$,
$b = 4.55 \times 10^{-6}$ K/W; the tube side carries a median 68 % of the clean resistance.

**Candidates and selection rule** (fixed before fitting). M0 constant $UA$; **M1** Wilson model; M1c M1 plus a
Nusselt film term $\propto \dot Q^{1/3}$ ([3], Eqs. 10-31, 10-33); M2 gradient boosting on flow, inlet temperature,
load and chilled-water outlet; M3 M1 × learned correction. M1 is the default and is replaced only if a candidate lowers
the leave-one-day-out RMSE with a 95 % paired-bootstrap interval of the difference entirely below zero. Model inputs
never include $T_\mathrm{co}$, $T_\mathrm{sat}$, condenser pressure, compressor power, condenser duty, subcooling or the
date: those change when the condenser fouls and would let a model "see" the fault.

### Plugging model
Plugging a fraction $p$ of the $N$ tubes leaves $N(1-p)$ active tubes carrying the same flow. The tube-side bundle
resistance scales by $(1-p)^{-0.2}$ and the constant term by $(1-p)^{-1}$, so the predicted health at the same operating
point is

$$H(p) = \frac{R_\mathrm{t} + R_\mathrm{c}}{R_\mathrm{t}(1-p)^{-0.2} + R_\mathrm{c}(1-p)^{-1}},
\qquad R_\mathrm{t} = a X_\mathrm{t},\; R_\mathrm{c} = b .$$

It uses only clean-day coefficients, so comparing it with the measured health is an independent test of the physics.
The equivalent tube loss $\hat p$ solves $H(\hat p) = \tilde H$ (bisection). The equivalent fouling resistance is
$R_\mathrm{eq} = 1/UA_\mathrm{meas} - 1/UA_\mathrm{clean}$ (area-integrated $R_\mathrm{f}/A$; $R_\mathrm{f}$ itself
needs the unknown area).

### Real-time twin
Days are replayed in date order, sample by sample; every quantity at time $t$ uses samples at or before $t$ only.

- **Steady state:** moving-slope method as used on this data by Wang & Cui [5]. Over a trailing 10 min window a line is
  fitted to $T_\mathrm{eo}$, $T_\mathrm{ci}$, $T_\mathrm{co}$, $T_\mathrm{sat}$, load and compressor power; steady when
  the chiller runs and every slope is below 0.03 K/min (temperatures) or 1.5 kW/min (powers). On development days it
  finds a median of 25 of 26 logged tests per day; steady state is reached 5–15 min after a set-point change [1].
- **Estimate:** trailing-window means → $UA_\mathrm{meas}$, $UA_\mathrm{clean}$, $H$, $R_\mathrm{eq}$.
- **Calibration:** clean $UA$ moved by up to about ±6 % between clean days after refrigerant / oil work, so the model is
  re-anchored on the last clean day before the plugging series (14 Oct, chosen from the test log):
  $k_\mathrm{cal} = \operatorname{median}(UA_\mathrm{meas}/UA_\mathrm{clean}) = 1.009$.
- **Alerts:** $\tilde H$ = median of the last 1 h of steady estimates. Warning when $\tilde H < 0.909$ for 30 min of
  steady operation, alarm when $\tilde H < 0.848$; each clears after 30 min above (no latching). Thresholds are
  $1 - 3s$ and $1 - 5s$ with $s = 0.030$, the RMS deviation of $\tilde H$ from 1 in a leave-one-day-out replay of the
  development days [7].

All constants are in [params.yaml](params.yaml), each with its unit, source and status (cited, derived or assumption).

---

## Evaluation

- Everything was fitted and tuned on development days (and the calibration day for the level). The design was then
  frozen and the test evaluation (`scripts/evaluate_test.py`) was run once.
- The October days had been looked at in aggregate during an early feasibility check; the Test B days had not, so
  Test B is the cleanest false-alarm test.
- Metrics: E1 accuracy of the clean model on clean days; E2 twin health vs a paired reference; E3 tube-loss estimate
  vs the log; E4 physics prediction of the fault; E5 alerts and false alerts.
- Yardsticks: a constant-$UA$ twin; an offline paired reference $H_\mathrm{ref}$ (each plugging-day test divided by the
  mean of the clean October days at the same test number); the twin without re-anchoring.
- Uncertainty: 95 % bootstrap intervals, over days (E1, false alerts) or over the tests within a day (E2–E4; one day
  per plugging level, so day-to-day variation of a level cannot be estimated).

---

## Results

**Model selection** (leave-one-day-out, 11 development days, 225 steady episodes):

| Model | RMSE of $UA$ | 95 % CI | RMSE of $T_\mathrm{co}$ |
|---|---|---|---|
| M0 constant $UA$ | 13.4 % | 8.2–18.6 | 0.37 K |
| **M1 Wilson physics (chosen)** | **6.6 %** | **5.9–7.4** | **0.18 K** |
| M1c physics + film | 6.6 % | 5.8–7.4 | 0.18 K |
| M2 gradient boosting | 7.8 % | 6.0–9.5 | 0.21 K |
| M3 hybrid | 6.7 % | 5.8–7.3 | 0.18 K |

No candidate passed the selection rule. The film term fitted a negative (unphysical) coefficient. Gradient boosting
scored 2.9 % in-sample but 7.8 % on unseen days, and when trained on full-flow days only and asked for the reduced-flow
days its error was 15.7 % against M1's 7.9 %: trees cannot extrapolate, the Wilson model carries the flow dependence.

**E1: clean days the model was not fitted to**

| Days | Episodes | RMSE of $UA$ | 95 % CI | Bias | RMSE of $T_\mathrm{co}$ |
|---|---|---|---|---|---|
| Test A clean days, re-anchored (6) | 113 | 5.9 % | 5.3–6.4 | −0.8 % | 0.15 K |
| Test B, September model (4) | 96 | 6.1 % | 4.1–7.5 | +1.3 % | 0.15 K |
| Drift check, September model (4) | 63 | 6.5 % | 4.4–8.9 | −0.3 % | 0.15 K |

**E2–E4: plugging days** (physics from clean-day coefficients only; twin in real time, re-anchored on 14 Oct)

| $p$ | $H_\mathrm{ref}$ measured (95 % CI) | $H(p)$ physics | twin $H$ (day median) | twin $\hat p$ | $\hat p - p$ |
|---|---|---|---|---|---|
| 0.061 | 0.964 (0.951–0.975) | 0.971 | 0.951 | 9.9 % | +3.8 pt |
| 0.122 | 0.932 (0.922–0.940) | 0.940 | 0.928 | 14.5 % | +2.3 pt |
| 0.201 | 0.903 (0.891–0.939) | 0.898 | 0.921 | 15.4 % | −4.8 pt |
| 0.299 | 0.830 (0.827–0.859) | 0.841 | 0.839 | 31.0 % | +1.1 pt |
| 0.451 | 0.728 (0.725–0.742) | 0.739 | 0.758 | 43.7 % | −1.4 pt |

Plugging 45 % of the tubes costs only 27 % of the conductance: the water runs faster in the remaining tubes. On the
six clean October days the twin's $\hat p$ was 0–2.4 %.

**E5: alerts** (hours into the day's record; the first usable estimate comes 0.6–0.8 h in)

| Date | $p$ | First warning | First alarm | End of day |
|---|---|---|---|---|
| 15 Oct | 0.061 | – | – | OK |
| 16 Oct | 0.122 | – | – | OK |
| 19 Oct | 0.201 | 6.9 h | – | OK (warning raised and cleared) |
| 20 Oct | 0.299 | 5.3 h | 5.9 h | alarm |
| 26 Oct | 0.451 | 4.3 h | 4.3 h | alarm |

No warning or alarm on the 6 clean October days, the 4 Test B days or the 4 drift-check days. After unplugging, the
alarm cleared after 1.0 h of usable steady operation. Losses of 6 % and 12 % ($H \approx 0.93$–0.96) lie inside the
clean-day scatter and are not flagged.

**Yardsticks and confounder.** The constant-$UA$ twin gives similar October alarms (the flow hardly changed in
October) but has twice M1's error when flow varies and cannot predict the fault or estimate $\hat p$. Without
re-anchoring, the September model gives day-median health of 0.92–1.05 on the drift-check days. With nitrogen in the
refrigerant, day-median health was 0.35–0.85 and every day alarmed; part of that drop is in the reading, because
`TRC` is computed from the total condenser pressure, which nitrogen raises [1].

---

## Limitations

- One machine, one test campaign and one day per plugging level: the results describe this condenser, and the
  day-to-day repeatability of a level is unknown.
- Fouling was emulated by plugging tubes (surface removed), not by deposits (resistance added); $R_\mathrm{eq}$ makes
  them comparable in conductance terms only.
- Clean $UA$ drifts by up to about ±6 % after refrigerant / oil work; the twin needs re-anchoring after maintenance.
- Tube geometry and area are unknown: no $U$ or $R_\mathrm{f}$ per unit area.
- One $UA$ lumps the desuperheating, condensing and subcooling zones.
- The twin detects a loss of condenser conductance, not its cause: non-condensable gas also lowers $UA$.
- The plugging-model prediction does not include the uncertainty of the fitted coefficients; sensor accuracy is not
  documented in the data.
- "Real time" means replaying recorded data with past samples only; there is no live connection, and the data contain
  no gradual fouling, so no prognosis was attempted.

---

## Notation

| Symbol | Meaning | Unit |
|---|---|---|
| $UA$ | overall conductance | W/K (shown in kW/K) |
| $\dot m_\mathrm{w}$, $c_p$ | cooling-water mass flow, specific heat | kg/s, J/(kg·K) |
| $T_\mathrm{ci}$, $T_\mathrm{co}$, $T_\mathrm{sat}$ | water inlet, water outlet, refrigerant saturation temperature | °C |
| $\dot Q_\mathrm{e}$ | evaporator duty (load) | W |
| $N$, $p$, $\hat p$ | number of tubes (164), fraction plugged (log), estimated equivalent fraction | – |
| $H$, $\tilde H$ | health $UA_\mathrm{meas}/UA_\mathrm{clean}$, its trailing 1 h median | – |
| $R_\mathrm{eq}$ | equivalent fouling resistance | K/W |
| $k_\mathrm{cal}$ | calibration factor after maintenance | – |

Code identifiers are ASCII (`UA_meas`, `T_ci`, `p_hat`, ...); SI units inside the code.

---

## Repository layout

| Path | Contents |
|---|---|
| `params.yaml` | every numeric constant with value, unit, source, status and verified flag |
| `src/hxtwin/` | `units`, `properties` (Table A-9), `rp1043` (loader), `quality`, `condenser` (physics), `steady`, `reference` (models), `twin`, `alerts`, `evaluate` |
| `scripts/` | the pipeline, run in the order of the quick start |
| `app/streamlit_app.py`, `run_dashboard.bat` | the dashboard and its launcher |
| `tests/` | unit tests (physics test-first) and dashboard smoke tests |
| `data/`, `results/` | git-ignored; see their READMEs |

---

## References

1. Comstock, M.C., Braun, J.E. and Groll, E.A. (2001). The sensitivity of chiller performance to common faults.
   *HVAC&R Research*, 7(3), 263–279. doi:10.1080/10789669.2001.10391274
2. Tian, Z. (2025). Chiller operation data set (ASHRAE RP-1043 test data, original 1999 workbooks). figshare.
   doi:10.6084/m9.figshare.28435232
3. Çengel, Y.A. and Ghajar, A.J. (2015). *Heat and Mass Transfer: Fundamentals and Applications*, 5th ed. McGraw-Hill.
4. Fernández-Seara, J., Uhía, F.J., Sieres, J. and Campo, A. (2007). A general review of the Wilson plot method and its
   modifications to determine convection coefficients in heat exchange devices. *Applied Thermal Engineering*,
   27(17–18), 2745–2757. doi:10.1016/j.applthermaleng.2007.04.004
5. Wang, S. and Cui, J. (2006). A robust fault detection and diagnosis strategy for centrifugal chillers.
   *HVAC&R Research*, 12(3), 407–428. doi:10.1080/10789669.2006.10391187
6. Zhou, Q., Wang, S. and Xiao, F. (2009). A novel strategy for the fault detection and diagnosis of centrifugal
   chiller systems. *HVAC&R Research*, 15(1), 57–75.
7. Dexter, A. and Pakanen, J. (eds.) (2001). *Demonstrating Automated Fault Detection and Diagnosis Methods in Real
   Buildings*. IEA ECBCS Annex 34, VTT Symposium 217.

The data were produced by ASHRAE Research Project 1043 and are used here for a course project, cited to ASHRAE RP-1043
and the figshare record; they are not redistributed in this repository.
