"""hx-twin dashboard: replay of the RP-1043 condenser twin.

Shows the frozen twin's replay produced by scripts/evaluate_test.py (results/test/replay_*.parquet): move the replay
time (or press Play) to watch the twin as if the 1999 data were arriving live. Everything shown at a time uses only
samples up to that time; the logged truth (plugged tubes) can be hidden.
Written for a visitor who has just heard the presentation: one question at the top, one main chart, a day-by-day
table, three steps saying how it works, and the technical charts folded away underneath.
Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hxtwin import rp1043
from hxtwin.params import Params

RESULTS = Path(__file__).resolve().parents[1] / "results" / "test"
# Replays in plain words: what was done to the chiller, and what the visitor should expect to see.
REPLAYS = {
    "Blocked tubes (the main test)": (
        "A", "October 1999: on five days the lab blocked 6 % to 45 % of the condenser's 164 tubes, with clean days in "
             "between. The twin should see the blocked days and stay quiet on the clean ones."),
    "Clean condenser, other conditions changed": (
        "B", "September 1999: the condenser was left alone while the evaporator water flow was cut by 10 to 40 %. "
             "The twin should raise no alert. After the first, clean reference day, these are days it had never seen "
             "before the test."),
    "A different fault: gas in the refrigerant": (
        "C", "November 1999 (after a clean day on 27 Oct): nitrogen was added to the refrigerant. This also hurts the condenser, so the twin alarms, "
             "but it cannot tell this fault apart from blocked tubes."),
}
# What the test log says was done on each replayed day (README, Data). Blocked-tube days are written from
# the tube count in params.yaml instead, so the numbers have one home.
DAY_NOTES = {"normal_cf": "clean; the twin is calibrated on this day", "normal1": "clean (the lab's reference day)",
             "fwe10": "clean; evaporator flow −10 %", "fwe20": "clean; evaporator flow −20 %",
             "fwe30": "clean; evaporator flow −30 %", "fwe40": "clean; evaporator flow −40 %",
             "nc5": "nitrogen in the refrigerant (most)", "nc3": "nitrogen in the refrigerant",
             "nc2": "nitrogen in the refrigerant", "nc1": "nitrogen in the refrigerant",
             "nc_trace": "a trace of nitrogen", "nc_trace2": "a trace of nitrogen"}
STEP = 30                  # slider step in samples (5 min of data)
PLAY_STEP = 360            # samples advanced per Play frame (1 h of data)
PLAY_PAUSE_S = 0.6
# Palette and type follow the author's portfolio (tahirdanish.vercel.app): off-white page, near-black ink, greys for
# secondary marks, hairline rules. Colour is kept for the three alert states only, so it always means something.
INK, SECONDARY, MUTED, FAINT, RULE = "#121212", "#555555", "#777777", "#9c9c9c", "rgba(0,0,0,0.08)"
STATE_COLOURS = {"ok": "#3f6b4e", "warning": "#b7791f", "alarm": "#b42318"}
STATE_NAMES = {"ok": "OK", "warning": "Warning", "alarm": "Alarm"}
STATE_TEXT = {"ok": "The condenser is working like a clean one.",
              "warning": "The condenser transfers heat noticeably worse than a clean one would. Worth watching.",
              "alarm": "The condenser transfers heat much worse than a clean one would. It needs attention."}
FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
P = Params()
N_TUBES = P["condenser.n_tubes"]

st.set_page_config(page_title="hx-twin: condenser twin", layout="wide", initial_sidebar_state="collapsed")

CSS = f"""
<style>
html, body, .stMarkdown, p, label, button, input {{ font-family: {FONT}; }}
[data-testid="stIconMaterial"] {{ font-family: "Material Symbols Rounded" !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebarCollapsedControl"] {{ display: none; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
.hx-nav {{ display: flex; justify-content: space-between; align-items: baseline;
          border-bottom: 1px solid rgba(0,0,0,0.05); padding-bottom: 14px; margin-bottom: 48px; }}
.hx-brand {{ font-size: 18px; font-weight: 500; color: {INK}; }}
.hx-hero {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 48px; align-items: start; margin-bottom: 40px; }}
.hx-hero h1 {{ font-size: clamp(2.3rem, 4.4vw, 3.6rem); font-weight: 500; letter-spacing: -0.04em;
              line-height: 1.05; color: {INK}; margin: 0; padding: 0; }}
.hx-hero p {{ font-size: 15px; line-height: 1.6; color: {SECONDARY}; margin-top: 10px; }}
.hx-hero [data-testid="stHeaderActionElements"] {{ display: none; }}
@media (max-width: 800px) {{ .hx-hero {{ grid-template-columns: 1fr; gap: 8px; }} }}
.hx-label {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: {INK};
            font-weight: 500; margin: 36px 0 4px 0; }}
.hx-sub {{ font-size: 14px; color: {SECONDARY}; margin-bottom: 14px; line-height: 1.55; }}
.hx-card {{ border-top: 1px solid {RULE}; padding-top: 14px; }}
.hx-card .k {{ font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase; color: {MUTED}; }}
.hx-card .v {{ font-size: 2.6rem; font-weight: 500; letter-spacing: -0.03em; line-height: 1.2; color: {INK}; }}
.hx-card .s {{ font-size: 13px; color: {SECONDARY}; line-height: 1.5; }}
.hx-dot {{ display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 12px;
          vertical-align: middle; }}
.hx-step .n {{ font-size: 11px; letter-spacing: 0.08em; color: {MUTED}; }}
.hx-step .t {{ font-size: 17px; font-weight: 500; margin: 4px 0 6px 0; }}
.hx-step .d {{ font-size: 13.5px; color: {SECONDARY}; line-height: 1.55; }}
[role="tablist"] {{ gap: 30px; border-bottom: 1px solid {RULE}; }}
[role="tab"] p {{ font-size: 12px !important; letter-spacing: 0.06em; text-transform: uppercase; color: {SECONDARY}; }}
[role="tab"][aria-selected="true"] p {{ color: {INK}; font-weight: 500; }}
[data-testid="stExpander"] details {{ border: none; border-top: 1px solid {RULE}; }}
[data-testid="stExpander"] summary p {{ font-size: 12px; letter-spacing: 0.06em; text-transform: uppercase; }}
.hx-foot {{ margin-top: 56px; padding-top: 14px; border-top: 1px solid {RULE}; font-size: 11px; color: {FAINT};
           letter-spacing: 0.04em; }}
</style>
"""


def section(number: int, name: str, sub: str = "") -> None:
    """Small tracked label in the portfolio's '01 / NAME' style, with an optional line of explanation under it."""
    st.markdown(f"<div class='hx-label'>{number:02d} / {name}</div>"
                + (f"<div class='hx-sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def card(key: str, value: str, sub: str = "", dot: str | None = None) -> str:
    """One headline number: small label, big value, one plain sentence."""
    lead = f"<span class='hx-dot' style='background:{dot}'></span>" if dot else ""
    return (f"<div class='hx-card'><div class='k'>{key}</div><div class='v'>{lead}{value}</div>"
            f"<div class='s'>{sub}</div></div>")


@st.cache_data
def load_replay(code: str) -> pd.DataFrame | None:
    path = RESULTS / f"replay_{code}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    # continuous replay clock: each day's record time, days placed one after another
    offsets, total = {}, 0.0
    for day, d in df.groupby("day", sort=False):
        offsets[day] = total
        total += d["t_s"].max() / 3600.0 + 0.5
    df["clock_h"] = df["day"].map(offsets) + df["t_s"] / 3600.0
    return df.reset_index(drop=True)


def day_note(day: str, p_true: float) -> str:
    """What the test log says was done that day, in plain words."""
    if p_true > 0:
        blocked = int(round(p_true * N_TUBES))
        return f"{blocked} of {N_TUBES} tubes blocked ({100 * p_true:.0f} %)"
    return DAY_NOTES.get(day, "clean (all tubes open)")


def health_sentence(h: float) -> str:
    """Plain reading of the smoothed health."""
    if not np.isfinite(h):
        return ""
    if h >= 1.0:
        return "Right now it is at least as good as the clean reference."
    return f"Right now it transfers heat {100 * h:.0f} % as well as a clean condenser."


def fmt(x: float, pattern: str) -> str:
    return pattern.format(x) if x is not None and np.isfinite(x) else "–"


def layout(fig: go.Figure, y_title: str, df: pd.DataFrame, height: int = 380) -> go.Figure:
    """Shared look of every chart: portfolio type and greys, hairline grid, a thin rule at each day start."""
    axis = dict(gridcolor=RULE, zeroline=False, linecolor=RULE, tickfont=dict(color=MUTED, size=11),
                title_font=dict(color=SECONDARY, size=12))
    fig.update_layout(height=height, margin=dict(t=40, b=10, l=10, r=10), xaxis_title="replay time (h)",
                      yaxis_title=y_title, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color=INK, size=12), xaxis=axis, yaxis=axis,
                      legend=dict(orientation="h", yanchor="top", y=-0.18, font=dict(color=SECONDARY)),
                      hoverlabel=dict(bgcolor="#f7f7f5", bordercolor=INK, font=dict(family=FONT, color=INK)),
                      xaxis_range=[0, float(df["clock_h"].max())])
    for _, d in df.groupby("day", sort=False):
        fig.add_vline(x=float(d["clock_h"].iloc[0]), line_color=RULE, line_width=1)
    return fig


def label_days(fig: go.Figure, df: pd.DataFrame, show_truth: bool) -> None:
    """Date of each day above the chart, and (if the truth is shown) how many tubes were blocked."""
    for day, d in df.groupby("day", sort=False):
        p_true = float(d["p_true"].iloc[0])
        text = pd.Timestamp(d["date"].iloc[0]).strftime("%d %b")
        if show_truth and p_true > 0:
            text += f"<br><b>{100 * p_true:.0f} % blocked</b>"
        fig.add_annotation(x=float(d["clock_h"].iloc[0]) + 0.3, y=1.0, yref="paper", yanchor="bottom",
                           xanchor="left", text=text, showarrow=False, align="left",
                           font=dict(size=10, color=INK if p_true > 0 and show_truth else MUTED))


def thin(frame: pd.DataFrame, n: int = 4000) -> pd.DataFrame:
    """Every k-th row so a plot never carries more than about n points (display only)."""
    k = max(1, len(frame) // n)
    return frame.iloc[::k]


st.markdown(CSS, unsafe_allow_html=True)
st.markdown("""
<div class="hx-nav"><span class="hx-brand">hx-twin.</span>
</div>
<div class="hx-hero">
  <h1>Is the condenser getting dirty?</h1>
  <p>This twin watches the water-cooled condenser of a real chiller, tested in a lab in 1999 (ASHRAE RP-1043). It
  replays the recorded sensors as if they were arriving live, and at every moment asks one question: is this
  condenser transferring heat as well as a clean one would under the same conditions?</p>
</div>
""", unsafe_allow_html=True)

# --- 01 controls ------------------------------------------------------------------------------------------------
section(1, "Choose what to replay")
choice = st.radio("Replay", list(REPLAYS), key="replay", horizontal=True, label_visibility="collapsed")
code, story = REPLAYS[choice]
st.markdown(f"<div class='hx-sub'>{story}</div>", unsafe_allow_html=True)
df = load_replay(code)
if df is None:
    st.error("No replay found. Run: python scripts/build_dataset.py, then fit_reference.py, run_twin.py and "
             "evaluate_test.py.")
    st.stop()

last = len(df) - 1
if "i" not in st.session_state or st.session_state["i"] > last:
    st.session_state["i"] = last
if "next_i" in st.session_state:
    st.session_state["i"] = min(st.session_state.pop("next_i"), last)
c_time, c_play, c_truth = st.columns([6, 1, 2])
i = c_time.slider("Replay time: drag to move through the days", 0, last, step=STEP, key="i", format=" ")
playing = c_play.toggle("Play", help="Advance 1 h of data per step")
show_truth = c_truth.toggle("Show what the lab did", value=True,
                            help="The test log: how many tubes were blocked. The twin never sees this.")

now = df.iloc[: i + 1]
est = now[now["H"].notna()]
cur = now.iloc[-1]
latest = est.iloc[-1] if len(est) else None
when = pd.Timestamp(cur["date"]).strftime("%A %d %B %Y")
st.markdown(f"<div class='hx-sub'>Now showing <b>{when}</b>, {cur['t_s'] / 3600:.1f} h into that day's record"
            + (f" · test log: {day_note(cur['day'], float(cur['p_true']))}" if show_truth else "")
            + "</div>", unsafe_allow_html=True)

# --- 02 the answer right now --------------------------------------------------------------------------------------
section(2, "What the twin says right now")
h_now = float(latest["H_smooth"]) if latest is not None else np.nan
p_now = float(latest["p_hat"]) if latest is not None else np.nan
waiting = not np.isfinite(h_now)
c = st.columns(3)
c[0].markdown(card("Status", STATE_NAMES[cur["state"]],
                   "Waiting for the chiller to settle: the twin only judges steady operation." if waiting
                   else STATE_TEXT[cur["state"]], dot=STATE_COLOURS[cur["state"]]), unsafe_allow_html=True)
c[1].markdown(card("Health", fmt(h_now, "{:.2f}"), "1.00 = as good as clean. " + health_sentence(h_now)),
              unsafe_allow_html=True)
truth = f"The lab actually blocked <b>{100 * float(cur['p_true']):.0f} %</b>." if show_truth else ""
c[2].markdown(card("Tubes blocked (twin's estimate)", fmt(100 * p_now, "{:.0f} %"),
                   "How many blocked tubes would explain this loss. " + truth), unsafe_allow_html=True)

# --- 03 main chart ------------------------------------------------------------------------------------------------
section(3, "Health over time",
        "Each dot is one estimate during steady operation; the black line is the last hour's median, which is "
        "what the alerts use. Below the amber line for "
        f"{P['alerts.persistence_steady_s'] / 60:.0f} minutes of steady running the twin warns; below the red line "
        "it alarms.")
e = thin(est)
y_low = min(0.6, float(np.nanmin(est["H_smooth"])) - 0.05) if len(est) and est["H_smooth"].notna().any() else 0.6
fig = go.Figure()
fig.add_hrect(y0=P["alerts.H_warn"], y1=1.3, fillcolor=STATE_COLOURS["ok"], opacity=0.05, line_width=0)
fig.add_hrect(y0=P["alerts.H_alarm"], y1=P["alerts.H_warn"], fillcolor=STATE_COLOURS["warning"], opacity=0.08,
              line_width=0)
fig.add_hrect(y0=0.0, y1=P["alerts.H_alarm"], fillcolor=STATE_COLOURS["alarm"], opacity=0.06, line_width=0)
fig.add_hline(y=P["alerts.H_warn"], line_dash="dot", line_width=1, line_color=STATE_COLOURS["warning"])
fig.add_hline(y=P["alerts.H_alarm"], line_dash="dot", line_width=1, line_color=STATE_COLOURS["alarm"])
fig.add_trace(go.Scatter(x=e["clock_h"], y=e["H"], mode="markers", marker=dict(size=2, opacity=0.5, color=FAINT),
                         name="single estimate", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=e["clock_h"], y=e["H_smooth"], mode="lines", line=dict(width=2, color=INK),
                         name="health, last hour's median", hovertemplate="health %{y:.2f}<extra></extra>"))
fig.add_vline(x=float(cur["clock_h"]), line_color=INK, line_width=1, line_dash="dash")
layout(fig, "health", df, height=440)
fig.update_yaxes(range=[y_low, 1.2])
label_days(fig, df, show_truth)
st.plotly_chart(fig, width="stretch")

# --- 04 day by day -------------------------------------------------------------------------------------------------
section(4, "Day by day", "The days replayed so far: what the lab did, and what the twin concluded on its own.")
rows = []
for day, d in now.groupby("day", sort=False):
    de = d[d["H"].notna()]
    row = {"Date": pd.Timestamp(d["date"].iloc[0]).strftime("%d %b %Y")}
    if show_truth:
        row["What the lab did (test log)"] = day_note(day, float(d["p_true"].iloc[0]))
    row["Twin: health"] = fmt(float(de["H"].median()), "{:.2f}") if len(de) else "–"
    row["Twin: tubes blocked"] = fmt(100 * float(de["p_hat"].median()), "{:.0f} %") if de["p_hat"].notna().any() else "–"
    row["Twin: status at end of day"] = STATE_NAMES[d["state"].iloc[-1]]
    rows.append(row)
# Tall enough to show every day without an inner scroll bar (about 35 px per row plus the header).
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=38 + 35 * len(rows))

# --- 05 how it works ----------------------------------------------------------------------------------------------
section(5, "How the twin decides")
steps = [("1", "Measure", "From the cooling water's temperatures in and out and its flow, work out how much heat "
                          "the condenser passes per degree of temperature difference (its conductance, UA)."),
         ("2", "Compare", "A physics model, fitted only on clean days, predicts what a clean condenser would do at "
                          "the same cooling-water flow and inlet temperature."),
         ("3", "Decide", f"Health = measured ÷ clean. Warning below {P['alerts.H_warn']}, alarm below "
                         f"{P['alerts.H_alarm']}, each only after "
                         f"{P['alerts.persistence_steady_s'] / 60:.0f} minutes of steady running, so one noisy reading cannot trigger it.")]
for col, (n, title, text) in zip(st.columns(3), steps):
    col.markdown(f"<div class='hx-step hx-card'><div class='n'>STEP {n}</div><div class='t'>{title}</div>"
                 f"<div class='d'>{text}</div></div>", unsafe_allow_html=True)

# --- 06 technical detail ------------------------------------------------------------------------------------------
st.markdown("<div style='height:36px'></div>", unsafe_allow_html=True)
with st.expander("06 / For the technical reader: signals, conductance, data and sources"):
    tab_tco, tab_ua, tab_data, tab_src = st.tabs(["Outlet temperature", "Conductance", "Data", "Sources"])
    with tab_tco:
        st.write(r"Measured cooling-water outlet $T_\mathrm{co}$ against the outlet a **clean** condenser would give "
                 r"at the same inlet temperature, flow and condensing temperature (10-minute trailing means). A "
                 r"fouled condenser heats the water less, so the measured value falls below the model.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=e["clock_h"], y=e["T_co"], mode="markers", marker=dict(size=3, color=INK),
                                 name="measured <i>T</i><sub>co</sub>"))
        fig.add_trace(go.Scatter(x=e["clock_h"], y=e["T_co_clean_pred"], mode="markers",
                                 marker=dict(size=3, color=FAINT), name="clean-model <i>T</i><sub>co</sub>"))
        st.plotly_chart(layout(fig, "<i>T</i><sub>co</sub> (°C)", df), width="stretch")
    with tab_ua:
        st.write(r"$H = UA_\mathrm{meas}/UA_\mathrm{clean,pred}$. The twin's tube estimate $\hat p$ is the fraction "
                 r"of tubes whose loss would explain the smoothed health (plugging model, built from clean days only).")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=e["clock_h"], y=e["UA_meas"] / 1000, mode="markers", marker=dict(size=2, color=INK),
                                 name="<i>UA</i><sub>meas</sub>"))
        fig.add_trace(go.Scatter(x=e["clock_h"], y=e["UA_clean_pred"] / 1000, mode="markers",
                                 marker=dict(size=2, color=FAINT), name="<i>UA</i><sub>clean,pred</sub>"))
        st.plotly_chart(layout(fig, "<i>UA</i> (kW/K)", df), width="stretch")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=e["clock_h"], y=100 * e["p_hat"], mode="lines", line=dict(width=2, color=INK),
                                 name="twin <i>p̂</i>"))
        if show_truth:
            fig.add_trace(go.Scatter(x=now["clock_h"], y=100 * now["p_true"], mode="lines",
                                     line=dict(color=FAINT, width=1.5, dash="dash"), name="logged <i>p</i> (test log)"))
        st.plotly_chart(layout(fig, "tubes lost (%)", df), width="stretch")
    with tab_data:
        st.markdown("ASHRAE Research Project 1043-RP (1999): a centrifugal water-cooled chiller (described as 90 tons, "
                    "316 kW) tested with faults introduced on purpose. Copy used: figshare DOI "
                    "10.6084/m9.figshare.28435232. Provenance, authenticity checks and known issues: README, Data.")
        # The plugged-tube count is the logged truth: hide it with the toggle like everywhere else.
        columns = ["date", "day", "role", "plugged", "file"] if show_truth else ["date", "day", "role", "file"]
        st.dataframe(rp1043.manifest()[columns], width="stretch")
    with tab_src:
        reg = pd.DataFrame(P.register())
        reg["value"] = reg["value"].astype(str)
        st.caption(f"Every number the twin uses, from params.yaml. {int((~reg['verified']).sum())} of {len(reg)} "
                   "are not yet verified against the original source.")
        st.dataframe(reg, width="stretch")

st.markdown("<div class='hx-foot'>hx-twin · Heat &amp; Mass Transfer course project, VIT · data: ASHRAE RP-1043 (1999), "
            "figshare DOI 10.6084/m9.figshare.28435232</div>", unsafe_allow_html=True)

if playing and i < last:
    time.sleep(PLAY_PAUSE_S)
    st.session_state["next_i"] = min(i + PLAY_STEP, last)
    st.rerun()
