# Shared look & feel for the EvidenceCast dashboard: CSS, hero, KPI cards, plotly theme.
# Imported by every page: `from app.components import ui; ui.setup()`.
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Palette (Google/Material light): orange = evidence pushing the forecast UP, cyan = pushing it DOWN.
UP, DOWN, INK, MUTED = "#E8710A", "#12A4B6", "#202124", "#5F6368"
FORECAST, ACTUAL, BASE, HIST = "#1A73E8", "#202124", "#80868B", "#C3CDDB"
GRID, LINE, SURFACE, ALERT, ALT = "#E3E9F3", "#C9D5E6", "#FFFFFF", "#D93025", "#7B61FF"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: 'Inter', 'Roboto', sans-serif; }
.stApp { background: linear-gradient(180deg, #EAF2FE 0%, #F6F9FE 320px, #F6F9FE 100%); }
.block-container { padding-top: 2rem; max-width: 1280px; }
h1, h2, h3, h4 { letter-spacing: -0.015em; color: #202124; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #FFFFFF 0%, #F1F6FE 100%);
  border-right: 1px solid #E3E9F3; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #E8F0FE; border-radius: 0 999px 999px 0; }
[data-testid="stSidebarNav"] a[aria-current="page"] span { color: #1967D2; font-weight: 600; }
.ec-hero { position: relative; padding: 2.3rem 2.5rem; border-radius: 24px; overflow: hidden;
  background: linear-gradient(120deg, #1A73E8 0%, #2B8CF0 45%, #4FC3F7 100%);
  box-shadow: 0 10px 30px rgba(26,115,232,.22); margin-bottom: 1.5rem; color: #FFFFFF; }
.ec-hero:after { content: ""; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
  border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,.28), transparent 70%); }
.ec-hero .ec-eyebrow { color: #D2E3FC; }
.ec-hero h1 { font-size: 2.5rem; margin: .35rem 0 .5rem 0; line-height: 1.1; color: #FFFFFF; }
.ec-hero h1 span[style] { color: #FFFFFF !important; text-decoration: underline; text-decoration-color: #FDD663;
  text-decoration-thickness: 4px; text-underline-offset: 6px; }
.ec-hero p span[style] { background: #FFFFFF; padding: .05rem .5rem; border-radius: 999px; font-weight: 700;
  box-shadow: 0 1px 3px rgba(0,0,0,.12); white-space: nowrap; }
.ec-hero p { color: #E8F0FE; font-size: 1.05rem; max-width: 760px; margin: 0; }
.ec-eyebrow { font-family: 'Roboto Mono', monospace; font-size: .74rem; letter-spacing: .16em;
  text-transform: uppercase; color: #1A73E8; font-weight: 600; }
.ec-card { background: #FFFFFF; border: 1px solid #E3E9F3; border-radius: 16px; padding: 1.1rem 1.25rem;
  height: 100%; box-shadow: 0 1px 2px rgba(60,64,67,.08), 0 2px 8px rgba(60,64,67,.06);
  transition: box-shadow .2s, transform .2s; }
.ec-card:hover { box-shadow: 0 6px 18px rgba(26,115,232,.16); transform: translateY(-2px); }
.ec-kpi-label { font-size: .76rem; color: #5F6368; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }
.ec-kpi-value { font-size: 1.9rem; font-weight: 700; margin-top: .2rem;
  background: linear-gradient(90deg, #1A73E8, #12A4B6); -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; }
.ec-kpi-sub { font-size: .82rem; color: #5F6368; margin-top: .15rem; }
.ec-step { font-family: 'Roboto Mono', monospace; color: #1A73E8; font-size: .78rem; font-weight: 600; }
.ec-card h4 { margin: .3rem 0 .4rem 0; }
.ec-card p { color: #5F6368; font-size: .93rem; margin: 0; }
.ec-eq { font-family: 'Roboto Mono', monospace; font-size: 1.35rem; display: flex; flex-wrap: wrap;
  gap: .7rem; align-items: center; justify-content: center; padding: 1.2rem; border-radius: 16px;
  background: linear-gradient(90deg, #F1F6FE, #E8F7FA); border: 1px solid #D2E3FC; }
.ec-eq .t { padding: .45rem .9rem; border-radius: 10px; background: #FFFFFF;
  box-shadow: 0 1px 3px rgba(60,64,67,.12); color: #202124; }
.ec-eq .op { color: #5F6368; }
.ec-eq small { display: block; font-size: .7rem; color: #5F6368; text-align: center; }
.ec-chip { display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .78rem;
  background: #E8F0FE; color: #1967D2; margin-right: .35rem; }
.ec-note { border-left: 4px solid #1A73E8; background: #FFFFFF; padding: .8rem 1rem;
  border-radius: 0 12px 12px 0; color: #3C4043; font-size: .92rem; margin: .6rem 0 1rem 0;
  box-shadow: 0 1px 3px rgba(60,64,67,.08); }
.ec-story { font-size: 1.02rem; line-height: 1.65; color: #3C4043; }
.ec-story b.up { color: #E8710A; } .ec-story b.down { color: #12A4B6; }
.ec-sec { font-family: 'Roboto Mono', monospace; font-size: .74rem; letter-spacing: .14em;
  text-transform: uppercase; color: #1A73E8; font-weight: 600; margin: 1.6rem 0 .3rem 0; }
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] { background: #FFFFFF; border-radius: 16px;
  border: 1px solid #E3E9F3; padding: .4rem; box-shadow: 0 1px 2px rgba(60,64,67,.06); }
.stButton > button, .stDownloadButton > button { border-radius: 999px; font-weight: 600; }
.stButton > button[kind="primary"] { background: linear-gradient(90deg, #1A73E8, #4FC3F7); border: none; }
</style>
"""


def setup() -> None:
    """Inject CSS and register the plotly theme. Call once at the top of each page."""
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_white"])
    tpl.layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, Roboto, sans-serif", color=INK, size=13),
                      xaxis=dict(gridcolor=GRID, zerolinecolor=LINE),
                      yaxis=dict(gridcolor=GRID, zerolinecolor=LINE),
                      hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font_color=INK),
                      colorway=[FORECAST, UP, DOWN, ALT, "#34A853", "#F9AB00"],
                      legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
                      margin=dict(l=10, r=10, t=40, b=10))
    pio.templates["evidencecast"] = tpl
    pio.templates.default = "evidencecast"


def hero(eyebrow: str, title: str, text: str) -> None:
    """Large gradient header card at the top of a page."""
    st.markdown(f'<div class="ec-hero"><div class="ec-eyebrow">{eyebrow}</div>'
                f'<h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]]) -> None:
    """Row of KPI cards. items = [(label, value, subtitle), ...]."""
    for col, (lab, val, sub) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="ec-card"><div class="ec-kpi-label">{lab}</div>'
                     f'<div class="ec-kpi-value">{val}</div><div class="ec-kpi-sub">{sub}</div></div>',
                     unsafe_allow_html=True)


def cards(items: list[tuple[str, str, str]]) -> None:
    """Row of story cards. items = [(step tag, heading, body), ...]."""
    for col, (tag, head, body) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="ec-card"><div class="ec-step">{tag}</div><h4>{head}</h4>'
                     f'<p>{body}</p></div>', unsafe_allow_html=True)


def section(text: str) -> None:
    """Small mono uppercase section label."""
    st.markdown(f'<div class="ec-sec">{html.escape(text)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    """Blue side-bar note (caveats, how to read a chart)."""
    st.markdown(f'<div class="ec-note">{text}</div>', unsafe_allow_html=True)


def equation(baseline: float, evidence: float, forecast: float, unit: str = "kW") -> None:
    """The core identity, with live numbers: baseline + Σ evidence = forecast."""
    color = UP if evidence >= 0 else DOWN
    st.markdown(
        f'<div class="ec-eq"><span class="t">{fmt(baseline)}<small>baseline</small></span>'
        f'<span class="op">+</span><span class="t" style="color:{color}">{fmt(evidence, sign="+")}'
        f'<small>Σ evidence</small></span><span class="op">=</span>'
        f'<span class="t" style="color:{FORECAST}">{fmt(forecast)}<small>forecast ({unit})</small>'
        f'</span></div>', unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Brand block at the top of the sidebar."""
    st.sidebar.markdown(
        '<div style="padding:.2rem 0 1rem 0"><div class="ec-eyebrow">Forecast-SEA</div>'
        '<div style="font-size:1.5rem;font-weight:700">Evidence<span style="color:#1A73E8">'
        'Cast</span></div><div style="color:#5F6368;font-size:.85rem">Forecasts that show '
        'their working.</div></div>', unsafe_allow_html=True)


FAQ = [
    ("What am I looking at?",
     "A forecast of electricity use for the next 24 hours, built from the previous 7 days. Use the "
     "<b>Dataset</b> switch for one French household (UCI, 2006–2010, kW) or the whole French grid "
     "(RTE, 2022–2023, MW, with Paris temperature)."),
    ("Why is the forecast sometimes wrong?",
     "Real homes are unpredictable: a guest, a holiday or a broken appliance changes usage in ways "
     "past data cannot show. The Benchmark page reports the real average error on unseen data."),
    ("Does 'evidence' tell me the cause?",
     "No. Evidence shows which past signals the <b>model</b> leaned on. It is a model-attributed "
     "driver, not proof of what physically happened in the house."),
    ("The data has gaps. Is that a problem?",
     "Real meters drop readings. Gaps of up to 6 hours are filled from neighbouring hours; long gaps are left "
     "empty on purpose rather than invented, and windows that touch them are skipped."),
    ("Why does a simpler model score better?",
     "On this dataset LightGBM has a slightly lower error. We show that honestly: Forecast-SEA "
     "trades a little accuracy for an exact, checkable explanation of every forecast."),
    ("Why is it slow sometimes?",
     "This free demo runs on a shared CPU. A forecast can take ~20 s, and the app sleeps when idle, "
     "so the first visit after a pause needs about a minute to wake up."),
    ("Is my data sent anywhere?",
     "No. The demo only reads files that ship with the app. You cannot upload anything, and no "
     "paid or external AI service is called."),
]


def sidebar_faq() -> None:
    """Plain-language FAQ for non-technical readers, pinned in the sidebar."""
    with st.sidebar.popover("Questions? Plain-English FAQ", icon=":material/help:", use_container_width=True):
        for q, a in FAQ:
            st.markdown(f"**{q}**  \n<span style='color:{MUTED}'>{a}</span>", unsafe_allow_html=True)


def fmt(v: float, unit: str = "", sign: str = "") -> str:
    """Readable number: 2 decimals for small values (kW), thousands separators for large (MW)."""
    d = 0 if abs(v) >= 1000 else 1 if abs(v) >= 100 else 2
    return f"{v:{sign},.{d}f} {unit}".strip()
