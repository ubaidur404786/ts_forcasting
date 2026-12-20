# Shared look & feel for the EvidenceCast dashboard: CSS, hero, KPI cards, plotly theme.
# Imported by every page: `from app.components import ui; ui.setup()`.
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Palette: amber = evidence pushing the forecast UP, teal = pushing it DOWN.
UP, DOWN, INK, MUTED = "#F5A524", "#2DD4BF", "#E6E9F0", "#8A93A6"
FORECAST, ACTUAL, BASE, HIST = "#F5A524", "#E6E9F0", "#7C8AA5", "#3B4558"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: 'Space Grotesk', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.02em; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#0E1420 0%,#0B0F17 100%);
  border-right: 1px solid #1E2636; }
.ec-hero { position: relative; padding: 2.2rem 2.4rem; border-radius: 20px; overflow: hidden;
  background: radial-gradient(1200px 300px at 0% 0%, rgba(245,165,36,.18), transparent 60%),
              radial-gradient(900px 300px at 100% 100%, rgba(45,212,191,.14), transparent 60%),
              #101623; border: 1px solid #1E2636; margin-bottom: 1.4rem; }
.ec-eyebrow { font-family: 'JetBrains Mono', monospace; font-size: .75rem; letter-spacing: .18em;
  text-transform: uppercase; color: #F5A524; }
.ec-hero h1 { font-size: 2.6rem; margin: .35rem 0 .5rem 0; line-height: 1.08; }
.ec-hero p { color: #AEB6C6; font-size: 1.05rem; max-width: 760px; margin: 0; }
.ec-card { background: #111827; border: 1px solid #1E2636; border-radius: 16px; padding: 1.1rem 1.2rem;
  height: 100%; transition: border-color .2s, transform .2s; }
.ec-card:hover { border-color: #F5A52466; transform: translateY(-2px); }
.ec-kpi-label { font-size: .78rem; color: #8A93A6; text-transform: uppercase; letter-spacing: .08em; }
.ec-kpi-value { font-family: 'JetBrains Mono', monospace; font-size: 1.85rem; font-weight: 600;
  color: #E6E9F0; margin-top: .2rem; }
.ec-kpi-sub { font-size: .82rem; color: #8A93A6; margin-top: .15rem; }
.ec-step { font-family: 'JetBrains Mono', monospace; color: #F5A524; font-size: .8rem; }
.ec-card h4 { margin: .3rem 0 .4rem 0; }
.ec-card p { color: #AEB6C6; font-size: .93rem; margin: 0; }
.ec-eq { font-family: 'JetBrains Mono', monospace; font-size: 1.35rem; display: flex; flex-wrap: wrap;
  gap: .7rem; align-items: center; justify-content: center; padding: 1.2rem; border-radius: 16px;
  background: #0E1420; border: 1px dashed #2A3448; }
.ec-eq .t { padding: .45rem .9rem; border-radius: 10px; background: #151D2C; }
.ec-eq .op { color: #8A93A6; }
.ec-eq small { display: block; font-size: .7rem; color: #8A93A6; text-align: center; }
.ec-chip { display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .78rem;
  border: 1px solid #2A3448; color: #AEB6C6; margin-right: .35rem; }
.ec-note { border-left: 3px solid #F5A524; background: #141B28; padding: .75rem 1rem;
  border-radius: 0 12px 12px 0; color: #C9CFDB; font-size: .92rem; margin: .6rem 0 1rem 0; }
.ec-story { font-size: 1.02rem; line-height: 1.65; color: #C9CFDB; }
.ec-story b.up { color: #F5A524; } .ec-story b.down { color: #2DD4BF; }
.ec-sec { font-family: 'JetBrains Mono', monospace; font-size: .75rem; letter-spacing: .16em;
  text-transform: uppercase; color: #8A93A6; margin: 1.6rem 0 .2rem 0; }
</style>
"""


def setup() -> None:
    """Inject CSS and register the plotly theme. Call once at the top of each page."""
    st.markdown(CSS, unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_dark"])
    tpl.layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Space Grotesk, sans-serif", color=INK, size=13),
                      xaxis=dict(gridcolor="#1E2636", zerolinecolor="#2A3448"),
                      yaxis=dict(gridcolor="#1E2636", zerolinecolor="#2A3448"),
                      hoverlabel=dict(bgcolor="#111827", bordercolor="#2A3448"),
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
    """Amber side-bar note (caveats, how to read a chart)."""
    st.markdown(f'<div class="ec-note">{text}</div>', unsafe_allow_html=True)


def equation(baseline: float, evidence: float, forecast: float, unit: str = "kW") -> None:
    """The core identity, with live numbers: baseline + Σ evidence = forecast."""
    color = UP if evidence >= 0 else DOWN
    st.markdown(
        f'<div class="ec-eq"><span class="t">{baseline:.3f}<small>baseline</small></span>'
        f'<span class="op">+</span><span class="t" style="color:{color}">{evidence:+.3f}'
        f'<small>Σ evidence</small></span><span class="op">=</span>'
        f'<span class="t" style="color:{FORECAST}">{forecast:.3f}<small>forecast ({unit})</small>'
        f'</span></div>', unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Brand block at the top of the sidebar."""
    st.sidebar.markdown(
        '<div style="padding:.2rem 0 1rem 0"><div class="ec-eyebrow">Forecast-SEA</div>'
        '<div style="font-size:1.5rem;font-weight:700">Evidence<span style="color:#F5A524">'
        'Cast</span></div><div style="color:#8A93A6;font-size:.85rem">Forecasts that show '
        'their working.</div></div>', unsafe_allow_html=True)
