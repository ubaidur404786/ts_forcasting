# EvidenceCast: Streamlit dashboard for the saved Forecast-SEA model (inference only).
# Run: .\.venv\Scripts\streamlit.exe run app/dashboard.py   (or run_dashboard.bat)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src`/`app` import

import streamlit as st

from app.components import ui

STATIC = Path(__file__).parent / "static"
st.set_page_config(page_title="EvidenceCast", page_icon=str(STATIC / "favicon.png"), layout="wide")
st.logo(str(STATIC / "icon.png"), size="large")
ui.setup()
ui.sidebar_brand()
ui.sidebar_faq()

V = Path(__file__).parent / "views"
nav = st.navigation({
    "Start here": [st.Page(V / "home.py", title="The story", icon=":material/auto_stories:", default=True)],
    "Explore a forecast": [
        st.Page(V / "forecast.py", title="1 · Forecast", icon=":material/show_chart:"),
        st.Page(V / "evidence.py", title="2 · Evidence", icon=":material/fact_check:"),
        st.Page(V / "investigate.py", title="3 · Investigate", icon=":material/troubleshoot:"),
    ],
    "Workspace": [
        st.Page(V / "workspace.py", title="Investigation workspace", icon=":material/folder_open:"),
        st.Page(V / "scenario.py", title="Scenario lab", icon=":material/science:"),
        st.Page(V / "monitoring.py", title="Monitoring", icon=":material/monitor_heart:"),
        st.Page(V / "system.py", title="System", icon=":material/memory:"),
    ],
    "Can I trust it?": [
        st.Page(V / "benchmark.py", title="Benchmark", icon=":material/leaderboard:"),
        st.Page(V / "how.py", title="How it works", icon=":material/account_tree:"),
    ],
    "Help": [st.Page(V / "guide.py", title="User guide", icon=":material/menu_book:")],
})
nav.run()
