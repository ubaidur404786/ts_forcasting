# EvidenceCast: Streamlit dashboard for the saved Forecast-SEA model (inference only).
# Run: .\.venv\Scripts\streamlit.exe run app/dashboard.py   (or run_dashboard.bat)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src`/`app` import

import streamlit as st

from app.services import model_service as ms

st.set_page_config(page_title="EvidenceCast", layout="wide")
st.title("EvidenceCast")
st.markdown(
    "Interpretable 24-hour household power forecasts from **Forecast-SEA**.\n\n"
    "- Forecast = baseline + sum of signed MIL evidence (kW).\n"
    "- Evidence is a *model-attributed driver*, not a root cause.\n"
    "- This app only loads the saved model; it never trains.\n\n"
    "Use the pages in the sidebar: Overview, Forecast, Evidence, Root Cause, Comparison."
)
p = ms.get_predictor()
st.caption(f"Model: {ms.load_config()['model_dir']} · lookback {p.schema['lookback']} h · "
           f"horizon {p.schema['horizon']} h · {len(p.schema['features'])} channels")
