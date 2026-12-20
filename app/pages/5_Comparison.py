# Comparison page: saved test metrics of Forecast-SEA vs baselines (read from JSON).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, so `src`/`app` import
import plotly.express as px
import streamlit as st

from app.services import model_service as ms

st.title("Model comparison (test split, kW)")
cfg = ms.load_config()
tab = ms.comparison_table(ms.ROOT / cfg["model_dir"], ms.ROOT / cfg["results_dir"])
st.dataframe(tab.round(4), width="stretch")
metric = st.selectbox("Metric", ["mae", "rmse", "mase", "smape"])
st.plotly_chart(px.bar(tab, x="model", y=metric), width="stretch")
st.caption("Numbers are read from saved result files; nothing is recomputed here.")
st.download_button("Download comparison CSV", ms.to_csv(tab), "comparison.csv", "text/csv")
