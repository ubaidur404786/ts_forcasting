# Forecast page: 24 h forecast vs actual for the chosen window, plus baseline.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, so `src`/`app` import
import plotly.graph_objects as go
import streamlit as st

from app.components.picker import pick_window
from app.services import model_service as ms

st.title("Forecast")
p, df = ms.get_predictor(), ms.get_data()
end = pick_window()
fr = ms.forecast_frame(p, df, end)
hist = df[p.schema["target"]].iloc[end - p.schema["lookback"]:end]
fig = go.Figure()
fig.add_scatter(x=hist.index, y=hist.values, name="history", line=dict(color="gray"))
fig.add_scatter(x=fr["time"], y=fr["actual_kw"], name="actual")
fig.add_scatter(x=fr["time"], y=fr["forecast_kw"], name="forecast")
fig.add_scatter(x=fr["time"], y=fr["baseline_kw"], name="baseline", line=dict(dash="dot"))
fig.update_layout(yaxis_title="kW", height=450)
st.plotly_chart(fig, width="stretch")
mae = (fr["actual_kw"] - fr["forecast_kw"]).abs().mean()
st.metric("MAE on this window (kW)", f"{mae:.3f}")
st.dataframe(fr, width="stretch")
st.download_button("Download forecast CSV", ms.to_csv(fr), "forecast.csv", "text/csv")
