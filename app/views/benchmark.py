# Benchmark page: saved test metrics of Forecast-SEA vs baselines (read from JSON, never recomputed).
# Opened by app/dashboard.py (st.navigation); not run on its own.
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.services import model_service as ms

cfg = ms.load_config()
tab = ms.comparison_table(ms.ROOT / cfg["model_dir"], ms.ROOT / cfg["results_dir"], cfg["dataset"])

ui.hero("Can I trust it? · Benchmark", "Accuracy, honestly reported",
        "Every model below forecast the same held-out test windows. Lower is better on all four metrics. "
        "Numbers are read from saved result files — nothing here is recomputed or tuned for display.")

metric = st.segmented_control("Metric", ["mae", "rmse", "mase", "smape"], default="mae",
                              format_func=str.upper) or "mae"
t = tab.sort_values(metric)
best, ours = t.iloc[0], t[t["model"] == "forecast_sea"].iloc[0]
colors = [ui.FORECAST if mdl == "forecast_sea" else "#C3CDDB" for mdl in t["model"]]
fig = go.Figure(go.Bar(x=t[metric], y=t["model"], orientation="h", marker_color=colors,
                       text=[f"{v:.3f}" for v in t[metric]], textposition="outside"))
fig.update_layout(height=320, xaxis_title=metric.upper(), yaxis=dict(autorange="reversed"))
st.plotly_chart(fig, width="stretch")

rank = int((t["model"] == "forecast_sea").to_numpy().argmax()) + 1
gap = (ours[metric] - best[metric]) / best[metric] * 100
verdict = ("Forecast-SEA has the best score." if rank == 1 else
           f"<b>{best['model']}</b> is most accurate here; Forecast-SEA is {gap:.1f}% behind it "
           "but is the only model that explains each forecast exactly.")
st.markdown(f"<div class='ec-story'>On <b>{metric.upper()}</b>, Forecast-SEA ranks <b>#{rank} of "
            f"{len(t)}</b>. {verdict}</div>", unsafe_allow_html=True)

ui.section("Full table")
st.dataframe(t.round(4), width="stretch", hide_index=True)
st.download_button("Download comparison CSV", ms.to_csv(t), "comparison.csv", "text/csv")
ui.note("MASE below 1 means the model beats a seasonal-naive forecast on average. "
        "The trade-off shown here — a little accuracy for exact, additive explanations — is the point of the project.")
