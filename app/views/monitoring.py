# Monitoring page: replay summary, rolling error, PSI drift and alerts from artifacts/monitoring.
# Opened by app/dashboard.py; shows only saved replay output (labelled as replay, not live traffic).
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.services import artifact_service as asv

ui.hero("Monitoring", "How did the model hold up on held-out data?",
        "A replay of the test split, logged one forecast at a time. This is not live production traffic.")

datasets = asv.monitoring_datasets()
if not datasets:
    st.info("No monitoring replay found. Run `scripts/monitor.py` (phase T11).")
    st.stop()

ds = st.sidebar.selectbox("Dataset", datasets)
s, roll = asv.load_monitoring(ds)
st.caption(f"Mode: {s.get('mode', '?')} · bundle: {s.get('bundle', '?')}")
lr = s.get("latest_rolling", {})
ui.kpis([("Forecasts logged", str(s.get("n_issues", "?")), "replayed origins"),
         ("Test MAE", f"{s.get('test_mae', float('nan')):.1f}", "whole replay"),
         ("Latest rolling MAE", f"{lr.get('mae', float('nan')):.1f}", f"last {int(lr.get('n_issues', 0))} forecasts")])

if roll is not None and not roll.empty:
    fig = go.Figure()
    fig.add_scatter(x=roll["origin"], y=roll["mae"], name="rolling MAE", mode="lines")
    fig.add_scatter(x=roll["origin"], y=roll["rmse"], name="rolling RMSE", mode="lines")
    fig.update_layout(height=300)
    st.plotly_chart(fig, width="stretch")
else:
    st.info("No rolling_metrics.csv for this dataset.")

c1, c2 = st.columns(2)
with c1:
    ui.section("Input drift (PSI vs train)")
    psi = pd.Series(s.get("psi", {}), name="psi").sort_values(ascending=False)
    if psi.empty:
        st.info("No PSI values saved.")
    else:
        st.dataframe(psi.to_frame(), height=360)
        st.caption(f"Drift window: {' → '.join(map(str, s.get('drift_window', [])))}")
with c2:
    ui.section("Alerts")
    alerts = s.get("alerts", [])
    if alerts:
        st.dataframe(pd.DataFrame(alerts), hide_index=True, height=360)
    else:
        st.success("No alerts in this replay.")
ui.note(s.get("note", "Alerts are informational."))
