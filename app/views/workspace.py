# Investigation workspace: browse saved T10 reports (MIL / counterfactual / Granger rankings side by side).
# Opened by app/dashboard.py; reads artifacts/reports/<dataset>/event_*.json only.
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.services import artifact_service as asv

ui.hero("Investigation workspace", "Saved deviation reports",
        "Each report puts three separate rankings next to each other. They are model-attributed "
        "drivers and statistical hints, not physical root causes.")

datasets = asv.report_datasets()
if not datasets:
    st.info("No investigation reports yet. Create them with "
            "`.\\.venv\\Scripts\\python.exe scripts/investigate.py` (phase T10).")
    st.stop()

ds = st.sidebar.selectbox("Dataset", datasets)
reports = asv.list_reports(ds)
if reports.empty:
    st.info(f"No readable reports for {ds}.")
    st.stop()
rid = st.sidebar.selectbox("Event", reports["id"],
                           format_func=lambda i: f"{i} · sev {reports.set_index('id').loc[i, 'severity']:.2f}")
r = asv.load_report(ds, rid)
if r is None:
    st.error("Report could not be read.")
    st.stop()

e = r["event"]
ui.kpis([("Event", e["start"][:10], f"{e['start'][11:16]} to {e['end'][:16]}"),
         ("Severity", f"{e['severity']:.2f}", f"{e['n_steps']} steps · {e['direction']} forecast"),
         ("Additivity error", f"{r['additivity_error']:.1e}", "|forecast − (baseline + Σ evidence)|")])

f = r["forecast"]
fig = go.Figure()
for key, name in [("actual", "actual"), ("forecast", "forecast"), ("baseline", "baseline")]:
    fig.add_scatter(x=f["time"], y=f[key], name=name, mode="lines")
fig.update_layout(height=320, yaxis_title=r["target"])
st.plotly_chart(fig, width="stretch")

ui.section("Three rankings (separate methods, do not merge)")
c1, c2, c3 = st.columns(3)
c1.caption("MIL evidence (model-attributed)")
c1.dataframe(pd.DataFrame(r["mil_ranking"])[["channel", "total", "gross"]].round(2), hide_index=True)
c2.caption(f"Counterfactual sensitivity ({r.get('counterfactual_strategy', '?')})")
c2.dataframe(pd.DataFrame(r["counterfactual_ranking"]).round(2), hide_index=True)
c3.caption("Granger screening (statistical, not causal)")
c3.dataframe(pd.DataFrame(r["statistical_ranking"]), hide_index=True,
              column_config={"p_value": st.column_config.NumberColumn("p-value", format="%.2e")})

a = r.get("agreement_topk", {})
if a:
    st.caption(f"Top-{a['k']} overlap · MIL vs counterfactual {a['mil_vs_counterfactual']:.2f} · "
               f"MIL vs Granger {a['mil_vs_statistical']:.2f} · "
               f"counterfactual vs Granger {a['counterfactual_vs_statistical']:.2f}")
ui.note(r["disclaimer"])
html_path = asv.ART / "reports" / ds / f"{rid}.html"
if html_path.exists():
    st.download_button("Download HTML report", html_path.read_bytes(), f"{rid}.html", "text/html")
