# Investigate page: residual anomalies, what-if removal of evidence, Granger screening.
# Opened by app/dashboard.py (st.navigation); not run on its own.
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.components.picker import pick_window
from app.services import model_service as ms
from src.causal import anomaly, counterfactual as cf, granger
from src.explainability import attribution as attr

p, df, cc = ms.get_predictor(), ms.get_data(), ms.causal_config()
U = ms.unit()  # target unit: kW or MW
S, names = p.schema, p.schema["features"]
end = pick_window()
fr = ms.forecast_frame(p, df, end)
ev = ms.predict_window(end)["evidence"]
spans = ms.patch_spans(df.index, end)

ui.hero("Step 3 · Investigate", "Is the story believable?",
        "Three independent checks. They help you investigate; none of them <i>proves</i> a root cause.")
t1, t2, t3 = st.tabs(["⚠️  Surprises", "🧪  What-if", "🔗  Candidate drivers"])

with t1:
    flags = anomaly.flag_anomalies(fr["actual_kw"], fr["forecast_kw"],
                                   min(cc["anomaly_window"], len(fr)), cc["anomaly_z"])
    flags.insert(0, "time", fr["time"].to_numpy())
    hit = flags[flags["is_anomaly"]]
    fig = go.Figure()
    fig.add_bar(x=flags["time"], y=flags["residual"], name="actual − forecast",
                marker_color=np.where(flags["residual"] >= 0, ui.UP, ui.DOWN))
    fig.add_scatter(x=hit["time"], y=hit["residual"], mode="markers", name=f"|z| > {cc['anomaly_z']}",
                    marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color="#D93025", width=3)))
    fig.update_layout(height=340, yaxis_title=U)
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"<div class='ec-story'><b>{len(hit)}</b> of {len(flags)} hours were flagged as "
                "surprising (rolling z-score of the residual). Short windows give few past residuals, "
                "so treat these z-scores as rough.</div>", unsafe_allow_html=True)

with t2:
    ui.note("Remove one piece of evidence: its input slice is replaced by the training mean and the "
            "model is run again. A big change means the model <b>relies</b> on that slice "
            "(model sensitivity, not real-world causation).")
    top = attr.rank_patches(ev, names, 10)
    opts = list(top.itertuples(index=False))
    pick = st.selectbox("Evidence piece to remove", opts, format_func=lambda r: (
        f"{ms.label(r.channel)} · {spans[r.patch][0]:%a %d %b %H:%M} · {ui.fmt(r.evidence, U, '+')}"))
    res = cf.patch_sensitivity(p, df.iloc[:end], pick.channel, int(pick.patch))
    fig = go.Figure()
    fig.add_scatter(x=fr["time"], y=res["original"], name="original forecast", line=dict(color=ui.FORECAST, width=3))
    fig.add_scatter(x=fr["time"], y=res["counterfactual"], name="without this slice",
                    line=dict(color="#7B61FF", width=3, dash="dash"))
    fig.add_scatter(x=fr["time"], y=fr["actual_kw"], name="actual", line=dict(color=ui.ACTUAL, width=1.5))
    fig.update_layout(height=360, yaxis_title=U, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    ui.kpis([("Mean shift", f"{ui.fmt(np.abs(res['delta']).mean(), U)}", "average |Δ forecast|"),
             ("Largest shift", f"{ui.fmt(res['delta'][np.argmax(np.abs(res['delta']))], U, '+')}",
              f"at {fr['time'].iloc[int(np.argmax(np.abs(res['delta'])))]:%H:%M}"),
             ("Evidence said", f"{ui.fmt(pick.evidence, U, '+')}", "Σ over horizon")])
    if st.button("Rank every signal by sensitivity (whole week removed)", icon=":material/bolt:"):
        st.session_state["sens"] = cf.channel_sensitivity(p, df.iloc[:end])
    if "sens" in st.session_state:
        s = st.session_state["sens"].iloc[::-1]
        st.plotly_chart(go.Figure(go.Bar(y=s["channel"].map(ms.label), x=s["sensitivity_kw"],
                                         orientation="h", marker_color="#7B61FF"))
                        .update_layout(height=360, xaxis_title=f"mean |Δ forecast| ({U})"), width="stretch")

with t3:
    ui.note("Granger screening asks: do past values of a signal help predict the target beyond its own "
            "past? A pass marks a <b>candidate causal driver</b> (Bonferroni-corrected), not proof.")
    if st.button("Run Granger tests on this week", icon=":material/play_arrow:"):
        win = df.iloc[end - S["lookback"]:end]
        st.session_state["granger"] = granger.granger_table(
            win, S["target"], S["scaled_features"][1:], cc["granger_maxlag"], cc["granger_alpha"])
    if "granger" in st.session_state:
        g = st.session_state["granger"].copy()
        g.insert(1, "signal", g["channel"].map(ms.label))
        st.dataframe(g, width="stretch", hide_index=True, column_config={
            "p_value": st.column_config.ProgressColumn("p-value", min_value=0.0, max_value=1.0, format="%.4f"),
            "candidate_causal_driver": st.column_config.CheckboxColumn("candidate driver")})
        st.download_button("Download Granger CSV", ms.to_csv(g), "granger.csv", "text/csv")
