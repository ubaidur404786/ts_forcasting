# Forecast page: 24 h forecast vs actual, plus an hour-by-hour waterfall from baseline to forecast.
# Opened by app/dashboard.py (st.navigation); not run on its own.
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.components.picker import pick_window
from app.services import model_service as ms

p, df = ms.get_predictor(), ms.get_data()
U = ms.unit()  # target unit: kW or MW
S, names = p.schema, p.schema["features"]
end = pick_window()
fr = ms.forecast_frame(p, df, end)
ev = ms.predict_window(end)["evidence"]  # [H, C, M] kW

ui.hero("Step 1 · Forecast", "What happens in the next 24 hours?",
        f"Starting {df.index[end]:%A %d %B %Y, %H:%M}. The blue line is the model's forecast; "
        "the black line is what actually happened (kept aside for checking).")

err = (fr["actual_kw"] - fr["forecast_kw"]).abs().mean()
err_b = (fr["actual_kw"] - fr["baseline_kw"]).abs().mean()
peak = fr.loc[fr["forecast_kw"].idxmax()]
ui.kpis([("Forecast energy", f"{ui.fmt(fr['forecast_kw'].sum(), U)}h", f"next 24 h (hourly {U} summed)"),
         ("Forecast peak", f"{ui.fmt(peak['forecast_kw'], U)}", f"at {peak['time']:%H:%M}"),
         ("Error, this window", f"{ui.fmt(err, U)}", "MAE vs actual"),
         ("vs. baseline alone", f"{(1 - err / err_b) * 100:+.0f}%" if err_b > 0 else "–",
          f"baseline MAE {ui.fmt(err_b, U)}")])

hist = df[S["target"]].iloc[end - S["lookback"]:end]
fig = go.Figure()
fig.add_scatter(x=hist.index, y=hist.values, name="history (model input)", line=dict(color=ui.HIST))
fig.add_scatter(x=fr["time"], y=fr["baseline_kw"], name="baseline", line=dict(color=ui.BASE, dash="dot"))
fig.add_scatter(x=fr["time"], y=fr["forecast_kw"], name="forecast", fill="tonexty",
                fillcolor="rgba(245,165,36,.14)", line=dict(color=ui.FORECAST, width=3))
fig.add_scatter(x=fr["time"], y=fr["actual_kw"], name="actual", line=dict(color=ui.ACTUAL, width=2))
fig.add_vrect(x0=fr["time"].iloc[0], x1=fr["time"].iloc[-1], fillcolor="#1A73E8", opacity=.04, line_width=0)
fig.update_layout(height=430, yaxis_title=U, hovermode="x unified",
                  xaxis=dict(rangeslider=dict(visible=True, thickness=.06),
                             range=[df.index[end - 72], fr["time"].iloc[-1]]))  # open on last 3 days + forecast
st.plotly_chart(fig, width="stretch")

# Waterfall: baseline -> each channel's evidence at hour h -> forecast.
ui.section("Pick an hour · see how its forecast is built")
h = st.select_slider("Hour", list(range(S["horizon"])), value=int(np.argmax(fr["forecast_kw"])),
                     format_func=lambda i: f"{fr['time'].iloc[i]:%a %H:%M}", label_visibility="collapsed")
by_ch = ev[h].sum(axis=1)  # [C] kW at hour h
order = np.argsort(-np.abs(by_ch))
labels = ["baseline"] + [ms.label(names[c]) for c in order] + ["forecast"]
vals = [fr["baseline_kw"].iloc[h]] + list(by_ch[order]) + [fr["forecast_kw"].iloc[h]]
wf = go.Figure(go.Waterfall(x=labels, y=vals, measure=["absolute"] + ["relative"] * len(order) + ["total"],
                            increasing=dict(marker_color=ui.UP), decreasing=dict(marker_color=ui.DOWN),
                            totals=dict(marker_color="#80868B"), connector=dict(line=dict(color="#C9D5E6")),
                            text=[ui.fmt(v, sign="+") if 0 < i < len(vals) - 1 else ui.fmt(v) for i, v in enumerate(vals)],
                            textposition="outside"))
wf.update_layout(height=420, yaxis_title=U, showlegend=False)
st.plotly_chart(wf, width="stretch")

# Plain-English reading of the waterfall.
top = [(ms.label(names[c]), by_ch[c]) for c in order[:3]]
parts = ", ".join(f"<b class='{'up' if v >= 0 else 'down'}'>{n} {ui.fmt(v, U, '+')}</b>" for n, v in top)
st.markdown(f"<div class='ec-story'>At <b>{fr['time'].iloc[h]:%H:%M}</b> the model starts from the "
            f"baseline of <b>{ui.fmt(fr['baseline_kw'].iloc[h], U)}</b> (the last observed value). "
            f"The strongest evidence: {parts}. Together all evidence moves it to "
            f"<b>{ui.fmt(fr['forecast_kw'].iloc[h], U)}</b>; the actual was "
            f"<b>{ui.fmt(fr['actual_kw'].iloc[h], U)}</b>.</div>", unsafe_allow_html=True)

with st.expander("Data table and download"):
    st.dataframe(fr, width="stretch", hide_index=True)
    st.download_button("Download forecast CSV", ms.to_csv(fr), "forecast.csv", "text/csv")
st.page_link("views/evidence.py", label="Next: where did this evidence come from?", icon=":material/arrow_forward:")
