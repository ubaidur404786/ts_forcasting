# Story page: what problem EvidenceCast solves, the core equation with live numbers, where to go next.
# Opened by app/dashboard.py (st.navigation); not run on its own.
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.services import model_service as ms

p, df, m = ms.get_predictor(), ms.get_data(), ms.metrics()
U = ms.unit()  # target unit: kW or MW
S = p.schema

ui.hero(f"Interpretable forecasting · {ms.load_config()['topic']}",
        "Know what's coming — <span style='color:#E8710A'>and why</span>.",
        f"EvidenceCast predicts the next {S['horizon']} hours of electricity demand and shows its "
        "working: every forecast is a simple baseline plus a set of signed <b>evidence</b> pieces, "
        "each tied to one input signal and one slice of recent history. No hidden reasoning, "
        "no post-hoc guesswork — the explanation adds up to the prediction exactly.")

ui.section("The problem")
ui.cards([
    ("01 · Black boxes", "Accurate isn't enough",
     "Planners, grid operators and facility managers must act on forecasts. When a model says "
     "“demand jumps tonight” they need to know <i>why</i> before they commit money or capacity."),
    ("02 · Post-hoc", "Most explanations are guesses",
     "Attention maps and SHAP-style tools approximate a model after the fact. They don't add up "
     "to the number you see, and can disagree with each other."),
    ("03 · EvidenceCast", "Explanation by construction",
     "The model's last layer <i>is</i> the explanation: forecast = baseline + Σ evidence. "
     "Read off which signal, from which hours, pushed the forecast up or down."),
])

# Live equation on the most recent complete window: averages over the 24 h horizon.
ends = ms.complete_window_ends(df, S["lookback"], S["horizon"])
end = st.session_state.get(ms.window_key(), ends[-1])
out = ms.predict_window(end)
ui.section(f"The core idea, live · forecast from {df.index[end]:%d %b %Y %H:%M} (24 h average)")
ui.equation(out["baseline"].mean(), out["evidence"].sum(axis=(1, 2)).mean(), out["forecast"].mean(), U)

t = df.index[end:end + S["horizon"]]
fig = go.Figure()
hist = df[S["target"]].iloc[end - 72:end]
fig.add_scatter(x=hist.index, y=hist.values, name="recent history", line=dict(color=ui.HIST, width=2))
fig.add_scatter(x=t, y=out["baseline"], name="baseline", line=dict(color=ui.BASE, dash="dot"))
fig.add_scatter(x=t, y=out["forecast"], name="forecast = baseline + evidence", fill="tonexty",
                fillcolor="rgba(245,165,36,.15)", line=dict(color=ui.FORECAST, width=3))
fig.add_vline(x=df.index[end], line=dict(color="#C9D5E6", dash="dash"))
fig.update_layout(height=320, yaxis_title=U)
st.plotly_chart(fig, width="stretch")
ui.note("The shaded band between the dotted baseline and the blue forecast <b>is</b> the evidence. "
        "Pages 1–3 break that band apart signal by signal and hour by hour.")

ui.section("Your path through the dashboard")
c = st.columns(3)
steps = [("views/forecast.py", "1 · Forecast", "What will demand be over the next 24 h, and how "
          "does it compare with what really happened?"),
         ("views/evidence.py", "2 · Evidence", "Which signals and which past hours drove the "
          "forecast up (orange) or down (cyan)?"),
         ("views/investigate.py", "3 · Investigate", "Was anything unusual? What happens if we "
          "remove a piece of evidence? Which signals are candidate drivers?")]
for col, (page, head, body) in zip(c, steps):
    with col:
        st.markdown(f'<div class="ec-card"><h4>{head}</h4><p>{body}</p></div>', unsafe_allow_html=True)
        st.page_link(page, label=f"Open {head.split('· ')[1]}", icon=":material/arrow_forward:")

ui.section("Saved test results (held-out data, never recomputed here)")
ui.kpis([("MAE", f"{ui.fmt(m['mae'], U)}", "mean absolute error"),
         ("RMSE", f"{ui.fmt(m['rmse'], U)}", "penalises big misses"),
         ("MASE", f"{m['mase']:.3f}", "< 1 beats seasonal naive"),
         ("Test windows", f"{m['n_windows']:,}", "24 h forecasts scored")])

ui.section("Where the same model applies")
st.markdown("".join(f'<span class="ec-chip">{d}</span>' for d in [
    "⚡ Grid & household load", "🌬️ Renewable output", "🛒 Retail demand", "🏭 IoT sensors",
    "🖥️ IT capacity", "🏢 Smart buildings"]), unsafe_allow_html=True)
ui.note("Evidence is a <b>model-attributed driver</b>: it shows what the model relied on, "
        "not a proven root cause in the physical world. See page 3 for causal screening tools.")
