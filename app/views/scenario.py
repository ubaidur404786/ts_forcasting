# Scenario lab: replace one input channel over the last hours and rerun the saved model (real inference).
# Opened by app/dashboard.py; uses src/causal/counterfactual (no training code).
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.components.picker import pick_window
from app.services import artifact_service as asv
from app.services import model_service as ms
from src.causal import counterfactual as cf

p, df = ms.get_predictor(), ms.get_data()
S = p.schema
end = pick_window()

ui.hero("Scenario lab", "What does the model do if an input changes?",
        "The model is rerun on an edited input window. The difference shows model sensitivity, "
        "not what would physically happen.")

names = [c for c in S["features"]]
col = st.selectbox("Channel to edit", names, format_func=ms.label)
hours = st.slider("Edit the last N hours of the input window", 1, S["lookback"], 24)
strategy = st.radio("Replace with", ["mean", "median", "rolling", "seasonal", "user"], horizontal=True)
value = None
if strategy == "user":
    cur = float(df[col].iloc[end - 1])
    value = st.number_input("Value (original units)", value=cur)

L = S["lookback"]
out = cf.counterfactual(p, df.iloc[:end], col, L - hours, L, value=value, strategy=strategy)
H = len(out["original"])
t = df.index[end:end + H]
fig = go.Figure()
fig.add_scatter(x=t, y=out["original"], name="original forecast", mode="lines")
fig.add_scatter(x=t, y=out["counterfactual"], name="scenario forecast", mode="lines")
fig.update_layout(height=320, yaxis_title=S["target"])
st.plotly_chart(fig, width="stretch")
d = out["delta"]
ui.kpis([("Mean |Δ|", f"{abs(d).mean():.3f}", "per forecast hour"),
         ("Max |Δ|", f"{abs(d).max():.3f}", "largest single-hour change"),
         ("Replacement", f"{out['replacement'].mean():.3f}", f"mean value · {strategy}")])
ui.note("No clipping to the training range is applied here; extreme user values can push the "
        "model outside the data it was trained on.")

ui.section("Saved batch sensitivity (T9)")
cds = asv.counterfactual_datasets()
if not cds:
    st.info("No saved counterfactual results. Run `scripts/counterfactual.py` (phase T9).")
else:
    ds = st.selectbox("Dataset", cds)
    res = asv.sensitivity_table(ds)
    if res is None:
        st.info("Counterfactual file is missing `sensitivity_kw`.")
    else:
        tab, raw = res
        st.caption(raw.get("label", ""))
        st.dataframe(tab.sort_values(tab.columns[0], ascending=False))
