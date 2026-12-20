# Evidence page: signed MIL evidence by signal, by past time slice and by forecast hour.
# Opened by app/dashboard.py (st.navigation); not run on its own.
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import ui
from app.components.picker import pick_window
from app.services import model_service as ms
from src.explainability import attribution as attr

p, df, cfg = ms.get_predictor(), ms.get_data(), ms.load_config()
U = ms.unit()  # target unit: kW or MW
names = p.schema["features"]
labels = [ms.label(n) for n in names]
end = pick_window()
out = ms.predict_window(end)
ev = out["evidence"]  # [H, C, M] kW, model-attributed drivers (not root causes)
spans = ms.patch_spans(df.index, end)

ui.hero("Step 2 · Evidence", "What pushed the forecast up or down?",
        "Each piece of evidence belongs to one <b>signal</b> (channel) and one <b>slice of the past week</b> "
        "(patch). <span style='color:#E8710A'>Orange pushes the forecast up</span>, "
        f"<span style='color:#12A4B6'>cyan pushes it down</span>. Units are {U} summed over the 24 forecast hours.")

gap = float(np.abs(out["forecast"] - out["baseline"] - ev.sum(axis=(1, 2))).max())
ui.kpis([("Additivity check", "✓ exact" if gap < 1e-3 else "✗ broken", f"max gap {gap:.1e} {U}"),
         ("Net evidence", f"{ui.fmt(ev.sum(), U, '+')}", "Σ over hours, signals, patches"),
         ("Pushing up", f"{ui.fmt(np.clip(ev, 0, None).sum(), U)}", "all orange pieces"),
         ("Pushing down", f"{ui.fmt(np.clip(ev, None, 0).sum(), U)}", "all cyan pieces")])

ui.section("Which signals mattered")
ch = attr.rank_channels(ev, names, by="gross").iloc[::-1]  # most active (gross) at top
ch["label"] = ch["channel"].map(ms.label)
bar = go.Figure()
bar.add_bar(y=ch["label"], x=ch["positive"], orientation="h", name="pushes up", marker_color=ui.UP)
bar.add_bar(y=ch["label"], x=ch["negative"], orientation="h", name="pushes down", marker_color=ui.DOWN)
bar.add_scatter(y=ch["label"], x=ch["total"], mode="markers", name="net",
                marker=dict(symbol="diamond", size=11, color="#202124", line=dict(color="#FFFFFF", width=1)))
bar.update_layout(barmode="relative", height=420, xaxis_title=U)
st.plotly_chart(bar, width="stretch")
ui.note("Sorted by gross evidence (up + |down|): a signal whose pushes cancel out still ranks "
        "high, because it moved the forecast. The diamond shows the net effect.")

ui.section("When in the past week the evidence came from")
pt = attr.patch_totals(ev)  # [C, M]
lim = float(np.abs(pt).max()) or 1.0
xs = [f"{a:%a %H:%M}" for a, _ in spans]
heat = go.Figure(go.Heatmap(z=pt, x=xs, y=labels, zmid=0, zmin=-lim, zmax=lim,
                            colorscale=[[0, ui.DOWN], [.5, "#FFFFFF"], [1, ui.UP]],
                            customdata=[[f"{a:%d %b %H:%M} → {b:%H:%M}" for a, b in spans]] * len(names),
                            hovertemplate="%{y}<br>%{customdata}<br>%{z:+.3f} " + U + "<extra></extra>",
                            colorbar=dict(title=U)))
heat.update_layout(height=430, xaxis_title="patch start (24 h slices, 12 h apart; right = most recent)")
st.plotly_chart(heat, width="stretch")
ui.note("Bright cells are the moments the model leaned on. A bright cell in the most recent columns "
        "means “what happened just now”; a bright cell ~7 days back means “same time last week”.")

ui.section("How evidence changes across the forecast day")
ph = attr.per_horizon(ev)  # [H, C]
t = df.index[end:end + p.schema["horizon"]]
area = go.Figure()
for c in np.argsort(-np.abs(ph).sum(axis=0))[:6]:
    area.add_bar(x=t, y=ph[:, c], name=labels[c])
area.add_scatter(x=t, y=ph.sum(axis=1), name="net evidence", line=dict(color="#202124", width=3))
area.update_layout(barmode="relative", height=380, yaxis_title=U, hovermode="x unified")
st.plotly_chart(area, width="stretch")

ui.section(f"Top {cfg['top_k_patches']} evidence pieces")
top = attr.rank_patches(ev, names, cfg["top_k_patches"])
top.insert(1, "signal", top["channel"].map(ms.label))
top["from"] = [spans[m][0] for m in top["patch"]]
top["to"] = [spans[m][1] for m in top["patch"]]
st.dataframe(top, width="stretch", hide_index=True, column_config={
    "evidence": st.column_config.NumberColumn(f"evidence ({U})", format="%+.3f")})
c1, c2 = st.columns(2)
c1.download_button("Download signal totals CSV", ms.to_csv(ch.iloc[::-1]), "channels.csv", "text/csv")
c2.download_button("Download top pieces CSV", ms.to_csv(pd.DataFrame(top)), "patches.csv", "text/csv")
ui.note("Explanations come only from the MIL evidence head, never from attention weights. "
        "Evidence is a model-attributed driver, not a root cause.")
st.page_link("views/investigate.py", label="Next: stress-test the evidence", icon=":material/arrow_forward:")
