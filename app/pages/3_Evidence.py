# Evidence page: signed MIL evidence by channel, patch and horizon (model-attributed drivers).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, so `src`/`app` import
import plotly.express as px
import streamlit as st

from app.components.picker import pick_window
from app.services import model_service as ms
from src.explainability import attribution as attr

st.title("Evidence")
st.info("MIL evidence = model-attributed driver, not a root cause. "
        "Explanations come from MIL evidence only, never from attention.")
p, df, cfg = ms.get_predictor(), ms.get_data(), ms.load_config()
end = pick_window()
out = p.predict(df.iloc[:end])
ev, names = out["evidence"], p.schema["features"]  # ev: [H, C, M] in kW
gap = abs(out["forecast"] - out["baseline"] - ev.sum(axis=(1, 2))).max()
st.caption(f"Check: max |forecast - baseline - sum(evidence)| = {gap:.2e} kW")
ch = attr.rank_channels(ev, names)
st.subheader("Channels")
st.plotly_chart(px.bar(ch, x="total", y="channel", orientation="h"),
                width="stretch")
st.download_button("Download channel evidence CSV", ms.to_csv(ch), "channels.csv", "text/csv")
st.subheader(f"Top {cfg['top_k_patches']} patches")
pt = attr.rank_patches(ev, names, cfg["top_k_patches"])
st.dataframe(pt, width="stretch")
st.download_button("Download patch evidence CSV", ms.to_csv(pt), "patches.csv", "text/csv")
st.subheader("Channel x patch heatmap (summed over horizon, kW)")
st.plotly_chart(px.imshow(attr.patch_totals(ev), y=names, color_continuous_scale="RdBu",
                          color_continuous_midpoint=0, aspect="auto"),
                width="stretch")
