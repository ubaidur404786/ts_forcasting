# Overview page: dataset summary, saved test metrics and training metadata.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, so `src`/`app` import
import json

import streamlit as st

from app.services import model_service as ms

st.title("Overview")
cfg, p, df = ms.load_config(), ms.get_predictor(), ms.get_data()
mdir = ms.ROOT / cfg["model_dir"]
m = json.loads((mdir / "metrics.json").read_text())
c = st.columns(4)
for col, k in zip(c, ("mae", "rmse", "mase", "smape")):
    col.metric(f"Test {k.upper()}", f"{m[k]:.3f}")
st.caption(f"Test windows: {m.get('n_windows')} · units: {m.get('units')}")
st.subheader("Data")
st.write(f"{len(df):,} hourly rows, {df.index.min()} to {df.index.max()}, "
         f"{int(df.isna().any(axis=1).sum()):,} rows with gaps.")
st.line_chart(df[p.schema["target"]].iloc[-24 * 60:])
st.subheader("Training metadata")
st.json(json.loads((mdir / "training_metadata.json").read_text()), expanded=False)
