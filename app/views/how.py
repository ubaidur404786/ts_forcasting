# How-it-works page: architecture and workflow diagrams plus a short glossary.
# Opened by app/dashboard.py (st.navigation); not run on its own.
import base64

import streamlit as st

from app.components import ui
from app.services import model_service as ms

S, mc = ms.get_predictor().schema, ms.model_config()["model"]
IMG = ms.ROOT / "docs" / "img"


def svg(name: str) -> None:
    """Show an SVG from docs/img at full width (base64 keeps it crisp)."""
    b64 = base64.b64encode((IMG / name).read_bytes()).decode()
    st.markdown(f'<div class="ec-card" style="padding:1rem"><img style="width:100%" '
                f'src="data:image/svg+xml;base64,{b64}"></div>', unsafe_allow_html=True)


ui.hero("Can I trust it? · How it works", "From raw signals to explained forecast",
        f"A patch Transformer reads the last {S['lookback']} h of {len(S['features'])} signals, "
        "multi-scale convolutions (SEA-Net style) sharpen local shapes, and a Multiple-Instance-Learning "
        "head turns every (signal, patch) pair into one signed piece of evidence.")
ui.kpis([("Lookback", f"{S['lookback']} h", "one week of history"),
         ("Horizon", f"{S['horizon']} h", "forecast length"),
         ("Patches", f"{mc['patch_length']} h / {mc['patch_stride']} h", "length / stride"),
         ("Model size", f"d = {mc['d_model']}", f"{mc['encoder_layers']} layers · {mc['n_heads']} heads")])

ui.section("Architecture")
svg("model_architecture.svg")
ui.section("Workflow")
svg("workflow.svg")

ui.section("Glossary")
c1, c2 = st.columns(2)
c1.markdown("""
- **Baseline** – a naive starting forecast (the last observed value).
- **Evidence** – signed amount (kW or MW, the target unit) one signal-slice adds to the forecast.
- **Patch** – a 24 h slice of the past week; slices overlap by 12 h.
""")
c2.markdown("""
- **Model-attributed driver** – what the model relied on; not a physical root cause.
- **Counterfactual** – re-run with a slice removed to test reliance.
- **Granger test** – statistical screen for *candidate* causal drivers.
""")
