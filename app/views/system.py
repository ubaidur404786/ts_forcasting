# System page: local model registry and the runtime actually detected on this machine.
# Opened by app/dashboard.py; reads artifacts/monitoring/registry.json and torch device info.
import streamlit as st

from app.components import ui
from app.services import artifact_service as asv

ui.hero("System", "What is installed and saved here?",
        "Saved bundles from the local registry and the runtime detected right now.")

info = asv.system_info()
ui.kpis([("Python", info["python"], info["os"][:40]),
         ("PyTorch", info["torch"].split("+")[0], "CUDA available" if info["cuda_available"] else "CPU only"),
         ("GPU memory", f"{info['gpu_memory_gb']} GB" if "gpu_memory_gb" in info else "none", info.get("gpu", "no CUDA device"))])

ui.section("Model registry")
reg = asv.load_registry()
if reg.empty:
    st.info("Registry not built yet. Run `scripts/monitor.py` (phase T11) to create it.")
else:
    show_smoke = st.toggle("Show smoke-test bundles", value=False)
    view = reg if show_smoke else reg[~reg["smoke"].fillna(False).astype(bool)]
    st.dataframe(view, hide_index=True)
    st.caption("Smoke bundles come from tiny test runs; their metrics are not meaningful.")
