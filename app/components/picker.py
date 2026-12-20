# Shared sidebar window picker; the chosen window end is kept in st.session_state.
from __future__ import annotations

import streamlit as st

from app.services import model_service as ms


def pick_window() -> int:
    """Sidebar select box over the latest complete windows. Returns the end row index."""
    p, df, cfg = ms.get_predictor(), ms.get_data(), ms.load_config()
    ends = ms.complete_window_ends(df, p.schema["lookback"], p.schema["horizon"])
    ends = ends[-cfg["recent_windows"]:]
    if not ends:
        st.error("No complete window in the data.")
        st.stop()
    default = st.session_state.get("window_end", ends[-1])
    idx = ends.index(default) if default in ends else len(ends) - 1
    end = st.sidebar.selectbox("Forecast start", ends, index=idx,
                               format_func=lambda e: str(df.index[e]))
    st.session_state["window_end"] = end
    return end
