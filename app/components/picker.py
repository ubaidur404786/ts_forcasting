# Shared sidebar window picker; the chosen window end is kept in st.session_state.
from __future__ import annotations

import streamlit as st

from app.services import model_service as ms


def pick_window() -> int:
    """Sidebar picker over the latest complete windows. Returns the end row index."""
    p, df, cfg = ms.get_predictor(), ms.get_data(), ms.load_config()
    ends = ms.complete_window_ends(df, p.schema["lookback"], p.schema["horizon"])
    ends = ends[-cfg["recent_windows"]:]
    if not ends:
        st.error("No complete window in the data.")
        st.stop()
    default = st.session_state.get(ms.window_key(), ends[-1])
    st.sidebar.markdown("**Forecast start**")
    end = st.sidebar.select_slider("Forecast start", ends, value=default if default in ends else ends[-1],
                                   format_func=lambda e: df.index[e].strftime("%a %d %b %Y · %H:%M"),
                                   label_visibility="collapsed")
    st.sidebar.caption(f"The model sees the {p.schema['lookback']} h before this moment and "
                       f"forecasts the next {p.schema['horizon']} h. Actuals are shown for checking.")
    st.session_state[ms.window_key()] = end
    return end
