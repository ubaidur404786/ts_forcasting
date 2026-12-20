# Root-cause page: residual anomalies, counterfactual sensitivity, Granger screening.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # project root, so `src`/`app` import
import streamlit as st

from app.components.picker import pick_window
from app.services import model_service as ms
from src.causal import anomaly, counterfactual as cf, granger

st.title("Root cause tools")
st.warning("These are investigation aids. Counterfactual = model sensitivity; "
           "Granger = *candidate* causal driver. Neither proves a root cause.")
p, df, cc = ms.get_predictor(), ms.get_data(), ms.causal_config()
end = pick_window()
fr = ms.forecast_frame(p, df, end)

st.subheader("Residual anomalies (this window)")
flags = anomaly.flag_anomalies(fr["actual_kw"], fr["forecast_kw"], min(cc["anomaly_window"], len(fr)),
                               cc["anomaly_z"])
flags.insert(0, "time", fr["time"].to_numpy())
st.dataframe(flags, width="stretch")
st.caption("Short windows give few past residuals; z-scores here are rough.")

st.subheader("Counterfactual channel sensitivity (kW)")
if st.button("Compute sensitivity"):
    sens = cf.channel_sensitivity(p, df.iloc[:end])
    st.session_state["sens"] = sens
if "sens" in st.session_state:
    st.bar_chart(st.session_state["sens"].set_index("channel"))
    st.download_button("Download sensitivity CSV", ms.to_csv(st.session_state["sens"]),
                       "sensitivity.csv", "text/csv")

st.subheader("Granger screening on the lookback window")
if st.button("Run Granger tests"):
    win = df.iloc[end - p.schema["lookback"]:end]
    gt = granger.granger_table(win, p.schema["target"], p.schema["scaled_features"][1:],
                               cc["granger_maxlag"], cc["granger_alpha"])
    st.session_state["granger"] = gt
if "granger" in st.session_state:
    st.dataframe(st.session_state["granger"], width="stretch")
    st.download_button("Download Granger CSV", ms.to_csv(st.session_state["granger"]),
                       "granger.csv", "text/csv")
