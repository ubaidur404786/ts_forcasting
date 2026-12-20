# Dashboard data/model access. Loads ONLY the saved bundle + processed data; never trains.
# Used by app/dashboard.py and app/pages/*. No imports from src/training.
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.inference.predict import Predictor

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs" / "dashboard.yaml"


def _raw_config() -> dict:
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def dataset_names() -> list[str]:
    """Datasets offered by the sidebar switch (configs/dashboard.yaml `datasets:`)."""
    return list(_raw_config()["datasets"])


def active() -> str:
    """Dataset chosen in the sidebar switch (default from config)."""
    cfg = _raw_config()
    name = st.session_state.get("dataset", cfg["default_dataset"])
    return name if name in cfg["datasets"] else cfg["default_dataset"]


def load_config() -> dict:
    """Dashboard settings, with the active dataset's block merged on top."""
    cfg = _raw_config()
    return {**cfg, **cfg["datasets"][active()], "dataset": active()}


def unit() -> str:
    """Unit of the target (and of evidence) for the active dataset, e.g. kW or MW."""
    return load_config()["unit"]


def causal_config() -> dict:
    """The `causal:` block of the model config (anomaly / Granger settings)."""
    path = ROOT / load_config()["causal_config"]
    return yaml.safe_load(path.read_text())["causal"]


@st.cache_resource
def _predictor(model_dir: str) -> Predictor:
    return Predictor.load(ROOT / model_dir)


def get_predictor() -> Predictor:
    """Saved bundle of the active dataset (loaded once per server process)."""
    return _predictor(load_config()["model_dir"])


@st.cache_data
def _data(data_path: str, features: tuple[str, ...]) -> pd.DataFrame:
    return pd.read_parquet(ROOT / data_path)[list(features)]


def get_data() -> pd.DataFrame:
    """Processed hourly data of the active dataset, restricted to the model's features."""
    return _data(load_config()["data_path"], tuple(get_predictor().schema["features"]))


def window_key() -> str:
    """Session key of the picked forecast start; one per dataset (indices differ)."""
    return f"window_end_{active()}"


def complete_window_ends(df: pd.DataFrame, lookback: int, horizon: int) -> list[int]:
    """End positions e where rows [e-L, e+H) have no NaN, so the forecast can be checked."""
    ok = df.notna().all(axis=1).to_numpy().astype(int)
    csum = np.concatenate([[0], np.cumsum(ok)])
    ends = []
    for e in range(lookback, len(df) - horizon + 1):
        if csum[e + horizon] - csum[e - lookback] == lookback + horizon:
            ends.append(e)
    return ends


def forecast_frame(p: Predictor, df: pd.DataFrame, end: int) -> pd.DataFrame:
    """Forecast for window ending at `end`, with actuals and timestamps (target units; columns keep the _kw name)."""
    H = p.schema["horizon"]
    out = p.predict(df.iloc[:end])
    actual = df[p.schema["target"]].iloc[end:end + H].to_numpy()
    return pd.DataFrame({"time": df.index[end:end + H], "actual_kw": actual,
                         "forecast_kw": out["forecast"], "baseline_kw": out["baseline"],
                         "evidence_sum_kw": out["evidence"].sum(axis=(1, 2))})


def comparison_table(p_metrics_dir: Path, results_dir: Path, dataset: str = "uci_household") -> pd.DataFrame:
    """Test metrics of Forecast-SEA and saved baselines, read from JSON (never recomputed)."""
    rows = []
    m = json.loads((p_metrics_dir / "metrics.json").read_text())
    rows.append({"model": "forecast_sea", **{k: m[k] for k in ("mae", "rmse", "mase", "smape")}})
    for f in sorted(results_dir.glob(f"*_{dataset}.json")):  # same dataset as the bundle
        res = json.loads(f.read_text()).get("results")
        if not isinstance(res, dict):  # not a metrics file (e.g. stability, deviation)
            continue
        for name, met in res.items():
            if name != "forecast_sea" and isinstance(met, dict) and "mae" in met:
                rows.append({"model": name, **{k: met[k] for k in ("mae", "rmse", "mase", "smape")}})
    return pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)


def to_csv(df: pd.DataFrame) -> bytes:
    """CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


def model_config() -> dict:
    """config.json of the saved bundle (patch length/stride, etc.)."""
    return json.loads((ROOT / load_config()["model_dir"] / "config.json").read_text())


def metrics() -> dict:
    """Saved test metrics of the bundle (never recomputed)."""
    return json.loads((ROOT / load_config()["model_dir"] / "metrics.json").read_text())


def label(name: str) -> str:
    """Plain-English channel label from configs/dashboard.yaml (falls back to the raw name)."""
    return load_config().get("channel_labels", {}).get(name, name)


def patch_spans(index: pd.Index, end: int) -> list[tuple]:
    """(start, stop) timestamps of each lookback patch for the window ending at `end`."""
    mc, L = model_config(), get_predictor().schema["lookback"]
    pl, ps = mc["model"]["patch_length"], mc["model"]["patch_stride"]
    starts = range(0, L - pl + 1, ps)  # M patches
    return [(index[end - L + s], index[end - L + s + pl - 1]) for s in starts]


@st.cache_data(show_spinner=False)
def _predict(model_dir: str, end: int) -> dict[str, np.ndarray]:
    return get_predictor().predict(get_data().iloc[:end])


def predict_window(end: int) -> dict[str, np.ndarray]:
    """Cached model output for the window ending at row `end` (forecast, baseline, evidence)."""
    return _predict(load_config()["model_dir"], end)
