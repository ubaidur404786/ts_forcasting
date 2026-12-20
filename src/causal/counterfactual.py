# Counterfactual sensitivity: replace one channel (or channel-patch) in the input, rerun the
# model, report how much the forecast moves. Label: "counterfactual sensitivity", not a cause.
# Use: channel_sensitivity(predictor, df) / patch_sensitivity(predictor, df, channel, patch).
import numpy as np
import pandas as pd

from src.inference.predict import Predictor


def _replace(df: pd.DataFrame, col: str, rows: slice, value: float | None) -> pd.DataFrame:
    """Copy of df with `col` in `rows` (of the last-lookback window) set to value (None = train mean)."""
    out = df.copy()
    idx = out.index[rows]
    out.loc[idx, col] = value if value is not None else 0.0
    return out


def _train_mean(p: Predictor, col: str) -> float:
    """Train mean in original units for scaled features; 0 for calendar features."""
    scaled = p.schema["scaled_features"]
    return float(p.scaler.mean_[scaled.index(col)]) if col in scaled else 0.0


def counterfactual(p: Predictor, df: pd.DataFrame, col: str, start: int, stop: int,
                   value: float | None = None) -> dict[str, np.ndarray]:
    """Replace df[col] at window rows [start, stop) and return original, new and delta forecasts (kW)."""
    L = p.schema["lookback"]
    win = df.iloc[-L:]
    v = _train_mean(p, col) if value is None else value
    base = p.predict(win)["forecast"]  # [H]
    new = p.predict(_replace(win, col, slice(start, stop), v))["forecast"]  # [H]
    return {"original": base, "counterfactual": new, "delta": new - base}


def channel_sensitivity(p: Predictor, df: pd.DataFrame) -> pd.DataFrame:
    """Mean |delta forecast| (kW) when each whole channel is replaced by its train mean."""
    L = p.schema["lookback"]
    rows = []
    for col in p.schema["features"]:
        d = counterfactual(p, df, col, 0, L)["delta"]
        rows.append({"channel": col, "sensitivity_kw": float(np.abs(d).mean())})
    return pd.DataFrame(rows).sort_values("sensitivity_kw", ascending=False, ignore_index=True)


def patch_sensitivity(p: Predictor, df: pd.DataFrame, col: str, patch: int) -> dict[str, np.ndarray]:
    """Counterfactual for one MIL patch of one channel (same rows the model's patch covers)."""
    plen, stride = p.model.patch_len, p.model.patch_stride
    return counterfactual(p, df, col, patch * stride, patch * stride + plen)
