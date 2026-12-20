# Counterfactual sensitivity: replace one channel (or channel-patch) in the input, rerun the
# model, report how much the forecast moves. Label: "counterfactual sensitivity", not a cause.
# Use: channel_sensitivity(p, df, strategy=...) / patch_sensitivity(p, df, channel, patch, strategy=...).
import numpy as np
import pandas as pd

from src.inference.predict import Predictor

STRATEGIES = ("mean", "median", "rolling", "seasonal", "user")


def _train_mean(p: Predictor, col: str) -> float:
    """Train mean in original units for scaled features; 0 for calendar features."""
    scaled = p.schema["scaled_features"]
    return float(p.scaler.mean_[scaled.index(col)]) if col in scaled else 0.0


def _seasonal(x: np.ndarray, start: int, stop: int, period: int) -> np.ndarray:
    """For each replaced row, the nearest same-phase value outside [start, stop) (earlier first)."""
    out = np.empty(stop - start)
    for j, i in enumerate(range(start, stop)):
        k = i - period
        while k >= start:  # step back past the replaced slice
            k -= period
        if k < 0:  # nothing earlier: take the first later same-phase row after the slice
            k = i + period
            while k < stop:
                k += period
        out[j] = x[k] if 0 <= k < len(x) else np.nan
    return out


def replacement_values(p: Predictor, win: pd.DataFrame, col: str, start: int, stop: int,
                       strategy: str = "mean", value: float | None = None,
                       period: int = 24, rolling: int = 24) -> np.ndarray:
    """Values that replace win[col] rows [start, stop). Only the input window or train stats are used."""
    x = win[col].to_numpy(dtype=float)  # [L]
    outside = np.delete(x, np.arange(start, stop))
    n = stop - start
    fallback = float(np.median(outside)) if outside.size else _train_mean(p, col)
    if strategy == "mean":
        return np.full(n, _train_mean(p, col))
    if strategy == "median":  # median of the unreplaced part of the window
        return np.full(n, fallback)
    if strategy == "rolling":  # mean of the `rolling` rows just before the slice
        prev = x[max(0, start - rolling):start]
        return np.full(n, prev.mean() if prev.size else fallback)
    if strategy == "seasonal":
        v = _seasonal(x, start, stop, period)
        return np.where(np.isnan(v), fallback, v)
    if strategy == "user":
        if value is None:
            raise ValueError("strategy 'user' needs value")
        return np.full(n, float(value))
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


def counterfactual(p: Predictor, df: pd.DataFrame, col: str, start: int, stop: int,
                   value: float | None = None, strategy: str | None = None,
                   bounds: tuple[float, float] | None = None, **kw) -> dict:
    """Replace df[col] at window rows [start, stop), rerun, return original/new/delta forecasts (kW).

    `value` alone keeps the old behaviour (strategy 'user'). `bounds` (e.g. train min/max) clips the
    replacement into the observed range so the model is not fed impossible inputs; n_clipped reports it.
    """
    L = p.schema["lookback"]
    win = df.iloc[-L:]
    strategy = strategy or ("user" if value is not None else "mean")
    v = replacement_values(p, win, col, start, stop, strategy, value, **kw)  # [stop-start]
    n_clipped = 0
    if bounds is not None:
        c = np.clip(v, bounds[0], bounds[1])
        n_clipped = int((c != v).sum())
        v = c
    new_win = win.copy()
    new_win[col] = new_win[col].astype("float64")  # float32/int columns refuse float64 values
    new_win.iloc[start:stop, new_win.columns.get_loc(col)] = v
    base = p.predict(win)["forecast"]  # [H]
    new = p.predict(new_win)["forecast"]  # [H]
    return {"original": base, "counterfactual": new, "delta": new - base,
            "replacement": v, "strategy": strategy, "n_clipped": n_clipped}


def channel_sensitivity(p: Predictor, df: pd.DataFrame, strategy: str = "mean",
                        bounds: dict[str, tuple[float, float]] | None = None, **kw) -> pd.DataFrame:
    """Mean |delta forecast| (kW) when each whole channel is replaced by the chosen strategy."""
    L = p.schema["lookback"]
    rows = []
    for col in p.schema["features"]:
        b = bounds.get(col) if bounds else None
        d = counterfactual(p, df, col, 0, L, strategy=strategy, bounds=b, **kw)["delta"]
        rows.append({"channel": col, "sensitivity_kw": float(np.abs(d).mean())})
    return pd.DataFrame(rows).sort_values("sensitivity_kw", ascending=False, ignore_index=True)


def patch_sensitivity(p: Predictor, df: pd.DataFrame, col: str, patch: int, **kw) -> dict:
    """Counterfactual for one MIL patch of one channel (same rows the model's patch covers)."""
    plen, stride = p.model.patch_len, p.model.patch_stride
    return counterfactual(p, df, col, patch * stride, patch * stride + plen, **kw)


def train_bounds(raw: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    """Per-channel (min, max) on the train split only, for range clipping."""
    tr = raw.loc[raw["split"] == "train", cols]
    return {c: (float(tr[c].min()), float(tr[c].max())) for c in cols}
