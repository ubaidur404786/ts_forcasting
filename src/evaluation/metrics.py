# Forecast error metrics on ORIGINAL units (kW), never on scaled values.
# All take y_true, y_pred of shape [N, H].
from __future__ import annotations

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE in percent; 0/0 pairs count as 0 error."""
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(2 * np.abs(y_true - y_pred), denom,
                      out=np.zeros_like(denom, dtype=float), where=denom > 0)
    return float(100 * np.mean(ratio))


def mase_scale(train_series: np.ndarray, season: int) -> float:
    """Mean |y_t - y_{t-season}| on the TRAIN series (NaN pairs ignored)."""
    diff = np.abs(train_series[season:] - train_series[:-season])
    return float(np.nanmean(diff))


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> float:
    """MAE divided by the seasonal-naive MAE on train. <1 beats seasonal naive."""
    return mae(y_true, y_pred) / scale


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> dict[str, float]:
    return {"mae": mae(y_true, y_pred), "rmse": rmse(y_true, y_pred),
            "mase": mase(y_true, y_pred, scale), "smape": smape(y_true, y_pred)}


def per_horizon(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> list[dict[str, float]]:
    """all_metrics for each forecast step separately; index 0 = 1 hour ahead."""
    return [all_metrics(y_true[:, h:h + 1], y_pred[:, h:h + 1], scale)
            for h in range(y_true.shape[1])]


def at_steps(per: list[dict[str, float]], steps: list[int]) -> dict[str, dict[str, float]]:
    """Pick 1-based steps (e.g. 1, 6, 24 hours ahead) out of a per_horizon list."""
    return {f"{s}h": per[s - 1] for s in steps if 1 <= s <= len(per)}


def interval_metrics(y_true: np.ndarray, q_pred: np.ndarray, quantiles: list[float]) -> dict[str, float]:
    """Coverage/width of the outer interval + mean pinball. q_pred [N, H, Q], sorted quantiles."""
    lo, hi = q_pred[..., 0], q_pred[..., -1]
    q = np.asarray(quantiles)
    err = y_true[..., None] - q_pred
    pin = np.maximum(q * err, (q - 1) * err)
    return {"interval": f"P{round(q[0] * 100)}-P{round(q[-1] * 100)}",
            "nominal_coverage": float(q[-1] - q[0]),
            "coverage": float(np.mean((y_true >= lo) & (y_true <= hi))),
            "mean_width": float(np.mean(hi - lo)),
            "pinball": float(pin.mean())}
