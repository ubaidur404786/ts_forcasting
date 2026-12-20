# Residual z-score anomalies: flag hours where actual - forecast is unusually large.
# Use: flag_anomalies(actual, forecast, window, z) -> DataFrame with residual, z, is_anomaly.
import numpy as np
import pandas as pd


def residual_zscore(actual: pd.Series, forecast: pd.Series, window: int) -> pd.DataFrame:
    """Rolling z-score of residuals. Uses only past residuals (shift 1) so it never peeks ahead."""
    resid = actual - forecast
    past = resid.shift(1).rolling(window, min_periods=max(2, window // 4))
    z = (resid - past.mean()) / past.std().replace(0, np.nan)
    return pd.DataFrame({"residual": resid, "z": z})


def flag_anomalies(actual: pd.Series, forecast: pd.Series, window: int, z: float) -> pd.DataFrame:
    """Add `is_anomaly` = |z| > threshold. NaN z (warm-up) is never an anomaly."""
    out = residual_zscore(actual, forecast, window)
    out["is_anomaly"] = out["z"].abs() > z
    return out
