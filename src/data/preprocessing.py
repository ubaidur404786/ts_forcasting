# Turn minute-level data into a clean hourly table ready for windowing.
# Steps: hourly resample -> fill short gaps -> calendar features -> chronological split -> scaler.
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def resample_hourly(df: pd.DataFrame, max_missing_fraction: float) -> pd.DataFrame:
    """Mean per hour. An hour with too many missing minutes becomes NaN."""
    means = df.resample("1h").mean()
    counts = df.resample("1h").count()           # non-NaN minutes per hour, per column
    min_minutes = 60 * (1.0 - max_missing_fraction)
    return means.where(counts >= min_minutes)    # also covers hours with no rows at all


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """For every NaN position, the length of the NaN run it belongs to (0 elsewhere)."""
    run_id = (isna != isna.shift()).cumsum()     # new id each time NaN/non-NaN flips
    run_len = isna.groupby(run_id).transform("sum")
    return run_len.where(isna, 0)


def fill_short_gaps(df: pd.DataFrame, max_gap_hours: int) -> pd.DataFrame:
    """Time-interpolate gaps of <= max_gap_hours. Longer gaps stay NaN (honest)."""
    filled = df.interpolate(method="time", limit_area="inside")
    for col in df.columns:
        too_long = _gap_lengths(df[col].isna()) > max_gap_hours
        filled.loc[too_long, col] = np.nan
    return filled


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add hour-of-day and day-of-week as sin/cos (so 23h is close to 0h)."""
    out = df.copy()
    hour = out.index.hour.to_numpy()
    dow = out.index.day_of_week.to_numpy()
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7).astype("float32")
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7).astype("float32")
    return out


def chronological_split(df: pd.DataFrame, ratios: dict[str, float]) -> pd.Series:
    """Label each row train / val / test by time order. Never random."""
    n = len(df)
    n_train = int(n * ratios["train"])
    n_val = int(n * ratios["val"])
    labels = np.array(["test"] * n, dtype=object)
    labels[:n_train] = "train"
    labels[n_train:n_train + n_val] = "val"
    return pd.Series(labels, index=df.index, name="split")


def fit_scaler(train: pd.DataFrame, columns: list[str]) -> StandardScaler:
    """Fit mean/std on TRAIN rows only (no look at future data). NaNs are ignored."""
    scaler = StandardScaler()
    scaler.fit(train[columns].to_numpy(dtype="float64"))
    return scaler
