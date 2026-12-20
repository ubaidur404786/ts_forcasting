# Change points in a series with PELT (ruptures). Returns segment boundaries and per-segment mean shift.
# Used by scripts/deviation.py on forecast residuals. A change point is a statistical break, not a cause.
from __future__ import annotations

import numpy as np
import pandas as pd
import ruptures as rpt


def pelt_changepoints(values: np.ndarray, model: str, penalty: float, min_size: int) -> list[int]:
    """Indices where a new segment starts (excluding 0 and len). NaN is filled with 0 (no deviation)."""
    x = np.nan_to_num(np.asarray(values, dtype="float64")).reshape(-1, 1)
    bkps = rpt.Pelt(model=model, min_size=min_size).fit(x).predict(pen=penalty)
    return [b for b in bkps if b < len(x)]


def segment_table(series: pd.Series, bkps: list[int]) -> pd.DataFrame:
    """One row per segment: start, end, length, mean, and mean shift vs the previous segment."""
    edges = [0, *bkps, len(series)]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        seg = series.iloc[a:b]
        rows.append({"start": series.index[a], "end": series.index[b - 1], "n_steps": b - a,
                     "mean": float(seg.mean())})
    df = pd.DataFrame(rows)
    df["shift"] = df["mean"].diff()
    return df
