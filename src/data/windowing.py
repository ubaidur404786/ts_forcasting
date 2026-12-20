# Sliding windows for forecasting: inputs [N, L, C] -> targets [N, H].
# Used by baselines and (later) the neural model. No I/O here.
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def make_windows(
    values: np.ndarray, target_idx: int, lookback: int, horizon: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut every window of `lookback` inputs followed by `horizon` targets.

    values: [T, C] float array. Windows touching any NaN are skipped.
    Returns X [N, L, C], y [N, H] and origins [N] (row index of first target).
    """
    total = lookback + horizon
    # [T-total+1, C, total] view, no copy yet.
    view = sliding_window_view(values, total, axis=0)
    ok = ~np.isnan(view).any(axis=(1, 2))      # drop windows with any NaN
    win = view[ok].transpose(0, 2, 1)          # [N, total, C]
    X = np.ascontiguousarray(win[:, :lookback, :], dtype=np.float32)
    y = np.ascontiguousarray(win[:, lookback:, target_idx], dtype=np.float32)
    origins = np.nonzero(ok)[0] + lookback
    return X, y, origins


def split_mask(origins: np.ndarray, split: np.ndarray, horizon: int, name: str) -> np.ndarray:
    """True where the window's first AND last target row lie in split `name`.

    Inputs may reach back into the previous split (that is past data, no leak),
    but targets never cross a split boundary.
    """
    first = split[origins]
    last = split[origins + horizon - 1]
    return (first == name) & (last == name)
