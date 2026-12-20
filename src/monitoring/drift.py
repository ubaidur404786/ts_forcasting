# Population Stability Index (PSI) per feature: reference = train split, current = a recent window.
# PSI = sum((cur% - ref%) * ln(cur% / ref%)) over quantile bins of the reference.
from __future__ import annotations

import numpy as np
import pandas as pd


def psi(ref: np.ndarray, cur: np.ndarray, bins: int, eps: float) -> float:
    """PSI with bin edges from reference quantiles. Returns NaN if the reference is constant."""
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf  # current values outside the train range land in end bins
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    c = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def psi_table(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str], bins: int, eps: float) -> dict[str, float]:
    """PSI for each column."""
    return {c: psi(ref[c].to_numpy(float), cur[c].to_numpy(float), bins, eps) for c in cols}
