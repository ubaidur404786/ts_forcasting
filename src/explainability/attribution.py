# Turn MIL evidence [H, C, M] into readable rankings: per channel, per patch, per horizon, +/- split.
# Used by the dashboard and reports: rank_channels(pred["evidence"], schema["features"]).
# Evidence is a "model-attributed driver", never a root cause.
from __future__ import annotations

import numpy as np
import pandas as pd


def channel_totals(evidence: np.ndarray) -> np.ndarray:
    """[H, C, M] -> [C]: total push of each channel over the whole forecast."""
    return evidence.sum(axis=(0, 2))


def patch_totals(evidence: np.ndarray) -> np.ndarray:
    """[H, C, M] -> [C, M]: which past time-patch of which channel mattered."""
    return evidence.sum(axis=0)


def per_horizon(evidence: np.ndarray) -> np.ndarray:
    """[H, C, M] -> [H, C]: channel push for each future hour."""
    return evidence.sum(axis=2)


def rank_channels(evidence: np.ndarray, names: list[str], by: str = "gross") -> pd.DataFrame:
    """Table of channels with net and gross evidence, sorted by `by` ("gross" or "net").

    net (column "total") = positive + negative; sum(net) == sum(forecast - baseline).
    gross = positive + |negative| = how much the channel moved the forecast in either
    direction. A channel with +20 and -18 has net +2 but gross 38: ranking by net alone
    would hide it, so gross is the default ranking.
    """
    pos = np.clip(evidence, 0, None).sum(axis=(0, 2))  # [C] pushes forecast up
    neg = np.clip(evidence, None, 0).sum(axis=(0, 2))  # [C] pushes forecast down
    df = pd.DataFrame({"channel": names, "total": pos + neg, "positive": pos,
                       "negative": neg, "gross": pos - neg})
    key = {"gross": df["gross"], "net": df["total"].abs()}[by]
    order = key.sort_values(ascending=False).index
    return df.loc[order].reset_index(drop=True)


def patch_gross(evidence: np.ndarray) -> np.ndarray:
    """[H, C, M] -> [C, M]: |evidence| summed over the horizon (no cancellation across steps)."""
    return np.abs(evidence).sum(axis=0)


def rank_patches(evidence: np.ndarray, names: list[str], top_k: int) -> pd.DataFrame:
    """Top-k (channel, patch) cells by |evidence| summed over the horizon."""
    pt = patch_totals(evidence)  # [C, M]
    c_idx, m_idx = np.unravel_index(np.argsort(-np.abs(pt), axis=None)[:top_k], pt.shape)
    return pd.DataFrame({"channel": [names[c] for c in c_idx], "patch": m_idx,
                         "evidence": pt[c_idx, m_idx]})
