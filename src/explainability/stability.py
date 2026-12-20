# Evidence stability: does the MIL evidence ranking stay the same when the input gets small Gaussian noise?
# Used by scripts/stability.py. Inputs are scaled tensors x [1, L, C] (noise sigma is in train-std units).
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def gross_scores(model, x: torch.Tensor) -> np.ndarray:
    """[C*M]: gross evidence |e| summed over horizon, one score per (channel, patch) instance."""
    ev = model(x)["evidence"][0].float()  # [H, C, M]
    return ev.abs().sum(dim=0).flatten().numpy()


def _ranks(v: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), like scipy.stats.rankdata."""
    return pd.Series(v).rank(method="average").to_numpy()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation; nan if either side is constant."""
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Share of the k highest-scoring items of a that are also in the top k of b."""
    ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
    return len(ta & tb) / k


def stability_report(model, x: torch.Tensor, sigmas: list[float], n_draws: int,
                     k: int, seed: int) -> dict[str, list[float]]:
    """Per sigma: mean Spearman and top-k overlap between clean and noisy evidence (n_draws noise samples)."""
    gen = torch.Generator().manual_seed(seed)
    clean = gross_scores(model, x)
    out = {"sigma": [], "spearman": [], "topk": []}
    for s in sigmas:
        rho, ov = [], []
        for _ in range(n_draws):
            noisy = gross_scores(model, x + s * torch.randn(x.shape, generator=gen))
            rho.append(spearman(clean, noisy))
            ov.append(topk_overlap(clean, noisy, k))
        out["sigma"].append(float(s))
        out["spearman"].append(float(np.nanmean(rho)))
        out["topk"].append(float(np.mean(ov)))
    return out
