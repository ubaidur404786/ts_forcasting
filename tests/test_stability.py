# Tests for src/explainability/stability.py (rank correlation, top-k overlap, noise behaviour).
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_stability.py -q
import numpy as np
import torch

from src.explainability.stability import spearman, stability_report, topk_overlap


class LinearEvidence(torch.nn.Module):
    """Toy model: evidence[h, c, m] = x[m, c] * w[c], so rankings depend on the input."""

    def __init__(self) -> None:
        super().__init__()
        self.w = torch.tensor([1.0, 2.0, 3.0])

    def forward(self, x):
        ev = (x[0] * self.w).T[None, None]  # [1, 1, C, M=L]
        return {"evidence": ev, "forecast": ev.sum(dim=(2, 3))}


def test_spearman_identity_and_reverse():
    a = np.array([1.0, 5.0, 3.0, 2.0])
    assert spearman(a, a) == 1.0
    assert abs(spearman(a, -a) + 1.0) < 1e-9


def test_topk_overlap():
    a = np.array([4.0, 3.0, 2.0, 1.0])
    assert topk_overlap(a, a, 2) == 1.0
    assert topk_overlap(a, -a, 2) == 0.0


def test_stability_drops_with_noise():
    torch.manual_seed(0)
    x = torch.randn(1, 20, 3)
    r = stability_report(LinearEvidence(), x, sigmas=[0.0, 0.01, 5.0], n_draws=3, k=5, seed=0)
    assert r["spearman"][0] == 1.0 and r["topk"][0] == 1.0  # no noise -> identical ranking
    assert r["spearman"][1] > 0.95
    assert r["spearman"][2] < r["spearman"][1]
