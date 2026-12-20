# Check that MIL evidence is faithful: removing what it calls important should change the forecast most.
# Deletion/insertion curves over patches, channel ablation, and a small Integrated Gradients (no captum needed).
# All inputs are scaled tensors x [1, L, C]; "removed" means set to 0 = the training mean after scaling.
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def _forecast(model, x: torch.Tensor) -> np.ndarray:
    return model(x)["forecast"][0].numpy()  # [H]


def _mask_patch(x: torch.Tensor, c: int, m: int, patch_len: int, stride: int) -> None:
    """Zero the time span of patch m of channel c (in place). Patches overlap, so neighbours lose a bit too."""
    x[0, m * stride: m * stride + patch_len, c] = 0.0


@torch.no_grad()
def channel_ablation(model, x: torch.Tensor) -> np.ndarray:
    """[C]: mean |forecast change| when one whole channel is set to 0."""
    base = _forecast(model, x)
    out = []
    for c in range(x.shape[-1]):
        xa = x.clone()
        xa[0, :, c] = 0.0
        out.append(np.abs(_forecast(model, xa) - base).mean())
    return np.array(out)


@torch.no_grad()
def deletion_curve(model, x: torch.Tensor, scores: np.ndarray, patch_len: int,
                   stride: int, steps: int) -> np.ndarray:
    """Remove patches from most to least important (by |scores| [C, M]).

    Returns [steps+1] mean |forecast change|. Faithful evidence -> curve rises fast.
    """
    base = _forecast(model, x)
    order = np.argsort(-np.abs(scores), axis=None)
    chunks = np.array_split(order, steps)
    xd, curve = x.clone(), [0.0]
    for chunk in chunks:
        for flat in chunk:
            c, m = np.unravel_index(flat, scores.shape)
            _mask_patch(xd, int(c), int(m), patch_len, stride)
        curve.append(float(np.abs(_forecast(model, xd) - base).mean()))
    return np.array(curve)


@torch.no_grad()
def insertion_curve(model, x: torch.Tensor, scores: np.ndarray, patch_len: int,
                    stride: int, steps: int) -> np.ndarray:
    """Start from an all-zero input, add patches back from most important.

    Returns [steps+1] mean |gap to the real forecast|. Faithful evidence -> curve falls fast.
    """
    base = _forecast(model, x)
    order = np.argsort(-np.abs(scores), axis=None)
    chunks = np.array_split(order, steps)
    xi = torch.zeros_like(x)
    curve = [float(np.abs(_forecast(model, xi) - base).mean())]
    for chunk in chunks:
        for flat in chunk:
            c, m = np.unravel_index(flat, scores.shape)
            sl = slice(int(m) * stride, int(m) * stride + patch_len)
            xi[0, sl, int(c)] = x[0, sl, int(c)]
        curve.append(float(np.abs(_forecast(model, xi) - base).mean()))
    return np.array(curve)


def area(curve: np.ndarray) -> float:
    """Normalised area under a curve (mean height). Compare MIL order vs random order."""
    return float(np.mean(curve))


def integrated_gradients(model, x: torch.Tensor, steps: int) -> np.ndarray:
    """[L, C] attribution of the summed forecast vs an all-zero baseline input.

    Only a cross-check of the MIL evidence; explanations shown to users come from MIL.
    """
    model.eval()
    alphas = torch.linspace(0, 1, steps).view(-1, 1, 1)  # [S, 1, 1]
    path = (alphas * x).requires_grad_(True)  # [S, L, C]
    model(path)["forecast"].sum().backward()
    avg_grad = path.grad.mean(dim=0)  # [L, C]
    return (x[0] * avg_grad).detach().numpy()


# ---------------------------------------------------------------------------
# Disjoint-segment protocol (preferred). Patches overlap (length 24, stride 12), so
# masking "patch m" also hides half of patches m-1 and m+1 and over-credits whatever was
# ranked first. Instead we split the window into NON-overlapping segments of `stride`
# steps, give each segment the share of patch scores that falls on it, and mask segments.
# Every time step is masked exactly once, so MIL order and random order remove the same
# amount of input and their curves are directly comparable.
# ---------------------------------------------------------------------------

def segment_scores(scores: np.ndarray, lookback: int, patch_len: int, stride: int) -> np.ndarray:
    """Patch scores [C, M] -> segment scores [C, S], S = ceil(lookback / stride).

    Each patch spreads |score| evenly over the time steps it covers; a segment sums its steps.
    """
    c, m = scores.shape
    per_step = np.zeros((c, lookback))
    for j in range(m):
        per_step[:, j * stride: j * stride + patch_len] += np.abs(scores[:, j:j + 1]) / patch_len
    n_seg = int(np.ceil(lookback / stride))
    pad = np.zeros((c, n_seg * stride - lookback))
    return np.concatenate([per_step, pad], axis=1).reshape(c, n_seg, stride).sum(-1)  # [C, S]


@torch.no_grad()
def segment_deletion_curve(model, x: torch.Tensor, order: np.ndarray, n_seg: int,
                           seg_len: int, steps: int) -> np.ndarray:
    """Mask segments in `order` (flat indices into [C, S]) in `steps` chunks.

    Returns [steps+1] mean |forecast change| vs the unmasked forecast.
    """
    base = _forecast(model, x)
    xd, curve = x.clone(), [0.0]
    for chunk in np.array_split(order, steps):
        for flat in chunk:
            c, s = divmod(int(flat), n_seg)
            xd[0, s * seg_len:(s + 1) * seg_len, c] = 0.0  # 0 = train mean after scaling
        curve.append(float(np.abs(_forecast(model, xd) - base).mean()))
    return np.array(curve)


def faithfulness_report(model, x: torch.Tensor, evidence: np.ndarray, steps: int,
                        n_random: int, seed: int) -> dict:
    """Compare deletion by MIL ranking vs random rankings on one window.

    evidence [H, C, M] (any units; only the order matters). Higher area = removing that
    evidence changed the forecast more. `ratio` > 1 means MIL beats random ordering.
    """
    plen, stride = model.patch_len, model.patch_stride
    seg = segment_scores(np.abs(evidence).sum(axis=0), x.shape[1], plen, stride)  # [C, S]
    n_seg = seg.shape[1]
    mil = segment_deletion_curve(model, x, np.argsort(-seg, axis=None), n_seg, stride, steps)
    rng = np.random.default_rng(seed)
    rand = np.stack([segment_deletion_curve(model, x, rng.permutation(seg.size), n_seg, stride, steps)
                     for _ in range(n_random)])
    rand_areas = rand.mean(axis=1)
    return {"mil_curve": mil, "random_curve_mean": rand.mean(axis=0),
            "mil_area": area(mil), "random_area_mean": float(rand_areas.mean()),
            "random_area_std": float(rand_areas.std()),
            "ratio": area(mil) / max(float(rand_areas.mean()), 1e-12)}
