# Forecast head: forecast = baseline + sum of all MIL evidence. Used by src/models/forecast_sea.py.
# The baseline is a simple, explainable starting point; evidence explains the change from it.
import torch


def make_baseline(x: torch.Tensor, target_index: int, horizon: int, kind: str) -> torch.Tensor:
    """x [B, L, C] (scaled) -> baseline [B, H] for the target channel."""
    y = x[:, :, target_index]                         # [B, L]
    if kind == "last_value":
        return y[:, -1:].expand(-1, horizon)          # repeat last observed value
    if kind == "seasonal_naive":
        # Same hours of the previous day. Only valid when horizon == one season (24 h):
        # for any other horizon y[:, -horizon:] is NOT a seasonal naive, so fail loudly.
        if horizon != 24:
            raise ValueError("seasonal_naive baseline needs horizon == 24; use last_value")
        return y[:, -horizon:]
    raise ValueError(f"Unknown baseline: {kind}")


def combine(baseline: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
    """baseline [B, H] + evidence [B, H, C, M] summed over C and M -> forecast [B, H]."""
    return baseline + evidence.sum(dim=(2, 3))
