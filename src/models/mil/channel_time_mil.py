# Channel-time MIL head: every (channel, patch) pair is an "instance" that adds signed evidence.
# evidence[b, h, c, m] = gate (0..1, "is this instance relevant?") x contribution (signed, "how much?").
# Used by src/models/forecast_sea.py. Evidence = model-attributed driver, NOT a root cause.
import torch
from torch import nn


class ChannelTimeMIL(nn.Module):
    """Turns encoder features [B, C, M, D] into evidence [B, H, C, M]."""

    def __init__(self, n_channels: int, d_model: int, horizon: int, top_k: int | None = None):
        super().__init__()
        # Channel embedding lets the shared head know WHICH channel an instance comes from.
        self.channel_emb = nn.Parameter(torch.zeros(n_channels, d_model))
        self.gate = nn.Linear(d_model, horizon)     # one relevance score per horizon step
        self.contrib = nn.Linear(d_model, horizon)  # one signed value per horizon step
        # Start at zero evidence (forecast == baseline). Summing C*M random values would
        # otherwise give a huge initial error and unstable early training.
        nn.init.zeros_(self.contrib.weight)
        nn.init.zeros_(self.contrib.bias)
        self.top_k = top_k

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z + self.channel_emb[None, :, None, :]           # [B, C, M, D]
        g = torch.sigmoid(self.gate(z))                      # [B, C, M, H]
        v = self.contrib(z)                                  # [B, C, M, H]
        ev = (g * v).permute(0, 3, 1, 2)                     # [B, H, C, M]
        if self.top_k is not None:
            ev = self._keep_top_k(ev)
        return ev

    def _keep_top_k(self, ev: torch.Tensor) -> torch.Tensor:
        """Zero all but the k largest |evidence| instances per (sample, horizon step)."""
        b, h, c, m = ev.shape
        flat = ev.reshape(b, h, c * m)
        k = min(self.top_k, c * m)
        idx = flat.abs().topk(k, dim=-1).indices
        mask = torch.zeros_like(flat).scatter(-1, idx, 1.0)
        return (flat * mask).reshape(b, h, c, m)  # forecast still == baseline + sum
