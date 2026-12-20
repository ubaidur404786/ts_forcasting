# Full Forecast-SEA model: patch encoder -> channel-time MIL -> baseline + evidence.
# Build: ForecastSEA(cfg["model"], n_channels, lookback, horizon, target_index).
import torch
from torch import nn

from src.models.encoders.patch_encoder import PatchEncoder
from src.models.forecast_head import combine, make_baseline
from src.models.mil.channel_time_mil import ChannelTimeMIL


class ForecastSEA(nn.Module):
    """Returns {forecast [B, H], evidence [B, H, C, M], baseline [B, H]}.

    With cfg["quantiles"] (e.g. [0.1, 0.5, 0.9]) it also returns quantiles [B, H, Q].
    The median is `forecast` (still baseline + evidence.sum()). Other quantiles are the
    median plus/minus non-negative gaps from their own MIL heads, so P10 <= P50 <= P90.
    """

    def __init__(self, cfg: dict, n_channels: int, lookback: int, horizon: int, target_index: int = 0):
        super().__init__()
        self.encoder = PatchEncoder(cfg, lookback)
        mil = cfg["mil"]
        self.mil = ChannelTimeMIL(n_channels, cfg["d_model"], horizon, mil.get("top_k"))
        self.baseline_kind = mil["baseline"]
        self.horizon = horizon
        self.target_index = target_index
        self.patch_len, self.patch_stride = cfg["patch_length"], cfg["patch_stride"]  # for counterfactual masks
        self.quantiles = sorted(cfg.get("quantiles") or [])
        if self.quantiles and 0.5 not in self.quantiles:
            raise ValueError("quantiles must include 0.5 (the median = forecast)")
        # One extra MIL head per non-median quantile. None -> old point model, same weights.
        n_extra = max(len(self.quantiles) - 1, 0)
        self.q_heads = nn.ModuleList(
            ChannelTimeMIL(n_channels, cfg["d_model"], horizon, mil.get("top_k")) for _ in range(n_extra))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(x)                                   # [B, C, M, D]
        evidence = self.mil(z)                                # [B, H, C, M]
        baseline = make_baseline(x, self.target_index, self.horizon, self.baseline_kind)
        forecast = combine(baseline, evidence.float())        # [B, H]
        out = {"forecast": forecast, "evidence": evidence, "baseline": baseline}
        if self.quantiles:
            out["quantiles"] = self._quantiles(z, forecast)
        return out

    def _quantiles(self, z: torch.Tensor, median: torch.Tensor) -> torch.Tensor:
        """[B, H, Q] in sorted quantile order. Gaps stack outward from the median."""
        mid = self.quantiles.index(0.5)
        gaps = [nn.functional.softplus(h(z).float().sum(dim=(2, 3))) for h in self.q_heads]  # [B, H] >= 0
        lower, upper = gaps[:mid], gaps[mid:]
        cols, cur = [], median
        for g in lower:                     # nearest-to-median first, going down
            cur = cur - g
            cols.insert(0, cur)
        cols.append(median)
        cur = median
        for g in upper:                     # going up
            cur = cur + g
            cols.append(cur)
        return torch.stack(cols, dim=-1)
