# Full Forecast-SEA model: patch encoder -> channel-time MIL -> baseline + evidence.
# Build: ForecastSEA(cfg["model"], n_channels, lookback, horizon, target_index).
import torch
from torch import nn

from src.models.encoders.patch_encoder import PatchEncoder
from src.models.forecast_head import combine, make_baseline
from src.models.mil.channel_time_mil import ChannelTimeMIL


class ForecastSEA(nn.Module):
    """Returns {forecast [B, H], evidence [B, H, C, M], baseline [B, H]}."""

    def __init__(self, cfg: dict, n_channels: int, lookback: int, horizon: int, target_index: int = 0):
        super().__init__()
        self.encoder = PatchEncoder(cfg, lookback)
        mil = cfg["mil"]
        self.mil = ChannelTimeMIL(n_channels, cfg["d_model"], horizon, mil.get("top_k"))
        self.baseline_kind = mil["baseline"]
        self.horizon = horizon
        self.target_index = target_index
        self.patch_len, self.patch_stride = cfg["patch_length"], cfg["patch_stride"]  # for counterfactual masks

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.encoder(x)                                   # [B, C, M, D]
        evidence = self.mil(z)                                # [B, H, C, M]
        baseline = make_baseline(x, self.target_index, self.horizon, self.baseline_kind)
        forecast = combine(baseline, evidence.float())        # [B, H]
        return {"forecast": forecast, "evidence": evidence, "baseline": baseline}
