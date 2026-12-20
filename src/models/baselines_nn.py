# Neural baselines (DLinear, TCN) trained with the same splits, trainer and metrics as Forecast-SEA.
# They give no MIL evidence: they exist only to benchmark accuracy. Train via scripts/train.py with
# configs/models/dlinear*.yaml or tcn*.yaml.
from __future__ import annotations

import torch
from torch import nn


class MovingAvg(nn.Module):
    """Moving average over time with edge padding, so the output keeps length L."""

    def __init__(self, kernel: int):
        super().__init__()
        self.kernel = kernel
        self.pool = nn.AvgPool1d(kernel, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B, L]
        left = x[:, :1].repeat(1, (self.kernel - 1) // 2)
        right = x[:, -1:].repeat(1, self.kernel // 2)
        padded = torch.cat([left, x, right], dim=1)  # [B, L + kernel - 1]
        return self.pool(padded.unsqueeze(1)).squeeze(1)  # [B, L]


class DLinear(nn.Module):
    """DLinear (Zeng et al. 2023): trend + remainder, each mapped L -> H by one linear layer.

    Univariate on the target channel, the standard channel-independent DLinear setting.
    """

    def __init__(self, cfg: dict, n_channels: int, lookback: int, horizon: int, target_index: int):
        super().__init__()
        self.target_index = target_index
        self.quantiles = None  # point model only
        self.decomp = MovingAvg(cfg["moving_avg"])
        self.trend = nn.Linear(lookback, horizon)
        self.seasonal = nn.Linear(lookback, horizon)

    def forward(self, x: torch.Tensor) -> dict:  # x [B, L, C]
        y = x[:, :, self.target_index]  # [B, L]
        trend = self.decomp(y)
        return {"forecast": self.trend(trend) + self.seasonal(y - trend)}  # [B, H]


class CausalBlock(nn.Module):
    """Two dilated causal convs with a residual connection (Bai et al. 2018)."""

    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation  # left pad only, so no future leakage
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x [B, C, L]
        h = self.drop(torch.relu(self.conv1(nn.functional.pad(x, (self.pad, 0)))))
        h = self.drop(torch.relu(self.conv2(nn.functional.pad(h, (self.pad, 0)))))
        return torch.relu(h + self.skip(x))  # [B, C_out, L]


class TCN(nn.Module):
    """Temporal convolutional network over all channels; the last time step maps to H outputs."""

    def __init__(self, cfg: dict, n_channels: int, lookback: int, horizon: int, target_index: int):
        super().__init__()
        self.quantiles = None  # point model only
        blocks, c_in = [], n_channels
        for i in range(cfg["levels"]):  # dilation 1, 2, 4, ... grows the receptive field
            blocks.append(CausalBlock(c_in, cfg["channels"], cfg["kernel"], 2 ** i, cfg["dropout"]))
            c_in = cfg["channels"]
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(cfg["channels"], horizon)

    def forward(self, x: torch.Tensor) -> dict:  # x [B, L, C]
        h = self.net(x.transpose(1, 2))  # [B, D, L]
        return {"forecast": self.head(h[:, :, -1])}  # [B, H]


def build_nn_baseline(cfg: dict, n_channels: int, lookback: int, horizon: int,
                      target_index: int) -> nn.Module:
    """Pick the baseline class by cfg['name']."""
    classes = {"dlinear": DLinear, "tcn": TCN}
    return classes[cfg["name"]](cfg, n_channels, lookback, horizon, target_index)
