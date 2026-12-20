# Patch encoder: patch embedding + positions + SEA multi-scale conv + small Transformer.
# Channel-independent: every channel goes through the same weights. Output [B, C, M, D].
import torch
from torch import nn

from src.data.patch_generator import make_patches, num_patches


class SEAMultiScaleConv(nn.Module):
    """SEA-Net-inspired block: parallel 1D convs (kernels 3/5/7) over the patch axis, summed."""

    def __init__(self, d_model: int, kernels: list[int], dropout: float):
        super().__init__()
        # padding k//2 keeps the number of patches M unchanged (odd kernels).
        self.convs = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, k, padding=k // 2) for k in kernels]
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [N, M, D]; Conv1d wants [N, D, M].
        h = z.transpose(1, 2)
        h = sum(conv(h) for conv in self.convs) / len(self.convs)
        h = torch.relu(h).transpose(1, 2)  # back to [N, M, D]
        return self.norm(z + self.drop(h))  # residual keeps the original signal


class PatchEncoder(nn.Module):
    """[B, L, C] -> [B, C, M, D] patch embeddings."""

    def __init__(self, cfg: dict, lookback: int):
        super().__init__()
        self.patch_length = cfg["patch_length"]
        self.stride = cfg["patch_stride"]
        d = cfg["d_model"]
        m = num_patches(lookback, self.patch_length, self.stride)
        self.embed = nn.Linear(self.patch_length, d)  # P -> D
        self.pos = nn.Parameter(torch.zeros(1, m, d))  # learned positions [1, M, D]
        nn.init.normal_(self.pos, std=0.02)
        self.use_sea = cfg.get("use_sea_features", True)
        self.sea = SEAMultiScaleConv(d, cfg["sea_conv_kernels"], cfg["dropout"])
        layer = nn.TransformerEncoderLayer(
            d, cfg["n_heads"], cfg["ff_dim"], cfg["dropout"], batch_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, cfg["encoder_layers"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = make_patches(x, self.patch_length, self.stride)  # [B, C, M, P]
        b, c, m, p = patches.shape
        z = self.embed(patches.reshape(b * c, m, p)) + self.pos  # [B*C, M, D]
        if self.use_sea:
            z = self.sea(z)
        z = self.transformer(z)  # [B*C, M, D]
        return z.reshape(b, c, m, -1)  # [B, C, M, D]
