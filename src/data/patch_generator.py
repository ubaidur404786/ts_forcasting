# Cut input windows into overlapping patches (PatchTST style), one series per channel.
# Used by the encoder: make_patches(x, patch_length=24, stride=12).
import torch


def num_patches(lookback: int, patch_length: int, stride: int) -> int:
    """How many patches fit in the lookback window (168, 24, 12 -> 13)."""
    return (lookback - patch_length) // stride + 1


def make_patches(x: torch.Tensor, patch_length: int, stride: int) -> torch.Tensor:
    """[B, L, C] -> [B, C, M, P]. Each channel is patched on its own (channel-independent)."""
    x = x.permute(0, 2, 1)  # [B, C, L]
    return x.unfold(dimension=-1, size=patch_length, step=stride)  # [B, C, M, P]
