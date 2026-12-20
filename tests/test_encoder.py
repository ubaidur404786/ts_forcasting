# Tests for patching and the patch encoder. Run: pytest -q tests/test_encoder.py
import torch
import yaml

from src.data.patch_generator import make_patches, num_patches
from src.models.encoders.patch_encoder import PatchEncoder

CFG = yaml.safe_load(open("configs/models/forecast_sea.yaml"))["model"]


def test_patch_shape_and_values():
    x = torch.arange(168.0).reshape(1, 168, 1).repeat(2, 1, 3)  # [2, 168, 3]
    p = make_patches(x, 24, 12)
    assert p.shape == (2, 3, 13, 24)
    assert num_patches(168, 24, 12) == 13
    assert p[0, 0, 1, 0] == 12  # second patch starts at stride 12


def test_encoder_shape_no_nan_small():
    enc = PatchEncoder(CFG, lookback=168).eval()
    out = enc(torch.randn(4, 168, 10))
    assert out.shape == (4, 10, 13, CFG["d_model"])
    assert not torch.isnan(out).any()
    assert sum(p.numel() for p in enc.parameters()) < 1_000_000
