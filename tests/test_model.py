# Tests for the full Forecast-SEA model. Run: pytest -q tests/test_model.py
import torch
import yaml

from src.models.forecast_sea import ForecastSEA

CFG = yaml.safe_load(open("configs/models/forecast_sea.yaml"))["model"]


def _run(cfg: dict) -> tuple[torch.Tensor, dict]:
    torch.manual_seed(0)
    model = ForecastSEA(cfg, n_channels=5, lookback=168, horizon=24).eval()
    x = torch.randn(2, 168, 5)  # [B, L, C]
    with torch.no_grad():
        return x, model(x)


def test_shapes_and_additivity():
    x, out = _run(CFG)
    assert out["forecast"].shape == (2, 24)
    assert out["evidence"].shape == (2, 24, 5, 13)
    assert torch.allclose(out["baseline"], x[:, -1:, 0].expand(-1, 24))
    total = out["baseline"] + out["evidence"].sum(dim=(2, 3))
    assert torch.allclose(out["forecast"], total, atol=1e-5)


def test_top_k_keeps_additivity():
    cfg = {**CFG, "mil": {**CFG["mil"], "top_k": 3}}
    _, out = _run(cfg)
    nonzero = (out["evidence"] != 0).sum(dim=(2, 3))
    assert (nonzero <= 3).all()
    total = out["baseline"] + out["evidence"].sum(dim=(2, 3))
    assert torch.allclose(out["forecast"], total, atol=1e-5)


def test_seasonal_naive_baseline_rejects_wrong_horizon():
    import pytest
    from src.models.forecast_head import make_baseline
    x = torch.randn(2, 48, 3)
    assert make_baseline(x, 0, 24, "seasonal_naive").shape == (2, 24)
    with pytest.raises(ValueError):
        make_baseline(x, 0, 6, "seasonal_naive")
