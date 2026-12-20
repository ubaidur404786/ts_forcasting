# T5 tests: quantile ordering, median additivity, pinball loss, interval metrics, old-bundle compat.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_quantiles.py -q
import copy

import numpy as np
import torch

from src.evaluation.metrics import interval_metrics
from src.models.forecast_sea import ForecastSEA
from src.training.trainer import pinball_loss

CFG = {"d_model": 16, "n_heads": 2, "encoder_layers": 1, "ff_dim": 32, "dropout": 0.0,
       "patch_length": 24, "patch_stride": 12, "sea_conv_kernels": [3], "use_sea_features": True,
       "mil": {"top_k": None, "baseline": "last_value"}, "quantiles": None}


def _model(quantiles):
    cfg = copy.deepcopy(CFG)
    cfg["quantiles"] = quantiles
    torch.manual_seed(0)
    m = ForecastSEA(cfg, n_channels=3, lookback=168, horizon=24).eval()
    for p in m.parameters():  # non-zero weights so gaps differ from the init value
        torch.nn.init.normal_(p, std=0.1)
    return m


def test_quantiles_ordered_and_median_is_additive():
    m = _model([0.9, 0.1, 0.5])  # unsorted on purpose
    out = m(torch.randn(4, 168, 3))
    q = out["quantiles"]
    assert q.shape == (4, 24, 3)
    assert torch.all(q[..., 0] <= q[..., 1]) and torch.all(q[..., 1] <= q[..., 2])
    assert torch.allclose(q[..., 1], out["forecast"])
    assert torch.allclose(out["forecast"], out["baseline"] + out["evidence"].sum(dim=(2, 3)), atol=1e-5)


def test_point_model_unchanged_and_old_weights_load():
    point = _model(None)
    assert "quantiles" not in point(torch.randn(2, 168, 3))
    fresh = ForecastSEA(copy.deepcopy(CFG), 3, 168, 24)
    fresh.load_state_dict(point.state_dict(), strict=True)  # old bundles load as before


def test_pinball_loss_values():
    y = torch.zeros(1, 1)
    q_pred = torch.tensor([[[1.0, 1.0]]])  # over-forecast by 1 at q=0.1 and q=0.9
    loss = pinball_loss(q_pred, y, [0.1, 0.9])
    assert torch.isclose(loss, torch.tensor((0.9 + 0.1) / 2))


def test_interval_metrics():
    y = np.array([[0.0, 5.0]])
    qp = np.array([[[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]])
    r = interval_metrics(y, qp, [0.1, 0.5, 0.9])
    assert r["coverage"] == 0.5 and r["mean_width"] == 2.0
    assert r["interval"] == "P10-P90" and abs(r["nominal_coverage"] - 0.8) < 1e-9
