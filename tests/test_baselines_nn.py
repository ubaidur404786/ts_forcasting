# Tests for the DLinear / TCN neural baselines: output shapes, causality, one training step.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_baselines_nn.py -q
import torch

from src.models.baselines_nn import build_nn_baseline

CFGS = [{"name": "dlinear", "moving_avg": 25},
        {"name": "tcn", "channels": 16, "kernel": 3, "levels": 6, "dropout": 0.0}]
B, L, C, H, TIDX = 4, 168, 5, 24, 0


def test_shapes_and_point_only():
    for cfg in CFGS:
        m = build_nn_baseline(cfg, C, L, H, TIDX)
        out = m(torch.randn(B, L, C))
        assert out["forecast"].shape == (B, H)
        assert m.quantiles is None


def test_tcn_is_causal():
    # Changing the input at time t must not change hidden states before t (no future leakage).
    m = build_nn_baseline(CFGS[1], C, L, H, TIDX).eval()
    x = torch.randn(1, L, C)
    x2 = x.clone()
    x2[:, 100:] += 5.0
    h1, h2 = m.net(x.transpose(1, 2)), m.net(x2.transpose(1, 2))
    assert torch.allclose(h1[:, :, :100], h2[:, :, :100])


def test_one_step_reduces_loss():
    torch.manual_seed(0)
    x, y = torch.randn(16, L, C), torch.randn(16, H)
    for cfg in CFGS:
        m = build_nn_baseline(cfg, C, L, H, TIDX)
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        losses = []
        for _ in range(5):
            loss = torch.nn.functional.mse_loss(m(x)["forecast"], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0]
