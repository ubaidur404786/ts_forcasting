# Trainer smoke test on CPU with tiny synthetic data: loss must go down; bundle saves 7 files.
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_trainer.py
import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.forecast_sea import ForecastSEA
from src.training.bundle import BUNDLE_FILES, save_bundle
from src.training.trainer import fit

CFG = {"d_model": 16, "n_heads": 2, "encoder_layers": 1, "ff_dim": 32, "dropout": 0.0,
       "patch_length": 8, "patch_stride": 4, "sea_conv_kernels": [3], "use_sea_features": True,
       "mil": {"top_k": None, "baseline": "last_value"}}
TCFG = {"learning_rate": 3e-3, "weight_decay": 0.0, "grad_clip_norm": 1.0, "epochs": 15,
        "early_stopping_patience": 100, "mixed_precision": False}


def _data(n=64, L=32, H=4, C=2):
    torch.manual_seed(0)
    x = torch.randn(n, L, C)
    y = x[:, -1:, 0] + 0.5 * x[:, -H:, 1]          # learnable target [n, H]
    return DataLoader(TensorDataset(x, y), batch_size=16)


def test_loss_decreases_and_bundle(tmp_path):
    dl = _data()
    model = ForecastSEA(CFG, n_channels=2, lookback=32, horizon=4)
    hist = fit(model, dl, dl, TCFG, torch.device("cpu"))
    assert hist["train_loss"][-1] < hist["train_loss"][0]

    sp = tmp_path / "s.joblib"
    joblib.dump(StandardScaler().fit(np.random.randn(10, 2)), sp)
    out = save_bundle(tmp_path / "b", model, {"model": CFG}, sp, {}, {}, {})
    assert sorted(p.name for p in out.iterdir()) == sorted(BUNDLE_FILES)
    w = torch.load(out / "model_weights.pt", weights_only=True)
    model.load_state_dict(w)
