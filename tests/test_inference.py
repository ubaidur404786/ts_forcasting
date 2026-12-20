# Inference tests: a reloaded bundle predicts exactly like the in-memory model; bad column order fails.
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_inference.py
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.inference.predict import Predictor
from src.models.forecast_sea import ForecastSEA
from src.training.bundle import save_bundle
from tests.test_trainer import CFG

FEATS = ["load", "temp", "hour_sin"]  # 2 scaled + 1 calendar
SCHEMA = {"features": FEATS, "scaled_features": FEATS[:2], "target": "load",
          "target_index": 0, "lookback": 32, "horizon": 4}


def _setup(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(50, 3)), columns=FEATS)
    sp = tmp_path / "s.joblib"
    joblib.dump(StandardScaler().fit(df[FEATS[:2]].to_numpy()), sp)
    torch.manual_seed(0)
    model = ForecastSEA(CFG, n_channels=3, lookback=32, horizon=4)
    torch.nn.init.normal_(model.mil.contrib.weight, std=0.1)  # non-zero evidence
    out = save_bundle(tmp_path / "b", model, {"model": CFG}, sp, SCHEMA, {}, {})
    return df, model, out


def test_reload_matches_and_sums(tmp_path):
    df, model, out = _setup(tmp_path)
    before = Predictor(model, joblib.load(out / "scaler.joblib"), SCHEMA).predict(df)
    after = Predictor.load(out).predict(df)
    np.testing.assert_allclose(before["forecast"], after["forecast"], rtol=1e-5)
    # Additivity survives the kW conversion.
    total = after["baseline"] + after["evidence"].sum(axis=(1, 2))  # evidence [H, C, M]
    np.testing.assert_allclose(after["forecast"], total, rtol=1e-4, atol=1e-5)


def test_wrong_column_order_raises(tmp_path):
    df, _, out = _setup(tmp_path)
    with pytest.raises(ValueError):
        Predictor.load(out).predict(df[FEATS[::-1]])
