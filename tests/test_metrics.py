# Tests for forecast metrics. Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_metrics.py
import numpy as np

from src.evaluation import metrics as M
from src.models.baselines import seasonal_naive


def test_basic_metrics():
    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    p = np.array([[2.0, 2.0], [3.0, 2.0]])
    assert M.mae(y, p) == 0.75
    assert np.isclose(M.rmse(y, p), np.sqrt(5 / 4))
    assert M.smape(y, y) == 0.0
    assert M.smape(np.zeros((1, 2)), np.zeros((1, 2))) == 0.0  # 0/0 safe


def test_mase_scale_and_value():
    train = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 3.0])
    scale = M.mase_scale(train, season=2)               # diffs 0,0,0,2 -> 0.5
    assert scale == 0.5
    assert M.mase(np.ones((1, 2)), np.zeros((1, 2)), scale) == 2.0


def test_seasonal_naive_repeats():
    x = np.arange(6, dtype=float)[None, :]              # [1, L=6]
    assert seasonal_naive(x, horizon=4, season=3).tolist() == [[3, 4, 5, 3]]
