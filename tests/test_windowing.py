# Tests for sliding windows. Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_windowing.py
import numpy as np

from src.data.windowing import make_windows, split_mask


def test_shapes_and_values():
    vals = np.arange(20, dtype=np.float32).reshape(10, 2)  # [T=10, C=2]
    X, y, origins = make_windows(vals, target_idx=0, lookback=3, horizon=2)
    assert X.shape == (6, 3, 2) and y.shape == (6, 2)
    assert origins[0] == 3
    assert np.array_equal(y[0], vals[3:5, 0])        # targets follow inputs
    assert np.array_equal(X[0], vals[0:3])


def test_nan_windows_skipped():
    vals = np.arange(10, dtype=np.float32).reshape(10, 1)
    vals[5] = np.nan
    X, y, origins = make_windows(vals, 0, lookback=2, horizon=1)
    assert not np.isnan(X).any() and not np.isnan(y).any()
    assert origins.tolist() == [2, 3, 4, 8, 9]  # 8 windows, 3 touch row 5


def test_split_mask_no_cross_boundary():
    split = np.array(["train"] * 6 + ["test"] * 4)
    origins = np.array([4, 5, 6])
    assert split_mask(origins, split, horizon=2, name="test").tolist() == [False, False, True]
    assert split_mask(origins, split, horizon=2, name="train").tolist() == [True, False, False]
