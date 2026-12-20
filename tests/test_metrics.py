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


def test_per_horizon_matches_overall_mae():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=(20, 24)), rng.normal(size=(20, 24))
    per = M.per_horizon(y, p, scale=1.0)
    assert len(per) == 24
    assert np.isclose(np.mean([m["mae"] for m in per]), M.mae(y, p))
    picked = M.at_steps(per, [1, 6, 24, 99])
    assert list(picked) == ["1h", "6h", "24h"] and picked["24h"] == per[23]


def test_compare_filters_by_dataset(tmp_path):
    import importlib.util
    import json
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "compare_results", Path(__file__).resolve().parents[1] / "scripts/compare_results.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = {"mae": 1.0, "rmse": 1.0, "mase": 1.0, "smape": 1.0}
    for name, ds in [("a", "x"), ("b", "y")]:
        (tmp_path / f"{name}.json").write_text(json.dumps({"dataset": ds, "units": "MW", "results": {name: m}}))
    (tmp_path / "old.json").write_text(json.dumps({"units": "kW", "results": {"old": m}}))
    got = mod.load_results("x", tmp_path)
    assert [list(r["results"]) for r in got] == [["a"]]
