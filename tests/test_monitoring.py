# Tests for src/monitoring (T11): log round-trip, rolling metrics, PSI, alerts, registry.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_monitoring.py -q
import json

import numpy as np
import pandas as pd

from src.monitoring.alerts import drift_alerts, metric_alerts
from src.monitoring.drift import psi
from src.monitoring.prediction_log import append_prediction, join_actuals, load_log, rolling_metrics
from src.monitoring.registry import build_registry


def test_log_and_rolling_metrics(tmp_path):
    idx = pd.date_range("2020-01-01", periods=48, freq="h")
    actual = pd.Series(np.arange(48.0), index=idx)
    log = tmp_path / "p.jsonl"
    append_prediction(log, "b", idx[0], list(idx[:24]), np.arange(24.0) + 1)  # error 1 everywhere
    append_prediction(log, "b", idx[24], list(idx[24:48]), np.arange(24.0, 48.0) + 3)  # error 3
    append_prediction(log, "b", idx[47], [idx[47] + pd.Timedelta("1h")], np.array([0.0]))  # no actual yet
    j = join_actuals(load_log(log), actual)
    assert len(j) == 48  # future row dropped
    r = rolling_metrics(j, "7D")
    assert np.isclose(r["mae"].iloc[0], 1.0) and np.isclose(r["mae"].iloc[-1], 2.0)
    assert np.isclose(r["rmse"].iloc[-1], np.sqrt(5.0))


def test_psi_behaviour():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    assert psi(ref, rng.normal(size=5000), 10, 1e-4) < 0.02
    assert psi(ref, rng.normal(2.0, 1.0, size=5000), 10, 1e-4) > 0.25
    assert np.isnan(psi(np.ones(100), rng.normal(size=100), 10, 1e-4))


def test_alerts():
    assert metric_alerts({"mae": 1.0}, 0.5, 1.5)[0]["kind"] == "error"
    assert metric_alerts({"mae": 0.6}, 0.5, 1.5) == []
    a = drift_alerts({"x": 0.3, "y": 0.15, "z": 0.01, "w": float("nan")}, 0.1, 0.25)
    assert [(d["feature"], d["level"]) for d in a] == [("x", "alert"), ("y", "warning")]


def test_registry(tmp_path):
    full = tmp_path / "m_v1"
    full.mkdir()
    for f in ["model_weights.pt", "config.json", "scaler.joblib", "feature_schema.json"]:
        (full / f).write_text("x")
    (full / "metrics.json").write_text(json.dumps({"mae": 0.4}))
    (tmp_path / "m_v1_smoke").mkdir()
    reg = build_registry(tmp_path)
    assert reg[0]["complete"] and reg[0]["metrics"]["mae"] == 0.4 and not reg[0]["smoke"]
    assert not reg[1]["complete"] and reg[1]["smoke"] and reg[1]["metrics"] is None
