# Tests for the T12 FastAPI service (uses saved bundle; skips if absent).
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_api.py -q
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import CFG, ROOT, app

BUNDLE = ROOT / CFG["saved_dir"] / CFG["default_model"]
DATA = ROOT / "data" / "processed" / "uci_household_hourly.parquet"
pytestmark = pytest.mark.skipif(not (BUNDLE.exists() and DATA.exists()), reason="bundle/data missing")
client = TestClient(app)


def _rows(n: int) -> tuple[list[dict], list[str]]:
    feats = client.get(f"/models/{CFG['default_model']}/schema").json()["features"]
    df = pd.read_parquet(DATA)[feats].dropna().iloc[:n]
    return df.astype("float64").to_dict("records"), feats


def test_health_and_models():
    assert client.get("/health").json()["status"] == "ok"
    names = [m["name"] for m in client.get("/models").json()]
    assert CFG["default_model"] in names
    assert not any(n.endswith("_smoke") for n in names)


def test_predict_additive_and_shapes():
    rows, feats = _rows(168)
    r = client.post("/predict", json={"rows": rows})
    assert r.status_code == 200, r.text
    body = r.json()
    H = body["horizon"]
    assert len(body["forecast"]) == H
    assert np.array(body["evidence_by_channel"]).shape == (H, len(feats))
    recon = np.array(body["baseline"]) + np.array(body["evidence_by_channel"]).sum(axis=1)
    assert np.allclose(recon, body["forecast"], atol=1e-3)
    assert "not physical root causes" in body["note"]


def test_bad_requests():
    rows, _ = _rows(10)
    assert client.post("/predict", json={"rows": rows}).status_code == 422  # too few rows
    assert client.post("/predict", json={"model": "../secrets", "rows": rows}).status_code == 404
    assert client.post("/predict", json={"model": "forecast_sea_v1_smoke", "rows": rows}).status_code == 404
    assert client.post("/predict", json={"rows": [{"x": 1.0}] * 168}).status_code == 422
