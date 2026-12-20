# FastAPI service: forecasts + MIL evidence from saved bundles, using the same Predictor as the dashboard.
# Run: .\.venv\Scripts\uvicorn.exe api.main:app --port 8000   (docs at http://127.0.0.1:8000/docs)
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference.predict import Predictor
from src.monitoring.registry import bundle_entry

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "api.yaml").read_text())
EVIDENCE_NOTE = "Evidence = model-attributed drivers (MIL), not physical root causes."

app = FastAPI(title="Forecast-SEA API", version="1.0")
_cache: dict[str, Predictor] = {}


class PredictRequest(BaseModel):
    model: str = CFG["default_model"]
    rows: list[dict[str, float | None]] = Field(..., description="Oldest first; at least `lookback` rows.")
    timestamps: list[str] | None = None


def _bundle_dir(name: str) -> Path:
    """Only complete, non-smoke forecast_sea bundles are servable (no path tricks)."""
    d = ROOT / CFG["saved_dir"] / name
    if "/" in name or "\\" in name or not name.startswith(CFG["model_prefix"]) or not d.is_dir():
        raise HTTPException(404, f"Unknown model '{name}'")
    entry = bundle_entry(d)
    if not entry["complete"] or entry["smoke"]:
        raise HTTPException(404, f"Model '{name}' is incomplete or a smoke bundle")
    return d


def get_predictor(name: str) -> Predictor:
    if name not in _cache:
        _cache[name] = Predictor.load(_bundle_dir(name))
    return _cache[name]


def _top_drivers(evidence: np.ndarray, features: list[str], k: int) -> list[dict]:
    """Rank channels by total |evidence| over horizon and patches. evidence: [H, C, M]."""
    per_channel = evidence.sum(axis=2)  # [H, C]
    score = np.abs(per_channel).sum(axis=0)  # [C]
    order = np.argsort(-score)[:k]
    return [{"feature": features[i], "abs_contribution": float(score[i]),
             "net_contribution": float(per_channel[:, i].sum())} for i in order]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "loaded_models": sorted(_cache)}


@app.get("/models")
def models() -> list[dict]:
    out = []
    for d in sorted((ROOT / CFG["saved_dir"]).iterdir()):
        if d.is_dir() and d.name.startswith(CFG["model_prefix"]):
            e = bundle_entry(d)
            if e["complete"] and not e["smoke"]:
                out.append({"name": e["name"], "dataset": e["dataset"], "metrics": e["metrics"]})
    return out


@app.get("/models/{name}/schema")
def schema(name: str) -> dict:
    return get_predictor(name).schema


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    if len(req.rows) > CFG["max_rows"]:
        raise HTTPException(413, f"At most {CFG['max_rows']} rows")
    p = get_predictor(req.model)
    feats = p.schema["features"]
    df = pd.DataFrame(req.rows)
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise HTTPException(422, f"Missing features: {missing}")
    try:
        out = p.predict(df[feats].astype("float64"))
    except ValueError as e:  # too few rows / NaN window
        raise HTTPException(422, str(e)) from e
    ev = out["evidence"]  # [H, C, M]
    return {
        "model": req.model,
        "last_input_timestamp": req.timestamps[-1] if req.timestamps else None,
        "horizon": p.schema["horizon"],
        "target": p.schema["target"],
        "forecast": out["forecast"].tolist(),
        "baseline": out["baseline"].tolist(),
        "evidence_by_channel": ev.sum(axis=2).tolist(),  # [H, C]
        "channels": feats,
        "top_drivers": _top_drivers(ev, feats, CFG["top_k"]),
        "additivity_max_abs_error": float(np.abs(out["forecast"] - out["baseline"] - ev.sum(axis=(1, 2))).max()),
        "note": EVIDENCE_NOTE,
    }
