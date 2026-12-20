# Load a saved model bundle and forecast without any training code.
# Run: .\.venv\Scripts\python.exe -m src.inference.predict --model forecast_sea_v1
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.forecast_sea import ForecastSEA

ROOT = Path(__file__).resolve().parents[2]


class Predictor:
    """Saved bundle -> forecast in original units (kW) + MIL evidence."""

    def __init__(self, model: ForecastSEA, scaler, schema: dict):
        self.model = model.eval()
        self.scaler = scaler
        self.schema = schema

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text())
        schema = json.loads((path / "feature_schema.json").read_text())
        model = ForecastSEA(cfg["model"], len(schema["features"]), schema["lookback"],
                            schema["horizon"], schema["target_index"])
        # weights_only=True: never unpickle arbitrary code from a weights file.
        state = torch.load(path / "model_weights.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return cls(model, joblib.load(path / "scaler.joblib"), schema)

    def _check_columns(self, df: pd.DataFrame) -> None:
        """Feature order must match training exactly, or channels get mixed up."""
        expected = self.schema["features"]
        if list(df.columns[: len(expected)]) != expected:
            raise ValueError(f"Columns must be (in order) {expected}, got {list(df.columns)}")

    def _to_tensor(self, df: pd.DataFrame) -> torch.Tensor:
        """Last `lookback` rows -> scaled tensor [1, L, C]."""
        L = self.schema["lookback"]
        if len(df) < L:
            raise ValueError(f"Need at least {L} rows, got {len(df)}")
        window = df.iloc[-L:]
        if window[self.schema["features"]].isna().any().any():
            raise ValueError("Input window contains NaN (data gap); pick a complete window.")
        scaled = self.scaler.transform(window[self.schema["scaled_features"]].to_numpy("float64"))
        cal = window[self.schema["features"][len(self.schema["scaled_features"]):]].to_numpy("float64")
        x = np.concatenate([scaled, cal], axis=1).astype("float32")
        return torch.from_numpy(x).unsqueeze(0)  # [1, L, C]

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Forecast the next `horizon` steps. Evidence is scaled to kW so the sum still holds."""
        self._check_columns(df)
        out = self.model(self._to_tensor(df))
        t = self.schema["target_index"]
        mu, sd = self.scaler.mean_[t], self.scaler.scale_[t]
        # forecast = baseline + sum(evidence) in scaled units, so in kW:
        # forecast_kW = (baseline*sd + mu) + sum(evidence*sd)
        return {
            "forecast": out["forecast"][0].numpy() * sd + mu,  # [H]
            "baseline": out["baseline"][0].numpy() * sd + mu,  # [H]
            "evidence": out["evidence"][0].numpy() * sd,  # [H, C, M] model-attributed drivers, not root causes
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="forecast_sea_v1")
    ap.add_argument("--data", default="data/processed/uci_household_hourly.parquet")
    args = ap.parse_args()
    pred = Predictor.load(ROOT / "models" / "saved" / args.model)
    df = pd.read_parquet(ROOT / args.data)[pred.schema["features"]]
    # Use the latest window with no gaps (the dataset has a few missing hours).
    ok = df.notna().all(axis=1).to_numpy()
    L = pred.schema["lookback"]
    end = max(i for i in range(L, len(df) + 1) if ok[i - L:i].all())
    print(f"Window ends at {df.index[end - 1]}")
    res = pred.predict(df.iloc[:end])
    print(f"Next {len(res['forecast'])} hours (kW):")
    print(np.round(res["forecast"], 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
