# Save the 7-file inference bundle so inference/dashboard never need training code.
# Files: model_weights.pt, config.json, scaler.joblib, feature_schema.json,
#        metrics.json, training_metadata.json, README.md
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

BUNDLE_FILES = ["model_weights.pt", "config.json", "scaler.joblib", "feature_schema.json",
                "metrics.json", "training_metadata.json", "README.md"]


def _dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def save_bundle(out_dir: Path, model: torch.nn.Module, config: dict, scaler_path: Path,
                schema: dict, metrics: dict, metadata: dict) -> Path:
    """Write all bundle files into `out_dir` (created if needed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # state_dict only (plain tensors) so it loads with torch.load(weights_only=True).
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / "model_weights.pt")
    _dump(out_dir / "config.json", config)
    shutil.copy(scaler_path, out_dir / "scaler.joblib")
    _dump(out_dir / "feature_schema.json", schema)
    _dump(out_dir / "metrics.json", metrics)
    _dump(out_dir / "training_metadata.json", metadata)
    units = metrics.get("units", "target units")
    name = config["model"].get("name", "forecast_sea")
    if name == "forecast_sea":
        how = ("Rebuild `ForecastSEA(config['model'], ...)` using `feature_schema.json`.\n"
               "Forecast = baseline + sum of MIL evidence. Evidence is a model-attributed driver,\n"
               "not a root cause.\n")
    else:  # neural baseline: accuracy benchmark only, no evidence
        how = ("Neural baseline: rebuild with `src.models.baselines_nn.build_nn_baseline`.\n"
               "It gives no MIL evidence; it is only an accuracy benchmark.\n")
    (out_dir / "README.md").write_text(
        f"# {name} saved bundle\n\n"
        "Load with `torch.load('model_weights.pt', weights_only=True)`.\n" + how +
        "Inputs are scaled with `scaler.joblib` (fitted on the train split only).\n"
        f"Metrics in `metrics.json` are on the chronological test split ({units}).\n")
    return out_dir
