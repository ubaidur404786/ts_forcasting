# Local model registry: a JSON index of saved bundles built from files that already exist on disk.
# Nothing is invented: missing metrics stay null.
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

REQUIRED = ["model_weights.pt", "config.json", "scaler.joblib", "feature_schema.json", "metrics.json"]


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _mtime(path: Path) -> str | None:
    """File modification time (ISO): the bundle has no explicit creation timestamp."""
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds") if path.exists() else None


def bundle_entry(d: Path) -> dict:
    """One registry row: name, completeness, metrics and training metadata as saved."""
    meta = _read(d / "training_metadata.json") or {}
    return {
        "name": d.name,
        "path": d.as_posix(),
        "complete": all((d / f).exists() for f in REQUIRED),
        "smoke": d.name.endswith("_smoke"),
        "metrics": _read(d / "metrics.json"),
        "dataset": meta.get("dataset"),
        "weights_modified": _mtime(d / "model_weights.pt"),
    }


def build_registry(saved_dir: Path) -> list[dict]:
    """Scan models/saved/* (directories only), sorted by name."""
    return [bundle_entry(d) for d in sorted(saved_dir.iterdir()) if d.is_dir()]
