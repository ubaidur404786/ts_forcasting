# MIL evidence stability: Spearman and top-k overlap of evidence rankings, clean vs noisy test windows.
# Run: .\.venv\Scripts\python.exe scripts/stability.py [--smoke]  -> artifacts/results/stability_<name>.json
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.faithfulness import test_window_ends  # noqa: E402
from src.explainability.stability import stability_report  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402


def evaluate_bundle(pred: Predictor, raw: pd.DataFrame, cfg: dict) -> dict:
    """Average stability_report over clean test windows (windows with gaps are skipped)."""
    L, feats = pred.schema["lookback"], pred.schema["features"]
    reps = []
    for end in test_window_ends(raw["split"].to_numpy(), L, cfg["n_windows"]):
        w = raw[feats].iloc[end - L:end]
        if w.isna().any().any():
            continue
        reps.append(stability_report(pred.model, pred._to_tensor(w), cfg["sigmas"],
                                     cfg["n_draws"], cfg["top_k"], cfg["seed"]))
    rho = np.array([r["spearman"] for r in reps])  # [windows, sigmas]
    ov = np.array([r["topk"] for r in reps])
    return {"n_windows": len(reps), "sigma": cfg["sigmas"],
            "spearman_mean": np.nanmean(rho, axis=0).tolist(), "spearman_min": np.nanmin(rho, axis=0).tolist(),
            "topk_mean": ov.mean(axis=0).tolist(), "topk_min": ov.min(axis=0).tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stability.yaml")
    ap.add_argument("--smoke", action="store_true", help="3 windows, first model, no file written")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    models = cfg["models"][:1] if args.smoke else cfg["models"]
    if args.smoke:
        cfg = {**cfg, "n_windows": 3, "n_draws": 2}
    for m in models:
        res = evaluate_bundle(Predictor.load(ROOT / m["bundle"]), pd.read_parquet(ROOT / m["data"]), cfg)
        print(f"{m['name']}: {res['n_windows']} windows")
        for i, s in enumerate(res["sigma"]):
            print(f"  sigma {s:<5} spearman {res['spearman_mean'][i]:.3f}  top{cfg['top_k']} {res['topk_mean'][i]:.2f}")
        if args.smoke:
            continue
        out = {"name": m["name"], "bundle": m["bundle"], "created": datetime.now(timezone.utc).isoformat(),
               "settings": {k: cfg[k] for k in ("n_windows", "n_draws", "top_k", "seed")}, **res}
        path = ROOT / "artifacts/results" / f"stability_{m['name']}.json"
        path.write_text(json.dumps(out, indent=2))
        print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
