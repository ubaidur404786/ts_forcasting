# MIL evidence faithfulness: mask top-evidence input segments vs random segments on test windows.
# Run: .\.venv\Scripts\python.exe scripts/faithfulness.py [--smoke]  -> artifacts/results/faithfulness_<dataset>.json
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

from src.explainability.faithfulness import faithfulness_report  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402


def test_window_ends(split: np.ndarray, lookback: int, n: int) -> np.ndarray:
    """Evenly spaced window ends whose whole lookback lies inside the test split."""
    test = np.nonzero(split == "test")[0]
    return np.unique(np.linspace(test[0] + lookback, test[-1] + 1, n).astype(int))


def evaluate_bundle(pred: Predictor, raw: pd.DataFrame, cfg: dict) -> dict:
    """Run faithfulness_report on each clean test window; summarise ratio = MIL area / random area."""
    L, feats = pred.schema["lookback"], pred.schema["features"]
    rows = []
    for end in test_window_ends(raw["split"].to_numpy(), L, cfg["n_windows"]):
        w = raw[feats].iloc[end - L:end]
        if w.isna().any().any():
            continue  # skip windows with gaps rather than impute
        r = faithfulness_report(pred.model, pred._to_tensor(w), pred.predict(w)["evidence"],
                                steps=cfg["steps"], n_random=cfg["n_random"], seed=cfg["seed"])
        rows.append({"window_end": str(raw.index[end - 1]), **{k: _py(v) for k, v in r.items()}})
    ratios = np.array([r["ratio"] for r in rows])
    return {"n_windows": len(rows), "ratio_mean": float(ratios.mean()),
            "ratio_median": float(np.median(ratios)), "ratio_min": float(ratios.min()),
            "ratio_max": float(ratios.max()), "share_better_than_random": float((ratios > 1).mean()),
            "windows": rows}


def _py(v):
    return v.tolist() if isinstance(v, np.ndarray) else float(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/faithfulness.yaml")
    ap.add_argument("--smoke", action="store_true", help="3 windows, first model, no file written")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    models = cfg["models"][:1] if args.smoke else cfg["models"]
    if args.smoke:
        cfg = {**cfg, "n_windows": 3, "n_random": 2}
    for m in models:
        res = evaluate_bundle(Predictor.load(ROOT / m["bundle"]), pd.read_parquet(ROOT / m["data"]), cfg)
        print(f"{m['dataset']}: {res['n_windows']} windows, ratio mean {res['ratio_mean']:.2f} "
              f"(min {res['ratio_min']:.2f}, max {res['ratio_max']:.2f}), "
              f"better than random in {res['share_better_than_random']:.0%}")
        if args.smoke:
            continue
        out = {"dataset": m["dataset"], "bundle": m["bundle"], "created": datetime.now(timezone.utc).isoformat(),
               "settings": {k: cfg[k] for k in ("n_windows", "steps", "n_random", "seed")}, **res}
        path = ROOT / "artifacts/results" / f"faithfulness_{m.get('name', m['dataset'])}.json"
        path.write_text(json.dumps(out, indent=2))
        print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
