# Evaluate a baseline on the chronological test split; writes artifacts/results/<model>.json.
# Run: .\.venv\Scripts\python.exe scripts/evaluate.py --model seasonal_naive|lightgbm
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "src" imports work when run as a script

from src.data.windowing import make_windows, split_mask  # noqa: E402
from src.evaluation.metrics import all_metrics, mase_scale  # noqa: E402
from src.models import baselines as bl  # noqa: E402


def load(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


def run_seasonal(X, y, tidx, H, seasons, scale) -> dict:
    target = X[:, :, tidx]  # [N, L]
    return {f"season_{s}h": all_metrics(y, bl.seasonal_naive(target, H, s), scale)
            for s in seasons}


def run_lightgbm(X, y, sets, tidx, cfg, scale) -> dict:
    feats = {k: bl.lag_features(X[m], tidx, cfg["target_lags"]) for k, m in sets.items()}
    models = bl.fit_lightgbm(feats["train"], y[sets["train"]], feats["val"], y[sets["val"]], cfg)
    pred = bl.predict_lightgbm(models, feats["test"])
    return {"lightgbm_direct": all_metrics(y[sets["test"]], pred, scale)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["seasonal_naive", "lightgbm"])
    ap.add_argument("--config", default="configs/models/baselines.yaml")
    args = ap.parse_args()

    cfg = load(args.config)
    ds = load(cfg["dataset_config"])
    np.random.seed(load(cfg["training_config"])["training"]["seed"])
    L, H = cfg["forecast"]["lookback"], cfg["forecast"]["horizon"]

    df = pd.read_parquet(ROOT / ds["processed_file"])
    cols = ds["features"] + ds["calendar_features"]
    tidx = cols.index(ds["target"])
    split = df["split"].to_numpy()

    # Unscaled values: baselines and metrics stay in kW.
    X, y, origins = make_windows(df[cols].to_numpy(np.float32), tidx, L, H)
    sets = {k: split_mask(origins, split, H, k) for k in ("train", "val", "test")}
    print("windows:", {k: int(m.sum()) for k, m in sets.items()})

    scale = mase_scale(df.loc[df["split"] == "train", ds["target"]].to_numpy(), cfg["mase_season"])
    if args.model == "seasonal_naive":
        t = sets["test"]
        res = run_seasonal(X[t], y[t], tidx, H, cfg["seasonal_naive"]["seasons"], scale)
    else:
        res = run_lightgbm(X, y, sets, tidx, cfg["lightgbm"], scale)

    out = {"model": args.model, "split": "test", "n_test_windows": int(sets["test"].sum()),
           "units": "kW", "lookback": L, "horizon": H, "results": res}
    path = ROOT / "artifacts/results" / f"{args.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    for name, m in res.items():
        print(f"{name:18s} MAE {m['mae']:.4f}  RMSE {m['rmse']:.4f}  "
              f"MASE {m['mase']:.3f}  sMAPE {m['smape']:.1f}%")
    print("saved", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
