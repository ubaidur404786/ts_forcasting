# Evaluate a model on a dataset's chronological test split, overall and per forecast step.
# Writes artifacts/results/<model>_<dataset>.json. Run:
#   .\.venv\Scripts\python.exe scripts/evaluate.py --model seasonal_naive|lightgbm --dataset force_rte
#   .\.venv\Scripts\python.exe scripts/evaluate.py --model forecast_sea --bundle models/saved/forecast_sea_rte_v1
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "src" imports work when run as a script

from src.data.windowing import make_windows, split_mask  # noqa: E402
from src.evaluation.metrics import all_metrics, at_steps, mase_scale, per_horizon  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402
from src.models import baselines as bl  # noqa: E402


def load(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


def score(y, pred, scale, steps) -> dict:
    """Overall metrics plus per-step metrics, highlighted at `steps` hours ahead."""
    per = per_horizon(y, pred, scale)
    return {**all_metrics(y, pred, scale), "at_steps": at_steps(per, steps), "per_horizon": per}


def run_seasonal(X, y, tidx, H, seasons, scale, steps) -> dict:
    target = X[:, :, tidx]  # [N, L]
    return {f"season_{s}h": score(y, bl.seasonal_naive(target, H, s), scale, steps) for s in seasons}


def run_lightgbm(X, y, sets, tidx, cfg, scale, steps) -> dict:
    feats = {k: bl.lag_features(X[m], tidx, cfg["target_lags"]) for k, m in sets.items()}
    models = bl.fit_lightgbm(feats["train"], y[sets["train"]], feats["val"], y[sets["val"]], cfg)
    pred = bl.predict_lightgbm(models, feats["test"])
    return {"lightgbm_direct": score(y[sets["test"]], pred, scale, steps)}


@torch.no_grad()
def run_bundle(pr: Predictor, X, y, scale, steps, batch: int) -> dict:
    """Saved Forecast-SEA bundle on unscaled windows X [N, L, C]; scaling done like Predictor."""
    n_sc = len(pr.schema["scaled_features"])
    N, L, C = X.shape
    sc = pr.scaler.transform(X[:, :, :n_sc].reshape(-1, n_sc).astype("float64")).reshape(N, L, n_sc)
    xs = np.concatenate([sc, X[:, :, n_sc:]], axis=2).astype("float32")
    t = pr.schema["target_index"]
    mu, sd = pr.scaler.mean_[t], pr.scaler.scale_[t]
    preds = [pr.model(torch.from_numpy(xs[i:i + batch]))["forecast"].numpy() for i in range(0, N, batch)]
    return {"forecast_sea": score(y, np.concatenate(preds) * sd + mu, scale, steps)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["seasonal_naive", "lightgbm", "forecast_sea"])
    ap.add_argument("--dataset", default=None, help="dataset name; default from the config / bundle")
    ap.add_argument("--bundle", default=None, help="saved bundle dir (forecast_sea only)")
    ap.add_argument("--config", default="configs/models/baselines.yaml")
    args = ap.parse_args()

    cfg = load(args.config)
    bundle_cfg = None
    if args.model == "forecast_sea":
        if not args.bundle:
            ap.error("--bundle is required for forecast_sea")
        bundle_cfg = json.loads((ROOT / args.bundle / "config.json").read_text())
    ds_path = (f"configs/datasets/{args.dataset}.yaml" if args.dataset
               else bundle_cfg["dataset_config"] if bundle_cfg else cfg["dataset_config"])
    ds = load(ds_path)
    np.random.seed(load(cfg["training_config"])["training"]["seed"])
    L, H, steps = cfg["forecast"]["lookback"], cfg["forecast"]["horizon"], cfg["report_steps"]

    df = pd.read_parquet(ROOT / ds["processed_file"])
    cols = ds["features"] + ds["calendar_features"]
    tidx = cols.index(ds["target"])
    split = df["split"].to_numpy()

    # Unscaled values: metrics stay in the dataset's target unit.
    X, y, origins = make_windows(df[cols].to_numpy(np.float32), tidx, L, H)
    sets = {k: split_mask(origins, split, H, k) for k in ("train", "val", "test")}
    print("dataset:", ds["name"], "| windows:", {k: int(m.sum()) for k, m in sets.items()})

    scale = mase_scale(df.loc[df["split"] == "train", ds["target"]].to_numpy(), cfg["mase_season"])
    t = sets["test"]
    if args.model == "seasonal_naive":
        res = run_seasonal(X[t], y[t], tidx, H, cfg["seasonal_naive"]["seasons"], scale, steps)
    elif args.model == "lightgbm":
        res = run_lightgbm(X, y, sets, tidx, cfg["lightgbm"], scale, steps)
    else:
        pr = Predictor.load(ROOT / args.bundle)
        if pr.schema["features"] != cols:
            raise SystemExit(f"bundle features {pr.schema['features']} do not match dataset {ds['name']}")
        res = run_bundle(pr, X[t], y[t], scale, steps, cfg["eval_batch_size"])

    out = {"model": args.model, "dataset": ds["name"], "bundle": args.bundle, "split": "test",
           "n_test_windows": int(t.sum()), "units": ds["target_unit"], "lookback": L, "horizon": H,
           "created": datetime.now().isoformat(timespec="seconds"), "results": res}
    path = ROOT / "artifacts/results" / f"{args.model}_{ds['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    for name, m in res.items():
        hs = "  ".join(f"{k} {v['mae']:.3f}" for k, v in m["at_steps"].items())
        print(f"{name:18s} MAE {m['mae']:.4f}  RMSE {m['rmse']:.4f}  MASE {m['mase']:.3f}"
              f"  sMAPE {m['smape']:.2f}% | MAE by step: {hs}")
    print("saved", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
