# Train Forecast-SEA and save the inference bundle.
# Smoke:  .\.venv\Scripts\python.exe scripts/train.py --config configs/models/forecast_sea.yaml --smoke
# Full:   .\.venv\Scripts\python.exe scripts/train.py --config configs/models/forecast_sea.yaml
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "src" imports work when run as a script

from src.data.windowing import make_windows, split_mask  # noqa: E402
from src.evaluation.metrics import all_metrics, interval_metrics, mase_scale  # noqa: E402
from src.models.forecast_sea import ForecastSEA  # noqa: E402
from src.training.bundle import save_bundle  # noqa: E402
from src.training.trainer import fit, pick_device, predict, predict_quantiles  # noqa: E402


def load(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text())


def scaled_values(df: pd.DataFrame, ds: dict, scaler) -> np.ndarray:
    """Scale measured features with the TRAIN-fitted scaler; calendar columns stay as is."""
    feats = scaler.transform(df[ds["features"]].to_numpy("float64"))
    cal = df[ds["calendar_features"]].to_numpy("float64")
    return np.concatenate([feats, cal], axis=1).astype(np.float32)   # [T, C]


def loaders(X, y, sets, bs) -> dict[str, DataLoader]:
    out = {}
    for k, m in sets.items():
        ds = TensorDataset(torch.from_numpy(X[m]), torch.from_numpy(y[m]))
        out[k] = DataLoader(ds, batch_size=bs, shuffle=(k == "train"), num_workers=0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models/forecast_sea.yaml")
    ap.add_argument("--smoke", action="store_true", help="few batches, 1 epoch, saves to *_smoke")
    args = ap.parse_args()

    cfg = load(args.config)
    ds, tcfg = load(cfg["dataset_config"]), load(cfg["training_config"])["training"]
    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    device = pick_device(tcfg["device"])
    if device.type == "cpu" and not tcfg["allow_cpu_training"] and not args.smoke:
        print("CUDA not available and allow_cpu_training is false: stopping.")
        return 1

    L, H = cfg["forecast"]["lookback"], cfg["forecast"]["horizon"]
    df = pd.read_parquet(ROOT / ds["processed_file"])
    scaler_path = ROOT / ds["processed_file"].replace(".parquet", "_scaler.joblib")
    scaler = joblib.load(scaler_path)
    cols = ds["features"] + ds["calendar_features"]
    tidx = cols.index(ds["target"])

    X, y, origins = make_windows(scaled_values(df, ds, scaler), tidx, L, H)
    split = df["split"].to_numpy()
    sets = {k: split_mask(origins, split, H, k) for k in ("train", "val", "test")}
    print("device:", device, "| windows:", {k: int(m.sum()) for k, m in sets.items()})
    dl = loaders(X, y, sets, tcfg["batch_size"])

    model = ForecastSEA(cfg["model"], len(cols), L, H, tidx)
    print("parameters:", sum(p.numel() for p in model.parameters()))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    smoke_n = tcfg["smoke_test_batches"] if args.smoke else None
    t0 = time.time()
    hist = fit(model, dl["train"], dl["val"], tcfg, device, smoke_n, 1 if args.smoke else None)
    if not np.isfinite(hist["best_val_loss"]):
        print("loss is not finite: stopping (see safe-train skill).")
        return 1

    # Test metrics in the target unit: undo the target scaling (target = scaler column tidx).
    mu, sd = scaler.mean_[tidx], scaler.scale_[tidx]
    pred = predict(model, dl["test"], device).numpy() * sd + mu
    y_test = y[sets["test"]] * sd + mu
    if args.smoke:
        pred, y_test = pred[: smoke_n * tcfg["batch_size"]], y_test[: smoke_n * tcfg["batch_size"]]
    train_target = df.loc[df["split"] == "train", ds["target"]].to_numpy()
    scale = mase_scale(train_target, load("configs/models/baselines.yaml")["mase_season"])
    metrics = {"split": "test", "units": ds["target_unit"], "n_windows": len(y_test), "smoke": args.smoke,
               **all_metrics(y_test, pred, scale)}
    if model.quantiles:  # interval quality on the same test windows, target unit
        qp = predict_quantiles(model, dl["test"], device).numpy()[: len(y_test)] * sd + mu
        metrics["quantiles"] = model.quantiles
        metrics["interval_metrics"] = interval_metrics(y_test, qp, model.quantiles)
        print("interval", metrics["interval_metrics"])
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
    print(f"test MAE {metrics['mae']:.4f}  RMSE {metrics['rmse']:.4f}  MASE {metrics['mase']:.3f}"
          f" | peak VRAM {peak:.2f} GB | {time.time() - t0:.0f}s")

    out = ROOT / (cfg["output"]["save_dir"] + ("_smoke" if args.smoke else ""))
    schema = {"features": cols, "scaled_features": ds["features"], "target": ds["target"],
              "target_index": tidx, "lookback": L, "horizon": H}
    meta = {"dataset": ds["name"], "device": str(device), "torch": torch.__version__,
            "peak_vram_gb": round(peak, 3), "seconds": round(time.time() - t0, 1),
            "training": tcfg, "history": hist}
    save_bundle(out, model, cfg, scaler_path, schema, metrics, meta)
    print("saved", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
