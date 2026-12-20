# T11: monitoring REPLAY over the held-out test split (not live traffic): prediction log, rolling
# metrics, PSI drift vs train, alerts, local registry. Run: .\.venv\Scripts\python.exe scripts/monitor.py [--smoke]
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.inference.predict import Predictor  # noqa: E402
from src.monitoring.alerts import drift_alerts, metric_alerts  # noqa: E402
from src.monitoring.drift import psi_table  # noqa: E402
from src.monitoring.prediction_log import append_prediction, join_actuals, load_log, rolling_metrics  # noqa: E402
from src.monitoring.registry import build_registry  # noqa: E402


def replay(p: Predictor, raw: pd.DataFrame, log_path: Path, bundle: str, every: int, limit: int | None) -> int:
    """Issue a forecast every `every` hours over the test split, using only past rows as input."""
    L, H = p.schema["lookback"], p.schema["horizon"]
    test_pos = [i for i in range(len(raw)) if raw["split"].iat[i] == "test"]
    n = 0
    for i in test_pos[::every]:
        if i < L or i + H > len(raw):
            continue
        try:
            out = p.predict(raw.iloc[i - L:i])  # past-only window
        except ValueError:  # data gap in the window: skip, as a live system would
            continue
        append_prediction(log_path, bundle, raw.index[i], list(raw.index[i:i + H]), out["forecast"])
        n += 1
        if limit and n >= limit:
            break
    return n


def run_model(m: dict, cfg: dict, smoke: bool) -> dict:
    p = Predictor.load(ROOT / m["bundle"])
    raw = pd.read_parquet(ROOT / m["data"])
    outdir = ROOT / "artifacts/monitoring" / m["name"]
    log_path = outdir / "predictions.jsonl"
    if log_path.exists():
        log_path.unlink()  # replay is regenerated from scratch each run
    n = replay(p, raw, log_path, m["bundle"], cfg["issue_every"], 3 if smoke else None)
    joined = join_actuals(load_log(log_path), raw[p.schema["target"]])
    roll = rolling_metrics(joined, cfg["metric_window"]).dropna()
    latest = roll.iloc[-1].to_dict() if len(roll) else {}
    test_mae = json.loads((ROOT / m["bundle"] / "metrics.json").read_text())["mae"]
    feats = p.schema["features"]
    cur = raw[raw["split"] == "test"].iloc[-cfg["drift_window"]:]
    psis = psi_table(raw[raw["split"] == "train"], cur, feats, cfg["psi_bins"], cfg["psi_eps"])
    alerts = metric_alerts(latest, test_mae, cfg["error_ratio_alert"])
    alerts += drift_alerts(psis, cfg["psi_warn"], cfg["psi_alert"])
    summary = {"mode": "replay of held-out test split (not live traffic)", "bundle": m["bundle"],
               "n_issues": n, "test_mae": test_mae, "latest_rolling": latest,
               "drift_window": [str(cur.index[0]), str(cur.index[-1])], "psi": psis, "alerts": alerts,
               "note": "Alerts are informational; no automatic retraining."}
    print(f"{m['name']}: {n} issues, latest rolling MAE {latest.get('mae', float('nan')):.3f} "
          f"(test MAE {test_mae:.3f}), {len(alerts)} alerts")
    if smoke:
        log_path.unlink(missing_ok=True)
        return summary
    roll.to_csv(outdir / "rolling_metrics.csv")
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/monitoring.yaml")
    ap.add_argument("--smoke", action="store_true", help="first model, 3 issues, no files kept")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    for m in cfg["models"][:1] if args.smoke else cfg["models"]:
        run_model(m, cfg, args.smoke)
    if not args.smoke:
        reg = build_registry(ROOT / "models/saved")
        (ROOT / "artifacts/monitoring/registry.json").write_text(json.dumps(reg, indent=2))
        print(f"registry: {len(reg)} bundles -> artifacts/monitoring/registry.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
