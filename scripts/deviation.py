# T8: forecast residuals on the test split -> MAD-z deviation events, CUSUM alarms, PELT change points.
# Run: .\.venv\Scripts\python.exe scripts/deviation.py [--smoke]  -> artifacts/results/deviation_<name>.json
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.causal.changepoint import pelt_changepoints, segment_table  # noqa: E402
from src.causal.deviation import deviation_frame, group_events  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402


def test_forecasts(pred: Predictor, raw: pd.DataFrame, max_blocks: int | None) -> pd.DataFrame:
    """Back-to-back horizon blocks over the test split; each uses only the lookback before it. Gaps skipped."""
    L, H, feats = pred.schema["lookback"], pred.schema["horizon"], pred.schema["features"]
    target = feats[pred.schema["target_index"]]
    test = (raw["split"] == "test").to_numpy().nonzero()[0]
    parts = []
    for start in range(test[0] + L, test[-1] + 2 - H, H):
        hist, fut = raw[feats].iloc[start - L:start], raw[target].iloc[start:start + H]
        if hist.isna().any().any() or fut.isna().any():
            continue
        parts.append(pd.DataFrame({"actual": fut, "forecast": pred.predict(hist)["forecast"]}))
        if max_blocks and len(parts) >= max_blocks:
            break
    return pd.concat(parts)


def analyse(df: pd.DataFrame, cfg: dict) -> dict:
    """Deviation frame, grouped events and PELT segments on the robust-z residual."""
    dev = deviation_frame(df["actual"], df["forecast"], cfg)
    z_ev = group_events(dev["z_flag"], dev["mad_z"], cfg["event_max_gap"], cfg["event_min_len"])
    cu_ev = group_events(dev["cusum_alarm"], dev["mad_z"], cfg["event_max_gap"], 1)
    bkps = pelt_changepoints(dev["mad_z"].to_numpy(), cfg["pelt_model"], cfg["pelt_penalty"], cfg["pelt_min_size"])
    segs = segment_table(dev["residual"], bkps)
    for t in (z_ev, cu_ev, segs):
        for c in ("start", "end"):
            t[c] = t[c].astype(str)
    return {"n_steps": len(dev), "n_z_flags": int(dev["z_flag"].sum()), "n_cusum_alarms": int(dev["cusum_alarm"].sum()),
            "z_events": z_ev.to_dict("records"), "cusum_events": cu_ev.to_dict("records"),
            "changepoints": segs.to_dict("records")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/deviation.yaml")
    ap.add_argument("--smoke", action="store_true", help="first model, 30 blocks, no file written")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    for m in cfg["models"][:1] if args.smoke else cfg["models"]:
        df = test_forecasts(Predictor.load(ROOT / m["bundle"]), pd.read_parquet(ROOT / m["data"]),
                            30 if args.smoke else None)
        res = analyse(df, cfg)
        print(f"{m['name']}: {res['n_steps']} h, z-flags {res['n_z_flags']}, z-events {len(res['z_events'])}, "
              f"cusum alarms {res['n_cusum_alarms']}, PELT segments {len(res['changepoints'])}")
        if args.smoke:
            continue
        out = {"name": m["name"], "bundle": m["bundle"], "created": datetime.now(timezone.utc).isoformat(),
               "note": "Statistical deviations of actual vs forecast; not physical causes.",
               "settings": {k: v for k, v in cfg.items() if k != "models"}, **res}
        path = ROOT / "artifacts/results" / f"deviation_{m['name']}.json"
        path.write_text(json.dumps(out, indent=2, default=str))
        print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
