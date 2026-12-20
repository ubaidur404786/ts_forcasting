# T9: counterfactual sensitivity of the forecast to each channel under several replacement strategies.
# Run: .\.venv\Scripts\python.exe scripts/counterfactual.py [--smoke]  -> artifacts/results/counterfactual_<name>.json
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
from src.causal.counterfactual import counterfactual, train_bounds  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402


def window_deltas(p: Predictor, win: pd.DataFrame, cfg: dict, bounds: dict | None) -> dict:
    """{strategy: {channel: mean |delta| kW}} for one window, plus clipped-value counts."""
    L, n = p.schema["lookback"], cfg["replace_last"]
    out, clipped = {}, {}
    for s in cfg["strategies"]:
        out[s], clipped[s] = {}, 0
        for col in p.schema["features"]:
            r = counterfactual(p, win, col, L - n, L, strategy=s, bounds=bounds[col] if bounds else None,
                               period=cfg["period"], rolling=cfg["rolling"])
            out[s][col] = float(np.abs(r["delta"]).mean())
            clipped[s] += r["n_clipped"]
    return {"sens": out, "clipped": clipped}


def topk_overlap(a: pd.Series, b: pd.Series, k: int) -> float:
    """Share of the top-k channels two strategies agree on."""
    return len(set(a.nlargest(k).index) & set(b.nlargest(k).index)) / k


def evaluate(p: Predictor, raw: pd.DataFrame, cfg: dict) -> dict:
    """Average channel sensitivity per strategy over clean test windows (windows with NaN skipped)."""
    L, feats = p.schema["lookback"], p.schema["features"]
    bounds = train_bounds(raw, feats) if cfg["clip_to_train_range"] else None
    sens, clipped = [], {s: 0 for s in cfg["strategies"]}
    for end in test_window_ends(raw["split"].to_numpy(), L, cfg["n_windows"]):
        win = raw[feats].iloc[end - L:end]
        if win.isna().any().any():
            continue
        r = window_deltas(p, win, cfg, bounds)
        sens.append(pd.DataFrame(r["sens"]))  # [channels, strategies]
        for s, c in r["clipped"].items():
            clipped[s] += c
    mean = sum(sens) / len(sens)
    strat, k = cfg["strategies"], min(cfg["top_k"], len(feats))
    overlap = {f"{a}|{b}": topk_overlap(mean[a], mean[b], k) for i, a in enumerate(strat) for b in strat[i + 1:]}
    spear = mean.rank().corr(method="pearson").round(3).to_dict()
    return {"n_windows": len(sens), "sensitivity_kw": mean.round(4).to_dict(), "n_clipped": clipped,
            f"top{k}_overlap": overlap, "spearman": spear}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/counterfactual.yaml")
    ap.add_argument("--smoke", action="store_true", help="2 windows, first model, no file written")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    models = cfg["models"][:1] if args.smoke else cfg["models"]
    if args.smoke:
        cfg = {**cfg, "n_windows": 2}
    for m in models:
        res = evaluate(Predictor.load(ROOT / m["bundle"]), pd.read_parquet(ROOT / m["data"]), cfg)
        print(f"{m['name']}: {res['n_windows']} windows, clipped {res['n_clipped']}")
        print(pd.DataFrame(res["sensitivity_kw"]).round(3).head(8).to_string())
        print({k: v for k, v in res.items() if k.startswith("top")})
        if args.smoke:
            continue
        out = {"name": m["name"], "bundle": m["bundle"], "created": datetime.now(timezone.utc).isoformat(),
               "label": "counterfactual sensitivity (model response to input replacement), not a physical cause",
               "settings": {k: v for k, v in cfg.items() if k != "models"}, **res}
        path = ROOT / "artifacts/results" / f"counterfactual_{m['name']}.json"
        path.write_text(json.dumps(out, indent=2))
        print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
