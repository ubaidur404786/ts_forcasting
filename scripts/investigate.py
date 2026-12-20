# T10: investigation reports (JSON + HTML) for the most severe deviation events of each model.
# Run: .\.venv\Scripts\python.exe scripts/investigate.py [--smoke]  -> artifacts/reports/<name>/event_*.{json,html}
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.causal.counterfactual import train_bounds  # noqa: E402
from src.inference.predict import Predictor  # noqa: E402
from src.investigation.report import build_report, render_html  # noqa: E402


def top_events(name: str, n: int) -> list[dict]:
    """Most severe z-events from the T8 deviation file (run scripts/deviation.py first)."""
    path = ROOT / "artifacts/results" / f"deviation_{name}.json"
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(ROOT)}: run scripts/deviation.py first")
    ev = json.loads(path.read_text())["z_events"]
    return sorted(ev, key=lambda e: abs(e["severity"]), reverse=True)[:n]


def run_model(m: dict, cfg: dict, smoke: bool) -> None:
    p = Predictor.load(ROOT / m["bundle"])
    raw = pd.read_parquet(ROOT / m["data"])
    feats = p.schema["features"]
    bounds = train_bounds(raw, feats) if cfg["clip_to_train_range"] else None
    outdir = ROOT / "artifacts/reports" / m["name"]
    for ev in top_events(m["name"], 1 if smoke else cfg["top_events"]):
        start = pd.Timestamp(ev["start"])
        i = raw.index.get_loc(start)
        ghist = raw[feats].iloc[max(0, i - cfg["granger_history"]):i]  # past-only, ends before the event
        rep = build_report(p, raw, start, ev, cfg, bounds, ghist)
        rep["bundle"] = m["bundle"]
        a = rep["agreement_topk"]
        print(f"{m['name']} {start}: top MIL {rep['mil_ranking'][0]['channel']}, top CF "
              f"{rep['counterfactual_ranking'][0]['channel']}, top stat {rep['statistical_ranking'][0]['channel']}, "
              f"overlap MIL/CF {a['mil_vs_counterfactual']:.2f}")
        if smoke:
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        stem = outdir / f"event_{start:%Y%m%d_%H%M}"
        stem.with_suffix(".json").write_text(json.dumps(rep, indent=2, default=str))
        stem.with_suffix(".html").write_text(render_html(rep), encoding="utf-8")
        print("wrote", stem.relative_to(ROOT), "(.json/.html)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/investigation.yaml")
    ap.add_argument("--smoke", action="store_true", help="first model, one event, no files written")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    for m in cfg["models"][:1] if args.smoke else cfg["models"]:
        run_model(m, cfg, args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
