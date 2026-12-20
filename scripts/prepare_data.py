# Build a processed hourly dataset + train-only scaler.
# Run: .\.venv\Scripts\python.exe scripts/prepare_data.py [--dataset force_rte]
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import json

import joblib
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "src" imports work when run as a script

from src.data.loaders.uci import load_uci_raw  # noqa: E402
from src.data.loaders.force import load_force  # noqa: E402
from src.data import preprocessing as prep  # noqa: E402
from src.data.validation import validate_frame  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uci_household")
    args = ap.parse_args()
    ds = yaml.safe_load((ROOT / f"configs/datasets/{args.dataset}.yaml").read_text())
    tr = yaml.safe_load((ROOT / "configs/training/default.yaml").read_text())

    if args.dataset == "force_rte":
        hourly = load_force(ROOT / ds["raw_dir"], ds)  # already hourly, local tz kept
    else:
        raw_path = ROOT / ds["raw_dir"] / ds["raw_file"]
        if not raw_path.exists():
            print(f"Missing {raw_path}. Run scripts/download_data.py first.")
            return 1
        print("Reading raw minute data (chunked)...")
        minute = load_uci_raw(raw_path, ds["parsing"], ds["features"])
        print(f"  minute rows: {len(minute):,}")
        hourly = prep.resample_hourly(minute, ds["resample"]["max_missing_fraction"])
        del minute  # free RAM
    nan_before = hourly.isna().any(axis=1).mean() * 100
    hourly = prep.fill_short_gaps(hourly, ds["missing_values"]["max_gap_hours"])
    hourly = prep.add_calendar_features(hourly)
    hourly["split"] = prep.chronological_split(hourly, tr["splits"])

    # Validate before saving: errors (duplicates, inf, constants, bad grid) stop here.
    vcfg = yaml.safe_load((ROOT / "configs/validation.yaml").read_text())
    report = validate_frame(hourly, ds["features"], vcfg)
    rep_path = ROOT / vcfg["report_dir"] / f"data_validation_{args.dataset}_prepare.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps({"dataset": args.dataset, "stage": "prepare", **report}, indent=2))
    for i in report["issues"]:
        print(f"  [{i['severity']}] {i['check']}: {i['message']}")
    if not report["ok"]:
        print(f"Validation failed, nothing saved. See {rep_path.relative_to(ROOT)}")
        return 1

    # Scaler: measured features only (calendar features are already in [-1, 1]).
    scaler = prep.fit_scaler(hourly[hourly["split"] == "train"], ds["features"])

    out = ROOT / ds["processed_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(out)  # unscaled values; scaling happens at window time
    scaler_path = out.with_name(out.stem + "_scaler.joblib")
    joblib.dump(scaler, scaler_path)

    nan_after = hourly[ds["features"]].isna().any(axis=1).mean() * 100
    print(f"Rows       : {len(hourly):,} hourly")
    print(f"Date range : {hourly.index.min()} -> {hourly.index.max()}")
    print(f"NaN rows   : {nan_before:.2f}% before gap fill, {nan_after:.2f}% after")
    print(f"Splits     : {hourly['split'].value_counts().to_dict()}")
    print(f"Saved      : {out.relative_to(ROOT)}, {scaler_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
