# Validate an existing processed dataset and save a JSON report (no data is changed).
# Run: .\.venv\Scripts\python.exe scripts/validate_data.py --dataset uci_household
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.validation import validate_frame  # noqa: E402


def save_report(report: dict, dataset: str, stage: str, cfg: dict) -> Path:
    """Write artifacts/reports/data_validation_<dataset>_<stage>.json."""
    out = ROOT / cfg["report_dir"] / f"data_validation_{dataset}_{stage}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dataset": dataset, "stage": stage, **report}, indent=2))
    return out


def print_report(report: dict) -> None:
    """Short console summary."""
    print(f"Rows {report['rows']:,}  {report['start']} -> {report['end']}")
    print(f"Errors {report['n_errors']}  Warnings {report['n_warnings']}")
    for i in report["issues"]:
        print(f"  [{i['severity']}] {i['check']}: {i['message']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uci_household")
    args = ap.parse_args()
    ds = yaml.safe_load((ROOT / f"configs/datasets/{args.dataset}.yaml").read_text())
    cfg = yaml.safe_load((ROOT / "configs/validation.yaml").read_text())
    df = pd.read_parquet(ROOT / ds["processed_file"])
    report = validate_frame(df, ds["features"], cfg)
    print_report(report)
    print(f"Saved {save_report(report, args.dataset, 'processed', cfg).relative_to(ROOT)}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
