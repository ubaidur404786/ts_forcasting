# Print one table of test metrics for a single dataset (results from other datasets are never mixed in).
# Run: .\.venv\Scripts\python.exe scripts/compare_results.py --dataset force_rte
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_results(dataset: str, folder: Path) -> list[dict]:
    """All result JSONs whose `dataset` key equals `dataset` (untagged old files are skipped)."""
    out = []
    for p in sorted(folder.glob("*.json")):
        data = json.loads(p.read_text())
        if data.get("dataset") == dataset and "results" in data and "units" in data:
            out.append(data)
    return out


def rows(results: list[dict]) -> list[tuple]:
    table = []
    for r in results:
        for name, m in r["results"].items():
            mae_at = {k: v["mae"] for k, v in m.get("at_steps", {}).items()}
            table.append((name, m["mae"], m["rmse"], m["mase"], m["smape"], mae_at, r["units"]))
    return sorted(table, key=lambda t: t[1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    table = rows(load_results(args.dataset, ROOT / "artifacts/results"))
    if not table:
        print("no tagged results for", args.dataset)
        return 1
    print(f"{args.dataset} test set (units: {table[0][6]}), sorted by MAE")
    for name, mae, rmse, mase, smape, at, _ in table:
        hs = "  ".join(f"{k} {v:.3f}" for k, v in at.items())
        print(f"{name:18s} MAE {mae:10.3f} RMSE {rmse:10.3f} MASE {mase:.3f} sMAPE {smape:6.2f}% | {hs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
