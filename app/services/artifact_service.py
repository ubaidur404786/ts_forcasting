# Read-only access to saved artifacts (reports, counterfactual, monitoring, registry) for the dashboard.
# Pure Python (no Streamlit) so it is unit-tested; every loader returns None/[] when a file is missing.
from __future__ import annotations

import json
import platform
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"


def _json(path: Path) -> dict | list | None:
    """Parsed JSON, or None if the file is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def report_datasets(art: Path = ART) -> list[str]:
    """Datasets that have at least one investigation report (artifacts/reports/<dataset>/event_*.json)."""
    d = art / "reports"
    return sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob("event_*.json"))) if d.exists() else []


def list_reports(dataset: str, art: Path = ART) -> pd.DataFrame:
    """One row per saved report: id, start, end, severity, direction. Empty frame if none."""
    rows = []
    for f in sorted((art / "reports" / dataset).glob("event_*.json")):
        r = _json(f)
        if not r or "event" not in r:
            continue
        e = r["event"]
        rows.append({"id": f.stem, "start": e.get("start"), "end": e.get("end"),
                     "severity": e.get("severity"), "direction": e.get("direction")})
    return pd.DataFrame(rows, columns=["id", "start", "end", "severity", "direction"])


def load_report(dataset: str, report_id: str, art: Path = ART) -> dict | None:
    """Full report JSON (ids are taken from list_reports, never from free text)."""
    if "/" in report_id or "\\" in report_id or ".." in report_id:
        return None
    return _json(art / "reports" / dataset / f"{report_id}.json")


def counterfactual_datasets(art: Path = ART) -> list[str]:
    """Datasets with a saved counterfactual summary (artifacts/results/counterfactual_<dataset>.json)."""
    return sorted(p.stem.removeprefix("counterfactual_") for p in (art / "results").glob("counterfactual_*.json"))


def sensitivity_table(dataset: str, art: Path = ART) -> tuple[pd.DataFrame, dict] | None:
    """Saved mean |delta forecast| per channel (rows) x strategy (cols), plus the raw JSON."""
    r = _json(art / "results" / f"counterfactual_{dataset}.json")
    if not r or "sensitivity_kw" not in r:
        return None
    return pd.DataFrame(r["sensitivity_kw"]), r


def monitoring_datasets(art: Path = ART) -> list[str]:
    """Datasets with a monitoring replay summary."""
    d = art / "monitoring"
    return sorted(p.name for p in d.iterdir() if (p / "summary.json").exists()) if d.exists() else []


def load_monitoring(dataset: str, art: Path = ART) -> tuple[dict, pd.DataFrame | None] | None:
    """(summary.json, rolling_metrics.csv or None) for one dataset, or None if no summary."""
    d = art / "monitoring" / dataset
    s = _json(d / "summary.json")
    if s is None:
        return None
    csv = d / "rolling_metrics.csv"
    roll = pd.read_csv(csv, parse_dates=["origin"]) if csv.exists() else None
    return s, roll


def load_registry(art: Path = ART) -> pd.DataFrame:
    """Local model registry as a table (empty frame if the registry was not built)."""
    reg = _json(art / "monitoring" / "registry.json") or []
    rows = [{"name": e.get("name"), "dataset": e.get("dataset"), "complete": e.get("complete"),
             "smoke": e.get("smoke"), "test_mae": (e.get("metrics") or {}).get("mae"),
             "units": (e.get("metrics") or {}).get("units"), "weights_modified": e.get("weights_modified")}
            for e in reg]
    return pd.DataFrame(rows, columns=["name", "dataset", "complete", "smoke", "test_mae", "units",
                                       "weights_modified"])


def system_info() -> dict:
    """Versions and device actually present on this machine (measured now, not assumed)."""
    import torch  # local import: only this page needs it
    info = {"python": platform.python_version(), "os": platform.platform(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available()}
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 2)
    return info
