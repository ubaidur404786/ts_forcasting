# Tests for app/services/model_service.py. Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_services.py
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

from app.services import model_service as ms

APP = Path(__file__).resolve().parents[1] / "app"


def test_window_ends_skip_gaps():
    df = pd.DataFrame({"a": np.arange(20.0)})
    df.iloc[10, 0] = np.nan
    ends = ms.complete_window_ends(df, lookback=4, horizon=2)
    assert ends and all(not (e - 4 <= 10 < e + 2) for e in ends)
    assert 4 in ends and 18 in ends


def test_comparison_table(tmp_path):
    (tmp_path / "m").mkdir(); (tmp_path / "r").mkdir()
    (tmp_path / "m" / "metrics.json").write_text(json.dumps(
        {"mae": 2.0, "rmse": 3.0, "mase": 1.0, "smape": 9.0}))
    (tmp_path / "r" / "naive_uci_household.json").write_text(json.dumps(
        {"results": {"naive": {"mae": 1.0, "rmse": 2.0, "mase": 0.5, "smape": 8.0, "at_steps": {}}}}))
    (tmp_path / "r" / "stability_uci_household.json").write_text(json.dumps({"results": [1, 2]}))  # skipped
    tab = ms.comparison_table(tmp_path / "m", tmp_path / "r")
    assert list(tab["model"]) == ["naive", "forecast_sea"]
    assert list(tab.columns) == ["model", "mae", "rmse", "mase", "smape"]


def test_app_never_imports_training():
    for f in APP.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(n.startswith("src.training") for n in names), f


def test_dashboard_datasets_config():
    cfg = yaml.safe_load((ROOT / "configs" / "dashboard.yaml").read_text(encoding="utf-8"))
    assert cfg["default_dataset"] in cfg["datasets"]
    for d in cfg["datasets"].values():
        assert {"title", "model_dir", "data_path", "causal_config", "unit"} <= set(d)
        assert (ROOT / d["causal_config"]).exists()


def test_fmt_readable_numbers():
    from app.components.ui import fmt
    assert fmt(54973.014, "MW") == "54,973 MW"
    assert fmt(0.4391, "kW", "+") == "+0.44 kW"
