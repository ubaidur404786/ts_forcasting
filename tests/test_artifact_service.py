# Tests for app/services/artifact_service.py: empty states and parsing of saved artifacts.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_artifact_service.py -q
import json

import pytest

from app.services import artifact_service as asv


def test_empty_artifacts_dir_gives_empty_states(tmp_path):
    assert asv.report_datasets(tmp_path) == []
    assert asv.list_reports("x", tmp_path).empty
    assert asv.load_report("x", "event_1", tmp_path) is None
    assert asv.counterfactual_datasets(tmp_path) == []
    assert asv.sensitivity_table("x", tmp_path) is None
    assert asv.monitoring_datasets(tmp_path) == []
    assert asv.load_monitoring("x", tmp_path) is None
    assert asv.load_registry(tmp_path).empty


def test_parses_synthetic_artifacts(tmp_path):
    rep = tmp_path / "reports" / "ds"
    rep.mkdir(parents=True)
    ev = {"start": "2020-01-01", "end": "2020-01-02", "severity": 3.0, "direction": "above"}
    (rep / "event_a.json").write_text(json.dumps({"event": ev}))
    (rep / "event_bad.json").write_text("{not json")
    assert asv.report_datasets(tmp_path) == ["ds"]
    assert list(asv.list_reports("ds", tmp_path)["id"]) == ["event_a"]
    assert asv.load_report("ds", "../event_a", tmp_path) is None  # no path traversal

    res = tmp_path / "results"
    res.mkdir()
    (res / "counterfactual_ds.json").write_text(json.dumps({"sensitivity_kw": {"mean": {"a": 1.0, "b": 2.0}}}))
    tab, _ = asv.sensitivity_table("ds", tmp_path)
    assert tab.loc["b", "mean"] == 2.0

    mon = tmp_path / "monitoring" / "ds"
    mon.mkdir(parents=True)
    (mon / "summary.json").write_text(json.dumps({"n_issues": 2}))
    s, roll = asv.load_monitoring("ds", tmp_path)
    assert s["n_issues"] == 2 and roll is None
    reg = [{"name": "m", "smoke": True, "metrics": {"mae": 1.5, "units": "kW"}}]
    (tmp_path / "monitoring" / "registry.json").write_text(json.dumps(reg))
    assert asv.load_registry(tmp_path).loc[0, "test_mae"] == 1.5


def test_real_reports_if_present():
    ds = asv.report_datasets()
    if not ds:
        pytest.skip("no saved reports")
    ids = asv.list_reports(ds[0])["id"]
    r = asv.load_report(ds[0], ids.iloc[0])
    assert {"mil_ranking", "counterfactual_ranking", "statistical_ranking"} <= set(r)
