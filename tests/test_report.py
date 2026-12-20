# Investigation report: separate rankings, past-only window, additivity, HTML disclaimer.
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_report.py
import numpy as np
import pandas as pd
import pytest

from src.inference.predict import Predictor
from src.investigation import report as rp
from tests.test_inference import FEATS, _setup

CFG = {"cf_strategy": "median", "granger_maxlag": 2, "granger_alpha": 0.05, "top_k": 2}


def test_report_rankings_separate_and_past_only(tmp_path):
    df, _, out = _setup(tmp_path)
    df.index = pd.date_range("2020-01-01", periods=len(df), freq="h")
    p = Predictor.load(out)
    start = df.index[40]
    hist, fut = rp.event_window(df, start, 32, 4)
    assert hist.index[-1] < start and fut.index[0] == start  # lookback never includes the event
    rep = rp.build_report(p, df, start, {"start": str(start)}, CFG, None, df.loc[:start].iloc[:-1])
    assert rep["additivity_error"] < 1e-4
    for key in ("mil_ranking", "counterfactual_ranking"):
        assert {r["channel"] for r in rep[key]} == set(FEATS)
    assert "load" not in {r["channel"] for r in rep["statistical_ranking"]}  # target never tested on itself
    assert 0 <= rep["agreement_topk"]["mil_vs_counterfactual"] <= 1
    page = rp.render_html(rep)
    assert "None of them proves physical causality" in page and page.count("<h2>") == 5
    with pytest.raises(ValueError):
        rp.event_window(df, df.index[5], 32, 4)


def test_statistical_ranking_handles_constant_channel():
    rng = np.random.default_rng(0)
    h = pd.DataFrame({"y": rng.normal(size=100), "x": rng.normal(size=100), "c": 1.0})
    t = rp.statistical_ranking(h, "y", ["y", "x", "c"], 2, 0.05).set_index("channel")
    assert np.isnan(t.loc["c", "p_value"]) and not t.loc["c", "significant"]
