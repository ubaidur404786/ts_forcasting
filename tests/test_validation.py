# Tests for src/data/validation.py on small synthetic hourly frames.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_validation.py -q
import numpy as np
import pandas as pd

from src.data.validation import validate_frame

CFG = {"expected_frequency": "1h", "max_nan_fraction": 0.05,
       "max_constant_run_hours": 24, "max_gap_warn_hours": 6}


def _frame(n: int = 200) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)}, index=idx)


def _checks(report: dict) -> set[str]:
    return {i["check"] for i in report["issues"]}


def test_clean_frame_ok():
    r = validate_frame(_frame(), ["a", "b"], CFG)
    assert r["ok"] and r["issues"] == []


def test_duplicates_and_unsorted():
    df = _frame()
    df = pd.concat([df, df.iloc[[5]]])  # duplicate at the end -> also unsorted
    r = validate_frame(df, ["a", "b"], CFG)
    assert not r["ok"] and {"duplicates", "sorted"} <= _checks(r)


def test_gap_and_irregular_frequency():
    df = _frame().drop(_frame().index[50:60])  # 10-hour hole
    r = validate_frame(df, ["a", "b"], CFG)
    assert r["ok"] and "gaps" in _checks(r)
    gap = next(i for i in r["issues"] if i["check"] == "gaps")
    assert gap["details"]["longest_gap_steps"] == 10
    df2 = _frame()
    df2.index = df2.index.where(df2.index != df2.index[3], df2.index[3] + pd.Timedelta("30min"))
    assert "frequency" in _checks(validate_frame(df2, ["a", "b"], CFG))


def test_constant_inf_nan_missing_column():
    df = _frame()
    df["b"] = 1.0
    df.iloc[10, 0] = np.inf
    r = validate_frame(df, ["a", "b", "c"], CFG)
    assert {"constant", "inf", "missing_column"} <= _checks(r) and not r["ok"]
    df2 = _frame()
    df2.iloc[:30, 0] = np.nan
    df2.iloc[100:140, 1] = 0.0
    r2 = validate_frame(df2, ["a", "b"], CFG)
    assert r2["ok"] and {"nan", "flat_run"} <= _checks(r2)
