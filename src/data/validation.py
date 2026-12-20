# Data validation: duplicates, gaps, irregular frequency, constants, inf, NaN.
# Used by scripts/prepare_data.py and scripts/validate_data.py. Thresholds: configs/validation.yaml.
from __future__ import annotations

import numpy as np
import pandas as pd


def _issue(check: str, severity: str, message: str, **details) -> dict:
    """One finding. severity is "error" (blocks training) or "warning"."""
    return {"check": check, "severity": severity, "message": message, "details": details}


def check_index(df: pd.DataFrame, freq: str) -> list[dict]:
    """Datetime index must be sorted, unique and on a regular grid."""
    issues: list[dict] = []
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        return [_issue("index_type", "error", "Index is not a DatetimeIndex")]
    if not idx.is_monotonic_increasing:
        issues.append(_issue("sorted", "error", "Timestamps are not sorted"))
    n_dup = int(idx.duplicated().sum())
    if n_dup:
        first = [str(t) for t in idx[idx.duplicated()][:5]]
        issues.append(_issue("duplicates", "error", f"{n_dup} duplicate timestamps", examples=first))
    step = pd.Timedelta(freq)
    diffs = pd.Series(idx[1:] - idx[:-1])
    off_grid = int((diffs % step != pd.Timedelta(0)).sum())
    if off_grid:
        issues.append(_issue("frequency", "error", f"{off_grid} steps not a multiple of {freq}"))
    return issues


def check_gaps(df: pd.DataFrame, freq: str, warn_hours: int) -> list[dict]:
    """Missing timestamps (holes in the grid), reported as gaps."""
    step = pd.Timedelta(freq)
    diffs = pd.Series(df.index[1:] - df.index[:-1], index=df.index[1:])
    big = diffs[diffs > step]
    if big.empty:
        return []
    missing = int(((big / step) - 1).sum())
    longest = big.max() / step - 1
    sev_list = big[(big / step - 1) > warn_hours]
    gaps = [{"after": str(t - d), "missing_steps": int(d / step - 1)} for t, d in sev_list[:5].items()]
    return [_issue("gaps", "warning", f"{missing} missing timestamps in {len(big)} gaps",
                   longest_gap_steps=int(longest), long_gaps=gaps)]


def _longest_constant_run(s: pd.Series) -> int:
    """Length of the longest run of identical non-NaN consecutive values."""
    v = s.dropna()
    if v.empty:
        return 0
    change = v.ne(v.shift()).cumsum()  # new id each time the value changes
    return int(change.value_counts().max())


def check_columns(df: pd.DataFrame, features: list[str], cfg: dict) -> list[dict]:
    """Per-feature checks: missing column, inf, NaN fraction, constant values."""
    issues: list[dict] = []
    for col in features:
        if col not in df.columns:
            issues.append(_issue("missing_column", "error", f"Feature '{col}' not in data"))
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        n_inf = int(np.isinf(s.to_numpy(dtype=float)).sum())
        if n_inf:
            issues.append(_issue("inf", "error", f"'{col}' has {n_inf} inf values", column=col))
        nan_frac = float(s.isna().mean())
        if nan_frac > cfg["max_nan_fraction"]:
            issues.append(_issue("nan", "warning", f"'{col}' is {nan_frac:.1%} NaN", column=col))
        if s.nunique(dropna=True) <= 1:
            issues.append(_issue("constant", "error", f"'{col}' is constant", column=col))
            continue
        run = _longest_constant_run(s)
        if run > cfg["max_constant_run_hours"]:
            issues.append(_issue("flat_run", "warning", f"'{col}' flat for {run} steps", column=col))
    return issues


def validate_frame(df: pd.DataFrame, features: list[str], cfg: dict) -> dict:
    """Run all checks. Returns a JSON-ready report; report["ok"] is False if any error."""
    freq = cfg["expected_frequency"]
    issues = check_index(df, freq)
    issues += check_gaps(df, freq, cfg["max_gap_warn_hours"])
    issues += check_columns(df, features, cfg)
    n_err = sum(i["severity"] == "error" for i in issues)
    return {
        "ok": n_err == 0,
        "rows": int(len(df)),
        "start": str(df.index.min()) if len(df) else None,
        "end": str(df.index.max()) if len(df) else None,
        "n_errors": n_err,
        "n_warnings": len(issues) - n_err,
        "issues": issues,
    }
