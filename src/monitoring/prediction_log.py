# Append-only JSONL prediction log and rolling error metrics once actuals are known.
# Used by scripts/monitor.py; each record = one forecast issue (origin + H-step forecast).
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def append_prediction(path: Path, bundle: str, origin: pd.Timestamp, times: list, forecast: np.ndarray) -> None:
    """Append one forecast issue. `origin` is the first forecast step; forecast is [H] in target units."""
    rec = {"bundle": bundle, "origin": str(origin), "time": [str(t) for t in times],
           "forecast": [float(x) for x in forecast]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def load_log(path: Path) -> pd.DataFrame:
    """Long table: one row per (origin, step) with columns origin, time, step, forecast."""
    rows = []
    if not path.exists():
        return pd.DataFrame(columns=["origin", "time", "step", "forecast"])
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for k, (t, y) in enumerate(zip(r["time"], r["forecast"])):
            rows.append({"origin": pd.Timestamp(r["origin"]), "time": pd.Timestamp(t), "step": k, "forecast": y})
    df = pd.DataFrame(rows)
    for c in ["origin", "time"]:  # mixed DST offsets would give object dtype; normalise tz-aware to UTC
        df[c] = pd.to_datetime(df[c], utc=df[c].map(lambda t: t.tzinfo is not None).any())
    return df


def join_actuals(log: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    """Attach actuals by timestamp; rows whose actual is not yet known are dropped."""
    if actual.index.tz is not None:
        actual = actual.tz_convert("UTC")
    out = log.assign(actual=log["time"].map(actual))
    return out.dropna(subset=["actual"]).reset_index(drop=True)


def rolling_metrics(joined: pd.DataFrame, window: str) -> pd.DataFrame:
    """Per-origin MAE/RMSE, then a time-based rolling mean over `window` (e.g. '7D')."""
    err = joined.assign(ae=(joined["forecast"] - joined["actual"]).abs(),
                        se=(joined["forecast"] - joined["actual"]) ** 2)
    per = err.groupby("origin").agg(mae=("ae", "mean"), mse=("se", "mean")).sort_index()
    roll = per.rolling(window).mean()
    return pd.DataFrame({"mae": roll["mae"], "rmse": np.sqrt(roll["mse"]), "n_issues": per["mae"].rolling(window).count()})
