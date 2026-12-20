# Load French national electricity (RTE eCO2mix) + Open-Meteo temperature into one hourly table.
# Used by scripts/download_data.py --dataset force_rte and scripts/prepare_data.py --dataset force_rte.
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests


def fetch_rte(cfg: dict, dest: Path) -> None:
    """Download the eCO2mix CSV export for cfg['period'] (only the needed columns)."""
    r, p = cfg["rte"], cfg["period"]
    params = {
        "select": ",".join([r["time_column"]] + r["columns"]),
        "where": f"{r['time_column']} >= date'{p['start']}' and {r['time_column']} < date'{p['end']}'",
        "order_by": r["time_column"],
        "delimiter": ",",
    }
    resp = requests.get(r["url"], params=params, timeout=300)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def fetch_weather(cfg: dict, dest: Path) -> None:
    """Download hourly temperature (UTC) from the Open-Meteo archive as CSV."""
    w, p = cfg["weather"], cfg["period"]
    end = (pd.Timestamp(p["end"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # API end is inclusive
    params = {"latitude": w["latitude"], "longitude": w["longitude"], "start_date": p["start"],
              "end_date": end, "hourly": w["variable"], "timezone": "UTC", "format": "csv"}
    resp = requests.get(w["url"], params=params, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)


def read_rte(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Raw 15/30-min RTE rows -> UTC-indexed float frame."""
    r = cfg["rte"]
    df = pd.read_csv(path, usecols=[r["time_column"]] + r["columns"])
    df.index = pd.to_datetime(df.pop(r["time_column"]), utc=True)
    df = df.apply(pd.to_numeric, errors="coerce").astype("float32")
    return df[~df.index.duplicated()].sort_index()


def read_weather(path: str | Path, cfg: dict) -> pd.DataFrame:
    """Open-Meteo CSV (3 metadata lines, then time,value) -> UTC-indexed frame."""
    df = pd.read_csv(path, skiprows=3)
    df.columns = ["time", cfg["weather"]["variable"]]
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    return df.astype("float32")


def hourly_mean(df: pd.DataFrame, max_missing_fraction: float) -> pd.DataFrame:
    """Hourly mean; an hour with fewer than (1-f) of the usual readings per column becomes NaN."""
    means = df.resample("1h").mean()
    counts = df.resample("1h").count()
    expected = counts.max()                      # readings per full hour, per column (e.g. 4 or 2)
    return means.where(counts >= expected * (1.0 - max_missing_fraction))


def load_force(raw_dir: str | Path, cfg: dict) -> pd.DataFrame:
    """Join RTE + weather on UTC hours, then express the index in local time (tz kept)."""
    raw_dir = Path(raw_dir)
    rte = hourly_mean(read_rte(raw_dir / cfg["rte_file"], cfg), cfg["resample"]["max_missing_fraction"])
    wx = read_weather(raw_dir / cfg["weather_file"], cfg)
    df = rte.join(wx, how="left")                # same UTC hour grid -> no shift, no future rows
    df.index = df.index.tz_convert(cfg["timezone"])
    return df[cfg["features"]]
