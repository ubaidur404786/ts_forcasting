# Tests for the RTE + Open-Meteo loader on tiny synthetic files (no network).
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_force.py
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.loaders.force import hourly_mean, load_force

CFG = yaml.safe_load(Path("configs/datasets/force_rte.yaml").read_text())


def _write_raw(tmp: Path, hours: int = 6) -> None:
    t = pd.date_range("2022-03-27 00:00", periods=hours * 4, freq="15min", tz="UTC")  # spans DST
    rte = pd.DataFrame({"date_heure": t.strftime("%Y-%m-%dT%H:%M:%S+00:00")})
    for i, c in enumerate(CFG["rte"]["columns"]):
        rte[c] = np.where(t.minute % 30 == 0, np.arange(len(t)) + i, np.nan)  # 30-min readings
    rte.to_csv(tmp / CFG["rte_file"], index=False)
    th = pd.date_range("2022-03-27 00:00", periods=hours, freq="1h")
    meta = "latitude,longitude\n48.8,2.3\n\n"
    body = pd.DataFrame({"time": th.strftime("%Y-%m-%dT%H:%M"), "t": np.arange(hours, dtype=float)})
    (tmp / CFG["weather_file"]).write_text(meta + body.to_csv(index=False))


def test_load_force_aligned_and_tz_kept(tmp_path):
    _write_raw(tmp_path)
    df = load_force(tmp_path, CFG)
    assert list(df.columns) == CFG["features"]
    assert str(df.index.tz) == CFG["timezone"]
    assert df.index.is_unique and df.index.is_monotonic_increasing  # DST shift: no duplicates
    # Temperature at UTC hour k must be value k (same hour, no shift = no leakage).
    utc_hours = df.index.tz_convert("UTC").hour
    assert np.allclose(df["temperature_2m"].to_numpy(), utc_hours)
    # Hourly mean of the two 30-min readings (index 4k and 4k+2) = 4k+1.
    assert np.allclose(df["consommation"].to_numpy(), 4 * utc_hours + 1)


def test_hourly_mean_drops_sparse_hours():
    t = pd.date_range("2022-01-01", periods=8, freq="15min", tz="UTC")
    s = pd.DataFrame({"x": [1.0, 2, 3, 4, np.nan, np.nan, np.nan, 5]}, index=t)
    out = hourly_mean(s, max_missing_fraction=0.5)
    assert out["x"].iloc[0] == 2.5 and np.isnan(out["x"].iloc[1])
