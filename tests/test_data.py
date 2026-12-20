# Tests for UCI loading and preprocessing, on tiny synthetic data (CPU, fast).
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_data.py
import numpy as np
import pandas as pd

from src.data import preprocessing as prep
from src.data.loaders.uci import load_uci_raw

FEATURES = ["Global_active_power", "Voltage", "Global_intensity",
            "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
PARSING = {"separator": ";", "na_values": ["?"], "date_format": "%d/%m/%Y %H:%M:%S"}


def _write_raw(tmp_path):
    header = "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;" \
             "Sub_metering_1;Sub_metering_2;Sub_metering_3"
    rows = ["16/12/2006;17:24:00;4.216;0.418;234.840;18.400;0.000;1.000;17.000",
            "16/12/2006;17:25:00;?;?;?;?;?;?;",
            "16/12/2006;17:26:00;5.360;0.436;233.630;23.000;0.000;1.000;16.000"]
    p = tmp_path / "raw.txt"
    p.write_text("\n".join([header, *rows]) + "\n")
    return p


def test_parsing_and_missing(tmp_path):
    df = load_uci_raw(_write_raw(tmp_path), PARSING, FEATURES, chunksize=2)
    assert list(df.columns) == FEATURES                      # feature order kept
    assert df.index[0] == pd.Timestamp("2006-12-16 17:24:00")  # day-first dates
    assert df.iloc[1].isna().all()                            # "?" -> NaN
    assert df["Voltage"].dtype == np.float32


def _hourly(n=100):
    idx = pd.date_range("2020-01-01", periods=n, freq="1h")
    return pd.DataFrame({"a": np.arange(n, dtype=float)}, index=idx)


def test_short_gap_filled_long_gap_kept():
    df = _hourly()
    df.iloc[10:13, 0] = np.nan   # 3 h gap -> filled
    df.iloc[50:60, 0] = np.nan   # 10 h gap -> stays NaN
    out = prep.fill_short_gaps(df, max_gap_hours=6)
    assert out.iloc[10:13, 0].notna().all()
    assert np.isclose(out.iloc[11, 0], 11.0)
    assert out.iloc[50:60, 0].isna().all()


def test_resample_drops_sparse_hours():
    idx = pd.date_range("2020-01-01", periods=120, freq="1min")
    df = pd.DataFrame({"a": 1.0}, index=idx)
    df.iloc[60:100, 0] = np.nan  # hour 2 has only 20/60 minutes
    out = prep.resample_hourly(df, max_missing_fraction=0.5)
    assert out.iloc[0, 0] == 1.0 and np.isnan(out.iloc[1, 0])


def test_split_is_chronological():
    split = prep.chronological_split(_hourly(), {"train": 0.7, "val": 0.15, "test": 0.15})
    assert list(split.iloc[[0, 69, 70, 84, 85, 99]]) == \
        ["train", "train", "val", "val", "test", "test"]


def test_scaler_round_trip_train_only():
    df = _hourly()
    split = prep.chronological_split(df, {"train": 0.7, "val": 0.15, "test": 0.15})
    scaler = prep.fit_scaler(df[split == "train"], ["a"])
    assert np.isclose(scaler.mean_[0], 34.5)                  # mean of 0..69 only
    x = df[["a"]].to_numpy()
    assert np.allclose(scaler.inverse_transform(scaler.transform(x)), x)


def test_calendar_features():
    out = prep.add_calendar_features(_hourly(24))
    assert {"hour_sin", "hour_cos", "dow_sin", "dow_cos"} <= set(out.columns)
    assert np.isclose(out["hour_sin"].iloc[0], 0.0)
