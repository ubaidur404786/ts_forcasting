# Load the raw UCI Household Power txt file (1-minute readings) into a DataFrame.
# Used by scripts/prepare_data.py. Reads in chunks so RAM stays low (~60 MB result).
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _parse_chunk(chunk: pd.DataFrame, features: list[str], date_format: str) -> pd.DataFrame:
    """Turn one raw chunk into a float32 frame indexed by timestamp."""
    # Source has separate Date and Time columns, e.g. "16/12/2006" + "17:24:00".
    stamps = pd.to_datetime(chunk["Date"] + " " + chunk["Time"], format=date_format)
    # "?" was already turned into NaN by read_csv; coerce anything else odd to NaN too.
    values = chunk[features].apply(pd.to_numeric, errors="coerce").astype("float32")
    values.index = pd.DatetimeIndex(stamps, name="timestamp")
    return values


def load_uci_raw(path: str | Path, parsing: dict, features: list[str],
                 chunksize: int = 200_000) -> pd.DataFrame:
    """Read the raw txt file and return minute-level data, columns in `features` order.

    parsing: the `parsing` block of configs/datasets/uci_household.yaml.
    """
    reader = pd.read_csv(
        path,
        sep=parsing["separator"],
        na_values=parsing["na_values"],
        dtype=str,              # parse numbers ourselves -> no mixed-type warnings
        chunksize=chunksize,
        low_memory=True,
    )
    parts = [_parse_chunk(c, features, parsing["date_format"]) for c in reader]
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="first")]  # safety: one row per minute
    return df
