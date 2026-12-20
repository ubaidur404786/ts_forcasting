# Synthetic step/spike tests for T8 deviation (MAD z, CUSUM, events) and PELT change points.
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_deviation.py -q
import numpy as np
import pandas as pd

from src.causal.changepoint import pelt_changepoints, segment_table
from src.causal.deviation import cusum, deviation_frame, group_events, mad_zscore

CFG = {"mad_window": 48, "z_threshold": 4.0, "cusum_k": 0.5, "cusum_h": 8.0}


def _series(n=400, seed=0):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.Series(np.random.default_rng(seed).normal(0, 1, n), index=idx)


def test_mad_z_is_past_only():
    r = _series()
    z1 = mad_zscore(r, 48)
    r2 = r.copy()
    r2.iloc[300:] += 100  # changing the future must not change the past
    pd.testing.assert_series_equal(z1.iloc[:300], mad_zscore(r2, 48).iloc[:300])


def test_spike_becomes_one_event():
    act = _series()
    act.iloc[200] += 15
    dev = deviation_frame(act, pd.Series(0.0, index=act.index), CFG)
    ev = group_events(dev["z_flag"], dev["mad_z"], 3, 1)
    assert dev["z_flag"].iloc[200]
    hit = ev[(ev["start"] <= act.index[200]) & (ev["end"] >= act.index[200])]
    assert len(hit) == 1 and hit.iloc[0]["direction"] == "above"


def test_cusum_detects_step_soon_after():
    z = pd.Series(np.r_[np.zeros(100), np.full(100, 2.0)])
    alarm = cusum(z, 0.5, 8.0)["cusum_alarm"]
    assert not alarm.iloc[:100].any()
    assert alarm.iloc[100:110].any()


def test_pelt_finds_step():
    x = np.r_[np.zeros(150), np.full(150, 5.0)] + np.random.default_rng(1).normal(0, 0.5, 300)
    bkps = pelt_changepoints(x, "l2", 20.0, 24)
    assert len(bkps) == 1 and abs(bkps[0] - 150) <= 3
    seg = segment_table(pd.Series(x), bkps)
    assert seg["shift"].iloc[1] > 4


def test_no_events_on_empty_flags():
    s = _series(50)
    assert group_events(s > 1e9, s, 3, 1).empty
