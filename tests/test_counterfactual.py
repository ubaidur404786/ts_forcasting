# Root-cause tools: counterfactual deltas, anomaly flags, Granger on a planted lagged driver.
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_counterfactual.py
import numpy as np
import pandas as pd

from src.causal import anomaly, counterfactual as cf, granger
from src.inference.predict import Predictor
from tests.test_inference import FEATS, _setup


def test_counterfactual_delta_and_noop(tmp_path):
    df, _, out = _setup(tmp_path)
    p = Predictor.load(out)
    r = cf.patch_sensitivity(p, df, FEATS[0], 0)
    np.testing.assert_allclose(r["delta"], r["counterfactual"] - r["original"], atol=1e-6)
    # Replacing a value by itself changes nothing.
    L = p.schema["lookback"]
    same = cf.counterfactual(p, df, FEATS[1], 0, 1, float(df[FEATS[1]].iloc[-L]))
    np.testing.assert_allclose(same["delta"], 0.0, atol=1e-5)
    table = cf.channel_sensitivity(p, df)
    assert set(table["channel"]) == set(FEATS) and (table["sensitivity_kw"] >= 0).all()


def test_anomaly_flags_spike():
    rng = np.random.default_rng(0)
    actual = pd.Series(rng.normal(size=300))
    actual[250] += 20
    flags = anomaly.flag_anomalies(actual, pd.Series(np.zeros(300)), window=48, z=4.0)
    assert flags["is_anomaly"].iloc[250] and flags["is_anomaly"].sum() <= 3
    assert not flags["is_anomaly"].iloc[:10].any()  # warm-up never flagged


def test_granger_finds_planted_driver():
    rng = np.random.default_rng(1)
    x, noise = rng.normal(size=600), rng.normal(size=600)
    y = np.roll(np.cumsum(x), 3) + 0.1 * noise  # y follows x with lag 3
    df = pd.DataFrame({"y": y, "x": np.cumsum(x), "z": np.cumsum(rng.normal(size=600))})
    t = granger.granger_table(df, "y", ["x", "z"], maxlag=5, alpha=0.05).set_index("channel")
    assert t.loc["x", "candidate_causal_driver"] and not t.loc["z", "candidate_causal_driver"]


def test_strategies_and_clipping(tmp_path):
    df, _, out = _setup(tmp_path)
    p = Predictor.load(out)
    L, col = p.schema["lookback"], FEATS[0]
    win = df.iloc[-L:]
    x = win[col].to_numpy(dtype=float)
    # seasonal: each replaced row takes the value one period earlier
    v = cf.replacement_values(p, win, col, L - 3, L, "seasonal", period=4)
    np.testing.assert_allclose(v, x[L - 7:L - 4])
    # rolling: mean of the rows just before the slice
    v = cf.replacement_values(p, win, col, L - 2, L, "rolling", rolling=5)
    np.testing.assert_allclose(v, x[L - 7:L - 2].mean())
    # median: median of the unreplaced rows
    v = cf.replacement_values(p, win, col, 0, 2, "median")
    np.testing.assert_allclose(v, np.median(x[2:]))
    # user value far outside the range is clipped into the bounds
    r = cf.counterfactual(p, df, col, 0, 3, value=1e6, bounds=(0.0, 5.0))
    assert r["n_clipped"] == 3 and (r["replacement"] == 5.0).all()
    np.testing.assert_allclose(r["delta"], r["counterfactual"] - r["original"], atol=1e-6)
