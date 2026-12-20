# Explanation tests: rankings add back to forecast - baseline; faithfulness tools return sane shapes.
# Run: .\.venv\Scripts\python.exe -m pytest -q tests/test_explain.py
import numpy as np
import torch

from src.explainability import attribution as A
from src.explainability import faithfulness as F
from src.inference.predict import Predictor
from tests.test_inference import FEATS, _setup


def test_rankings_sum_to_forecast_minus_baseline(tmp_path):
    df, _, out = _setup(tmp_path)
    res = Predictor.load(out).predict(df)
    ev, gap = res["evidence"], (res["forecast"] - res["baseline"]).sum()
    table = A.rank_channels(ev, FEATS)
    np.testing.assert_allclose(table["total"].sum(), gap, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(table["total"], table["positive"] + table["negative"], atol=1e-6)
    assert (table["positive"] >= 0).all() and (table["negative"] <= 0).all()
    np.testing.assert_allclose(A.patch_totals(ev).sum(), gap, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(A.per_horizon(ev).sum(axis=1), res["forecast"] - res["baseline"],
                               rtol=1e-4, atol=1e-5)
    assert len(A.rank_patches(ev, FEATS, top_k=3)) == 3


def test_faithfulness_shapes(tmp_path):
    df, _, out = _setup(tmp_path)
    pred = Predictor.load(out)
    x = pred._to_tensor(df)  # [1, 32, 3]
    scores = A.patch_totals(pred.predict(df)["evidence"])  # [C, M]
    assert F.channel_ablation(pred.model, x).shape == (3,)
    dc = F.deletion_curve(pred.model, x, scores, patch_len=8, stride=4, steps=4)
    ic = F.insertion_curve(pred.model, x, scores, patch_len=8, stride=4, steps=4)
    assert dc.shape == ic.shape == (5,) and dc[0] == 0.0
    assert ic[-1] < 1e-5  # all patches back -> original forecast
    assert F.integrated_gradients(pred.model, x, steps=8).shape == (32, 3)


def test_gross_ranking_surfaces_cancelling_channel():
    # Channel 0: +20 and -18 (net +2, gross 38). Channel 1: +5 only (net 5, gross 5).
    ev = np.zeros((2, 2, 1))
    ev[0, 0, 0], ev[1, 0, 0], ev[0, 1, 0] = 20.0, -18.0, 5.0
    gross = A.rank_channels(ev, ["a", "b"])
    net = A.rank_channels(ev, ["a", "b"], by="net")
    assert gross["channel"].tolist() == ["a", "b"] and gross.loc[0, "gross"] == 38.0
    assert net["channel"].tolist() == ["b", "a"]
    np.testing.assert_allclose(A.patch_gross(ev)[:, 0], [38.0, 5.0])


def test_segment_scores_conserve_mass_and_are_disjoint():
    scores = np.array([[1.0, -2.0, 3.0]])  # [C=1, M=3], L=16, P=8, S=4
    seg = F.segment_scores(scores, lookback=16, patch_len=8, stride=4)
    assert seg.shape == (1, 4)
    np.testing.assert_allclose(seg.sum(), np.abs(scores).sum())
    np.testing.assert_allclose(seg[0], [0.5, 1.5, 2.5, 1.5])


def test_faithfulness_report_masks_everything(tmp_path):
    df, _, out = _setup(tmp_path)
    pred = Predictor.load(out)
    x = pred._to_tensor(df)
    rep = F.faithfulness_report(pred.model, x, pred.predict(df)["evidence"], steps=4,
                                n_random=3, seed=0)
    assert rep["mil_curve"].shape == (5,) and rep["mil_curve"][0] == 0.0
    # Both orders end with the whole window masked -> identical final forecast change.
    np.testing.assert_allclose(rep["mil_curve"][-1], rep["random_curve_mean"][-1], rtol=1e-5)
    assert rep["ratio"] > 0
