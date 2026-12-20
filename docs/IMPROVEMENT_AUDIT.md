# Improvement Audit — Forecast-SEA + EvidenceCast

Audit date: 2026-12-20. Based on reading the code (not the older docs) and running
`pytest -q` → **29 passed** (CPU, ~41 s). Saved bundles found: `forecast_sea_v1` (UCI),
`forecast_sea_rte_v1` (RTE, test MAE 1342 MW, MASE 0.499), plus two smoke bundles.

Status keys: COMPLETE · PARTIAL · MISSING · BROKEN · NEEDS_VALIDATION

## 1. What exists

| Area | File / symbol | Status | Notes |
|---|---|---|---|
| Patch encoder + SEA multi-scale conv + Transformer | `src/models/encoders/patch_encoder.py` `PatchEncoder`, `SEAMultiScaleConv` | COMPLETE | Channel-independent, `[B,C,M,D]`. Tested (`tests/test_encoder.py`). |
| Channel-time MIL head | `src/models/mil/channel_time_mil.py` `ChannelTimeMIL` | COMPLETE | gate × signed contribution, evidence `[B,H,C,M]`. |
| Additive head `forecast = baseline + Σ evidence` | `src/models/forecast_head.py` `combine` | COMPLETE | Enforced by `tests/test_explain.py`, `tests/test_model.py`. |
| Baseline `last_value` | `forecast_head.make_baseline` | COMPLETE | |
| Baseline `seasonal_naive` | `forecast_head.make_baseline` | BROKEN (latent) | Uses `y[:, -horizon:]` — only a seasonal naive when `horizon == 24`. For other horizons it silently returns a wrong baseline. Config also lists `learned`, which raises. |
| Training loop | `src/training/trainer.py` `fit` | COMPLETE | MSE loss, AMP, early stopping. No checkpoint-resume, no seed for torch in trainer (set in `scripts/train.py`). |
| Bundle save/load | `src/training/bundle.py`, `src/inference/predict.py` `Predictor` | COMPLETE | `weights_only=True`. No version/registry. |
| Data (UCI, RTE) | `src/data/loaders/*`, `src/data/preprocessing.py` | COMPLETE | Chronological split, scaler on train only. |
| Windowing | `src/data/windowing.py` | COMPLETE | Targets never cross split boundaries. |
| Data validation module | — | MISSING | Only NaN-window skipping. No duplicate/irregular-frequency/tz checks or report. |
| Metrics MAE/RMSE/MASE/sMAPE | `src/evaluation/metrics.py` | PARTIAL | Aggregate only; **no per-horizon metrics**, no quantile/coverage metrics. |
| Probabilistic forecasting | config `quantiles: null` | MISSING | Point forecast only; no pinball loss. |
| Baselines | `src/models/baselines.py`, `scripts/evaluate.py` | PARTIAL | Seasonal naive + LightGBM only, and only for **UCI** (`configs/models/baselines.yaml`). No DLinear/TCN/PatchTST. |
| Benchmark table | `app/services/model_service.comparison_table` | NEEDS_VALIDATION | Results JSONs carry no dataset name; if the dashboard points at the RTE model, UCI baselines (kW) would be mixed with RTE (MW). Currently safe only because the dashboard uses UCI. |
| Channel ranking | `src/explainability/attribution.py` `rank_channels` | PARTIAL | Sorts by **net** total → positive/negative cancellation hides active channels. No gross magnitude. |
| Patch ranking / heatmap scores | `attribution.patch_totals`, `rank_patches` | PARTIAL | Sums signed evidence over horizon → cancellation across horizon steps. |
| Faithfulness: deletion/insertion | `src/explainability/faithfulness.py` | PARTIAL | Masks overlapping patches (stride 12, length 24) → masking one patch leaks into neighbours; **no random-order baseline**, so curves cannot be judged. |
| Evidence stability | — | MISSING | |
| Integrated gradients cross-check | `faithfulness.integrated_gradients` | COMPLETE | Cross-check only. |
| Anomaly detection | `src/causal/anomaly.py` | PARTIAL | Rolling residual z-score (past-only, no leak). No MAD/CUSUM/PELT. |
| Forecast deviation events | — | MISSING | No start/end/duration/severity events. |
| Change-point detection | — | MISSING | |
| Counterfactual | `src/causal/counterfactual.py` | PARTIAL | Train-mean replacement only; no median/seasonal strategies; no range checks. |
| Granger | `src/causal/granger.py` | COMPLETE | Bonferroni, labelled "candidate causal driver". |
| Investigation reports | — | MISSING | |
| Monitoring / drift / registry | — | MISSING | Dashboard is backtesting only. |
| API (FastAPI) | — | MISSING | |
| Docker / CI | — | MISSING | |
| Efficiency measurement | — | MISSING | No params/latency/memory report. |
| Dashboard | `app/` | COMPLETE (for current scope) | Never imports `src/training` ✓. Units hard-labelled "kW" (wrong for RTE). |

## 2. Bugs and technical debt (ranked)

1. **Cancellation in channel ranking** — `attribution.rank_channels` (high, affects every explanation shown).
2. **Faithfulness test is not interpretable** — overlapping-patch leakage + no random baseline (`faithfulness.deletion_curve`, `insertion_curve`) (high).
3. **`seasonal_naive` baseline wrong for horizon ≠ 24** — `forecast_head.make_baseline` (medium, latent).
4. **Benchmarks not tagged by dataset** — `scripts/evaluate.py`, `comparison_table` (medium).
5. Hard-coded "kW" in `Predictor.predict` docstring and dashboard labels (low).
6. Counterfactual `_replace(value=None)` writes `0.0` in original units (only reached if called directly) (low).

## 3. Missing tests
Per-horizon metrics, gross ranking, segment masking / random baseline, horizon≠24 baselines,
data validation, quantile ordering, API, monitoring, end-to-end synthetic pipeline.

## 4. Performance limits
Full Transformer over `C × M` sequences is small (d_model 64, 2 layers) — fits 6 GB. Faithfulness
loops call the model once per step on CPU; fine for single windows, slow for whole test sets.

## 5. Recommended sequence
See `docs/IMPLEMENTATION_PLAN.md`. Explanation correctness first, then evaluation, then
quantiles, then investigation, monitoring, API, dashboard.
