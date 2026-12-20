# Implementation Status

Legend: Implemented · Tested · Experimentally evaluated · Planned. See `IMPLEMENTATION_PLAN.md`.

## Done

### T1 — Evidence correctness (2026-12-20) — Implemented + Tested
- `attribution.rank_channels(..., by="gross"|"net")`: new `gross` column (up + |down|), default
  ranking by gross so cancelling channels are not hidden. `total` (net) kept for compatibility.
- `attribution.patch_gross`: |evidence| over the horizon, no cross-step cancellation.
- `faithfulness.segment_scores / segment_deletion_curve / faithfulness_report`: disjoint-segment
  masking (segment = patch stride), MIL order vs `n_random` random orders, same total masked.
- `forecast_head.make_baseline("seasonal_naive")` now raises unless horizon == 24 (was silently wrong).
- Dashboard Evidence page ranks by gross and explains it.
- Tests: `tests/test_explain.py` (+3), `tests/test_model.py` (+1). Suite: 33 passed (CPU).

**Experimental check (scratch run, 10 evenly spaced test windows, 8 steps, 5 random orders):**

| Bundle | MIL/random deletion-area ratio (mean, min–max) |
|---|---|
| `forecast_sea_v1` (UCI) | 0.95 (0.60–1.28) — **not better than random** |
| `forecast_sea_rte_v1` (RTE) | 1.26 (1.16–1.40) — consistently better than random |

Interpretation: on UCI, MIL evidence ranking is not faithful under this protocol; on RTE it is
modestly faithful. Superseded by the saved T2 run below.

## Planned
None. T1–T15 done. T15: Dockerfile + CI written; Docker image not built yet, CI not run yet (nothing pushed).

## T2 — Faithfulness script (done, 2026-12-20)
- `scripts/faithfulness.py` + `configs/faithfulness.yaml`; writes `artifacts/results/faithfulness_<dataset>.json`
  (per-window curves, settings, timestamp). `--smoke` runs 3 windows, writes nothing.
- Test: `tests/test_faithfulness_script.py` (window lookback stays inside test split). Suite: 34 passed.
- Saved run (50 evenly spaced test windows, 8 steps, 5 random orders, seed 0; windows with NaN skipped):

| Dataset | Windows | Ratio mean | Min | Max | Better than random |
|---|---|---|---|---|---|
| UCI household (`forecast_sea_v1`) | 44 | 1.00 | 0.56 | 1.38 | 50% |
| RTE France (`forecast_sea_rte_v1`) | 50 | 1.23 | 1.00 | 1.40 | 98% |

Conclusion: UCI evidence ranking is no better than random — do not present it as faithful.
RTE evidence is consistently, modestly better than random.

## T3 — Per-horizon evaluation (done, 2026-12-20)
`scripts/evaluate.py --model seasonal_naive|lightgbm|forecast_sea --dataset ... [--bundle ...]` writes
`artifacts/results/<model>_<dataset>.json` with a `dataset` key, units, overall metrics and metrics per step.
`scripts/compare_results.py --dataset X` only compares files tagged with X. The old untagged
`lightgbm.json` / `seasonal_naive.json` (UCI) are kept and skipped. Forecast-SEA RTE re-score matches
its saved metrics.json (MAE 1342.375 MW).

| Dataset | Model | MAE | MASE | MAE 1h | MAE 6h | MAE 24h |
|---|---|---|---|---|---|---|
| force_rte (MW) | Forecast-SEA | 1342.4 | 0.499 | 584.2 | 1183.5 | 1606.6 |
| force_rte (MW) | LightGBM | 1530.5 | 0.569 | 470.3 | 1477.2 | 1662.9 |
| force_rte (MW) | Seasonal naive 24h | 2524.9 | 0.939 | 2519.8 | 2520.0 | 2532.3 |
| uci_household (kW) | LightGBM | 0.418 | 0.631 | 0.311 | 0.422 | 0.422 |
| uci_household (kW) | Forecast-SEA | 0.439 | 0.663 | 0.335 | 0.453 | 0.452 |
| uci_household (kW) | Seasonal naive 24h | 0.510 | 0.770 | 0.513 | 0.510 | 0.508 |

Findings: on RTE Forecast-SEA wins overall but LightGBM is better at 1 h ahead. On UCI LightGBM beats
Forecast-SEA at every highlighted step.

## T4 — Data validation (done, 2026-12-20)
- `src/data/validation.py`: checks sorted/unique datetime index, regular 1h grid, missing-timestamp gaps,
  missing columns, inf, NaN fraction, constant columns, long flat runs. Errors vs warnings; thresholds in `configs/validation.yaml`.
- `scripts/prepare_data.py` now validates before saving and saves nothing on errors.
- `scripts/validate_data.py` checks the existing processed parquet (read-only) → `artifacts/reports/data_validation_<ds>_processed.json`.
- Results on current data: RTE 0 errors, 0 warnings. UCI 0 errors, 2 warnings (Sub_metering_1 flat 631 h, Sub_metering_2 flat 158 h — long zero-use periods, kept).

## T5 — Quantile forecasting (done, 2026-12-20)
- Optional `model.quantiles` (e.g. [0.1, 0.5, 0.9]). Median = `forecast` = baseline + evidence.sum(); other quantiles = median -/+ softplus gaps from extra MIL heads, so P10 <= P50 <= P90.
- Pinball loss when quantiles are set; MSE otherwise. `interval_metrics` (coverage, width, pinball) saved in metrics.json.
- Old bundles (quantiles null) load unchanged. New configs: `forecast_sea_q.yaml`, `forecast_sea_rte_q.yaml` (save to `*_q_v1`, old models untouched).
- Test results, quantile model vs old point model (old in brackets):
  - UCI: MAE 0.416 (0.439) kW, RMSE 0.602 (0.594), MASE 0.628 (0.663); P10-P90 coverage 0.785 (nominal 0.80), width 1.29 kW. Early stop epoch 18.
  - RTE: MAE 1188 (1342) MW, RMSE 1754 (1898), MASE 0.442 (0.499); coverage 0.753, width 3369 MW. Ran all 30 epochs; val still falling.
- Faithfulness (`configs/faithfulness_q.yaml`): UCI ratio 1.13, beats random 77% (old 1.00, 50%); RTE 1.25, 98% (old 1.23, 98%).
- Caveats: intervals slightly under-cover; gain cannot be split between loss change and extra heads; evidence = model sensitivity, not causality.

## T6 — DLinear + TCN neural baselines (done, 2026-12-20)
- `src/models/baselines_nn.py`: DLinear (25 h moving-average trend + remainder, univariate on the target channel) and TCN (6 dilated causal residual blocks over all channels, receptive field 253 h).
- `scripts/train.py` picks the model from `model.name`. It uses the same splits, scaler, trainer and metrics. A full (non-smoke) baseline run writes `artifacts/results/<name>_<dataset>.json` with per-horizon metrics, so the benchmark page lists it.
- Configs: `configs/models/{dlinear,tcn,dlinear_rte,tcn_rte}.yaml`. Bundle READMEs say baselines give no MIL evidence.
- Tests: `tests/test_baselines_nn.py` (shapes, TCN causality, loss falls). Smoke runs on both datasets succeed (≤0.03 GB VRAM).
- Test results (MAE / RMSE / MASE):
  - UCI (kW): DLinear 0.437 / 0.592 / 0.659; TCN 0.428 / 0.579 / 0.646. For comparison: Forecast-SEA point 0.439, quantile P50 0.416, LightGBM 0.418.
  - RTE (MW): DLinear 1465 / 2107 / 0.545; TCN 1816 / 2414 / 0.675. For comparison: Forecast-SEA point 1342, quantile P50 1188, LightGBM 1530.
  - Run times: DLinear 216–265 s, TCN 467–683 s; peak VRAM ≤0.03 GB.
- Reading: on UCI, every learned model lands within about 0.02 kW MAE of the others. On RTE, Forecast-SEA clearly beats the neural baselines. TCN does worst on RTE, possibly underfit with the default settings (no tuning was done).

## T7 — Evidence stability (done, 2026-12-20)
Implemented + tested + experimentally evaluated. `src/explainability/stability.py`, `scripts/stability.py`,
`configs/stability.yaml`, `tests/test_stability.py`. Gaussian noise (std in train-std units) is added to the scaled
input. Gross evidence |e| per (channel, patch) is compared clean vs noisy: Spearman correlation and top-10 overlap.
50 test windows per model (UCI: 44 without gaps), 5 noise draws each. Source: `artifacts/results/stability_*.json`.

| Bundle | σ=0.01 ρ / top10 | σ=0.05 | σ=0.1 | σ=0.2 |
|---|---|---|---|---|
| uci_household | 1.000 / 0.99 | 0.999 / 0.95 | 0.997 / 0.92 | 0.986 / 0.84 |
| force_rte | 1.000 / 0.99 | 0.997 / 0.95 | 0.990 / 0.90 | 0.970 / 0.82 |
| uci_household_q | 1.000 / 0.99 | 0.997 / 0.95 | 0.990 / 0.91 | 0.969 / 0.80 |
| force_rte_q | 1.000 / 0.99 | 0.997 / 0.96 | 0.989 / 0.93 | 0.969 / 0.84 |

Caveat: a high Spearman score over all C×M instances is partly driven by the many low-evidence instances. The top-10
overlap is the stricter measure. Stability means the evidence is consistent; it does not show the evidence is correct.

## T8 — Deviation events and change points (done, 2026-12-20)
- `src/causal/deviation.py`: past-only rolling MAD z-score, two-sided CUSUM, event grouping (start/end/severity/direction).
- `src/causal/changepoint.py`: PELT (`ruptures`, l2 cost) + segment mean-shift table.
- `scripts/deviation.py` + `configs/deviation.yaml`: residual = actual − P50 forecast over back-to-back 24 h test blocks.
- Results (artifacts/results/deviation_*.json): UCI 4416 h → 93 z-flags, 66 events, 88 CUSUM alarms, 3 PELT segments;
  RTE 2448 h → 40 z-flags, 10 events, 77 CUSUM alarms, 13 PELT segments.
- Events are statistical deviations of actual vs forecast, not physical causes. Tests: `tests/test_deviation.py` (5).

## T9 — Counterfactual strategies (done, 2026-12-20)
- `src/causal/counterfactual.py`: replacement strategies mean (train), median (rest of window), rolling (N h before the
  slice), seasonal (same hour one period earlier), user value; optional clipping to train-split (min, max), `n_clipped` reported.
  The old `value=` call still works (= user strategy). Float32/int columns are cast before replacement.
- `scripts/counterfactual.py` + `configs/counterfactual.yaml`: replace the last 24 h of each channel on clean test windows.
- Results (artifacts/results/counterfactual_*.json): UCI 26 windows, RTE 30. Top-5 channel overlap between strategies
  0.8–1.0 on both. Magnitudes depend on the strategy: RTE `consommation` 7568 (mean) vs 1839 (seasonal), in target units.
  Seasonal leaves calendar features nearly unchanged (they repeat daily), so their sensitivity is ~0 there.
- Label: counterfactual sensitivity of the model, not a physical cause. Tests: `tests/test_counterfactual.py` (4). Suite: 56 passed.

## T10 — Investigation reports (done, 2026-12-20)
- `src/investigation/report.py`, `scripts/investigate.py`, `configs/investigation.yaml`: for the 5 most severe T8 z-events
  per model, forecast vs actual on the event hours (past-only lookback) plus three rankings kept separate and never merged:
  MIL evidence (gross), counterfactual sensitivity (median strategy, train-range clipped), and Granger p-values
  (720 h past-only, Bonferroni). Top-5 overlap between rankings is reported. Output: artifacts/reports/<name>/event_*.{json,html}.
- Results (10 reports): MIL vs CF top-5 overlap 0.8–1.0. Granger tops are often calendar features (hour_cos for all RTE events),
  which reflects daily periodicity, not a driver. Every report states that none of the rankings proves physical causality.
- Tests: `tests/test_report.py` (2). Suite: 58 passed.

## T11 — Monitoring (done, 2026-12-20)
- `src/monitoring/` (prediction_log, drift, alerts, registry), `scripts/monitor.py`, `configs/monitoring.yaml`.
  A **replay** of the held-out test split, not live traffic: a forecast is issued every 24 h from past-only windows (gaps skipped)
  and logged to JSONL. Actuals are joined by timestamp, giving a 7-day rolling MAE/RMSE. Feature PSI is computed for the last
  168 test hours against the train split. Alerts fire when rolling MAE exceeds 1.5× the test MAE, at PSI ≥ 0.10 (warning)
  and at PSI ≥ 0.25 (alert). Alerts are informational only; nothing retrains automatically.
  Output: artifacts/monitoring/<name>/{predictions.jsonl, rolling_metrics.csv, summary.json} and artifacts/monitoring/registry.json.
- Results:
  - UCI: 193 issues, latest rolling MAE 0.511 against a test MAE of 0.439, so no error alert. There are 4 PSI alerts (Global_intensity 0.78, …) and 1 warning (Voltage).
  - RTE: 109 issues, latest rolling MAE 1581 against a test MAE of 1342. Every load and generation channel is in PSI alert (gaz 7.6, temperature 5.1).
    The RTE drift window is the Christmas week. One winter week compared with the whole train distribution inflates PSI, so this reflects seasonality as much as drift.
  - The registry has 15 bundles, built only from metrics files already on disk.
- Fix: RTE timestamps carry mixed DST offsets, so log times are normalised to UTC before the join.
- Tests: `tests/test_monitoring.py` (4). Suite: 62 passed.

## T12 — FastAPI service (done, 2026-12-20)
- `api/main.py` with settings in `configs/api.yaml`. It uses the same `Predictor` as the dashboard and imports nothing from `src/training`.
- Endpoints: `GET /health`, `GET /models` (complete, non-smoke forecast_sea bundles only), `GET /models/{name}/schema` and `POST /predict`.
- `POST /predict` returns:
  - forecast and baseline
  - evidence per channel, shape [H, C]
  - the top-k drivers
  - the additivity error
  - a note that the evidence is model-attributed, not a root cause
- The API rejects unknown names, path-like names and smoke bundles (404), too few rows, NaN windows and missing features (422), and oversized bodies (413).
- New dependencies: fastapi, uvicorn, httpx.
- Tested: `tests/test_api.py` (3 tests). Not load-tested or benchmarked.
- Run: `.\.venv\Scripts\uvicorn.exe api.main:app --port 8000`

## T13 — Dashboard pages (done, 2026-12-20)
- `app/services/artifact_service.py` is a read-only loader with no Streamlit. Every loader returns None or an empty result when a file is missing, and each page then shows a hint naming the script that creates the file.
- New pages in the "Workspace" nav group:
  - **Investigation workspace**: lists the T10 reports. It shows the event, the additivity error, the forecast chart, and the MIL, counterfactual and Granger rankings in separate columns with their top-k overlap. The HTML report can be downloaded.
  - **Scenario lab**: reruns the saved UCI model with one channel edited over the last N hours (mean, median, rolling, seasonal or a user value). It also shows the saved T9 sensitivity table. Values are not clipped to the training range here, and the page says so.
  - **Monitoring**: shows the T11 replay summary, rolling MAE and RMSE, PSI and alerts, labelled as a replay, not live traffic.
  - **System**: shows the Python, torch and GPU detected at runtime, and the local registry with smoke bundles hidden by default.
- Tested: `tests/test_artifact_service.py` (3 tests). All four pages were checked in a real Streamlit server, plus a headless AppTest.
- Known issues:
  - The first page load after server start once failed with "partially initialized module pandas". A reload fixed it. This looks like a startup import race and was not fixed.
  - The scenario lab uses only the UCI bundle from `configs/dashboard.yaml`.

## T14 — Efficiency benchmark (done, 2026-12-20)
- `scripts/benchmark_efficiency.py` (settings: `configs/efficiency.yaml`) loads every complete, non-smoke bundle in `models/saved/` with `weights_only=True`. For each it measures:
  - the parameter count and the weights file size
  - forward-pass latency (median and p90 over 50 runs, after 5 warmup runs) at batch 1 and batch 8, on CPU and on CUDA (FP16 autocast)
  - peak CUDA memory allocated
- Results go to `artifacts/results/efficiency.json`, along with the environment details.
- Measured on an RTX 3050 6 GB Laptop with 8 CPU threads (one run):

| Model | Params | Latency, CPU batch 1 | Latency, CUDA batch 1 | Peak GPU memory (batch 8) |
|---|---|---|---|---|
| DLinear | 8.1k | 0.3 ms | 1.3 ms | about 8 MB |
| Forecast-SEA | 135k | 6–7 ms | 7–9 ms | about 10 MB |
| Forecast-SEA quantile | 142k | 6–8 ms | 11 ms | about 10 MB |
| TCN | 140k | 7 ms | 6 ms | about 10 MB |

- Limits:
  - Inputs are random tensors, which is fine because latency does not depend on the values.
  - The timings cover the model forward pass only. Scaling, pandas and evidence post-processing are not included.
  - Timings vary from run to run by roughly ±30% on this laptop.
  - At batch 1 the GPU is not faster than the CPU, because kernel-launch overhead dominates for models this small.
  - CPU RAM is not measured because the per-process figures were too noisy.
- Tested: `tests/test_benchmark_efficiency.py` (2 tests).
