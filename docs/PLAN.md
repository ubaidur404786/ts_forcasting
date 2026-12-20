# Forecast-SEA — Final Build Plan

One phase per session step. Prompt: **"start phase N"** (uses the `run-phase` skill).
After each phase: run `/compact`. Each phase lists: Needs · Create · Tests · Check.

Milestone that matters most: **Phase 7** — a saved model that reloads and gives the same prediction.

---

## Phase 1 — Setup  [x]
Done: folders, configs, requirements, `scripts/check_env.py`, `scripts/download_data.py`, docs.
Check: `python scripts/check_env.py` prints `AMP test : OK`.

## Phase 2 — UCI data  [x]
Needs: Phase 1, `.venv` working.
Create:
- `src/data/loaders/uci.py` — read raw txt in chunks, parse dates, `?` → NaN.
- `src/data/preprocessing.py` — hourly resample, gap interpolation (≤6 h), calendar features, chronological split, scaler fit on train.
- `scripts/prepare_data.py` — writes `data/processed/uci_household_hourly.parquet`.
- `notebooks/01_eda.ipynb` — short EDA (plots saved to `artifacts/figures/`).
Tests: `tests/test_data.py` (parsing, missing values, feature order, scaler round-trip, split order).
Check: `python scripts/download_data.py` then `python scripts/prepare_data.py` → prints rows, date range, NaN %.

## Phase 3 — Baselines  [x]
Needs: processed parquet.
Create:
- `src/data/windowing.py` — sliding windows `[N, 168, C]` → `[N, 24]`, skips windows with NaN.
- `src/evaluation/metrics.py` — MAE, RMSE, MASE, sMAPE.
- `src/models/baselines.py` — seasonal naive (24 h & 168 h), LightGBM (lag features).
- `scripts/evaluate.py --model seasonal_naive|lightgbm` → `artifacts/results/<model>.json`.
Tests: `tests/test_windowing.py`, `tests/test_metrics.py`.
Check: both baselines print test MAE/RMSE.

## Phase 4 — Patch encoder  [x]
Needs: windowing.
Create:
- `src/data/patch_generator.py` — `[B, L, C]` → `[B, C, M, P]` (P=24, stride 12, M=13).
- `src/models/encoders/patch_encoder.py` — patch embedding + positional encoding + SEA multi-scale conv (k 3/5/7) + 2-layer Transformer, channel-independent → `[B, C, M, D]`.
Tests: `tests/test_encoder.py` (shapes, no NaN, param count < 1M).

## Phase 5 — MIL head (Forecast-SEA)  [x]
Needs: encoder.
Create:
- `src/models/mil/channel_time_mil.py` — channel embedding, per-horizon gate (sigmoid) × signed contribution → evidence `[B, H, C, M]`, optional top-k.
- `src/models/forecast_head.py` — baseline (last value) + Σ evidence.
- `src/models/forecast_sea.py` — full model, returns `{forecast, evidence, baseline}`.
Tests: `tests/test_model.py` — **forecast == baseline + evidence sum** (atol 1e-5), shapes.

## Phase 6 — Training + saving  [x]
Needs: model. Use `safe-train` skill.
Create:
- `src/training/trainer.py` — AdamW, AMP, grad clip, early stopping, best checkpoint, history.
- `src/training/bundle.py` — save the 7-file bundle to `models/saved/forecast_sea_v1/`.
- `scripts/train.py --config ... [--smoke]`.
- Optional: `src/models/baselines_nn.py` (small TCN, PatchTST without MIL) using the same trainer.
Tests: `tests/test_trainer.py` (smoke on CPU with tiny data, loss decreases).
Check: smoke run, then user-approved full run in Terminal panel.

## Phase 7 — Independent inference  [x]  ★ key milestone
Needs: saved bundle.
Create: `src/inference/predict.py` — `Predictor.load(path)`: rebuild model from config, `weights_only=True`, load scaler, validate feature order, `predict(df) → forecast (original units) + evidence`.
Tests: `tests/test_inference.py` — prediction before save == after reload; wrong column order raises error.
Check: `python -m src.inference.predict --model forecast_sea_v1` prints 24 values in kW.

## Phase 8 — Explanations  [x]
Needs: Predictor.
Create: `src/explainability/attribution.py` (channel/patch rankings, +/− split, per-horizon), `src/explainability/faithfulness.py` (deletion/insertion curves, channel ablation, optional Integrated Gradients via captum).
Tests: `tests/test_explain.py` (rankings sum back to forecast − baseline).

## Phase 9 — Root-cause investigation  [x]
Needs: Predictor.
Create: `src/causal/anomaly.py` (residual z-score anomalies), `src/causal/counterfactual.py` (mask/replace channel-patch → rerun model → difference), `src/causal/granger.py` (statsmodels), optional `pcmci.py` (tigramite).
Tests: `tests/test_counterfactual.py`.
Labels only: "model-attributed driver", "candidate causal driver", "counterfactual sensitivity".

## Phase 10 — EvidenceCast dashboard  [x]
Needs: Phases 7–9.
Create: `app/services/model_service.py` (`@st.cache_resource` loader, no training imports), `app/dashboard.py` + `app/pages/` 1_Overview, 2_Forecast, 3_Evidence, 4_Root_Cause, 5_Comparison; CSV downloads; `run_dashboard.bat`.
Tests: `tests/test_services.py`.
Check: `streamlit run app/dashboard.py` and click through all 5 pages.

## Phase 11 — French electricity (RTE / FORCE)  [x]
Needs: working UCI pipeline.
Create: `configs/datasets/force_rte.yaml`, `src/data/loaders/force.py` (small date range, load + temperature + few generation channels + calendar, timezone kept, no leakage), document licence in `docs/dataset_guide.md`. Train `forecast_sea_rte_v1` with the same scripts.

## Phase 12 — Final check + docs  [x]
Full `pytest`, fresh-venv install test, README with real metrics and screenshots, `docs/*_guide.md`, ticked Definition of Done.

---
Optional later: X-IMS TEP loader, SNCF transport loader, quantile intervals (pinball loss).

## Phase 13+ — Improvement programme (see IMPLEMENTATION_PLAN.md)
- [x] Audit + plan + status docs
- [x] T1 Evidence correctness (gross ranking, segment faithfulness, baseline guard)
- [x] T2 Faithfulness script (`scripts/faithfulness.py`, JSON in artifacts/results)
- [x] T3 Per-horizon evaluation, dataset-tagged results, RTE baselines (`scripts/evaluate.py`, `scripts/compare_results.py`)
- [x] T4 Data validation (`src/data/validation.py`, `scripts/validate_data.py`, check in `prepare_data.py`)
- [x] T5 Quantile forecasting (UCI + RTE trained, faithfulness checked)
- [x] T6 DLinear + TCN baselines (UCI + RTE trained)
- [x] T7 Evidence stability (Spearman / top-k under noise, 4 bundles)
- [x] T8 Deviation events (MAD z, CUSUM) + PELT change points on test residuals
- [x] T9 Counterfactual strategies (mean/median/rolling/seasonal/user) + train-range clipping
- [x] T10 Investigation reports (JSON + HTML) with separate MIL / counterfactual / Granger rankings
- [x] T11 Monitoring replay: prediction log, rolling metrics, PSI drift, alerts, local registry
- [x] T12 FastAPI service: /health, /models, /models/{name}/schema, /predict (shared Predictor, MIL evidence)
- [x] T13 Dashboard pages: Investigation workspace, Scenario lab, Monitoring, System (artifact_service, empty states)
- [x] T14 Efficiency benchmark: params, weights size, CPU/GPU latency, peak GPU memory (scripts/benchmark_efficiency.py)
- [x] T15 Dockerfile (CPU, dashboard or API), GitHub Actions CI (pytest, CPU), docs/deployment.md
