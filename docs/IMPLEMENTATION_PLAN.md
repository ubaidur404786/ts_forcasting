# Implementation Plan (Phases 13+)

One task per session. Each task: implement → test → update `IMPLEMENTATION_STATUS.md`.
No full training without user approval (smoke first).

| # | Task | Files | Tests | Acceptance |
|---|---|---|---|---|
| T1 | **Evidence correctness**: gross vs net ranking; disjoint-segment masking protocol; random-order faithfulness baseline; fix `seasonal_naive` baseline for H≠24 | `src/explainability/attribution.py`, `src/explainability/faithfulness.py`, `src/models/forecast_head.py`, `app/views/evidence.py` | `tests/test_explain.py`, `tests/test_model.py` | Cancelling channel ranks high by gross; segment masks are disjoint and cover window; faithfulness report compares MIL vs random; baseline errors loudly when invalid |
| T2 | **Faithfulness script** over N test windows, saved JSON | `scripts/faithfulness.py`, config block | smoke test on synthetic bundle | Real numbers written to `artifacts/results/`, never hard-coded |
| T3 | **Per-horizon evaluation** + dataset-tagged results; RTE baselines | `src/evaluation/metrics.py`, `scripts/evaluate.py`, `configs/models/baselines*.yaml` | `tests/test_metrics.py` | Metrics per step and at 1/6/24 h; JSON has `dataset` key; comparison filters by dataset |
| T4 | **Data validation module** + report | `src/data/validation.py`, `scripts/prepare_data.py` | `tests/test_validation.py` | Detects duplicates, gaps, irregular freq, constants, inf |
| T5 | **Quantile forecasting** (P10/P50/P90): per-quantile MIL contrib heads, pinball loss, coverage/width metrics, bundle compat (old bundles = point) | model, trainer, predict, metrics | ordering, pinball, old-bundle load | P50 keeps additivity; `P10≤P50≤P90` enforced; needs retrain (ask user) |
| T6 | DLinear + TCN baselines | `src/models/baselines_nn.py` | shapes, smoke | Same splits/metrics |
| T7 | Evidence stability | `src/explainability/stability.py` | rank-corr test | Spearman/top-k overlap under noise |
| T8 | Deviation events, MAD z, CUSUM, PELT (`ruptures` — ask before adding) | `src/causal/deviation.py`, `changepoint.py` | synthetic step tests | Events with start/end/severity |
| T9 | Counterfactual strategies + range clipping | `src/causal/counterfactual.py` | tests | median / rolling / seasonal / user |
| T10 | Investigation report JSON + HTML | `src/investigation/report.py` | report test | Separate MIL / CF / statistical rankings |
| T11 | Monitoring: prediction log, rolling metrics, PSI drift, alerts, local registry | `src/monitoring/` | tests | No auto-retrain |
| T12 | FastAPI service sharing `Predictor` | `api/` | `tests/test_api.py` (TestClient) | Endpoints in master prompt |
| T13 | Dashboard pages (Investigation workspace, Scenario lab, Monitoring, System) | `app/views/` | service tests | Empty states, no fake data |
| T14 | Efficiency benchmark | `scripts/benchmark_efficiency.py` | — | Measured params/latency/memory |
| T15 | Dockerfile, CI, docs set | root, `.github/`, `docs/` | CI runs pytest on synthetic data | |
