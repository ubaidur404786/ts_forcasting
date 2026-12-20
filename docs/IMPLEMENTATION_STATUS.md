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
T4 data validation ·
T5 quantiles · T6 DLinear/TCN · T7 stability · T8 deviation/change points · T9 counterfactual
strategies · T10 reports · T11 monitoring · T12 FastAPI · T13 dashboard · T14 efficiency · T15 Docker/CI/docs.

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
