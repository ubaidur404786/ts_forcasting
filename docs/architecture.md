# Forecast-SEA architecture

| Stage | Module (planned path) | Shape |
|---|---|---|
| Scaled input | `src/data/windowing.py` | `[B, L=168, C]` |
| Patching | `src/data/patch_generator.py` | `[B, C, M, P=24]`, stride 12 → M=13 |
| Patch embed + pos. enc. | `src/models/encoders/` | `[B, C, M, D=64]` |
| SEA multi-scale conv (k=3,5,7) | `src/models/encoders/` | added to patch embeddings |
| Transformer (2 layers, 4 heads), channel-independent | `src/models/encoders/` | `[B·C, M, D]` |
| Channel embedding | `src/models/mil/` | instance = (c, m) |
| Gate `σ(g(z))`, contribution `f(z)` per horizon | `src/models/mil/` | `[B, H, C, M]` each |
| Evidence = gate × contribution | `src/models/mil/` | `[B, H, C, M]` |
| Forecast = baseline + Σ evidence | `src/models/forecast_head.py` | `[B, H]` |

Invariant tested in `tests/`: `forecast == baseline + evidence.sum((-1, -2))`.
Attention weights are never shown as explanations; only the signed evidence is.
MIL evidence is labelled as a model attribution, not as a causal root cause.
