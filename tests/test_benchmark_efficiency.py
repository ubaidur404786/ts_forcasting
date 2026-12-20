# Tests for scripts/benchmark_efficiency.py on a tiny synthetic bundle (CPU only, fast).
# Run: .\.venv\Scripts\python.exe -m pytest tests/test_benchmark_efficiency.py -q
import importlib.util
import json
from pathlib import Path

import torch

from src.models.baselines_nn import build_nn_baseline

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts/benchmark_efficiency.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _bundle(tmp: Path, name: str) -> Path:
    """Write a minimal DLinear bundle: config, schema, weights."""
    p = tmp / name
    p.mkdir()
    mcfg = {"name": "dlinear", "moving_avg": 5}
    model = build_nn_baseline(mcfg, 3, 24, 6, 0)
    torch.save(model.state_dict(), p / "model_weights.pt")
    (p / "config.json").write_text(json.dumps({"model": mcfg}))
    schema = {"features": ["a", "b", "c"], "lookback": 24, "horizon": 6, "target_index": 0}
    (p / "feature_schema.json").write_text(json.dumps(schema))
    return p


def test_bench_bundle_measures_real_model(tmp_path):
    p = _bundle(tmp_path, "dlinear_t")
    cfg = {"batch_sizes": [1, 2], "warmup": 1, "repeats": 3, "fp16_on_gpu": True}
    r = bench.bench_bundle(p, cfg, ["cpu"])
    model, _, _ = bench.load_model(p)
    assert r["params"] == sum(x.numel() for x in model.parameters()) > 0
    assert r["weights_mb"] > 0
    for b in ("batch_1", "batch_2"):
        lat = r["latency"]["cpu"][b]
        assert 0 < lat["median_ms"] <= lat["p90_ms"]


def test_bundles_skips_smoke_and_incomplete(tmp_path):
    _bundle(tmp_path, "m_v1")
    _bundle(tmp_path, "m_v1_smoke")
    (tmp_path / "broken").mkdir()
    cfg = {"saved_dir": str(tmp_path), "skip_smoke": True}
    assert [p.name for p in bench.bundles(cfg)] == ["m_v1"]
