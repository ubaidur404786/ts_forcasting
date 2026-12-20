# T14: measure params, weights size, inference latency and peak GPU memory of saved bundles.
# Run: .\.venv\Scripts\python.exe scripts/benchmark_efficiency.py [--repeats 50] [--cpu-only]
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.baselines_nn import build_nn_baseline  # noqa: E402
from src.models.forecast_sea import ForecastSEA  # noqa: E402



def load_model(path: Path) -> tuple[torch.nn.Module, dict, str]:
    """Rebuild the model from config + schema and load weights (weights_only=True)."""
    cfg = json.loads((path / "config.json").read_text())
    schema = json.loads((path / "feature_schema.json").read_text())
    mcfg = cfg["model"]
    name = mcfg.get("name", "forecast_sea")
    args = (len(schema["features"]), schema["lookback"], schema["horizon"], schema["target_index"])
    model = ForecastSEA(mcfg, *args) if name == "forecast_sea" else build_nn_baseline(mcfg, *args)
    model.load_state_dict(torch.load(path / "model_weights.pt", map_location="cpu", weights_only=True))
    return model.eval(), schema, name


def time_forward(model, x: torch.Tensor, warmup: int, repeats: int, fp16: bool) -> list[float]:
    """Wall-clock ms per forward pass. Inputs are random: latency does not depend on values."""
    cuda = x.is_cuda
    times = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda and fp16):
        for i in range(warmup + repeats):
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()  # wait for the GPU, or we only time the kernel launch
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return times


def summarize(times: list[float]) -> dict:
    s = sorted(times)
    return {"median_ms": round(statistics.median(s), 3), "p90_ms": round(s[int(0.9 * (len(s) - 1))], 3)}


def bench_device(model, shape: tuple, device: str, cfg: dict) -> dict:
    """Latency per batch size on one device; peak memory on CUDA."""
    model = model.to(device)
    out = {}
    for b in cfg["batch_sizes"]:
        x = torch.randn(b, *shape, device=device)  # [B, L, C]
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        res = summarize(time_forward(model, x, cfg["warmup"], cfg["repeats"], cfg["fp16_on_gpu"]))
        if device == "cuda":
            res["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        out[f"batch_{b}"] = res
    model.to("cpu")
    return out


def bench_bundle(path: Path, cfg: dict, devices: list[str]) -> dict:
    model, schema, name = load_model(path)
    shape = (schema["lookback"], len(schema["features"]))
    return {
        "bundle": path.name, "model": name, "lookback": shape[0], "channels": shape[1],
        "horizon": schema["horizon"],
        "params": sum(p.numel() for p in model.parameters()),
        "weights_mb": round((path / "model_weights.pt").stat().st_size / 2**20, 3),
        "latency": {d: bench_device(model, shape, d, cfg) for d in devices},
    }


def bundles(cfg: dict) -> list[Path]:
    """Complete bundles only (weights + schema present), smoke bundles skipped if configured."""
    found = []
    for p in sorted((ROOT / cfg["saved_dir"]).iterdir()):
        if cfg["skip_smoke"] and p.name.endswith("_smoke"):
            continue
        if (p / "model_weights.pt").exists() and (p / "feature_schema.json").exists():
            found.append(p)
    return found


def env_info() -> dict:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"python": platform.python_version(), "torch": torch.__version__, "os": platform.platform(),
            "cpu": platform.processor(), "cpu_threads": torch.get_num_threads(), "gpu": gpu}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/efficiency.yaml")
    ap.add_argument("--repeats", type=int)
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    if a.repeats:
        cfg["repeats"] = a.repeats
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() and not a.cpu_only else [])
    rows = []
    for p in bundles(cfg):
        r = bench_bundle(p, cfg, devices)
        rows.append(r)
        lat = "  ".join(f"{d} b1={r['latency'][d]['batch_1']['median_ms']}ms" for d in devices)
        print(f"{r['bundle']:<24} params={r['params']:>9,}  {lat}")
    res = {"created": datetime.now().isoformat(timespec="seconds"), "env": env_info(),
           "settings": {k: cfg[k] for k in ("batch_sizes", "warmup", "repeats", "fp16_on_gpu")},
           "note": "Measured on this machine with random inputs; timings vary run to run.",
           "results": rows}
    out = ROOT / cfg["out"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
