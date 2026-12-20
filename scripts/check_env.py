"""Report Python, RAM, disk and GPU status, and run a tiny CUDA + AMP smoke test."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> int:
    print(f"Python      : {sys.version.split()[0]} ({sys.executable})")
    try:
        import psutil

        vm = psutil.virtual_memory()
        print(f"RAM         : {vm.total / 1e9:.1f} GB total, {vm.available / 1e9:.1f} GB available")
    except ImportError:
        print("RAM         : psutil not installed")
    free = shutil.disk_usage(Path(__file__).resolve().parents[1]).free
    print(f"Disk free   : {free / 1e9:.1f} GB (project drive)")

    try:
        import torch
    except ImportError:
        print("torch       : NOT INSTALLED - see docs/setup.md")
        return 1

    print(f"torch       : {torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("CUDA        : NOT available - CPU fallback only")
        return 1

    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"GPU         : {props.name}, {total_b / 1e9:.1f} GB total, {free_b / 1e9:.1f} GB free")

    # Minimal forward/backward with FP16 autocast on a model-sized tensor.
    x = torch.randn(8, 168, 6, device="cuda")
    layer = torch.nn.Linear(6, 64).cuda()
    scaler = torch.amp.GradScaler("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        loss = layer(x).pow(2).mean()
    scaler.scale(loss).backward()
    torch.cuda.synchronize()
    print(f"AMP test    : OK (loss={loss.item():.4f}, peak mem {torch.cuda.max_memory_allocated() / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
