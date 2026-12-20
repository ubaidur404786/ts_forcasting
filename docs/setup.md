# Environment setup (Windows 11, PowerShell)

Run from the project folder `D:\Documents\portfolio_projects\ts_forcasting`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts/check_env.py
```

If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Why cu126
The NVIDIA driver (592.82) reports CUDA 13.1, which runs any CUDA 12.x wheel.
The PyTorch wheel bundles its own CUDA runtime, so no CUDA Toolkit install is needed.
The download is ~2.5 GB.

## Hardware detected (Phase 1)
- GPU: NVIDIA GeForce RTX 3050 Laptop, 6 GB VRAM (plan said 3060; same VRAM budget)
- RAM: 7.6 GB usable
- Disk: D: 21 GB free, C: 47 GB free
- Python: 3.11, 3.12, 3.9 installed; project uses 3.11 in `.venv`
