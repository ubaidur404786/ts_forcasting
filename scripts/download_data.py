"""Download the UCI Household Power Consumption dataset (Stage 1).

Usage:
    python scripts/download_data.py [--dataset uci_household] [--force]

Manual fallback: download the zip from
https://archive.ics.uci.edu/dataset/235 and extract
household_power_consumption.txt into data/raw/uci_household/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import requests
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so "src" imports work
MIN_FREE_GB = 1.0  # zip ~20 MB + extracted ~130 MB; keep a safe margin


def download(url: str, dest: Path) -> None:
    """Stream a file to disk with a progress bar (never held fully in RAM)."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def download_force(cfg: dict, raw_dir: Path, force: bool) -> int:
    """RTE eCO2mix + Open-Meteo: two small API exports (a few MB)."""
    from src.data.loaders.force import fetch_rte, fetch_weather
    if shutil.disk_usage(raw_dir).free / 1e9 < MIN_FREE_GB:
        print("Not enough free disk space. Aborting.")
        return 1
    for name, fn in ((cfg["rte_file"], fetch_rte), (cfg["weather_file"], fetch_weather)):
        dest = raw_dir / name
        if dest.exists() and not force:
            print(f"Already present: {dest}")
            continue
        print(f"Downloading {name} ...")
        try:
            fn(cfg, dest)
        except requests.RequestException as e:
            print(f"Download failed: {e}")
            return 1
        print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="uci_household")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / f"configs/datasets/{args.dataset}.yaml").read_text())
    raw_dir = ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset == "force_rte":
        return download_force(cfg, raw_dir, args.force)
    target = raw_dir / cfg["raw_file"]

    if target.exists() and not args.force:
        print(f"Already present: {target}")
        return 0

    free_gb = shutil.disk_usage(raw_dir).free / 1e9
    if free_gb < MIN_FREE_GB:
        print(f"Only {free_gb:.1f} GB free; need {MIN_FREE_GB} GB. Aborting.")
        return 1

    zip_path = raw_dir / "download.zip"
    try:
        download(cfg["download_url"], zip_path)
    except requests.RequestException as e:
        print(f"Download failed: {e}\nSee the manual fallback in this script's docstring.")
        return 1

    with zipfile.ZipFile(zip_path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(cfg["raw_file"]))
        with zf.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    zip_path.unlink()
    print(f"Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
