# Generic training loop: AdamW, FP16 autocast (CUDA), grad clipping, early stopping.
# Used by scripts/train.py. Keeps the best (lowest val loss) weights in memory.
from __future__ import annotations

import copy
import time

import torch
from torch import nn
from torch.utils.data import DataLoader


def pick_device(name: str) -> torch.device:
    """'auto' -> cuda if available, else cpu."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def pinball_loss(q_pred: torch.Tensor, y: torch.Tensor, quantiles: list[float]) -> torch.Tensor:
    """Mean pinball (quantile) loss. q_pred [B, H, Q], y [B, H]."""
    q = torch.tensor(quantiles, device=y.device, dtype=q_pred.dtype)  # [Q]
    err = y.unsqueeze(-1) - q_pred                                     # [B, H, Q]
    return torch.maximum(q * err, (q - 1) * err).mean()


def _loss(out: dict, y: torch.Tensor, model) -> torch.Tensor:
    """MSE for point models; pinball over all quantiles for quantile models."""
    if "quantiles" in out:
        return pinball_loss(out["quantiles"].float(), y, model.quantiles)
    return nn.functional.mse_loss(out["forecast"].float(), y)


def _run_epoch(model, loader, device, opt=None, scaler=None, cfg=None, max_batches=None) -> float:
    """One pass over `loader`. Trains when `opt` is given, else evaluates. Returns mean loss."""
    train = opt is not None
    model.train(train)
    use_amp = bool(cfg and cfg["mixed_precision"]) and device.type == "cuda"
    total, n = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)               # [B, L, C], [B, H]
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=use_amp):
            loss = _loss(model(x), y, model)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                         # clip on real gradient values
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(n, 1)


def fit(model: nn.Module, train_dl: DataLoader, val_dl: DataLoader, cfg: dict,
        device: torch.device, max_batches: int | None = None, epochs: int | None = None) -> dict:
    """Train with early stopping on val loss. Loads best weights back. Returns history."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(device.type, enabled=cfg["mixed_precision"] and device.type == "cuda")
    best, best_state, wait = float("inf"), None, 0
    history = {"train_loss": [], "val_loss": [], "epoch_seconds": []}
    for ep in range(epochs or cfg["epochs"]):
        t0 = time.time()
        tr = _run_epoch(model, train_dl, device, opt, scaler, cfg, max_batches)
        va = _run_epoch(model, val_dl, device, cfg=cfg, max_batches=max_batches)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        history["epoch_seconds"].append(round(time.time() - t0, 1))
        print(f"epoch {ep + 1:3d}  train {tr:.4f}  val {va:.4f}  ({history['epoch_seconds'][-1]}s)", flush=True)
        if va < best:
            best, best_state, wait = va, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["early_stopping_patience"]:
                print("early stopping")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best
    return history


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Forecasts for every batch, concatenated on CPU: [N, H]."""
    model.eval().to(device)
    return torch.cat([model(x.to(device))["forecast"].float().cpu() for x, _ in loader])


@torch.no_grad()
def predict_quantiles(model: nn.Module, loader: DataLoader, device: torch.device) -> torch.Tensor:
    """Quantile forecasts concatenated on CPU: [N, H, Q]. Only for quantile models."""
    model.eval().to(device)
    return torch.cat([model(x.to(device))["quantiles"].float().cpu() for x, _ in loader])
