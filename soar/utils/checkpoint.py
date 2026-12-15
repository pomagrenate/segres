from __future__ import annotations

"""Checkpoint save/load utilities.

Features:
  - Atomic writes: checkpoints are written to a temporary file and then
    ``os.replace``d into place, so an interrupted save never leaves a
    truncated ``.pt`` file.
  - Format versioning and integrity verification.
  - Optional RNG state (torch CPU/CUDA, numpy, python random) capture and
    restoration for exact resume reproducibility.
  - Optional payload of resolved config / experiment metadata.
"""

import os
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .ema import ModelEMA

CHECKPOINT_FORMAT_VERSION = 2


def get_rng_states(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Capture CPU + CUDA + numpy + python RNG states."""
    states: Dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return states


def set_rng_states(states: Dict[str, Any], device: Optional[torch.device] = None) -> None:
    """Restore RNG states captured by :func:`get_rng_states`."""
    if "torch_cpu" in states:
        torch.set_rng_state(states["torch_cpu"])
    if "numpy" in states:
        try:
            np.random.set_state(states["numpy"])
        except Exception:
            pass
    if "python" in states:
        try:
            random.setstate(states["python"])
        except Exception:
            pass
    if "torch_cuda_all" in states and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(states["torch_cuda_all"])
        except Exception:
            pass


def _atomic_torch_save(ckpt: Dict[str, Any], filepath: str) -> None:
    """Write checkpoint atomically via temp file + os.replace."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        os.close(fd)
        torch.save(ckpt, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str,
    ema_model: Optional[ModelEMA] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    model_name: Optional[str] = None,
    num_classes: Optional[int] = None,
    class_names: Optional[Dict[int, str]] = None,
    rng_states: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    history: Optional[Dict[str, Any]] = None,
    best_metrics: Optional[Dict[str, Any]] = None,
    best_epoch: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save training checkpoint with optimizer, scheduler, EMA, and AMP scaler state.

    Writes atomically: the file is fully written to a temporary sibling and
    then moved into place, so readers never observe a partial checkpoint.
    """
    ckpt = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "loss": loss,
        "model_name": model_name or getattr(model, "name", model.__class__.__name__),
        "num_classes": num_classes,
        "class_names": class_names,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if ema_model is not None:
        ckpt["ema_state_dict"] = ema_model.state_dict()
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    if rng_states is not None:
        ckpt["rng_states"] = rng_states
    if config is not None:
        ckpt["config"] = config
    if history is not None:
        ckpt["history"] = history
    if best_metrics is not None:
        ckpt["best_metrics"] = best_metrics
    if best_epoch is not None:
        ckpt["best_epoch"] = best_epoch
    if extra is not None:
        ckpt["extra"] = extra

    _atomic_torch_save(ckpt, filepath)


def verify_checkpoint(filepath: str, model: Optional[nn.Module] = None) -> Dict[str, Any]:
    """Validate checkpoint integrity without mutating any model.

    Returns a report dict: ``{"ok": bool, "errors": [...], "info": {...}}``.
    """
    report: Dict[str, Any] = {"ok": False, "errors": [], "info": {}}
    path = Path(filepath)
    if not path.exists():
        report["errors"].append(f"Checkpoint file does not exist: {filepath}")
        return report
    if path.stat().st_size == 0:
        report["errors"].append("Checkpoint file is empty (interrupted write?).")
        return report
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        report["errors"].append(f"Failed to deserialize checkpoint: {e}")
        return report

    if not isinstance(ckpt, dict):
        report["errors"].append("Checkpoint payload is not a dict.")
        return report

    report["info"] = {
        "epoch": ckpt.get("epoch"),
        "loss": ckpt.get("loss"),
        "model_name": ckpt.get("model_name"),
        "num_classes": ckpt.get("num_classes"),
        "format_version": ckpt.get("format_version", 1),
        "has_optimizer": "optimizer_state_dict" in ckpt,
        "has_scheduler": "scheduler_state_dict" in ckpt,
        "has_scaler": "scaler_state_dict" in ckpt,
        "has_ema": "ema_state_dict" in ckpt,
        "has_rng": "rng_states" in ckpt,
        "has_config": "config" in ckpt,
        "has_history": "history" in ckpt,
    }

    sd = ckpt.get("model_state_dict") or ckpt.get("state_dict")
    if sd is None:
        report["errors"].append("Checkpoint has no model state dict.")
    else:
        report["info"]["model_state_dict_keys"] = len(sd)
        if model is not None:
            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(sd.keys())
            missing = model_keys - ckpt_keys
            unexpected = ckpt_keys - model_keys
            if missing:
                report["errors"].append(f"Checkpoint missing {len(missing)} model keys (e.g. {sorted(missing)[:3]})")
            if unexpected:
                report["errors"].append(f"Checkpoint has {len(unexpected)} unexpected keys (e.g. {sorted(unexpected)[:3]})")
            # shape check on common keys
            mismatched = [
                k for k in (model_keys & ckpt_keys)
                if hasattr(sd[k], "shape") and sd[k].shape != model.state_dict()[k].shape
            ]
            if mismatched:
                report["errors"].append(f"{len(mismatched)} parameter shape mismatches (e.g. {mismatched[:3]})")

    report["ok"] = len(report["errors"]) == 0
    return report


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    ema_model: Optional[ModelEMA] = None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    device: str = "cpu",
    restore_rng: bool = False,
    rng_device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load training checkpoint.

    Args:
        restore_rng: If True, restore RNG states stored in the checkpoint
            (torch CPU/CUDA, numpy, python random). Missing states are skipped.
        rng_device: Device context used to decide whether CUDA RNG states apply.
    """
    ckpt = torch.load(filepath, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        model.load_state_dict(ckpt["state_dict"])
    elif isinstance(ckpt, nn.Module):
        model.load_state_dict(ckpt.state_dict())
    else:
        model.load_state_dict(ckpt)

    if optimizer is not None and isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if ema_model is not None and isinstance(ckpt, dict) and "ema_state_dict" in ckpt:
        ema_model.load_state_dict(ckpt["ema_state_dict"])
    if scheduler is not None and isinstance(ckpt, dict) and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and isinstance(ckpt, dict) and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    if restore_rng and isinstance(ckpt, dict) and "rng_states" in ckpt:
        set_rng_states(ckpt["rng_states"], device=rng_device)

    return {
        "epoch": ckpt.get("epoch", 0) if isinstance(ckpt, dict) else 0,
        "loss": ckpt.get("loss", float("inf")) if isinstance(ckpt, dict) else float("inf"),
        "model_name": ckpt.get("model_name") if isinstance(ckpt, dict) else None,
        "num_classes": ckpt.get("num_classes") if isinstance(ckpt, dict) else None,
        "class_names": ckpt.get("class_names") if isinstance(ckpt, dict) else None,
        "history": ckpt.get("history") if isinstance(ckpt, dict) else None,
        "best_metrics": ckpt.get("best_metrics") if isinstance(ckpt, dict) else None,
        "best_epoch": ckpt.get("best_epoch") if isinstance(ckpt, dict) else None,
        "config": ckpt.get("config") if isinstance(ckpt, dict) else None,
        "checkpoint": ckpt,
    }
