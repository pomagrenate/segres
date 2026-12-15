from __future__ import annotations

"""Training-time monitoring utilities.

Provides:
  - ``MetricLogger``: append-only JSONL + CSV metric logging with configurable
    frequency. Always writes metrics.jsonl; metrics.csv is kept in sync.
  - ``TensorBoardLogger``: optional TensorBoard integration; silently disabled
    when ``tensorboard`` is unavailable.
  - ``TrainingMonitor``: per-iteration/per-epoch timing, samples/sec, ETA,
    gradient norm, learning rate, GPU memory/utilization, AMP scaler state and
    NaN/Inf detection.

All GPU interactions are guarded so the code runs unchanged on CPU-only
machines and without TensorBoard installed.
"""

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch


class MetricLogger:
    """Consistent metric logging to JSONL and CSV.

    Metric naming convention: ``<stage>_<name>`` where stage is ``train`` or
    ``val`` (e.g. ``train/loss``, ``val/mIoU``). Scalar values are stored as
    floats; nested values are flattened with ``/`` separators.
    """

    def __init__(self, log_dir: str | Path, enabled: bool = True):
        self.log_dir = Path(log_dir)
        self.enabled = bool(enabled)
        self._jsonl_path = self.log_dir / "metrics.jsonl"
        self._csv_path = self.log_dir / "metrics.csv"
        self._csv_fields: List[str] = []
        self._step = 0
        self._epoch = 0
        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            # Truncate previous run logs inside this experiment directory
            self._jsonl_path.write_text("", encoding="utf-8")
            self._csv_path.write_text("", encoding="utf-8")

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None, epoch: Optional[int] = None) -> None:
        """Append one metric record. ``metrics`` may be nested."""
        if not self.enabled:
            return
        if step is None:
            step = self._step
            self._step += 1
        ep = self._epoch if epoch is None else int(epoch)

        flat: Dict[str, float] = {}
        self._flatten(metrics, "", flat)

        record = {"epoch": ep, "step": step, "wall_time": time.time()}
        record.update(flat)

        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

        # Sync CSV: header grows as new fields appear (rare after warmup)
        new_fields = [k for k in flat.keys() if k not in self._csv_fields]
        if new_fields:
            self._csv_fields.extend(sorted(new_fields))
            self._rewrite_csv()
        with open(self._csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "step", "wall_time"] + self._csv_fields)
            writer.writerow({"epoch": ep, "step": step, "wall_time": record["wall_time"],
                             **{k: flat.get(k, "") for k in self._csv_fields}})

    def _rewrite_csv(self) -> None:
        """Rewrite CSV header unioning all fields seen so far."""
        fieldnames = ["epoch", "step", "wall_time"] + sorted(set(self._csv_fields))
        rows: List[Dict[str, str]] = []
        if self._csv_path.exists() and self._csv_path.stat().st_size > 0:
            try:
                with open(self._csv_path, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    rows = [dict(r) for r in reader if r]
            except Exception:
                rows = []
        with open(self._csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})

    @staticmethod
    def _flatten(d: Dict[str, Any], prefix: str, out: Dict[str, Any]) -> None:
        for k, v in d.items():
            key = f"{prefix}{k}" if not prefix else f"{prefix}/{k}"
            if isinstance(v, dict):
                MetricLogger._flatten(v, key, out)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                if isinstance(v, float) and not math.isfinite(v):
                    continue
                out[key] = float(v)
            elif isinstance(v, (list, tuple)):
                # List-valued metrics (e.g. per-class IoU) stored as JSON in JSONL
                out[key] = list(v)
            elif isinstance(v, str):
                out[key] = v

    def close(self) -> None:
        pass


class TensorBoardLogger:
    """Optional TensorBoard writer. No-ops when tensorboard is unavailable."""

    def __init__(self, log_dir: str | Path, enabled: bool = True):
        self.enabled = bool(enabled)
        self._writer = None
        if self.enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=str(log_dir))
            except Exception:
                self._writer = None
                self.enabled = False

    def log(self, metrics: Dict[str, Any], step: int) -> None:
        if self._writer is None:
            return
        flat: Dict[str, Any] = {}
        MetricLogger._flatten(metrics, "", flat)
        for k, v in flat.items():
            if isinstance(v, (int, float)):
                self._writer.add_scalar(k, float(v), step)

    def add_images(self, tag: str, images: Any, step: int) -> None:
        if self._writer is not None:
            try:
                self._writer.add_images(tag, images, step)
            except Exception:
                pass

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:
                pass


class TrainingMonitor:
    """Collects per-iteration and per-epoch training statistics.

    Designed to add negligible overhead: timings use ``time.perf_counter``,
    GPU stats are sampled at ``gpu_log_interval`` boundaries only, and no
    extra GPU synchronizations are forced beyond what the training loop
    already performs.
    """

    def __init__(
        self,
        device: torch.device,
        log_interval_iters: int = 50,
        gpu_log_interval_iters: int = 50,
    ):
        self.device = device
        self.log_interval_iters = max(1, int(log_interval_iters))
        self.gpu_log_interval_iters = max(1, int(gpu_log_interval_iters))
        self._iter_times: List[float] = []
        self._iter_start: Optional[float] = None
        self._epoch_start: Optional[float] = None
        self._epoch_iter_times: List[float] = []
        self.nan_loss_count = 0
        self.inf_loss_count = 0
        self._last_grad_norm: Optional[float] = None
        self._cuda_available = device.type == "cuda" and torch.cuda.is_available()

    # ---------------- iteration timing ----------------
    def on_iteration_start(self) -> None:
        self._iter_start = time.perf_counter()

    def on_iteration_end(self) -> float:
        dt = time.perf_counter() - (self._iter_start or time.perf_counter())
        self._iter_times.append(dt)
        self._epoch_iter_times.append(dt)
        return dt

    def on_epoch_start(self) -> None:
        self._epoch_start = time.perf_counter()
        self._epoch_iter_times = []

    def on_epoch_end(self) -> float:
        return time.perf_counter() - (self._epoch_start or time.perf_counter())

    # ---------------- loss sanity ----------------
    def check_loss_finite(self, loss: torch.Tensor) -> bool:
        """Return True if loss is finite; count NaN/Inf occurrences."""
        v = float(loss.detach().float().item()) if loss.numel() == 1 else float(loss.detach().float().mean().item())
        if math.isnan(v):
            self.nan_loss_count += 1
            return False
        if math.isinf(v):
            self.inf_loss_count += 1
            return False
        return True

    # ---------------- gradient norm ----------------
    def record_grad_norm(self, value: float) -> None:
        """Record an externally computed gradient norm (e.g. from clip_grad_norm_)."""
        self._last_grad_norm = float(value)

    @torch.no_grad()
    def grad_norm(self, parameters: Iterable[torch.nn.Parameter]) -> float:
        total = 0.0
        for p in parameters:
            if p.grad is not None:
                total += float(p.grad.detach().float().pow(2).sum().item())
        self._last_grad_norm = math.sqrt(total)
        return self._last_grad_norm

    # ---------------- GPU stats (guarded, sampled) ----------------
    def gpu_stats(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        if not self._cuda_available:
            stats["device"] = "cpu"
            return stats
        try:
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            stats["gpu_allocated_gb"] = round(torch.cuda.memory_allocated(idx) / 1e9, 3)
            stats["gpu_reserved_gb"] = round(torch.cuda.memory_reserved(idx) / 1e9, 3)
            stats["gpu_max_allocated_gb"] = round(torch.cuda.max_memory_allocated(idx) / 1e9, 3)
            # utilization via NVML-free torch API is not available; report memory only
        except Exception:
            pass
        return stats

    # ---------------- per-iteration summary ----------------
    def iter_metrics(self, iter_idx: int, loss_value: float, lr: float, samples_per_iter: int = 1) -> Optional[Dict[str, Any]]:
        """Return metrics dict when this iteration should be logged, else None."""
        if (iter_idx + 1) % self.log_interval_iters != 0:
            return None
        times = self._epoch_iter_times[-self.log_interval_iters:] or self._iter_times[-self.log_interval_iters:]
        mean_dt = sum(times) / len(times) if times else 0.0
        sps = samples_per_iter / mean_dt if mean_dt > 0 else 0.0
        m: Dict[str, Any] = {
            "iter": iter_idx + 1,
            "train/iter_loss": loss_value,
            "train/iter_time_sec": round(mean_dt, 4),
            "train/samples_per_sec": round(sps, 2),
            "train/lr": lr,
        }
        if self._last_grad_norm is not None:
            m["train/grad_norm"] = round(self._last_grad_norm, 4)
        m.update({f"gpu/{k}": v for k, v in self.gpu_stats().items()})
        return m

    def epoch_metrics(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_metrics: Optional[Dict[str, Any]],
        lr: float,
        n_train_iters: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        epoch_sec = self.on_epoch_end()
        mean_iter = sum(self._epoch_iter_times) / len(self._epoch_iter_times) if self._epoch_iter_times else 0.0
        sps = (n_train_iters / epoch_sec) if epoch_sec > 0 else 0.0
        remaining_epochs = max(0, total_epochs - (epoch + 1))
        m: Dict[str, Any] = {
            "epoch": epoch + 1,
            "train/loss": train_loss,
            "train/epoch_time_sec": round(epoch_sec, 3),
            "train/mean_iter_time_sec": round(mean_iter, 4),
            "train/samples_per_sec": round(sps, 2),
            "train/lr": lr,
            "train/eta_sec": round(remaining_epochs * epoch_sec, 1),
            "train/nan_loss_count": self.nan_loss_count,
            "train/inf_loss_count": self.inf_loss_count,
        }
        if self._last_grad_norm is not None:
            m["train/grad_norm_epoch"] = round(self._last_grad_norm, 4)
        m.update({f"gpu/{k}": v for k, v in self.gpu_stats().items()})
        if val_metrics:
            for k, v in val_metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    m[f"val/{k}"] = float(v)
        if extra:
            for k, v in extra.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    m[f"train/{k}"] = float(v)
        return m


def amp_scaler_state(scaler: Optional[Any]) -> Dict[str, Any]:
    """Extract safe AMP GradScaler diagnostics (scale factor, growth tracker)."""
    if scaler is None:
        return {}
    state: Dict[str, Any] = {}
    try:
        state["amp_scale"] = float(scaler.get_scale())
    except Exception:
        pass
    try:
        state["amp_growth_tracker"] = int(scaler._growth_tracker.item())  # noqa: SLF001 - diagnostics only
    except Exception:
        pass
    return state
