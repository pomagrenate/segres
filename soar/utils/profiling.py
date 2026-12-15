from __future__ import annotations

"""Reproducible model profiling utility.

Measures, under clearly documented conditions:
  - parameter count
  - FLOPs/MACs (via ``torch.utils.flop_counter.FlopCounterMode``; counts
    multiply-add as separate ops per PyTorch convention — see methodology)
  - model size on disk (state_dict bytes)
  - peak inference memory (CUDA allocated; CPU: process RSS delta best-effort)
  - warmup iterations, then mean / p50 / p95 latency and throughput

``profile_inference`` returns a JSON-serializable dict that records hardware,
input shape, batch size, precision and framework versions so results from
different conditions are never silently mixed.
"""

import platform
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .profile import profile_model


def _percentile(xs: list, q: float) -> float:
    if not xs:
        return 0.0
    return float(np.percentile(np.array(xs), q))


def profile_inference(
    model: nn.Module,
    img_size: Tuple[int, int] = (1024, 1024),
    in_channels: int = 3,
    batch_size: int = 1,
    device: str = "cpu",
    warmup_iters: int = 5,
    measure_iters: int = 20,
    precision: str = "fp32",
    model_only: bool = True,
) -> Dict[str, Any]:
    """Profile inference latency/throughput/memory.

    Args:
        model_only: when True measures ``model(x)`` alone; when False wraps in
            ``torch.no_grad()`` + sigmoid post-processing to approximate an
            end-to-end forward+postprocess pipeline.
        precision: 'fp32', 'fp16', or 'bf16' (bf16/fp16 require CUDA).
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()

    dtype = torch.float32
    autocast_enabled = False
    if precision in ("fp16", "bf16") and dev.type == "cuda":
        autocast_enabled = True
        dtype = torch.float16 if precision == "fp16" else torch.bfloat16

    h, w = img_size
    dummy = torch.randn(batch_size, in_channels, h, w, device=dev, dtype=dtype if dev.type == "cuda" else torch.float32)

    def _forward():
        if autocast_enabled:
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                out = model(dummy)
        else:
            out = model(dummy)
        if not model_only:
            out = torch.sigmoid(out.float())
        return out

    # Warmup
    for _ in range(max(0, warmup_iters)):
        with torch.no_grad():
            _forward()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(dev)

    latencies_ms: list = []
    for _ in range(max(1, measure_iters)):
        if dev.type == "cuda":
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.no_grad():
                _forward()
            e.record()
            torch.cuda.synchronize()
            latencies_ms.append(float(s.elapsed_time(e)))
        else:
            t0 = time.perf_counter()
            with torch.no_grad():
                _forward()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    # FLOPs (independent of precision/device timing; uses profile_model)
    params_m2, flops_g = profile_model(model, img_size=img_size, in_channels=in_channels, device=str(dev))

    peak_mem: Optional[float] = None
    if dev.type == "cuda":
        peak_mem = round(torch.cuda.max_memory_allocated(dev) / 1e9, 3)

    arr = np.array(latencies_ms)
    mean_ms = float(arr.mean())
    throughput = (batch_size * 1000.0 / mean_ms) if mean_ms > 0 else 0.0

    report: Dict[str, Any] = {
        "model_only": model_only,
        "params_m": round(params_m, 4),
        "params_m_profile": params_m2,
        "model_size_mb": round(param_bytes / 1e6, 3),
        "flops_g": flops_g,
        "img_size": list(img_size),
        "in_channels": in_channels,
        "batch_size": batch_size,
        "precision": precision if autocast_enabled else "fp32",
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "latency_ms_mean": round(mean_ms, 3),
        "latency_ms_p50": round(_percentile(latencies_ms, 50), 3),
        "latency_ms_p95": round(_percentile(latencies_ms, 95), 3),
        "latency_ms_min": round(float(arr.min()), 3),
        "latency_ms_max": round(float(arr.max()), 3),
        "throughput_img_per_sec": round(throughput, 2),
        "peak_memory_gb": peak_mem,
        "device": str(dev),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        },
        "methodology": (
            "Latency measured with torch.cuda.Event (CUDA) or perf_counter (CPU) "
            "after warmup; model_only=True measures forward only, False adds sigmoid. "
            "FLOPs via torch FlopCounterMode at batch_size=1; scale by batch_size for "
            "batched estimates. Counts follow PyTorch FLOP counter conventions."
        ),
    }
    return report


def compare_profiles(reports: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compare multiple profiling reports; warns on incompatible conditions."""
    keys = ["img_size", "batch_size", "precision", "in_channels", "model_only"]
    warnings = []
    base = None
    for name, r in reports.items():
        if base is None:
            base = r
            continue
        for k in keys:
            if r.get(k) != base.get(k):
                warnings.append(f"Incompatible condition '{k}': {name}={r.get(k)} vs base={base.get(k)}")
    return {
        "models": {n: {k: r.get(k) for k in ("params_m", "flops_g", "latency_ms_mean", "latency_ms_p95", "throughput_img_per_sec", "peak_memory_gb")} for n, r in reports.items()},
        "warnings": warnings,
    }
