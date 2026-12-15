from __future__ import annotations

"""Robustness evaluation under controlled input perturbations.

Applies a fixed suite of perturbations (Gaussian noise, blur,
brightness/contrast, JPEG compression artifacts, resolution change) to model
inputs and measures metric degradation relative to the unmodified baseline.

Robustness results are kept strictly separate from standard benchmark results:
``run_robustness_evaluation`` returns a report tagged ``kind="robustness"``
that must not be merged into benchmark tables.
"""

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .evaluator import evaluate_model


def _as_float_img(t: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    """Return float tensor plus observed (min, max) for range-aware perturbation."""
    x = t.detach().float()
    return x, float(x.min().item()), float(x.max().item())


def gaussian_noise(sigma: float = 0.05) -> Callable[[torch.Tensor], torch.Tensor]:
    """Additive Gaussian noise. ``sigma`` is relative to observed value range."""
    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x, lo, hi = _as_float_img(imgs)
        scale = max(hi - lo, 1e-6)
        noise = torch.randn_like(x) * (sigma * scale)
        return (x + noise).clamp(lo, hi)
    return _t


def gaussian_blur(sigma: float = 1.0, kernel: int = 5) -> Callable[[torch.Tensor], torch.Tensor]:
    """Gaussian blur via depthwise conv (per-channel, same padding)."""
    coords = torch.arange(kernel, dtype=torch.float32) - kernel // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    kx = g.view(1, 1, 1, kernel)
    ky = g.view(1, 1, kernel, 1)

    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x = imgs.detach().float()
        b, c, h, w = x.shape
        # depthwise blur: one kernel applied per channel via groups=c
        kx = g.view(1, 1, 1, kernel).expand(c, 1, 1, kernel).contiguous()
        ky = g.view(1, 1, kernel, 1).expand(c, 1, kernel, 1).contiguous()
        pad = kernel // 2
        xg = F.pad(x, (pad,) * 4, mode="reflect")
        xg = F.conv2d(xg, kx, groups=c)
        xg = F.conv2d(xg, ky, groups=c)
        lo = float(x.min().item())
        hi = 255.0 if float(x.max().item()) > 1.5 else 1.0
        return xg.clamp(lo, hi)
    return _t


def brightness(factor: float = 1.2) -> Callable[[torch.Tensor], torch.Tensor]:
    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x, lo, hi = _as_float_img(imgs)
        return (x * factor).clamp(lo, hi)
    return _t


def contrast(factor: float = 1.2) -> Callable[[torch.Tensor], torch.Tensor]:
    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x, lo, hi = _as_float_img(imgs)
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - mean) * factor + mean).clamp(lo, hi)
    return _t


def jpeg_compression(quality: int = 50) -> Callable[[torch.Tensor], torch.Tensor]:
    """JPEG compression artifacts. Operates per-image on CPU (uint8 HWC)."""
    q = int(max(1, min(100, quality)))

    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x, lo, hi = _as_float_img(imgs)
        device = imgs.device
        b, c, h, w = x.shape
        outs = []
        span = max(hi - lo, 1e-6)
        is_uint8_range = hi > 1.5
        for i in range(b):
            im = x[i].permute(1, 2, 0).cpu().numpy()
            if is_uint8_range:
                u8 = np.clip(im, 0, 255).astype(np.uint8)
            else:
                u8 = np.clip(im / span * 255.0 if span > 1.5 else im * 255.0, 0, 255).astype(np.uint8)
            if u8.shape[-1] == 1:
                u8 = np.repeat(u8, 3, axis=-1)
            elif u8.shape[-1] > 3:
                u8 = u8[..., :3]
            ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                dec = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB).astype(np.float32)
                if not is_uint8_range:
                    dec = dec / 255.0 * span + lo
                # resize back if needed (jpeg keeps size; safety)
                if dec.shape[:2] != (h, w):
                    dec = cv2.resize(dec, (w, h), interpolation=cv2.INTER_LINEAR)
                arr = dec.transpose(2, 0, 1)
                if arr.shape[0] != c:
                    if c == 1:
                        arr = arr[:1]
                    else:
                        arr = np.resize(arr, (c, h, w))
                outs.append(torch.from_numpy(np.ascontiguousarray(arr)))
            else:
                outs.append(x[i].cpu())
        out = torch.stack(outs).to(device)
        return out.clamp(lo, hi)
    return _t


def resolution_change(scale: float = 0.5) -> Callable[[torch.Tensor], torch.Tensor]:
    """Downscale then upscale with bilinear interpolation."""
    s = float(scale)

    def _t(imgs: torch.Tensor) -> torch.Tensor:
        x = imgs.detach().float()
        b, c, h, w = x.shape
        small = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
        return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return _t


DEFAULT_PERTURBATIONS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gaussian_noise_0.05": gaussian_noise(0.05),
    "gaussian_noise_0.10": gaussian_noise(0.10),
    "blur_sigma1": gaussian_blur(1.0, 5),
    "brightness_1.2": brightness(1.2),
    "brightness_0.8": brightness(0.8),
    "contrast_1.2": contrast(1.2),
    "jpeg_q50": jpeg_compression(50),
    "jpeg_q10": jpeg_compression(10),
    "resolution_0.5": resolution_change(0.5),
    "resolution_0.25": resolution_change(0.25),
}


def run_robustness_evaluation(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Optional[Dict[int, str]] = None,
    perturbations: Optional[Dict[str, Callable[[torch.Tensor], torch.Tensor]]] = None,
    threshold: float = 0.5,
    include_absent_classes: bool = False,
    per_image: bool = False,
    use_amp: bool = False,
    metrics: Sequence[str] = ("miou", "mdice", "boundary_iou", "cldice"),
    desc_prefix: str = "Robustness",
) -> Dict[str, Any]:
    """Evaluate baseline + each perturbation; report metric degradation.

    Returns::

        {
          "kind": "robustness",
          "baseline": {<aggregate metrics>},
          "perturbations": {
              "<name>": {"metrics": {...}, "delta": {"miou": ..., ...},
                         "retention_pct": {"miou": ...}}
          }
        }
    """
    perturbations = perturbations or DEFAULT_PERTURBATIONS

    baseline = evaluate_model(
        model, dataloader, device, num_classes,
        class_names=class_names, threshold=threshold,
        include_absent_classes=include_absent_classes,
        per_image=per_image, use_amp=use_amp,
        desc=f"{desc_prefix}: clean",
    )
    base_agg = baseline.get("aggregate", {})

    results: Dict[str, Any] = {
        "kind": "robustness",
        "threshold": threshold,
        "baseline": base_agg,
        "perturbations": {},
    }

    for name, transform in perturbations.items():
        rep = evaluate_model(
            model, dataloader, device, num_classes,
            class_names=class_names, threshold=threshold,
            include_absent_classes=include_absent_classes,
            per_image=per_image, image_transform=transform, use_amp=use_amp,
            desc=f"{desc_prefix}: {name}",
        )
        agg = rep.get("aggregate", {})
        delta: Dict[str, Optional[float]] = {}
        retention: Dict[str, Optional[float]] = {}
        for m in metrics:
            b = base_agg.get(m)
            v = agg.get(m)
            if b is None or v is None:
                delta[m] = None
                retention[m] = None
            else:
                delta[m] = float(v) - float(b)
                retention[m] = (float(v) / float(b) * 100.0) if abs(float(b)) > 1e-9 else None
        results["perturbations"][name] = {
            "metrics": agg,
            "delta": delta,
            "retention_pct": retention,
        }

    return results
