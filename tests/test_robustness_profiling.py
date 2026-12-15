from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from soar.evaluation.robustness import (
    DEFAULT_PERTURBATIONS,
    gaussian_noise,
    gaussian_blur,
    brightness,
    contrast,
    jpeg_compression,
    resolution_change,
    run_robustness_evaluation,
)
from soar.utils.profiling import profile_inference, compare_profiles


def _img():
    torch.manual_seed(0)
    return torch.rand(1, 3, 32, 32)


def test_perturbations_preserve_shape_and_range():
    x = _img()
    for name, fn in DEFAULT_PERTURBATIONS.items():
        y = fn(x.clone())
        assert y.shape == x.shape, name
        assert torch.isfinite(y).all(), name


def test_gaussian_noise_changes_pixels():
    x = _img()
    noisy = gaussian_noise(0.2)(x.clone())
    assert not torch.allclose(noisy, x)


def test_brightness_direction():
    x = _img()
    bright = brightness(1.5)(x.clone())
    dark = brightness(0.5)(x.clone())
    assert bright.mean() > x.mean()
    assert dark.mean() < x.mean()


def test_jpeg_compression_runs():
    x = (_img() * 255).byte().float() / 255.0
    y = jpeg_compression(50)(x)
    assert y.shape == x.shape


def test_resolution_change_roundtrip():
    x = _img()
    y = resolution_change(0.5)(x)
    assert y.shape == x.shape


class _ConstModel(nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3])


def test_profile_inference_cpu():
    model = _ConstModel()
    rep = profile_inference(
        model, img_size=(32, 32), in_channels=3, batch_size=1,
        device="cpu", warmup_iters=1, measure_iters=3, precision="fp32",
        model_only=True,
    )
    for k in ("params_m", "latency_ms_mean", "latency_ms_p50", "latency_ms_p95",
              "throughput_img_per_sec", "model_size_mb", "environment", "methodology"):
        assert k in rep, k
    assert rep["latency_ms_mean"] > 0
    assert rep["device"] == "cpu"


def test_compare_profiles_warns_on_mismatch():
    r1 = {"img_size": [32, 32], "batch_size": 1, "precision": "fp32",
          "in_channels": 3, "model_only": True, "params_m": 1.0,
          "latency_ms_mean": 10.0, "latency_ms_p95": 12.0,
          "throughput_img_per_sec": 100.0, "peak_memory_gb": None}
    r2 = dict(r1, batch_size=4, params_m=1.0)
    cmp = compare_profiles({"a": r1, "b": r2})
    assert any("batch_size" in w for w in cmp["warnings"])
    cmp2 = compare_profiles({"a": r1, "b": r1})
    assert cmp2["warnings"] == []
