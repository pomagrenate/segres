from __future__ import annotations

"""Optional ONNX export and parity checking.

ONNX is an *optional* feature: ``onnx`` and ``onnxruntime`` are not project
dependencies. All functions raise a clear ``ImportError``-style ``RuntimeError``
when the packages are missing.

``verify_onnx_parity`` compares PyTorch vs ONNX Runtime outputs and reports
the maximum absolute difference; callers decide whether it is within an
acceptable tolerance for their use case.
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def _require_onnx():
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "ONNX export requires optional packages 'onnx' and 'onnxruntime'. "
            "Install them explicitly (they are intentionally not core dependencies)."
        ) from e


def export_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    img_size: Tuple[int, int] = (1024, 1024),
    in_channels: int = 3,
    opset: int = 17,
    dynamic_axes: bool = False,
    simplify: bool = False,
) -> str:
    """Export a segmentation model to ONNX.

    Args:
        dynamic_axes: allow dynamic H/W (note: SOAR pads to multiples of 32
            internally; static shapes are recommended for exact parity).
        simplify: run onnxsim if available.
    """
    _require_onnx()
    import onnx

    model = model.eval()
    dummy = torch.randn(1, in_channels, img_size[0], img_size[1])
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dynamic = None
    if dynamic_axes:
        dynamic = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "height", 3: "width"},
        }

    torch.onnx.export(
        model,
        dummy,
        str(path),
        opset_version=opset,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=dynamic,
        do_constant_folding=True,
    )

    if simplify:
        try:
            import onnxsim

            onnx_model, check = onnxsim.simplify(str(path))
            if check:
                onnx.save(onnx_model, str(path))
        except ImportError:
            pass

    # sanity check the exported graph
    onnx.checker.check_model(str(path))
    return str(path)


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: str | Path,
    img_size: Tuple[int, int] = (256, 256),
    in_channels: int = 3,
    device: str = "cpu",
    rtol: float = 1e-3,
    atol: float = 1e-3,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compare PyTorch vs ONNX Runtime logits on a random input.

    Returns max/mean absolute difference and whether outputs agree within
    ``rtol``/``atol`` (allclose semantics on logits).
    """
    _require_onnx()
    import onnxruntime as ort

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model = model.to(dev).eval()

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, in_channels, img_size[0], img_size[1], generator=g)
    with torch.no_grad():
        torch_out = model(x.to(dev)).float().cpu().numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_out = sess.run(None, {input_name: x.numpy().astype(np.float32)})[0]

    diff = np.abs(torch_out - ort_out)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    allclose = bool(np.allclose(torch_out, ort_out, rtol=rtol, atol=atol))

    return {
        "ok": allclose,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "rtol": rtol,
        "atol": atol,
        "img_size": list(img_size),
        "seed": seed,
        "note": "Parity checked on logits; downstream sigmoid/threshold behaviour may differ slightly.",
    }
