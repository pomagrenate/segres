from __future__ import annotations

"""Model evaluation runner.

``evaluate_model`` runs a model over a PyTorch DataLoader of segmentation
batches (the same dict batches produced by ``collate_fn``) and produces a
complete, exportable evaluation report via
:class:`SegmentationMetricAccumulator`.

An optional ``image_transform`` hook may be applied to the image tensor
*before* the model call — this is the hook used by the robustness evaluation
suite to inject controlled perturbations.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import SegmentationMetricAccumulator


def _ensure_4d(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 3:
        return x.unsqueeze(0)
    return x


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Optional[Dict[int, str]] = None,
    threshold: float = 0.5,
    include_absent_classes: bool = False,
    exclude_channels: Optional[Sequence[int]] = None,
    compute_boundary_cldice: bool = True,
    per_image: bool = True,
    image_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    use_amp: bool = False,
    desc: str = "Evaluating",
) -> Dict[str, Any]:
    """Run evaluation and return the full report dict.

    Args:
        model: model in eval mode (set internally).
        dataloader: yields dict batches with ``image``, ``mask``,
            ``valid_mask``, ``image_id``.
        device: compute device.
        num_classes: number of foreground channels.
        image_transform: optional ``Tensor[B,C,H,W] -> Tensor`` applied to
            images after transfer to device, before the model.
        use_amp: enable autocast for the forward pass.
    """
    model.eval()
    model.to(device)

    acc = SegmentationMetricAccumulator(
        num_classes=num_classes,
        class_names=class_names,
        device=device,
        threshold=threshold,
        include_absent_classes=include_absent_classes,
        exclude_channels=exclude_channels,
        compute_boundary_cldice=compute_boundary_cldice,
        per_image=per_image,
    )

    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, enabled=(use_amp and device.type == "cuda"))
        if hasattr(torch, "amp")
        else _nullcontext()
    )

    pbar = tqdm(dataloader, desc=desc, leave=False, bar_format="{desc}: {percentage:3.0f}%|{bar:20}{r_bar}")
    for batch in pbar:
        images = _ensure_4d(batch["image"].to(device, non_blocking=True))
        masks = batch.get("mask")
        if masks is not None:
            masks = _ensure_4d(masks.to(device, non_blocking=True))
        else:
            masks = torch.zeros(
                (images.shape[0], num_classes, images.shape[-2], images.shape[-1]),
                device=device, dtype=torch.float32,
            )
        valid = batch.get("valid_mask")
        valid = _ensure_4d(valid.to(device, non_blocking=True)) if valid is not None else None

        if image_transform is not None:
            images = image_transform(images)

        with autocast_ctx:
            logits = model(images)
        probs = torch.sigmoid(logits.float())

        ids = batch.get("image_id")
        acc.update(probs, masks, valid_masks=valid, image_ids=ids)

    return acc.compute()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def export_evaluation_report(
    report: Dict[str, Any],
    out_dir: str | Path,
    prefix: str = "eval",
    include_per_image: bool = True,
) -> Dict[str, str]:
    """Export evaluation report to JSON + CSV files.

    Writes:
      - ``<prefix>.json``      full report (aggregate, per-class, confusion, per-image)
      - ``<prefix>_classes.csv`` per-class metric table
      - ``<prefix>_per_image.csv`` per-image metrics (if present)
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    json_path = out / f"{prefix}.json"
    payload = dict(report)
    if not include_per_image:
        payload = {k: v for k, v in report.items() if k != "per_image"}
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    written["json"] = str(json_path)

    classes_path = out / f"{prefix}_classes.csv"
    rows = []
    for pc in report.get("per_class", []):
        rows.append({
            "class": pc.get("name"),
            "index": pc.get("index"),
            "absent": pc.get("absent"),
            "excluded": pc.get("excluded"),
            "iou": pc.get("iou"),
            "dice": pc.get("dice"),
            "precision": pc.get("precision"),
            "recall": pc.get("recall"),
            "boundary_iou": pc.get("boundary_iou"),
            "cldice": pc.get("cldice"),
            "tp": pc.get("tp"),
            "fp": pc.get("fp"),
            "fn": pc.get("fn"),
            "tn": pc.get("tn"),
            "gt_pixels": pc.get("gt_pixels"),
            "pred_pixels": pc.get("pred_pixels"),
        })
    if rows:
        with open(classes_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        written["classes_csv"] = str(classes_path)

    per_image = report.get("per_image") or []
    if per_image:
        pi_path = out / f"{prefix}_per_image.csv"
        flat_rows = []
        for r in per_image:
            row = {
                "image_id": r.get("image_id"),
                "miou": r.get("miou"),
                "dice": r.get("dice"),
                "has_gt": r.get("has_gt"),
                "pred_pixels": r.get("pred_pixels"),
                "gt_pixels": r.get("gt_pixels"),
            }
            for k, v in (r.get("per_class_iou") or {}).items():
                row[f"iou_{k}"] = v
            flat_rows.append(row)
        with open(pi_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
        written["per_image_csv"] = str(pi_path)

    return written


def _json_default(o: Any) -> Any:
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)
