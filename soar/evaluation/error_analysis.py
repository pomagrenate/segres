from __future__ import annotations

"""Evaluation-time error analysis and visualization artifacts.

Generates, for a configurable number of samples:
  - input image / GT mask / predicted mask panels
  - false-positive and false-negative maps
  - boundary-error visualization
  - best- and worst-performing samples ranked by per-image mIoU
  - per-class confusion matrix heatmap (PNG)

All outputs are written under ``out_dir`` with hard caps on artifact counts
to avoid unbounded directories.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PALETTE = [
    (0, 0, 255), (0, 255, 0), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (0, 165, 255), (255, 128, 0), (128, 255, 0),
]


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Convert float/uint image array (CHW or HWC) to uint8 HWC RGB."""
    a = img
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    elif a.shape[-1] > 3:
        a = a[..., :3]
    a = a.astype(np.float32)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-6:
        out = np.zeros_like(a, dtype=np.uint8)
    elif hi <= 1.5 and lo >= -0.5:
        out = np.clip((a - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    else:
        out = np.clip(a, 0, 255).astype(np.uint8)
    return out


def _colorize_binary(masks_chw: np.ndarray, palette: Sequence[Tuple[int, int, int]] = PALETTE) -> np.ndarray:
    """Colorize (C,H,W) binary masks into an RGB image."""
    c, h, w = masks_chw.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(min(c, len(palette))):
        m = masks_chw[ch] > 0.5
        col = palette[ch % len(palette)]
        for i in range(3):
            out[:, :, i] = np.maximum(out[:, :, i], m * col[i])
    return out


def _boundary_np(mask_chw: np.ndarray, d: int = 2) -> np.ndarray:
    """Numpy morphological boundary via cv2 erosion (matches d-band approx)."""
    k = 2 * d + 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = np.zeros_like(mask_chw, dtype=bool)
    for c in range(mask_chw.shape[0]):
        m = (mask_chw[c] > 0.5).astype(np.uint8)
        er = cv2.erode(m, ker)
        out[c] = (m - er) > 0
    return out


def _save_panel_strip(
    panels: List[np.ndarray],
    titles: List[str],
    out_path: Path,
    preview_size: Tuple[int, int] = (512, 512),
) -> None:
    resized = [cv2.resize(p, preview_size, interpolation=cv2.INTER_AREA) for p in panels]
    for p, t in zip(resized, titles):
        cv2.rectangle(p, (0, 0), (p.shape[1], 24), (30, 30, 30), -1)
        cv2.putText(p, t, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    strip = np.hstack(resized)
    cv2.imwrite(str(out_path), strip, [cv2.IMWRITE_PNG_COMPRESSION, 2])


@torch.no_grad()
def generate_error_analysis(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Optional[Dict[int, str]] = None,
    out_dir: str | Path = "eval_artifacts",
    top_k: int = 5,
    bottom_k: int = 5,
    threshold: float = 0.5,
    max_fp_fn_samples: int = 10,
    preview_size: Tuple[int, int] = (512, 512),
    desc: str = "Error analysis",
) -> Dict[str, Any]:
    """Run inference once, rank samples by per-image mIoU and emit artifacts.

    Returns a summary dict with per-image scores and written file paths.
    """
    out = Path(out_dir)
    strips_dir = out / "strips"
    fp_fn_dir = out / "fp_fn_maps"
    for d in (out, strips_dir, fp_fn_dir):
        d.mkdir(parents=True, exist_ok=True)

    model.eval()
    model.to(device)

    records: List[Dict[str, Any]] = []
    pbar = tqdm(dataloader, desc=desc, leave=False, bar_format="{desc}: {percentage:3.0f}%|{bar:20}{r_bar}")
    for batch in pbar:
        images = batch["image"].to(device)
        if images.ndim == 3:
            images = images.unsqueeze(0)
        masks = batch.get("mask")
        gt_np = masks[0].cpu().numpy() if masks is not None else None  # batch=1 assumed for artifacts
        valid = batch.get("valid_mask")
        if valid is not None:
            valid = valid.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits.float())
        pred_bin = (probs >= threshold).float()
        if valid is not None:
            pred_bin = pred_bin * valid.float().expand_as(pred_bin)

        img_id = batch.get("image_id", ["sample"])[0]
        pred_np = pred_bin[0].cpu().numpy()
        gt = gt_np
        if gt is not None:
            inter = (pred_np * gt).sum(axis=(1, 2))
            union = np.clip(pred_np + gt, 0, 1).sum(axis=(1, 2))
            present = gt.sum(axis=(1, 2)) > 0
            if present.any():
                ious = inter[present] / np.clip(union[present], 1e-7, None)
                miou = float(ious.mean())
            else:
                miou = float("nan")
        else:
            miou = float("nan")

        records.append({
            "image_id": str(img_id),
            "miou": miou,
            "image": images[0].cpu().numpy(),
            "gt": gt,
            "pred": pred_np,
            "prob": probs[0].cpu().numpy(),
        })

    # Rank samples (NaN miou -> treat as worst for visibility only if GT exists)
    def _score(r):
        return r["miou"] if not math.isnan(r["miou"]) else -1.0

    ranked = sorted(records, key=_score, reverse=True)
    best = ranked[:top_k]
    worst = list(reversed(ranked[-bottom_k:])) if len(ranked) > top_k else []

    written: Dict[str, Any] = {"best": [], "worst": [], "fp_fn": []}

    def render(r: Dict[str, Any], tag: str):
        img_u8 = _to_uint8_rgb(r["image"])
        gt_col = _colorize_binary(r["gt"]) if r["gt"] is not None else np.zeros_like(img_u8)
        pred_col = _colorize_binary(r["pred"])
        overlay = img_u8.copy()
        active = np.any(pred_col > 0, axis=-1)
        overlay[active] = cv2.addWeighted(img_u8, 0.5, pred_col, 0.5, 0)[active]
        panels = [img_u8, gt_col, pred_col, overlay]
        titles = ["Input", "GT", f"Pred (thr={threshold})", "Overlay"]
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in r["image_id"])
        path = strips_dir / f"{tag}_{safe_id}.png"
        _save_panel_strip(panels, titles, path, preview_size)
        return str(path)

    for r in best:
        written["best"].append({"image_id": r["image_id"], "miou": r["miou"], "strip": render(r, "best")})
    for r in worst:
        written["worst"].append({"image_id": r["image_id"], "miou": r["miou"], "strip": render(r, "worst")})

    # FP / FN / boundary-error maps for worst samples
    for r in worst[:max_fp_fn_samples]:
        if r["gt"] is None:
            continue
        pred = r["pred"] > 0.5
        gt = r["gt"] > 0.5
        fp = pred & ~gt
        fn = ~pred & gt
        b_err = (_boundary_np(pred.astype(np.float32)) | _boundary_np(gt.astype(np.float32))) & (pred != gt)

        h, w = pred.shape[1], pred.shape[2]
        fp_map = np.zeros((h, w, 3), dtype=np.uint8); fp_map[fp.any(axis=0)] = (0, 0, 255)
        fn_map = np.zeros((h, w, 3), dtype=np.uint8); fn_map[fn.any(axis=0)] = (255, 0, 0)
        be_map = np.zeros((h, w, 3), dtype=np.uint8); be_map[b_err.any(axis=0)] = (0, 255, 255)

        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in r["image_id"])
        base = fp_fn_dir / safe_id
        cv2.imwrite(str(base.with_name(base.name + "_fp.png")), fp_map)
        cv2.imwrite(str(base.with_name(base.name + "_fn.png")), fn_map)
        cv2.imwrite(str(base.with_name(base.name + "_boundary_error.png")), be_map)
        written["fp_fn"].append({"image_id": r["image_id"], "fp": str(base) + "_fp.png",
                                 "fn": str(base) + "_fn.png", "boundary": str(base) + "_boundary_error.png"})

    # Persist per-image scores
    scores_path = out / "per_image_scores.json"
    with open(scores_path, "w", encoding="utf-8") as f:
        json.dump([
            {"image_id": r["image_id"], "miou": (None if math.isnan(r["miou"]) else r["miou"])}
            for r in records
        ], f, indent=2)

    return {
        "out_dir": str(out),
        "num_samples": len(records),
        "artifacts": written,
        "per_image_scores": str(scores_path),
    }


def plot_confusion_matrix(
    confusion: Dict[str, Dict[str, int]],
    out_path: str | Path,
    title: str = "Per-class confusion (TP/FP/FN/TN)",
) -> Optional[str]:
    """Render a confusion summary heatmap PNG. Returns path or None."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    names = list(confusion.keys())
    if not names:
        return None
    metrics = ["tp", "fp", "fn", "tn"]
    data = np.array([[confusion[n].get(m, 0) for m in metrics] for n in names], dtype=float)
    # log scale for readability across imbalanced counts
    data_norm = np.log10(data + 1.0)

    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.8), 4))
    im = ax.imshow(data_norm, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(metrics)), metrics)
    ax.set_yticks(range(len(names)), names)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="log10(count + 1)")
    for i in range(len(names)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{int(data[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if data_norm[i, j] > data_norm.max() * 0.6 else "black")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)
