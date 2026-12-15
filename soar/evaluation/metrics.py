from __future__ import annotations

"""Dataset-level segmentation metric accumulation.

Correctness contract
--------------------
* Metrics are accumulated as *counts* (TP/FP/FN/TN, boundary intersections,
  skeleton overlaps) across the whole dataset and only converted to ratios at
  the end. This yields true dataset-level (micro) metrics — never a biased
  average of per-batch ratios.
* ``ignore_index`` / invalid pixels are excluded through ``valid_mask``
  (letterbox padding etc.). Pixels where ``valid_mask == 0`` contribute to no
  count for any class.
* Empty classes (no GT pixels anywhere in the split) are handled explicitly:
  their IoU/Dice are reported as ``None`` and excluded from mIoU unless
  ``include_absent_classes=True``.
* Thresholding is a single configurable ``threshold`` applied to sigmoid
  probabilities, consistently for all classes.
* The "background" is implicit: a pixel belongs to the background iff no
  foreground channel is active. There is no dedicated background channel
  unless the model was trained with one; ``background_channel`` can be set to
  exclude a specific channel index from all aggregates when needed.
"""

from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


def extract_boundary(mask: torch.Tensor, d: int = 2) -> torch.Tensor:
    """Morphological contour band of a binary mask via min-pooling erosion."""
    kernel_size = 2 * d + 1
    eroded = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=d)
    return F.relu(mask - eroded)


def soft_skeletonize(x: torch.Tensor, n_iter: int = 2) -> torch.Tensor:
    """Differentiable soft skeletonization (identical to training-time clDice)."""
    skel = torch.zeros_like(x)
    for _ in range(n_iter):
        eroded = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        opened = F.max_pool2d(eroded, kernel_size=3, stride=1, padding=1)
        delta = F.relu(x - opened)
        skel = skel + delta * (1.0 - skel)
        x = eroded
    return skel.clamp(0.0, 1.0)


def _binary_metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> Dict[str, Optional[float]]:
    """Derive IoU/Dice/Precision/Recall from confusion counts."""
    inter = tp
    union = tp + fp + fn
    denom_pc = tp + fp
    denom_rc = tp + fn
    denom_dice = 2.0 * tp + fp + fn
    return {
        "iou": (inter / union) if union > 0 else None,
        "dice": (2.0 * inter / denom_dice) if denom_dice > 0 else None,
        "precision": (tp / denom_pc) if denom_pc > 0 else None,
        "recall": (tp / denom_rc) if denom_rc > 0 else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def compute_binary_metrics(pred: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """Compute IoU/Dice/Precision/Recall for a single binary pair (no GT => NaN-safe)."""
    p = pred.detach().float().reshape(-1) > 0.5
    g = gt.detach().float().reshape(-1) > 0.5
    tp = float((p & g).sum().item())
    fp = float((p & ~g).sum().item())
    fn = float((~p & g).sum().item())
    tn = float((~p & ~g).sum().item())
    m = _binary_metrics_from_counts(tp, fp, fn, tn)
    return {k: (v if v is not None else float("nan")) for k, v in m.items()}


class SegmentationMetricAccumulator:
    """Streaming dataset-level metric accumulator.

    Args:
        num_classes: number of foreground channels.
        class_names: optional mapping channel index -> name.
        threshold: probability threshold for binarization.
        boundary_d: dilation radius for boundary IoU.
        cldice_iters: skeletonization iterations for clDice.
        include_absent_classes: include classes with zero GT pixels in mIoU.
        exclude_channels: channel indices excluded from aggregates (e.g. a
            dedicated background channel).
        compute_boundary_cldice: disable to save compute on large evals.
        per_image: store per-image metric rows.
    """

    # Per-class count layout (per channel):
    #   0 inter, 1 union, 2 pred_card, 3 gt_card,
    #   4 b_inter, 5 b_union, 6 skel_prec_inter, 7 skel_prec_total,
    #   8 skel_sens_inter, 9 skel_sens_total, 10 valid_pixels
    N_TERMS = 11

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[Dict[int, str]] = None,
        device: torch.device = torch.device("cpu"),
        threshold: float = 0.5,
        boundary_d: int = 2,
        cldice_iters: int = 2,
        include_absent_classes: bool = False,
        exclude_channels: Optional[Sequence[int]] = None,
        compute_boundary_cldice: bool = True,
        per_image: bool = True,
    ):
        self.num_classes = max(1, int(num_classes))
        self.class_names = class_names or {i: f"Class_{i}" for i in range(self.num_classes)}
        self.device = device
        self.threshold = float(threshold)
        self.boundary_d = int(boundary_d)
        self.cldice_iters = int(cldice_iters)
        self.include_absent_classes = bool(include_absent_classes)
        self.exclude_channels = set(int(c) for c in (exclude_channels or []))
        self.compute_boundary_cldice = bool(compute_boundary_cldice)
        self.per_image = bool(per_image)
        self.reset()

    def reset(self) -> None:
        self.counts = torch.zeros((self.N_TERMS, self.num_classes), dtype=torch.float64, device=self.device)
        self.sample_count = 0
        self.per_image_rows: List[Dict[str, Any]] = []

    @torch.no_grad()
    def update(
        self,
        pred_probs: torch.Tensor,
        target_masks: torch.Tensor,
        valid_masks: Optional[torch.Tensor] = None,
        image_ids: Optional[Sequence[str]] = None,
    ) -> None:
        """Accumulate one batch.

        Args:
            pred_probs: ``[B, C, H, W]`` probabilities in [0, 1].
            target_masks: ``[B, C, H, W]`` binary (or soft) ground truth.
            valid_masks: ``[B, 1, H, W]`` or broadcastable validity mask.
            image_ids: optional identifiers for per-image metrics.
        """
        probs = pred_probs.to(self.device, non_blocking=True).float()
        gt = target_masks.to(self.device, non_blocking=True).float()
        if probs.ndim == 3:
            probs = probs.unsqueeze(0)
        if gt.ndim == 3:
            gt = gt.unsqueeze(0)

        bin_preds = (probs >= self.threshold).to(dtype=torch.float32)
        gt = gt.clamp(0.0, 1.0)

        valid_px_per_channel: Optional[torch.Tensor] = None
        if valid_masks is not None:
            vm = valid_masks.to(self.device, non_blocking=True).float()
            if vm.ndim == 2:
                vm = vm.unsqueeze(0).unsqueeze(0)
            elif vm.ndim == 3:
                vm = vm.unsqueeze(1)
            # valid pixel count uses the first channel only (validity is spatial)
            valid_px_per_channel = vm[:, :1].sum().reshape(1)  # total valid pixels this batch
            bin_preds = bin_preds * vm
            gt = gt * vm

        # Align channel counts defensively
        c = min(probs.shape[1], gt.shape[1], self.num_classes)
        bin_preds = bin_preds[:, :c]
        gt = gt[:, :c]

        # ---- dataset-level counts ----
        inter = (bin_preds * gt).sum(dim=(0, 2, 3))
        union = (bin_preds + gt).clamp_max(1.0).sum(dim=(0, 2, 3))
        pred_card = bin_preds.sum(dim=(0, 2, 3))
        gt_card = gt.sum(dim=(0, 2, 3))
        if valid_px_per_channel is not None:
            valid_px = valid_px_per_channel.to(torch.float64).expand(c)
        else:
            valid_px = torch.full((c,), float(gt.shape[0] * gt.shape[2] * gt.shape[3]), dtype=torch.float64, device=self.device)

        b_inter = torch.zeros(c, dtype=torch.float64, device=self.device)
        b_union = torch.zeros(c, dtype=torch.float64, device=self.device)
        sp_inter = torch.zeros(c, dtype=torch.float64, device=self.device)
        sp_total = torch.zeros(c, dtype=torch.float64, device=self.device)
        ss_inter = torch.zeros(c, dtype=torch.float64, device=self.device)
        ss_total = torch.zeros(c, dtype=torch.float64, device=self.device)

        if self.compute_boundary_cldice:
            b_pred = extract_boundary(bin_preds, d=self.boundary_d)
            b_gt = extract_boundary(gt, d=self.boundary_d)
            b_inter = (b_pred * b_gt).sum(dim=(0, 2, 3))
            b_union = (b_pred + b_gt).clamp_max(1.0).sum(dim=(0, 2, 3))

            skel_pred = soft_skeletonize(bin_preds, n_iter=self.cldice_iters)
            skel_true = soft_skeletonize(gt, n_iter=self.cldice_iters)
            sp_inter = (skel_pred * gt).sum(dim=(0, 2, 3))
            sp_total = skel_pred.sum(dim=(0, 2, 3))
            ss_inter = (skel_true * bin_preds).sum(dim=(0, 2, 3))
            ss_total = skel_true.sum(dim=(0, 2, 3))

        self.counts[0, :c] += inter.double()
        self.counts[1, :c] += union.double()
        self.counts[2, :c] += pred_card.double()
        self.counts[3, :c] += gt_card.double()
        self.counts[4, :c] += b_inter.double()
        self.counts[5, :c] += b_union.double()
        self.counts[6, :c] += sp_inter.double()
        self.counts[7, :c] += sp_total.double()
        self.counts[8, :c] += ss_inter.double()
        self.counts[9, :c] += ss_total.double()
        self.counts[10, :c] += valid_px.double()
        self.sample_count += int(probs.shape[0])

        # ---- per-image rows ----
        if self.per_image:
            b = probs.shape[0]
            ids = list(image_ids) if image_ids is not None else [f"sample_{self.sample_count - b + i}" for i in range(b)]
            for i in range(b):
                row: Dict[str, Any] = {"image_id": ids[i] if i < len(ids) else f"sample_{i}"}
                p_i = bin_preds[i : i + 1]
                g_i = gt[i : i + 1]
                inter_i = (p_i * g_i).sum(dim=(0, 2, 3))
                union_i = (p_i + g_i).clamp_max(1.0).sum(dim=(0, 2, 3))
                pred_i = p_i.sum(dim=(0, 2, 3))
                gt_i = g_i.sum(dim=(0, 2, 3))
                ious = (inter_i / union_i.clamp_min(1e-7)).tolist()
                dices = ((2.0 * inter_i) / (pred_i + gt_i).clamp_min(1e-7)).tolist()
                # per-image mIoU over channels with GT>0 (consistent with aggregate policy)
                present = [ci for ci in range(c) if gt_i[ci].item() > 0]
                if present:
                    row["miou"] = float(sum(ious[ci] for ci in present) / len(present))
                    row["dice"] = float(sum(dices[ci] for ci in present) / len(present))
                else:
                    row["miou"] = float("nan")
                    row["dice"] = float("nan")
                row["has_gt"] = bool(len(present) > 0)
                row["pred_pixels"] = int(pred_i.sum().item())
                row["gt_pixels"] = int(gt_i.sum().item())
                row["per_class_iou"] = {self.class_names.get(ci, f"Class_{ci}"): float(ious[ci]) for ci in range(c)}
                self.per_image_rows.append(row)

    # ------------------------------------------------------------------
    def _class_report(self, c: int) -> Dict[str, Any]:
        inter = float(self.counts[0, c])
        union = float(self.counts[1, c])
        pred_card = float(self.counts[2, c])
        gt_card = float(self.counts[3, c])
        b_inter = float(self.counts[4, c])
        b_union = float(self.counts[5, c])
        sp_i = float(self.counts[6, c])
        sp_t = float(self.counts[7, c])
        ss_i = float(self.counts[8, c])
        ss_t = float(self.counts[9, c])
        valid = float(self.counts[10, c])

        fp = max(pred_card - inter, 0.0)
        fn = max(gt_card - inter, 0.0)
        tn = max(valid - union, 0.0)
        m = _binary_metrics_from_counts(inter, fp, fn, tn)
        biou = (b_inter / b_union) if b_union > 0 else None
        t_prec = (sp_i + 1e-7) / (sp_t + 1e-7)
        t_sens = (ss_i + 1e-7) / (ss_t + 1e-7)
        cldice = (2.0 * t_prec * t_sens / (t_prec + t_sens + 1e-7)) if (sp_t > 0 or ss_t > 0) else None

        absent = gt_card == 0
        return {
            "name": self.class_names.get(c, f"Class_{c}"),
            "index": c,
            "absent": absent,
            "excluded": c in self.exclude_channels,
            "iou": m["iou"],
            "dice": m["dice"],
            "precision": m["precision"],
            "recall": m["recall"],
            "boundary_iou": biou,
            "cldice": cldice,
            "tp": int(round(inter)),
            "fp": int(round(fp)),
            "fn": int(round(fn)),
            "tn": int(round(tn)),
            "gt_pixels": int(round(gt_card)),
            "pred_pixels": int(round(pred_card)),
            "valid_pixels": int(round(valid)),
        }

    @staticmethod
    def _safe_mean(vals: List[Optional[float]]) -> Optional[float]:
        vv = [v for v in vals if v is not None]
        return (sum(vv) / len(vv)) if vv else None

    def compute(self) -> Dict[str, Any]:
        """Finalize and return the full evaluation report."""
        reports = [self._class_report(c) for c in range(self.num_classes)]

        def _agg(metric: str) -> Optional[float]:
            vals = []
            for r in reports:
                if r["excluded"]:
                    continue
                if r["absent"] and not self.include_absent_classes:
                    continue
                vals.append(r[metric])
            return self._safe_mean(vals)

        aggregate = {
            "samples": self.sample_count,
            "num_classes": self.num_classes,
            "threshold": self.threshold,
            "miou": _agg("iou"),
            "mdice": _agg("dice"),
            "precision": _agg("precision"),
            "recall": _agg("recall"),
            "boundary_iou": _agg("boundary_iou"),
            "cldice": _agg("cldice"),
        }

        confusion = {
            r["name"]: {"tp": r["tp"], "fp": r["fp"], "fn": r["fn"], "tn": r["tn"]}
            for r in reports
            if not r["excluded"]
        }

        per_image = self.per_image_rows if self.per_image else []

        return {
            "aggregate": aggregate,
            "per_class": reports,
            "confusion_matrix": confusion,
            "per_image": per_image,
        }
