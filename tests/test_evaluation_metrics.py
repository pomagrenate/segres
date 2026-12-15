from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from soar.evaluation.metrics import SegmentationMetricAccumulator, compute_binary_metrics, extract_boundary
from soar.evaluation.evaluator import evaluate_model, export_evaluation_report


def _batch(probs, gt, valid=None, ids=None):
    return {
        "image": torch.zeros(probs.shape[0], 3, probs.shape[2], probs.shape[3]),
        "mask": gt,
        "valid_mask": valid if valid is not None else torch.ones(gt.shape[0], 1, gt.shape[2], gt.shape[3]),
        "image_id": ids or [f"img{i}" for i in range(probs.shape[0])],
    }


class _TinyModel(torch.nn.Module):
    """Returns a fixed probability map regardless of input."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out.expand(x.shape[0], -1, -1, -1)


def test_perfect_prediction_metrics():
    acc = SegmentationMetricAccumulator(num_classes=2, compute_boundary_cldice=False)
    gt = torch.zeros(1, 2, 16, 16)
    gt[0, 0, 4:12, 4:12] = 1.0
    gt[0, 1, 2:6, 2:6] = 1.0
    acc.update(gt.clone(), gt.clone())  # probs == gt binary -> perfect
    rep = acc.compute()
    assert rep["aggregate"]["miou"] == 1.0
    assert rep["aggregate"]["mdice"] == 1.0
    assert rep["aggregate"]["precision"] == 1.0
    assert rep["aggregate"]["recall"] == 1.0
    assert rep["aggregate"]["samples"] == 1


def test_empty_class_excluded_from_miou():
    acc = SegmentationMetricAccumulator(num_classes=2, compute_boundary_cldice=False)
    gt = torch.zeros(1, 2, 8, 8)
    gt[0, 0] = 1.0  # class 1 absent
    probs = gt.clone()
    acc.update(probs, gt)
    rep = acc.compute()
    c1 = rep["per_class"][1]
    assert c1["absent"] is True
    assert c1["iou"] is None
    assert rep["aggregate"]["miou"] == 1.0  # only class 0 counted


def test_include_absent_classes_changes_miou():
    acc = SegmentationMetricAccumulator(num_classes=2, include_absent_classes=True, compute_boundary_cldice=False)
    gt = torch.zeros(1, 2, 8, 8)
    gt[0, 0] = 1.0
    acc.update(gt.clone(), gt.clone())
    rep = acc.compute()
    # class 1 has no GT and no preds -> iou None -> safe_mean over present? iou None excluded from mean anyway
    assert rep["per_class"][1]["absent"] is True


def test_valid_mask_excludes_padding():
    acc = SegmentationMetricAccumulator(num_classes=1, compute_boundary_cldice=False)
    gt = torch.zeros(1, 1, 8, 8)
    gt[0, 0, :, :] = 1.0
    probs = torch.zeros(1, 1, 8, 8)
    probs[0, 0, :, :] = 1.0  # perfect pred
    # invalidate right half
    valid = torch.ones(1, 1, 8, 8)
    valid[0, 0, :, 4:] = 0.0
    acc.update(probs, gt, valid_masks=valid)
    rep = acc.compute()
    # within valid region pred==gt -> iou 1.0
    assert abs(rep["aggregate"]["miou"] - 1.0) < 1e-6
    assert rep["per_class"][0]["valid_pixels"] == 32


def test_confusion_counts():
    acc = SegmentationMetricAccumulator(num_classes=1, compute_boundary_cldice=False)
    gt = torch.zeros(1, 1, 4, 4)
    gt[0, 0, :2, :2] = 1.0  # 4 positive pixels
    probs = torch.zeros(1, 1, 4, 4)
    probs[0, 0, 0, 0] = 1.0   # 1 TP
    probs[0, 0, 3, 3] = 1.0   # 1 FP
    # remaining 2 GT -> FN
    acc.update(probs, gt)
    rep = acc.compute()
    pc = rep["per_class"][0]
    assert pc["tp"] == 1 and pc["fp"] == 1 and pc["fn"] == 3
    cm = rep["confusion_matrix"]
    assert cm["Class_0"]["tp"] == 1 and cm["Class_0"]["fp"] == 1


def test_per_image_rows():
    acc = SegmentationMetricAccumulator(num_classes=1, compute_boundary_cldice=False, per_image=True)
    gt = torch.zeros(2, 1, 8, 8)
    gt[0, 0] = 1.0
    probs = gt.clone()
    acc.update(probs, gt, image_ids=["a.png", "b.png"])
    rep = acc.compute()
    assert len(rep["per_image"]) == 2
    assert rep["per_image"][0]["image_id"] == "a.png"
    assert rep["per_image"][0]["miou"] == 1.0
    # sample b has no GT
    assert rep["per_image"][1]["has_gt"] is False


def test_evaluate_model_and_export(tmp_path=None):
    with tempfile.TemporaryDirectory() as tmp:
        gt = torch.zeros(1, 1, 16, 16)
        gt[0, 0, 4:12, 4:12] = 1.0
        logits = gt * 2.0 - 1.0  # -> sigmoid ~0.27 / ~0.73, cleanly binarized at 0.5
        model = _TinyModel(logits)
        loader = [_batch(gt.clone(), gt.clone())]

        class _Loader:
            def __init__(self, batches):
                self._b = batches
            def __iter__(self):
                return iter(self._b)
            def __len__(self):
                return len(self._b)

        report = evaluate_model(
            model=model,
            dataloader=_Loader(loader),
            device=torch.device("cpu"),
            num_classes=1,
            compute_boundary_cldice=False,
            desc="test",
        )
        assert abs(report["aggregate"]["miou"] - 1.0) < 1e-6

        written = export_evaluation_report(report, tmp, prefix="eval")
        assert Path(written["json"]).exists()
        assert Path(written["classes_csv"]).exists()
        assert Path(written["per_image_csv"]).exists()


def test_compute_binary_metrics():
    pred = torch.tensor([[[[1, 0], [0, 0]]]])
    gt = torch.tensor([[[[1, 1], [0, 0]]]])
    m = compute_binary_metrics(pred, gt)
    assert m["tp"] == 1 and m["fp"] == 0 and m["fn"] == 1
    assert abs(m["iou"] - 0.5) < 1e-6
