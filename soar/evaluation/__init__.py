from __future__ import annotations

from .metrics import SegmentationMetricAccumulator, compute_binary_metrics
from .evaluator import evaluate_model, export_evaluation_report
from .error_analysis import generate_error_analysis, plot_confusion_matrix

__all__ = [
    "SegmentationMetricAccumulator",
    "compute_binary_metrics",
    "evaluate_model",
    "export_evaluation_report",
    "generate_error_analysis",
    "plot_confusion_matrix",
]
