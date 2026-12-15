from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from soar.utils.monitoring import MetricLogger, TensorBoardLogger, TrainingMonitor, amp_scaler_state


def test_metric_logger_jsonl_and_csv():
    with tempfile.TemporaryDirectory() as tmp:
        logger = MetricLogger(tmp, enabled=True)
        logger.set_epoch(0)
        logger.log({"train": {"loss": 0.5, "lr": 1e-4}, "val": {"iou": 0.7}}, step=1, epoch=0)
        logger.log({"train": {"loss": 0.4}, "val": {"iou": 0.8}}, step=2, epoch=1)

        jsonl = Path(tmp) / "metrics.jsonl"
        csv_path = Path(tmp) / "metrics.csv"
        assert jsonl.exists() and csv_path.exists()

        lines = jsonl.read_text().strip().splitlines()
        assert len(lines) == 2
        rec0 = json.loads(lines[0])
        assert rec0["train/loss"] == 0.5
        assert rec0["val/iou"] == 0.7
        assert rec0["epoch"] == 0 and rec0["step"] == 1

        csv_text = csv_path.read_text()
        assert "train/loss" in csv_text and "val/iou" in csv_text


def test_metric_logger_disabled_is_noop():
    with tempfile.TemporaryDirectory() as tmp:
        logger = MetricLogger(tmp, enabled=False)
        logger.log({"a": 1.0})
        assert not (Path(tmp) / "metrics.jsonl").exists()


def test_tensorboard_logger_graceful_without_tensorboard():
    with tempfile.TemporaryDirectory() as tmp:
        # enabled=True but tensorboard may or may not be installed; must not raise
        tb = TensorBoardLogger(Path(tmp) / "tb", enabled=True)
        tb.log({"train/loss": 1.0}, step=1)
        tb.close()
        assert isinstance(tb.enabled, bool)


def test_monitor_nan_inf_detection():
    mon = TrainingMonitor(device=torch.device("cpu"), log_interval_iters=2)
    assert mon.check_loss_finite(torch.tensor(1.0)) is True
    assert mon.check_loss_finite(torch.tensor(float("nan"))) is False
    assert mon.nan_loss_count == 1
    assert mon.check_loss_finite(torch.tensor(float("inf"))) is False
    assert mon.inf_loss_count == 1


def test_monitor_iter_metrics_interval():
    mon = TrainingMonitor(device=torch.device("cpu"), log_interval_iters=2, gpu_log_interval_iters=100)
    mon.on_epoch_start()
    results = []
    for i in range(5):
        mon.on_iteration_start()
        mon.record_grad_norm(1.5)
        mon.on_iteration_end()
        m = mon.iter_metrics(iter_idx=i, loss_value=0.5, lr=1e-4, samples_per_iter=1)
        results.append(m)
    # iterations 1 and 3 (0-indexed i=1,3) should log
    assert results[0] is None
    assert results[1] is not None
    assert results[2] is None
    assert results[3] is not None
    assert results[1]["train/grad_norm"] == 1.5
    assert "gpu/device" in results[1]


def test_monitor_epoch_metrics():
    mon = TrainingMonitor(device=torch.device("cpu"))
    mon.on_epoch_start()
    mon.nan_loss_count = 2
    m = mon.epoch_metrics(
        epoch=0,
        total_epochs=10,
        train_loss=0.3,
        val_metrics={"iou": 0.9, "dice": 0.8},
        lr=1e-4,
        n_train_iters=100,
        extra={"amp_scale": 1024.0},
    )
    assert m["train/loss"] == 0.3
    assert m["val/iou"] == 0.9
    assert m["train/eta_sec"] >= 0
    assert m["train/nan_loss_count"] == 2
    assert m["train/amp_scale"] == 1024.0


def test_amp_scaler_state_none():
    assert amp_scaler_state(None) == {}
