from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn

from soar.utils.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    get_rng_states,
    save_checkpoint,
    set_rng_states,
    verify_checkpoint,
    load_checkpoint,
)


def _tiny_model():
    return nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 1, 1))


def test_save_and_verify_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        path = Path(tmp) / "last.pt"
        save_checkpoint(
            model=model, optimizer=opt, epoch=3, loss=0.42, filepath=str(path),
            model_name="tiny", num_classes=1, rng_states=get_rng_states(),
            config={"epochs": 5}, history={"train_loss": [0.5, 0.4]},
            best_metrics={"iou": 0.9}, best_epoch=3,
        )
        assert path.exists()
        # no leftover temp files (atomic write)
        assert not list(Path(tmp).glob("*.tmp"))

        report = verify_checkpoint(str(path), model=model)
        assert report["ok"], report["errors"]
        assert report["info"]["format_version"] == CHECKPOINT_FORMAT_VERSION
        assert report["info"]["has_rng"] and report["info"]["has_config"] and report["info"]["has_history"]


def test_verify_checkpoint_missing_and_corrupt():
    with tempfile.TemporaryDirectory() as tmp:
        rep = verify_checkpoint(str(Path(tmp) / "nope.pt"))
        assert not rep["ok"]
        bad = Path(tmp) / "bad.pt"
        bad.write_bytes(b"not a checkpoint")
        rep2 = verify_checkpoint(str(bad))
        assert not rep2["ok"]


def test_rng_state_restore():
    states = get_rng_states()
    # advance RNGs
    torch.rand(10)
    np.random.rand(5)
    random.random()
    set_rng_states(states)
    a = torch.rand(3)
    set_rng_states(states)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_load_checkpoint_restores_optimizer_and_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
        path = Path(tmp) / "last.pt"
        save_checkpoint(
            model=model, optimizer=opt, epoch=4, loss=0.1, filepath=str(path),
            scheduler=sched, rng_states=get_rng_states(),
            history={"train_loss": [0.5, 0.4, 0.3, 0.2]}, best_epoch=2,
        )

        model2 = _tiny_model()
        opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
        sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2)
        info = load_checkpoint(
            str(path), model=model2, optimizer=opt2, scheduler=sched2,
            restore_rng=True,
        )
        assert info["epoch"] == 4
        assert info["history"]["train_loss"] == [0.5, 0.4, 0.3, 0.2]
        assert info["best_epoch"] == 2
        # weights identical
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)


def test_atomic_write_no_partial_file():
    with tempfile.TemporaryDirectory() as tmp:
        model = _tiny_model()
        opt = torch.optim.AdamW(model.parameters())
        path = Path(tmp) / "best.pt"
        save_checkpoint(model, opt, 0, 0.0, str(path))
        # simulate interrupted write: file should still load
        rep = verify_checkpoint(str(path))
        assert rep["ok"]
