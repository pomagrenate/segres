from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import torch
import yaml

from soar.engine.trainer import BaseTrainer


def _make_dataset(root: Path):
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(0)
    for split, n in (("train", 3), ("val", 2)):
        for i in range(n):
            img = rng.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / split / f"img{i}.jpg"), img)
            with open(root / "labels" / split / f"img{i}.txt", "w") as f:
                f.write("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
                f.write("1 0.5 0.5 0.9 0.5 0.9 0.9 0.5 0.9\n")

    cfg = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": {0: "road", 1: "building"},
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg))
    return yaml_path


def _trainer(yaml_path, ckpt_dir, **kw):
    defaults = dict(
        model_cfg="configs/models/soar_nano1.yaml",
        data_root=str(yaml_path),
        img_size=(64, 64),
        epochs=1,
        batch_size=1,
        device="cpu",
        checkpoint_dir=str(ckpt_dir),
        num_workers=0,
        tensorboard=False,
        iter_log_interval=1,
        gpu_log_interval=1,
    )
    defaults.update(kw)
    return BaseTrainer(**defaults)


def test_training_creates_experiment_dir_and_artifacts():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yaml_path = _make_dataset(root)
        ckpt = root / "checkpoints"

        trainer = _trainer(yaml_path, ckpt, seed=7, experiment_name="exp1",
                           experiment_group="g", tags={"k": "v"})
        trainer.train()

        # experiment dir under checkpoints/<model>/<run_id>
        run_dirs = [d for d in (ckpt / trainer.model_name).iterdir() if d.is_dir()]
        assert len(run_dirs) == 1
        exp = run_dirs[0]
        for fname in ("experiment.yaml", "environment.json", "metrics.jsonl",
                      "metrics.csv", "history.json", "last.pt", "experiment_summary.json"):
            assert (exp / fname).exists(), fname

        import yaml as _yaml
        meta = _yaml.safe_load((exp / "experiment.yaml").read_text())
        assert meta["seed"] == 7
        assert meta["experiment_group"] == "g"
        assert meta["tags"] == {"k": "v"}

        summary = json.loads((exp / "experiment_summary.json").read_text())
        assert summary["ended_at"] is not None
        assert "best_metrics" in summary

        # metrics.jsonl has epoch-level records
        lines = (exp / "metrics.jsonl").read_text().strip().splitlines()
        assert len(lines) >= 1
        rec = json.loads(lines[-1])
        assert "train/loss" in rec and "val/iou" in rec

        # history.json written
        hist = json.loads((exp / "history.json").read_text())
        assert len(hist["train_loss"]) == 1


def test_resume_restores_state():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yaml_path = _make_dataset(root)
        ckpt = root / "checkpoints"

        t1 = _trainer(yaml_path, ckpt, epochs=1, seed=3)
        t1.train()
        assert t1.start_epoch == 0

        last_pt = t1.checkpoint_dir / "last.pt"
        assert last_pt.exists()

        # Resume: new trainer should pick up epoch 1 -> start_epoch == 1, epochs=2
        t2 = _trainer(yaml_path, ckpt, epochs=2, resume="latest", seed=3,
                      experiment_dir=None)
        # _load_checkpoint runs in __init__; start_epoch should be 1
        assert t2.start_epoch == 1, f"expected start_epoch=1 got {t2.start_epoch}"
        assert t2.best_loss < float("inf")


def test_seed_reproducibility_of_init():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yaml_path = _make_dataset(root)
        ckpt = root / "checkpoints"
        t = _trainer(yaml_path, ckpt, seed=11)
        # same seed -> same initial weights
        t2 = _trainer(yaml_path, ckpt / "other", seed=11)
        for p1, p2 in zip(t.model.parameters(), t2.model.parameters()):
            assert torch.equal(p1, p2)
