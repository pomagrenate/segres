from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml

from soar.utils.dataset_check import check_dataset


def _make_dataset(root: Path, with_val: bool = True):
    """Create a minimal images/labels polygon dataset."""
    for split in ("train", "val"):
        if split == "val" and not with_val:
            continue
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(root / "images" / "train" / "a.jpg"), img)
    cv2.imwrite(str(root / "images" / "train" / "b.jpg"), img)
    with open(root / "labels" / "train" / "a.txt", "w") as f:
        f.write("0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n")
    with open(root / "labels" / "train" / "b.txt", "w") as f:
        f.write("1 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8\n")

    if with_val:
        cv2.imwrite(str(root / "images" / "val" / "c.jpg"), img)
        with open(root / "labels" / "val" / "c.txt", "w") as f:
            f.write("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n")
            f.write("1 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9\n")

    cfg = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val" if with_val else "images/train",
        "nc": 2,
        "names": {0: "road", 1: "building"},
    }
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg))
    return yaml_path


def test_check_dataset_clean():
    with tempfile.TemporaryDirectory() as tmp:
        yaml_path = _make_dataset(Path(tmp))
        report = check_dataset(str(yaml_path), splits=("train", "val"), num_classes=2,
                                max_samples_per_split=8)
        assert report.num_classes == 2
        assert "train" in report.splits and "val" in report.splits
        train = report.splits["train"]
        assert train.num_images == 2
        assert train.num_missing_mask == 0
        assert train.num_invalid_images == []
        assert train.num_dim_mismatch == []
        assert report.augmentation_sync_ok is True
        # class histogram populated
        assert train.class_histogram


def test_check_dataset_detects_missing_mask():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yaml_path = _make_dataset(root)
        # add an image with no label file
        img = np.full((64, 64, 3), 200, dtype=np.uint8)
        cv2.imwrite(str(root / "images" / "train" / "orphan.jpg"), img)

        report = check_dataset(str(yaml_path), splits=("train",), num_classes=2,
                                max_samples_per_split=8)
        train = report.splits["train"]
        assert train.num_images == 3
        assert train.num_missing_mask >= 1
        assert any("mask" in w for w in report.warnings)


def test_check_dataset_report_serialization():
    with tempfile.TemporaryDirectory() as tmp:
        yaml_path = _make_dataset(Path(tmp))
        report = check_dataset(str(yaml_path), splits=("train",), num_classes=2,
                                max_samples_per_split=4)
        d = report.to_dict()
        assert d["data_root"]
        md = report.to_markdown()
        assert "Dataset Validation Report" in md
        # JSON serializable
        json.dumps(d, default=str)
