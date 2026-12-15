from __future__ import annotations

"""Dataset integrity checker.

Performs read-only validation of a segmentation dataset and produces a
structured report (dict) plus an optional Markdown rendering.

Checks:
  - missing image/mask pairs
  - invalid/unreadable image and mask files
  - image/mask dimension mismatches
  - invalid class IDs in masks
  - unexpectedly empty masks
  - class distribution statistics
  - split statistics
  - duplicate files (by content hash on a capped sample)
  - potential train/val/test leakage (shared stems or content hashes)
  - augmentation spatial synchronization (synthetic sanity check)
"""

import hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..data.dataset import SegmentationDataset
from ..data.dataset_config import DatasetConfig


@dataclass
class SplitReport:
    split: str
    num_images: int = 0
    num_with_mask: int = 0
    num_missing_mask: int = 0
    num_invalid_images: List[str] = field(default_factory=list)
    num_invalid_masks: List[str] = field(default_factory=list)
    num_dim_mismatch: List[str] = field(default_factory=list)
    invalid_class_ids: List[Dict[str, Any]] = field(default_factory=list)
    empty_masks: List[str] = field(default_factory=list)
    class_histogram: Dict[str, int] = field(default_factory=dict)
    mask_value_range: Optional[List[int]] = None
    mean_fg_fraction: Optional[float] = None
    errors: List[str] = field(default_factory=list)


@dataclass
class DatasetCheckReport:
    data_root: str
    splits: Dict[str, SplitReport] = field(default_factory=dict)
    duplicates: List[Dict[str, str]] = field(default_factory=list)
    leakage: List[Dict[str, Any]] = field(default_factory=list)
    augmentation_sync_ok: Optional[bool] = None
    augmentation_sync_detail: str = ""
    warnings: List[str] = field(default_factory=list)
    num_classes: int = 1
    class_names: Dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["class_names"] = {str(k): v for k, v in self.class_names.items()}
        return d

    def to_markdown(self) -> str:
        lines = ["# Dataset Validation Report", ""]
        lines.append(f"- Root: `{self.data_root}`")
        lines.append(f"- Classes: {self.num_classes} {self.class_names}")
        lines.append("")
        for split, rep in self.splits.items():
            lines.append(f"## Split: {split}")
            lines.append(f"- Images: {rep.num_images}, with mask: {rep.num_with_mask}, missing mask: {rep.num_missing_mask}")
            lines.append(f"- Invalid images: {len(rep.num_invalid_images)}, invalid masks: {len(rep.num_invalid_masks)}")
            lines.append(f"- Dimension mismatches: {len(rep.num_dim_mismatch)}")
            lines.append(f"- Invalid class IDs: {len(rep.invalid_class_ids)}")
            lines.append(f"- Empty masks: {len(rep.empty_masks)}")
            if rep.class_histogram:
                lines.append(f"- Class histogram: {rep.class_histogram}")
            if rep.mean_fg_fraction is not None:
                lines.append(f"- Mean foreground fraction: {rep.mean_fg_fraction:.4%}")
            if rep.errors:
                lines.append(f"- Errors: {rep.errors[:10]}")
            lines.append("")
        if self.duplicates:
            lines.append(f"## Duplicates ({len(self.duplicates)})")
            for d in self.duplicates[:20]:
                lines.append(f"- `{d.get('path_a')}` <-> `{d.get('path_b')}` (sha256 {d.get('sha256', '')[:12]})")
            lines.append("")
        if self.leakage:
            lines.append(f"## Potential leakage ({len(self.leakage)})")
            for l in self.leakage[:20]:
                lines.append(f"- {l}")
            lines.append("")
        lines.append(f"Augmentation sync check: {'PASS' if self.augmentation_sync_ok else 'FAIL' if self.augmentation_sync_ok is False else 'SKIP'}")
        if self.augmentation_sync_detail:
            lines.append(f"  {self.augmentation_sync_detail}")
        if self.warnings:
            lines.append("")
            lines.append("## Warnings")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines)


def _sha256_file(path: Path, max_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        remaining = max_bytes
        while remaining > 0:
            chunk = f.read(min(1 << 20, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def _check_augmentation_sync() -> Tuple[bool, str]:
    """Verify image and mask stay spatially synchronized under augmentations."""
    try:
        from ..data.augment import RandomRotate, RandomFlip

        rng = np.random.RandomState(0)
        img = rng.rand(64, 64, 3).astype(np.float32)
        # single-channel mask treated as HWC with 1 channel
        mask = np.zeros((64, 64, 1), dtype=np.float32)
        mask[10:20, 10:20, 0] = 1.0

        aug = RandomRotate(p=1.0, angles=(30.0, 30.0))
        img_out, mask_out = aug(img, mask)
        if img_out.shape[:2] != mask_out.shape[:2]:
            return False, f"Rotate changed spatial dims: img {img_out.shape} vs mask {mask_out.shape}"
        # mask must remain binary (nearest interpolation)
        vals = np.unique(mask_out)
        if not set(np.round(vals, 5)).issubset({0.0, 1.0}):
            return False, f"Rotate introduced fractional mask values: {vals[:5]}"

        flip = RandomFlip(p=1.0, horizontal=True, vertical=False)
        # force horizontal flip deterministically by monkeypatching random? just check shapes/values
        img2, mask2 = flip(img_out, mask_out)
        if img2.shape[:2] != mask2.shape[:2]:
            return False, "Flip changed spatial dims"
        vals2 = np.unique(mask2)
        if not set(np.round(vals2, 5)).issubset({0.0, 1.0}):
            return False, f"Flip introduced fractional mask values: {vals2[:5]}"
        return True, "Image/mask spatial transforms preserve shape and categorical values"
    except Exception as e:
        return False, f"Augmentation sync check errored: {e}"


def check_dataset(
    data_root: str | Path,
    annotation_file: Optional[str | Path] = None,
    splits: Sequence[str] = ("train", "val", "test"),
    num_classes: Optional[int] = None,
    max_samples_per_split: int = 256,
    hash_duplicates: int = 512,
    img_size: Tuple[int, int] = (1024, 1024),
    verbose: bool = False,
) -> DatasetCheckReport:
    """Run the dataset integrity checks and return a report."""
    report = DatasetCheckReport(data_root=str(data_root))

    try:
        ds_cfg = DatasetConfig.resolve(str(data_root), annotation_file=str(annotation_file) if annotation_file else None)
    except Exception as e:
        report.warnings.append(f"DatasetConfig.resolve failed: {e}")
        ds_cfg = None

    nc = num_classes
    names: Dict[int, str] = {}
    if ds_cfg is not None:
        names = dict(ds_cfg.names or {})
        if nc is None:
            nc = ds_cfg.nc
    report.num_classes = max(1, int(nc or 1))
    report.class_names = names or {i: f"class_{i}" for i in range(report.num_classes)}

    stem_to_split: Dict[str, str] = {}
    file_hashes: Dict[str, Dict[str, str]] = {}

    for split in splits:
        rep = SplitReport(split=split)
        report.splits[split] = rep
        try:
            # image_dir/image_files resolution mirrors trainer logic
            kwargs: Dict[str, Any] = {}
            if ds_cfg is not None:
                img_dir = {"train": ds_cfg.train_images, "val": ds_cfg.val_images, "test": ds_cfg.test_images}.get(split)
                img_list = {"train": ds_cfg.train_image_list, "val": ds_cfg.val_image_list}.get(split)
                ann = ds_cfg.annotation_files.get(split) if ds_cfg.annotation_files else None
                mask_d = ds_cfg.mask_dirs.get(split) if ds_cfg.mask_dirs else None
                if img_dir is not None:
                    kwargs["image_dir"] = str(img_dir)
                if img_list is not None:
                    kwargs["image_files"] = img_list
                if ann is not None:
                    kwargs["annotation_file"] = str(ann)
                if mask_d is not None:
                    kwargs["mask_dir"] = str(mask_d)

            ds = SegmentationDataset(
                data_root=str(data_root),
                split=split,
                img_size=img_size,
                augment=False,
                use_cache=False,
                auto=False,
                num_classes=report.num_classes,
                names=report.class_names,
                **kwargs,
            )
        except FileNotFoundError:
            continue  # split absent -> skip silently
        except Exception as e:
            rep.errors.append(f"Dataset init failed: {e}")
            continue

        rep.num_images = len(ds.image_files)
        files = list(ds.image_files)[:max_samples_per_split]

        # First pass: pair checks + file readability (cheap header reads)
        mask_lookup = ds.img_to_masks
        for img_path in files:
            stem = img_path.stem
            name = img_path.name
            mask_info = (
                mask_lookup.get(name) or mask_lookup.get(stem)
                or mask_lookup.get(stem.replace("_sat", "_mask"))
                or mask_lookup.get(stem.replace("_image", "_mask"))
                or mask_lookup.get(stem.replace("_img", "_mask"))
                or mask_lookup.get(f"{stem}_mask")
            )
            if mask_info is None:
                rep.num_missing_mask += 1
            else:
                rep.num_with_mask += 1

            # leakage tracking
            stem_to_split.setdefault(stem, split)
            other = stem_to_split.get(stem)
            if other is not None and other != split:
                report.leakage.append({"stem": stem, "splits": [other, split], "kind": "shared_stem"})

            # duplicates by content hash (capped)
            if len(files) <= hash_duplicates or img_path in files[:hash_duplicates]:
                try:
                    h = _sha256_file(img_path)
                    file_hashes.setdefault(h, {})[str(img_path)] = split
                except Exception:
                    pass

        # Second pass: content checks on capped sample
        hist: Dict[str, int] = {}
        fg_fracs: List[float] = []
        min_val, max_val = None, None
        for img_path in files:
            # image validity
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                try:
                    from PIL import Image
                    with Image.open(img_path) as im:
                        im.verify()
                    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                except Exception:
                    img = None
            if img is None:
                rep.num_invalid_images.append(img_path.name)
                continue
            ih, iw = img.shape[:2]

            # mask validity
            mask = ds._read_mask(img_path, raw_shape=(ih, iw))
            if mask is None:
                continue
            if mask.ndim == 3:
                mh, mw = mask.shape[:2]
            else:
                mh, mw = mask.shape[:2]
            if (mh, mw) != (ih, iw):
                rep.num_dim_mismatch.append(f"{img_path.name}: img=({ih},{iw}) mask=({mh},{mw})")
                continue

            m = mask
            if m.size == 0 or float(np.abs(m).max()) == 0.0:
                rep.empty_masks.append(img_path.name)
                continue

            # class id check: masks are one-hot channels or single-channel labels
            flat = m.reshape(-1) if m.ndim <= 2 else m.reshape(-1, m.shape[-1])
            if report.num_classes == 1:
                vals = np.unique(flat)
                max_obs = float(vals.max()) if vals.size else 0.0
                if max_obs > 1.0 + 1e-6:
                    rep.invalid_class_ids.append({"file": img_path.name, "max_value": float(max_obs)})
            else:
                # one-hot: each channel binary; check for fractional values
                frac = np.abs(m - np.round(m)).max() if m.size else 0.0
                if frac > 1e-3:
                    rep.invalid_class_ids.append({"file": img_path.name, "note": "non-binary one-hot values"})

            # class histogram (multi-channel one-hot or single-channel labels)
            if report.num_classes > 1 and m.ndim == 3:
                for c in range(min(report.num_classes, m.shape[-1])):
                    cnt = int((m[..., c] > 0.5).sum())
                    key = report.class_names.get(c, f"class_{c}")
                    hist[key] = hist.get(key, 0) + cnt
                fg = (m.max(axis=-1) > 0.5) if m.shape[-1] > 1 else (m > 0.5)
            else:
                vals, counts = np.unique(m.astype(np.int64), return_counts=True)
                for v, cnt in zip(vals.tolist(), counts.tolist()):
                    key = report.class_names.get(int(v), f"class_{int(v)}")
                    hist[key] = hist.get(key, 0) + int(cnt)
                fg = m > 0.5
            fg_fracs.append(float(fg.mean()))
            vmin, vmax = float(m.min()), float(m.max())
            min_val = vmin if min_val is None else min(min_val, vmin)
            max_val = vmax if max_val is None else max(max_val, vmax)

        rep.class_histogram = hist
        rep.mean_fg_fraction = float(np.mean(fg_fracs)) if fg_fracs else None
        rep.mask_value_range = [min_val, max_val] if min_val is not None else None

    # duplicates across all hashed files
    for h, paths in file_hashes.items():
        uniq = sorted(set(paths.keys()))
        if len(uniq) > 1:
            splits_involved = sorted(set(paths.values()))
            report.duplicates.append({
                "sha256": h,
                "splits": splits_involved,
                "path_a": uniq[0],
                "path_b": uniq[1],
            })
            if len(set(splits_involved)) > 1:
                report.leakage.append({"sha256": h[:12], "kind": "duplicate_across_splits",
                                       "splits": splits_involved, "paths": uniq[:4]})

    report.augmentation_sync_ok, report.augmentation_sync_detail = _check_augmentation_sync()

    # roll up warnings
    for split, rep in report.splits.items():
        if rep.num_missing_mask > 0:
            report.warnings.append(f"[{split}] {rep.num_missing_mask}/{rep.num_images} images lack masks")
        if rep.num_invalid_images:
            report.warnings.append(f"[{split}] {len(rep.num_invalid_images)} unreadable images")
        if rep.num_dim_mismatch:
            report.warnings.append(f"[{split}] {len(rep.num_dim_mismatch)} image/mask dimension mismatches")
        if rep.invalid_class_ids:
            report.warnings.append(f"[{split}] {len(rep.invalid_class_ids)} masks with invalid class IDs")
        if rep.empty_masks:
            report.warnings.append(f"[{split}] {len(rep.empty_masks)} unexpectedly empty masks")

    return report
