from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import yaml

from soar.utils.ablation import (
    apply_ablation_ops,
    generate_ablation_suite,
    default_suite,
    load_model_yaml,
)
from soar.models import SegmentationModel

BASE = Path(__file__).resolve().parent.parent / "configs" / "models" / "soar_nano1.yaml"


def _names(cfg):
    return [l[2] for sec in ("backbone", "decoder", "neck", "head") for l in cfg.get(sec, [])]


def test_replace_same_kind():
    cfg = load_model_yaml(BASE)
    out = apply_ablation_ops(cfg, [{"replace": {"SpectralCtx": "Ctx"}}])
    names = _names(out)
    assert "SpectralCtx" not in names
    assert "Ctx" in names
    # original untouched
    assert "SpectralCtx" in _names(cfg)


def test_replace_incompatible_kind_rejected():
    cfg = load_model_yaml(BASE)
    with pytest.raises(ValueError):
        apply_ablation_ops(cfg, [{"replace": {"SpectralCtx": "Fuse"}}])
    with pytest.raises(ValueError):
        apply_ablation_ops(cfg, [{"replace": {"Unknown": "Ctx"}}])


def test_set_args_and_repeat():
    cfg = load_model_yaml(BASE)
    out = apply_ablation_ops(cfg, [{"set_args": {"LKR": [3, 2.0]}}])
    for sec in ("backbone", "decoder"):
        for l in out.get(sec, []):
            if l[2] == "LKR":
                assert l[3] == [3, 2.0]
    out2 = apply_ablation_ops(cfg, [{"set_repeat": {"LKR": 1}}])
    for sec in ("backbone", "decoder"):
        for l in out2.get(sec, []):
            if l[2] == "LKR":
                assert l[1] == 1


def test_generate_suite_writes_yaml_and_model_builds():
    with tempfile.TemporaryDirectory() as tmp:
        records = generate_ablation_suite(BASE, default_suite(), out_dir=tmp)
        assert len(records) == 4
        for rec in records:
            assert Path(rec["yaml_path"]).exists()
        # every variant must still build a valid model (same interface)
        for rec in records:
            model = SegmentationModel(cfg=rec["yaml_path"], nc=1, verbose=False)
            assert model.nc == 1


def test_default_suite_covers_full_model():
    suite = default_suite()
    assert suite[0]["name"] == "full"
    assert suite[0]["ops"] == []
