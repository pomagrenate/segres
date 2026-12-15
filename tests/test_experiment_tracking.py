from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from soar.utils.experiment import (
    create_experiment_dir,
    finalize_experiment,
    list_experiments,
    load_experiment_summary,
    make_run_id,
    git_info,
    environment_info,
    dataset_fingerprint,
)
from soar.utils.aggregate import collect_group_runs, aggregate_runs, aggregate_experiment_group


def test_run_id_unique_and_sortable():
    a, b = make_run_id(), make_run_id()
    assert a != b
    assert len(a) > 10


def test_create_experiment_dir_writes_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        ctx = create_experiment_dir(
            checkpoint_dir=tmp,
            model_name="soar",
            experiment_name="test-exp",
            experiment_group="groupA",
            seed=42,
            resolved_config={"epochs": 2, "lr": 1e-4},
            model_cfg={"arch": "soar"},
            dataset_info={"root": tmp},
        )
        exp_dir = ctx.experiment_dir
        assert exp_dir.exists()
        assert (exp_dir / "experiment.yaml").exists()
        assert (exp_dir / "environment.json").exists()

        with open(exp_dir / "experiment.yaml", "r", encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        assert meta["experiment_name"] == "test-exp"
        assert meta["experiment_group"] == "groupA"
        assert meta["seed"] == 42
        assert meta["resolved_config"]["epochs"] == 2
        assert "git" in meta and "environment" in meta

        env = json.loads((exp_dir / "environment.json").read_text())
        assert "python_version" in env and "torch_version" in env


def test_experiments_never_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        c1 = create_experiment_dir(tmp, model_name="m")
        c2 = create_experiment_dir(tmp, model_name="m")
        assert c1.experiment_dir != c2.experiment_dir
        assert len(list_experiments(tmp)) == 2


def test_finalize_and_load_summary():
    with tempfile.TemporaryDirectory() as tmp:
        ctx = create_experiment_dir(tmp, model_name="m", experiment_group="g1")
        finalize_experiment(
            ctx,
            best_metrics={"best_epoch": 3, "best_loss": 0.1, "metrics": {"iou": 0.8, "dice": 0.85}},
            history_path=ctx.experiment_dir / "history.json",
            checkpoint_refs={"best": "best.pt"},
        )
        summary = load_experiment_summary(ctx.experiment_dir)
        assert summary is not None
        assert summary["experiment_group"] == "g1"
        assert summary["best_metrics"]["metrics"]["iou"] == 0.8
        assert summary["ended_at"] is not None


def test_git_info_and_environment_info_shapes():
    gi = git_info()
    assert set(gi) >= {"commit", "branch", "dirty", "available"}
    ei = environment_info()
    assert "python_version" in ei and "torch_version" in ei


def test_dataset_fingerprint_missing_root():
    fp = dataset_fingerprint("/nonexistent/path/xyz")
    assert fp["exists"] is False


def test_aggregate_stats():
    runs = [
        {"run_id": "r1", "seed": 1, "run_dir": "a", "metrics": {"iou": 0.8, "dice": 0.85}},
        {"run_id": "r2", "seed": 2, "run_dir": "b", "metrics": {"iou": 0.9, "dice": 0.88}},
        {"run_id": "r3", "seed": 3, "run_dir": "c", "metrics": {"iou": 0.7, "dice": 0.8}},
    ]
    agg = aggregate_runs(runs, metric_keys=("iou", "dice"))
    assert agg["num_runs"] == 3 and not agg["single_run"]
    iou = agg["metrics"]["iou"]
    assert abs(iou["mean"] - (0.8 + 0.9 + 0.7) / 3) < 1e-9
    assert iou["min"] == 0.7 and iou["max"] == 0.9
    assert iou["std"] > 0


def test_aggregate_single_run_flagged():
    runs = [{"run_id": "r1", "seed": 1, "run_dir": "a", "metrics": {"iou": 0.8}}]
    agg = aggregate_runs(runs, metric_keys=("iou",))
    assert agg["single_run"] is True
    assert agg["metrics"]["iou"] == {"value": 0.8, "n": 1}


def test_aggregate_experiment_group_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        for i, iou in enumerate((0.7, 0.8)):
            ctx = create_experiment_dir(
                tmp, model_name="m", experiment_group="seeds", seed=100 + i,
            )
            finalize_experiment(
                ctx,
                best_metrics={"best_epoch": 1, "best_loss": 0.1, "metrics": {"iou": iou, "dice": iou + 0.05}},
            )
        agg = aggregate_experiment_group(tmp, "seeds", metric_keys=("iou",))
        assert agg["num_runs"] == 2
        assert abs(agg["metrics"]["iou"]["mean"] - 0.75) < 1e-9
        # group filtering
        other = collect_group_runs(tmp, experiment_group="nonexistent")
        assert other == []
