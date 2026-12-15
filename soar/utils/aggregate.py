from __future__ import annotations

"""Multi-run experiment aggregation for statistical reliability.

Groups experiment directories (by ``experiment_group`` metadata or explicit
paths) and computes mean / std / min / max of selected metrics across runs.

Single-run results are reported as such; aggregates are only produced when
>= 2 runs exist. No significance claims are made — only descriptive stats.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from .experiment import list_experiments, load_experiment_summary

METRIC_KEYS = ("iou", "miou", "dice", "mdice", "precision", "recall", "boundary_iou", "cldice", "loss")


def _metric_lookup(metrics: Dict[str, Any], key: str) -> Optional[float]:
    """Find a metric value tolerating common naming variants."""
    if not metrics:
        return None
    candidates = [key]
    if key == "iou":
        candidates += ["miou", "mIoU"]
    if key == "dice":
        candidates += ["mdice", "mDice", "Dice"]
    if key == "boundary_iou":
        candidates += ["bIoU", "b_iou"]
    if key == "cldice":
        candidates += ["clDice", "cl_dice"]
    for k in candidates:
        v = metrics.get(k)
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            # metrics may be stored as fractions or percents; keep raw value
            return float(v)
    return None


def collect_group_runs(
    checkpoint_dir: Union[str, Path],
    experiment_group: Optional[str] = None,
    run_dirs: Optional[Sequence[Union[str, Path]]] = None,
) -> List[Dict[str, Any]]:
    """Collect run summaries for an experiment group."""
    runs: List[Dict[str, Any]] = []
    if run_dirs:
        candidates = [Path(p) for p in run_dirs]
    else:
        candidates = list_experiments(checkpoint_dir)

    for d in candidates:
        summary = load_experiment_summary(d)
        if summary is None:
            continue
        if experiment_group is not None:
            grp = summary.get("experiment_group")
            if grp != experiment_group:
                continue
        best = summary.get("best_metrics") or {}
        # best_metrics may be nested under "metrics"
        metrics = best.get("metrics", best) if isinstance(best, dict) else {}
        runs.append({
            "run_dir": str(d),
            "run_id": summary.get("run_id") or d.name,
            "seed": summary.get("seed"),
            "experiment_name": summary.get("experiment_name"),
            "tags": summary.get("tags") or {},
            "best_epoch": summary.get("best_epoch") or (best.get("best_epoch") if isinstance(best, dict) else None),
            "metrics": metrics,
            "ended_at": summary.get("ended_at"),
        })
    return runs


def aggregate_runs(runs: Sequence[Dict[str, Any]], metric_keys: Sequence[str] = METRIC_KEYS) -> Dict[str, Any]:
    """Compute descriptive statistics per metric across runs."""
    n = len(runs)
    result: Dict[str, Any] = {
        "num_runs": n,
        "single_run": n < 2,
        "note": "Descriptive statistics only; no significance testing performed.",
        "runs": [{"run_id": r["run_id"], "seed": r["seed"], "run_dir": r["run_dir"]} for r in runs],
        "metrics": {},
    }
    for key in metric_keys:
        vals = []
        for r in runs:
            v = _metric_lookup(r.get("metrics") or {}, key)
            if v is not None:
                vals.append(v)
        if not vals:
            continue
        if len(vals) == 1:
            result["metrics"][key] = {"value": vals[0], "n": 1}
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1) if len(vals) > 1 else 0.0
        result["metrics"][key] = {
            "mean": mean,
            "std": math.sqrt(var),
            "min": min(vals),
            "max": max(vals),
            "n": len(vals),
            "values": vals,
        }
    return result


def aggregate_experiment_group(
    checkpoint_dir: Union[str, Path],
    experiment_group: str,
    metric_keys: Sequence[str] = METRIC_KEYS,
    out_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Aggregate all runs belonging to an experiment group; optionally save JSON."""
    runs = collect_group_runs(checkpoint_dir, experiment_group=experiment_group)
    agg = aggregate_runs(runs, metric_keys=metric_keys)
    agg["experiment_group"] = experiment_group
    agg["checkpoint_dir"] = str(checkpoint_dir)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(agg, f, indent=2)
        agg["output"] = str(p)
    return agg
