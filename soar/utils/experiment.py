from __future__ import annotations

"""Experiment management utilities.

Every training run gets a uniquely identifiable experiment directory that stores
everything required to reproduce the run: the fully resolved configuration,
model architecture configuration, dataset information, random seed, git commit
hash and working-tree status, Python/PyTorch/CUDA versions, hardware details,
timestamps, training history, best metrics and checkpoint references.

Directory layout (created inside the user-supplied checkpoint directory)::

    <checkpoint_dir>/<model_name>/<run_id>/
        experiment.yaml        # resolved configuration + metadata
        environment.json       # software/hardware environment snapshot
        metrics.jsonl          # per-epoch metric log (also written by monitor)
        metrics.csv            # per-epoch metric log (also written by monitor)
        history.json           # full training history
        best_metrics.json      # best validation metrics + checkpoint reference
        last.pt / best.pt / epoch_*.pt
"""

import hashlib
import json
import platform
import subprocess
import sys
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


def _yaml_safe(obj: Any) -> Any:
    """Convert arbitrary objects to YAML-safe plain types via JSON round-trip."""
    return json.loads(json.dumps(obj, default=str))


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_info(repo_root: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Collect git commit hash and dirty-working-tree status.

    Returns a dict that is always populated; fields are ``None``/empty when git
    or the repository is unavailable.
    """
    info: Dict[str, Any] = {
        "commit": None,
        "branch": None,
        "dirty": None,
        "available": False,
    }
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    try:
        def _git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()

        commit = _git("rev-parse", "HEAD")
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        status = _git("status", "--porcelain")
        if commit:
            info.update(
                commit=commit,
                branch=branch or None,
                dirty=bool(status),
                available=True,
            )
    except Exception:
        pass
    return info


def environment_info() -> Dict[str, Any]:
    """Snapshot of software and hardware environment for reproducibility."""
    info: Dict[str, Any] = {
        "python_version": sys.version,
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_cuda_version"] = torch.version.cuda
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "capability": ".".join(map(str, torch.cuda.get_device_capability(i))),
                    "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
                }
                for i in range(torch.cuda.device_count())
            ]
            try:
                info["cudnn_version"] = torch.backends.cudnn.version()
            except Exception:
                info["cudnn_version"] = None
    except Exception:
        info["torch_version"] = None

    for pkg in ("numpy", "opencv-python-headless", "opencv-python", "pillow", "scipy", "matplotlib", "tensorboard", "onnx", "onnxruntime"):
        try:
            mod = __import__(pkg.split("-")[0])
            info[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            info[f"{pkg}_version"] = None

    return info


def dataset_fingerprint(data_root: Union[str, Path], annotation_file: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Best-effort dataset identity: file counts, total bytes and a content hash.

    Hashes file *names and sizes* (not full contents, to stay fast on large
    datasets); set ``hash_contents=True`` behaviour is intentionally avoided.
    """
    root = Path(data_root)
    fp: Dict[str, Any] = {"root": str(root), "exists": root.exists()}
    if not root.exists():
        return fp

    try:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".npy", ".fits", ".fit"}
        files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        fp["image_like_files"] = len(files)
        fp["total_bytes"] = sum(p.stat().st_size for p in files)
        h = hashlib.sha256()
        for p in sorted(files, key=lambda x: str(x)):
            try:
                st = p.stat()
                h.update(f"{p.name}|{st.st_size}\n".encode())
            except OSError:
                continue
        fp["filelist_sha256"] = h.hexdigest()[:16]
    except Exception as e:  # pragma: no cover - defensive
        fp["error"] = str(e)

    if annotation_file:
        ap = Path(annotation_file)
        fp["annotation_file"] = str(ap)
        fp["annotation_exists"] = ap.exists()
        if ap.exists():
            fp["annotation_sha256"] = hashlib.sha256(ap.read_bytes()).hexdigest()[:16]
    return fp


def resolve_model_config(model_cfg: Any) -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of the model configuration."""
    if isinstance(model_cfg, dict):
        return {"type": "dict", "config": model_cfg}
    if isinstance(model_cfg, (str, Path)):
        p = Path(model_cfg)
        if p.suffix.lower() in (".yaml", ".yml") and p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return {"type": "yaml", "path": str(p), "config": yaml.safe_load(f)}
            except Exception as e:
                return {"type": "yaml", "path": str(p), "error": str(e)}
        return {"type": "name_or_path", "value": str(model_cfg)}
    return {"type": type(model_cfg).__name__, "repr": repr(model_cfg)}


def make_run_id() -> str:
    """Unique, sortable run identifier: YYYYMMDD_HHMMSS_<8 hex>."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


@dataclass
class ExperimentContext:
    """Container for everything recorded about a single experiment run."""

    run_id: str
    experiment_dir: Path
    experiment_name: Optional[str] = None
    experiment_group: Optional[str] = None
    parent_experiment: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    seed: Optional[int] = None
    started_at: str = field(default_factory=_utcnow_iso)
    ended_at: Optional[str] = None
    resolved_config: Dict[str, Any] = field(default_factory=dict)
    model_config: Dict[str, Any] = field(default_factory=dict)
    dataset_info: Dict[str, Any] = field(default_factory=dict)
    git: Dict[str, Any] = field(default_factory=dict)
    environment: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["experiment_dir"] = str(self.experiment_dir)
        return d


def create_experiment_dir(
    checkpoint_dir: Union[str, Path],
    model_name: Optional[str] = None,
    run_id: Optional[str] = None,
    experiment_name: Optional[str] = None,
    experiment_group: Optional[str] = None,
    parent_experiment: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
    seed: Optional[int] = None,
    resolved_config: Optional[Dict[str, Any]] = None,
    model_cfg: Any = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Union[str, Path]] = None,
) -> ExperimentContext:
    """Create a new unique experiment directory and write metadata files.

    Never overwrites an existing experiment: the directory name embeds a UTC
    timestamp and a random suffix.
    """
    base = Path(checkpoint_dir)
    run_id = run_id or make_run_id()
    parent = base / model_name if model_name else base
    exp_dir = parent / run_id
    exp_dir.mkdir(parents=True, exist_ok=False)

    ctx = ExperimentContext(
        run_id=run_id,
        experiment_dir=exp_dir,
        experiment_name=experiment_name,
        experiment_group=experiment_group,
        parent_experiment=parent_experiment,
        tags=dict(tags or {}),
        seed=seed,
        resolved_config=dict(resolved_config or {}),
        model_config=resolve_model_config(model_cfg),
        dataset_info=dict(dataset_info or {}),
        git=git_info(repo_root),
        environment=environment_info(),
    )

    # experiment.yaml - human readable resolved configuration
    payload = _yaml_safe(ctx.to_dict())
    with open(exp_dir / "experiment.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)

    # environment.json - machine readable environment snapshot
    with open(exp_dir / "environment.json", "w", encoding="utf-8") as f:
        json.dump(payload["environment"], f, indent=2)

    return ctx


def finalize_experiment(ctx: ExperimentContext, best_metrics: Optional[Dict[str, Any]] = None,
                        history_path: Optional[Union[str, Path]] = None,
                        checkpoint_refs: Optional[Dict[str, str]] = None) -> None:
    """Mark an experiment finished and record best metrics / checkpoint refs."""
    ctx.ended_at = _utcnow_iso()
    summary = {
        "run_id": ctx.run_id,
        "experiment_name": ctx.experiment_name,
        "experiment_group": ctx.experiment_group,
        "parent_experiment": ctx.parent_experiment,
        "tags": ctx.tags,
        "seed": ctx.seed,
        "started_at": ctx.started_at,
        "ended_at": ctx.ended_at,
        "best_metrics": best_metrics or {},
        "checkpoint_refs": checkpoint_refs or {},
        "history_file": str(history_path) if history_path else None,
    }
    out = ctx.experiment_dir / "experiment_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    # Refresh experiment.yaml with end timestamp
    try:
        full = _yaml_safe(ctx.to_dict())
        full["experiment_summary"] = summary
        with open(ctx.experiment_dir / "experiment.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(full, f, sort_keys=False, default_flow_style=False)
    except Exception:
        pass


def list_experiments(checkpoint_dir: Union[str, Path]) -> list:
    """List experiment directories under a checkpoint root."""
    root = Path(checkpoint_dir)
    results = []
    if not root.exists():
        return results
    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue
        for run_dir in sorted(model_dir.iterdir()):
            if run_dir.is_dir():
                results.append(run_dir)
    return results


def load_experiment_summary(exp_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Load experiment_summary.json if present, else experiment.yaml."""
    exp_dir = Path(exp_dir)
    s = exp_dir / "experiment_summary.json"
    if s.exists():
        try:
            with open(s, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    y = exp_dir / "experiment.yaml"
    if y.exists():
        try:
            with open(y, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception:
            return None
    return None
