from __future__ import annotations

"""Ablation study support.

Generates *configuration variants* of a SOAR model YAML for controlled
ablations. The original architecture is never modified at runtime — each
ablation is an explicit, inspectable YAML file that can be trained with the
standard ``train`` command and linked to the parent experiment via
``--parent-experiment`` / ``--experiment-group`` / ``--tags``.

Supported operations (all validated against the layer registry kinds):

* ``replace``   – swap every occurrence of module ``A`` for module ``B``
                  where both share the same registry ``kind`` (ch/keep/multi/head)
                  so channel semantics and multi-input wiring stay valid.
* ``replace_first`` / ``replace_last`` – swap only the first/last occurrence.
* ``set_repeat`` – change the repeat count ``n`` of a module (depth ablation).
                  Only valid for modules that allow ``n > 1``.
* ``set_args``  – override a module's argument list (e.g. kernel size).

Example suite::

    [
      {"name": "full", "ops": []},
      {"name": "no_spectral_ctx", "ops": [{"replace": {"SpectralCtx": "Ctx"}}]},
      {"name": "no_wave_stem",   "ops": [{"replace": {"WaveStem": "Conv"}}]},
      {"name": "lkr_k3",         "ops": [{"set_args": {"LKR": [3, 2.0]}}]},
    ]
"""

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

# Modules grouped by registry "kind" — swaps are only allowed within a kind.
_KIND = {
    # ch-kind: cls(c1, c2, *args)
    "CBA": "ch", "WaveStem": "ch", "Down": "ch", "Ctx": "ch",
    "SpectralCtx": "ch", "Conv": "ch", "Bottleneck": "ch", "C3k2": "ch",
    "SPPF": "ch", "Upsample": "ch", "nn.Conv2d": "ch",
    # keep-kind: cls(c1, *args), channel preserving
    "LKR": "keep",
    # multi-kind: cls([c1,...], c2, *args)
    "Fuse": "multi", "Agg": "multi", "Concat": "multi",
    # head-kind: cls(c1, nc, mid, *args)
    "SegHead": "head",
}

SECTIONS = ("backbone", "decoder", "neck", "head")


def _iter_layers(cfg: Dict[str, Any]):
    for section in SECTIONS:
        for layer in cfg.get(section) or []:
            yield section, layer


def _check_swap(src: str, dst: str) -> None:
    if src not in _KIND:
        raise ValueError(f"Unknown module '{src}' for ablation (known: {sorted(_KIND)})")
    if dst not in _KIND:
        raise ValueError(f"Unknown replacement module '{dst}'")
    if _KIND[src] != _KIND[dst]:
        raise ValueError(
            f"Cannot replace '{src}' ({_KIND[src]}-kind) with '{dst}' ({_KIND[dst]}-kind): "
            "registry kinds differ, which would break channel wiring."
        )


def apply_ablation_ops(cfg: Dict[str, Any], ops: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Apply a list of ablation operations to a model config dict.

    The input dict is not mutated; a deep-copied, modified config is returned.
    """
    out = copy.deepcopy(cfg)
    for op in ops or []:
        if "replace" in op:
            mapping = op["replace"]
            for src, dst in mapping.items():
                _check_swap(src, dst)
            for _sec, layer in _iter_layers(out):
                if layer[2] in mapping:
                    layer[2] = mapping[layer[2]]
        elif "replace_first" in op or "replace_last" in op:
            key = "replace_first" if "replace_first" in op else "replace_last"
            mapping = op[key]
            for src, dst in mapping.items():
                _check_swap(src, dst)
            matches = [l for _s, l in _iter_layers(out) if l[2] in mapping]
            targets = matches[:1] if key == "replace_first" else matches[-1:]
            for layer in targets:
                layer[2] = mapping[layer[2]]
        elif "set_repeat" in op:
            for name, n in op["set_repeat"].items():
                if name not in _KIND:
                    raise ValueError(f"Unknown module '{name}'")
                hits = [l for _s, l in _iter_layers(out) if l[2] == name]
                if not hits:
                    raise ValueError(f"Module '{name}' not present in config")
                for layer in hits:
                    layer[1] = int(n)
        elif "set_args" in op:
            for name, args in op["set_args"].items():
                if name not in _KIND:
                    raise ValueError(f"Unknown module '{name}'")
                hits = [l for _s, l in _iter_layers(out) if l[2] == name]
                if not hits:
                    raise ValueError(f"Module '{name}' not present in config")
                for layer in hits:
                    layer[3] = list(args)
        else:
            raise ValueError(f"Unknown ablation op: {op}")
    return out


def load_model_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_ablation_suite(
    base_cfg: Union[str, Path, Dict[str, Any]],
    suite: List[Dict[str, Any]],
    out_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Generate ablation variant configs.

    Args:
        base_cfg: path to base model YAML or an already-loaded config dict.
        suite: list of ``{"name": str, "ops": [...], "description": str?}``.
        out_dir: if given, write each variant as ``<name>.yaml`` and include
            ``"yaml_path"`` in the returned records.

    Returns a list of records: ``{"name", "description", "config", "yaml_path"?}``.
    """
    base = load_model_yaml(base_cfg) if not isinstance(base_cfg, dict) else copy.deepcopy(base_cfg)
    results: List[Dict[str, Any]] = []
    seen = set()
    for entry in suite:
        name = entry.get("name")
        if not name:
            raise ValueError("Each ablation suite entry requires a 'name'")
        if name in seen:
            raise ValueError(f"Duplicate ablation name '{name}'")
        seen.add(name)
        cfg = apply_ablation_ops(base, entry.get("ops") or [])
        rec: Dict[str, Any] = {
            "name": name,
            "description": entry.get("description", ""),
            "ops": entry.get("ops") or [],
            "config": cfg,
        }
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            ypath = out / f"{name}.yaml"
            with open(ypath, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            rec["yaml_path"] = str(ypath)
        results.append(rec)
    return results


def default_suite() -> List[Dict[str, Any]]:
    """A reasonable starter ablation suite for SOAR configs."""
    return [
        {"name": "full", "description": "Unmodified full model", "ops": []},
        {"name": "no_spectral_ctx", "description": "Replace SpectralCtx with Ctx (dilated local context only)",
         "ops": [{"replace": {"SpectralCtx": "Ctx"}}]},
        {"name": "no_wave_stem", "description": "Replace WaveStem with plain 1x1 Conv projection",
         "ops": [{"replace": {"WaveStem": "Conv"}}]},
        {"name": "lkr_k3", "description": "LKR large-kernel blocks with k=3 instead of default",
         "ops": [{"set_args": {"LKR": [3, 2.0]}}]},
    ]
