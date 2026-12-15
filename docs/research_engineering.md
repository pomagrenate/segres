# Research Engineering Guide

This document describes the experiment-tracking, monitoring, checkpointing,
evaluation and analysis infrastructure layered on top of the SOAR training
engine. It is the authoritative reference for reproducing runs and for
interpreting the artifacts each run produces.

---

## 1. Architecture overview (unchanged)

SOAR is a resolution-preserving segmentation network defined declaratively in
YAML (`configs/models/*.yaml`): `WaveStem` → strided `Down`/`LKR` backbone →
`SpectralCtx` global context → gated `Fuse` decoder → multi-scale `Agg` →
sub-pixel `SegHead`. The training engine (`soar/engine/trainer.py`) enforces
physical `batch_size=1` with gradient accumulation, EMA, AMP, DDP and a
composite loss (`soar/losses`). None of these behaviours were modified by the
engineering layer; all additions are additive.

## 2. Experiment management

Every `train` invocation creates a unique run directory:

```
<checkpoint_dir>/<model_name>/<run_id>/
    run_id = YYYYMMDD_HHMMSS_<8 hex>          # UTC, collision-free
```

`experiment.yaml` records: resolved training config, model config (parsed YAML
or name), dataset fingerprint (file count/bytes/name-hash + annotation hash),
seed, experiment name/group/parent/tags, git commit + dirty flag, start/end
timestamps. `environment.json` records Python, PyTorch, CUDA runtime, cuDNN,
GPU models and package versions. `experiment_summary.json` is written at the
end of training with best metrics and checkpoint references.

A run can be reproduced from `experiment.yaml` + `environment.json`; the
resolved config contains every user-facing knob (loss config, preprocessing,
sampler, augmentation, logging intervals).

**Flags:** `--seed`, `--experiment-name`, `--experiment-group`,
`--parent-experiment`, `--tags k=v,...`, `--experiment-dir` (advanced).

## 3. Monitoring

`soar/utils/monitoring.py` provides three components:

- `MetricLogger` — append-only `metrics.jsonl` + `metrics.csv` inside the run
  dir. Metric names use `<stage>/<name>` (`train/loss`, `val/mIoU`,
  `gpu/gpu_allocated_gb`, `amp/amp_scale`, ...). Non-finite values are skipped.
- `TensorBoardLogger` — optional `SummaryWriter`; auto-disables when
  `tensorboard` is not installed or `--no-tensorboard` is passed.
- `TrainingMonitor` — per-iteration timing, samples/sec, ETA, gradient norm
  (taken from `clip_grad_norm_`, no extra backward), GPU memory stats sampled
  at `gpu_log_interval`, AMP scaler diagnostics, and NaN/Inf loss counters.

Iteration-level records are emitted every `--iter-log-interval` iterations;
epoch-level records every epoch. A non-finite loss **skips the optimizer step**
for that iteration (counted in `train/nan_loss_count` / `train/inf_loss_count`).
GPU utilization % is not available through `torch.cuda` alone; memory
(allocated/reserved/peak) is reported instead — documented limitation.

## 4. Checkpointing & resume

`soar/utils/checkpoint.py` writes checkpoints **atomically** (temp file +
`os.replace`), so an interrupted write can never produce a truncated
`last.pt`/`best.pt` that looks valid.

Format v2 checkpoints contain: model/optimizer/scheduler/EMA/AMP-scaler state
dicts, `rng_states` (torch CPU+CUDA, numpy, python `random`), resolved `config`,
`history`, `best_metrics`, `best_epoch`, `format_version`.

Resume restores **all** of the above — verified by
`tests/test_trainer_experiment.py::test_resume_restores_state`, which checks
`start_epoch`, `best_loss` and RNG state rather than only weights.

`--resume latest` resolves the most recent `last.pt` across
`<checkpoint_dir>/<model>/*/last.pt` (new layout) and legacy flat
`<checkpoint_dir>/<model>/*.pt`. `verify_checkpoint` (CLI:
`verify-checkpoint`) checks existence, deserializability, required keys and —
when a model is supplied — key/shape agreement.

## 5. Evaluation framework

`soar/evaluation/metrics.py` — `SegmentationMetricAccumulator`:

- Accumulates **counts** (TP/FP/FN/TN per class, boundary intersections,
  skeleton overlaps) across the whole split; ratios are computed once at the
  end. This is true dataset-level (micro) aggregation — there is no
  per-batch-ratio averaging.
- `valid_mask` excludes padded/invalid pixels from every count.
- Classes with zero GT are marked `absent`, reported with `iou=None`, and
  excluded from mIoU unless `include_absent_classes=True`.
- `exclude_channels` supports an explicit background channel when a model is
  trained with one; otherwise background is implicit (no foreground channel
  active).
- Threshold is a single configurable value applied to sigmoid probabilities.
- Per-image rows (optional) contain mIoU/Dice over GT-present channels plus
  per-class IoU — useful for best/worst sample ranking.

Metrics: IoU, Dice/F1, Precision, Recall, boundary IoU (morphological band,
d=2), clDice (soft skeletonization, n=2 — identical formulation to training).

`soar/evaluation/evaluator.py` — `evaluate_model` runs any DataLoader of
collate-style batches; `export_evaluation_report` writes `eval.json`,
`eval_classes.csv`, `eval_per_image.csv`.

`soar/evaluation/error_analysis.py` — `generate_error_analysis` ranks samples
by per-image mIoU and emits input/GT/prediction/overlay strips, FP/FN maps and
a confusion-matrix heatmap. Output size is bounded by `top_k`/`bottom_k`.

## 6. Dataset validation

`soar/utils/dataset_check.py` + `check-data` CLI. Checks per split: missing
image/mask pairs, unreadable files (cv2 + PIL fallback), image/mask dimension
mismatches, invalid class IDs (non-binary one-hot / out-of-range labels),
unexpectedly empty masks, class histograms, mean foreground fraction, file
content duplicates (SHA-256, capped), cross-split leakage (shared stems and
identical content), and augmentation synchronization (spatial transforms keep
shapes and never introduce fractional mask values — masks use nearest
interpolation throughout `soar/data/augment.py`).

## 7. Ablation support

`soar/utils/ablation.py` + `ablate` CLI generates *config variants* — the
runtime architecture is untouched. Operations are validated against the layer
registry kinds (`ch`/`keep`/`multi`/`head`) so channel wiring cannot silently
break:

- `replace` / `replace_first` / `replace_last` — same-kind module swaps
  (e.g. `SpectralCtx`→`Ctx`, `WaveStem`→`Conv`, `Ctx`→`SpectralCtx`).
- `set_args` — override a module's argument list (e.g. `LKR` kernel size).
- `set_repeat` — change a module's repeat count `n`.

Each variant is an inspectable YAML file. Train variants under a shared
`--experiment-group` and link them with `--parent-experiment <run_dir>`; results
are compared with `aggregate`. No ablation results are fabricated — only the
machinery exists.

## 8. Statistical reliability

`--seed` makes runs reproducible; repeating a run with different seeds under
one `--experiment-group` enables `aggregate` (mean/std/min/max per metric via
`soar/utils/aggregate.py`). Aggregates require ≥2 runs; single-run groups are
flagged `single_run: true`. Reports contain descriptive statistics only — no
significance testing is claimed.

## 9. Performance profiling

`soar/utils/profiling.py` + `profile` CLI. `profile_inference` measures, after
warmup: params, state-dict size, FLOPs (PyTorch `FlopCounterMode`, batch=1,
PyTorch counting conventions), mean/p50/p95/min/max latency, throughput and
peak CUDA memory. `model_only=True` times the forward pass; `--pipeline` adds
sigmoid post-processing. Every report embeds hardware, input shape, batch
size, precision and framework versions plus a methodology note;
`compare_profiles` warns when conditions are incompatible.

## 10. Robustness evaluation

`soar/evaluation/robustness.py` + `robustness` CLI. Runs the clean baseline
then each selected perturbation through the same `evaluate_model` path and
reports per-metric deltas and retention %. Built-in perturbations: Gaussian
noise (σ=0.05/0.10), Gaussian blur (σ=1), brightness (×1.2/×0.8), contrast
(×1.2), JPEG compression (q50/q10), resolution change (×0.5/×0.25). Robustness
results are written separately (`--out`) and never mixed into benchmark tables.

## 11. Inference pipeline

`BasePredictor` supports `--batch-size N` (collate already batches), per-batch
latency with p50/p95/min/max and throughput in `summary.json`, mask + color
overlay + visual-strip outputs, and optional GT metrics. `--export-onnx`
exports via `torch.onnx` and verifies logit parity with onnxruntime
(`soar/utils/onnx_export.py`); onnx/onnxruntime are optional dependencies and
the command degrades gracefully when absent.

## 12. Testing

`tests/` covers: metric correctness on synthetic tensors (perfect prediction,
empty classes, valid-mask exclusion, confusion counts, per-image rows),
checkpoint save/verify/load + RNG + optimizer/scheduler restore, atomic writes,
experiment dir creation/finalize/list/aggregate, monitoring loggers and NaN
guards, dataset checks, perturbation functions, profiling, ablation ops
(including that every generated variant still builds), and end-to-end
1-epoch training + resume on a synthetic dataset.

## 13. Reproduction instructions

1. `python -m pip install -e .` (see README for CUDA pinning).
2. Train: `python cli.py train --model <cfg> --data <root> --seed 42
   --experiment-group <g>`.
3. Monitor: `tensorboard --logdir checkpoints/<model>/<run_id>/tensorboard`
   or inspect `metrics.jsonl`.
4. Evaluate: `python cli.py eval --weights <run>/best.pt --data <root>
   --split test --error-analysis`.
5. Aggregate seeds/ablations: `python cli.py aggregate --checkpoint-dir
   checkpoints --group <g>`.

## 14. Known limitations

- GPU *utilization %* is not reported (torch.cuda exposes memory, not SM
  utilization); use `nvidia-smi`/`pynvml` for that.
- `metrics.csv` grows columns as new metric keys appear; very long runs
  produce wide CSVs — `metrics.jsonl` is the canonical record.
- ONNX export is optional and verified on logits only; sigmoid/threshold
  downstream may differ within fp tolerance.
- clDice/bIoU cost extra compute; disable with `--no-boundary-cldice` on very
  large evals.
- `benchmarks/` now contains only the baseline model definitions and the
  `build_model` registry; all training/evaluation goes through the unified
  `BaseTrainer`/`BaseValidator`/`BasePredictor` pipeline.
- Dataset fingerprint hashes names+sizes, not full contents (speed); treat it
  as a change detector, not a cryptographic dataset ID.
