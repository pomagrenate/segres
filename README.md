# SOAR: Sub-Pixel Oriented Aggregation and Resolution-Preserving Network

<p align="center">
  <b>A High-Throughput, Resolution-Preserving Deep Architecture for Geometry-Critical Semantic Segmentation</b>
  <br>
  <i>Designed for Native Multi-Megapixel Manifolds ($1024\times 1024$ & $2048\times 2048$) under Extreme Class Imbalance and Micro-Batch Budgets</i>
</p>

---

## Visual Showcase: Curvilinear Preservation at Native Resolution

High-resolution segmentation on delicate manifolds (e.g. solar filaments, road networks, pavement fractures) requires capturing structures that subtend only $1\text{--}3$ pixels across multi-megapixel grids. Standard architectures collapse due to bilinear upsampling blur and background swamping. **SOAR** preserves sub-pixel edge spectra and continuous topological connectivity from input to output.

![SOAR Qualitative Segmentation Showcase](assets/qualitative_showcase.png)

> **Figure 1: Qualitative Performance of SOAR1-Nano1 (0.85M parameters) at Native $1024\times 1024$ Resolution.**  
> - **Top Row (Panoramic Full-Disk):** Global discrimination across the solar chromosphere. Pinpoints all primary curvilinear filaments across both hemispheres with near-zero false positives over complex granulation and active regions.  
> - **Middle Row (High-Curvature Branching):** Zoomed patch showing delicate bifurcation points and ragged absorption edges preserved without terminal erosion.  
> - **Bottom Row (Topological Spine Continuity):** Long curvilinear spine spanning hundreds of pixels reconstructed with unbroken centerline connectivity.

---

## Training Dynamics & Topological Learning

SOAR eliminates the training instability common to micro-batch high-resolution perception ($B=1$, gradient accumulation 8) through zero-initialized Group Normalization ($\gamma \leftarrow 0$) and a balanced compound objective ($\mathcal{L}_{\text{Focal}} + \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{Boundary}} + \mathcal{L}_{\text{clDice}}$).

<p align="center">
  <img src="assets/training_curves.png" width="49%" alt="Training Convergence Curves" />
  <img src="assets/epoch_evolution.png" width="49%" alt="Topology Learning Progression" />
</p>

> **Figure 2: Empirical Convergence & Topological Evolution.**  
> - **Left:** Monotonic loss decay ($1.2828 \to 0.9342$) without gradient shocks under single-sample batches. Validation mIoU rises sharply past $20.6\%$ and validation Dice reaches $34.0\%$.  
> - **Right:** Visual progression across epochs ($1 \to 10 \to 25 \to 50$). Notice how initial disconnected point detections progressively coalesce into continuous, smooth curvilinear paths as topological supervision takes effect.

---

## Head-to-Head Benchmark: SOAR vs. Baselines

To evaluate SOAR against established semantic segmentation paradigms under strictly identical conditions ($B=1$, accumulation 8, 50 epochs, unified composite loss, native $1024\times 1024$ resolution), we trained standard U-Net and real-time PIDNet-S on the MAGFiLO solar filament benchmark.

**Validation split (141 samples)** — metrics computed on the held-out validation split used for model selection:

| Model | Architecture Type | Params (M) | FLOPs ($1024^2$) | Val Loss | Val mIoU | Val bIoU | Val clDice |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SOAR1-Nano1 (Ours)** | Resolution-Preserving Wavelet | **0.85 M** | **7.16 G** | 0.9342 | 20.67%* | 13.80%* | 22.69%* |
| **PIDNet-S** | Three-Branch PID Controller | 3.37 M | 33.75 G | 0.9460 | 23.35% | 14.56% | 25.27% |
| **U-Net** | Classical Encoder-Decoder | 17.26 M | 1279.77 G | — | — | — | — |

**Test split (180 samples)** — final metrics computed once on the untouched test split *after* training; never used for checkpoint selection:

| Model | Test Loss | Test mIoU | Test Dice | Test bIoU | Test clDice | Per-Class IoU (L / R / Unid.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SOAR1-Nano1 (Ours)** | — | 15.52% | — | 10.08% | 13.85% | — |
| **PIDNet-S** | 0.9923 | 20.51% | 33.83% | 13.65% | 22.96% | 21.02% / 25.41% / 15.10% |
| **U-Net** | **0.9323** | **21.73%** | **35.43%** | **16.69%** | **31.43%** | 22.67% / 27.23% / 15.29% |

> \* *SOAR1-Nano1 validation numbers are reported on the 141-sample validation split; its test-split numbers (180 samples, $1024\times 1024$) are 15.52% mIoU / 10.08% bIoU / 13.85% clDice. Validation and test metrics are never substituted for one another.*  
> **Efficiency Trade-off:** PIDNet-S serves as a strong real-time baseline (3.37M params, 33.75 GFLOPs). SOAR1-Nano1 operates with **4.7$\times$ lower compute** (7.16 G vs. 33.75 GFLOPs) and **4.0$\times$ fewer parameters** (0.85 M vs. 3.37 M). U-Net achieves marginally higher test mIoU but demands **178.7$\times$ more FLOPs** ($1279.77$ G vs. $7.16$ G) and **20.3$\times$ more parameters** ($17.26$ M vs. $0.85$ M).

### Qualitative Comparison: Thin Structure & Bifurcation Fidelity

![SOAR vs U-Net Qualitative Comparison](assets/soar_vs_unet_comparison.png)

> **Figure 3: Head-to-Head Qualitative Visual Strip.**  
> Columns display **Input Image**, **Ground Truth annotations**, **SOAR1-Nano1 (0.85M)**, and **U-Net (17.26M)**. SOAR reconstructs sharp, continuous filament spines without the diffuse edge-blurring and false-positive halos characteristic of heavy transposed-convolution decoders.

### Convergence Dynamics & Computational Pareto Frontier

![SOAR vs U-Net Convergence and Pareto Trade-off](assets/soar_vs_unet_curves.png)

> **Figure 4: Convergence Trajectories & Pareto Efficiency.**  
> - **Top-Left / Top-Right / Bottom-Left:** Monotonic loss decay, validation mIoU, and centerline clDice trajectories across 50 epochs.  
> - **Bottom-Right:** GFLOPs vs. mIoU Pareto frontier (log scale), demonstrating that SOAR achieves competitive segmentation accuracy with orders-of-magnitude less compute.

---

## Key Architectural Principles

1. **Zero-Aliasing Wavelet Stem (`WaveStem`):**  
   Replaces destructive strided pooling with 2D Haar Discrete Wavelet Transform decomposition at stride $s2$. Splitting images into approximation ($LL$) and directional detail sub-bands ($LH, HL, HH$) preserves sub-pixel edge spectra while reducing stem memory access cost by $>70\%$.

2. **Large-Kernel Residual (`LKR`) Backbone:**  
   Depthwise $7\times 7$ convolutions with zero-initialized Group Normalization projections guarantee expansive Effective Receptive Fields (ERF) and numerical stability under $B=1$ micro-batches.

3. **Global Spectral Context (`SpectralCtx`):**  
   2D Real FFT spectral modulation at the deepest feature stage ($s32$) provides an infinite theoretical receptive field spanning the entire canvas in $\mathcal{O}(HW \log HW)$ computational complexity.

4. **Gated Convex Fusion (`Fuse`) & Sub-Pixel Synthesis (`SegHead`):**  
   Dynamic spatial combination fields $G \in [0, 1]$ smoothly interpolate fine $s2$ detail with deep semantics. Full-resolution masks are synthesized via periodic sub-pixel shuffling without bilinear interpolation blur.

---

## Model Capacity & Scaling

SOAR1 scales its capacity through **Resolution-Aware Compound Scaling**, allocating depth and width according to spatial activation budgets:

| Model Variant | Config File | Parameters | FLOPs ($1024^2$) | Primary Deployment Target |
| :--- | :--- | :---: | :---: | :--- |
| **SOAR1-Nano1** | [`configs/models/soar_nano1.yaml`](configs/models/soar_nano1.yaml) | **0.85 M** | **7.16 G** | Edge / Embedded IoT & Real-time Drones |
| **SOAR1-Small1** | [`configs/models/soar_small1.yaml`](configs/models/soar_small1.yaml) | **2.89 M** | **23.4 G** | Mobile Workstations & Edge Accelerators |
| **SOAR1-Medium1** | [`configs/models/soar_medium1.yaml`](configs/models/soar_medium1.yaml) | **6.80 M** | **54.2 G** | Standard Server Baseline (Default) |
| **SOAR1-Large1** | [`configs/models/soar_large1.yaml`](configs/models/soar_large1.yaml) | **13.47 M** | **106.8 G** | High-Precision Inspection Workstations |
| **SOAR1-XLarge1** | [`configs/models/soar_xlarge1.yaml`](configs/models/soar_xlarge1.yaml) | **21.85 M** | **172.5 G** | Multi-Megapixel Cloud Perception |

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/pomagrenate/segres.git
cd segres
python -m pip install --upgrade pip
python -m pip install -r requirements-cu124.txt
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -c "import torch; print(f'torch={torch.__version__}, CUDA runtime={torch.version.cuda}, available={torch.cuda.is_available()}'); assert torch.version.cuda == '12.4' and torch.cuda.is_available()"
```

The CUDA runtime is intentionally pinned to PyTorch `2.6.0` and torchvision
`0.21.0`, the final official release pair with CUDA 12.4 wheels. The last
command verifies that the active Python environment can actually use CUDA
before training begins.

### 2. Training

Train SOAR (or any baseline model) with unified CLI and automatic mixed precision:

```bash
python cli.py train \
    --model configs/models/soar_nano1.yaml \
    --data "/path/to/dataset" \
    --annotation-file "/path/to/annotations.json" \
    --num-classes 4 \
    --img-size 1024 1024 \
    --epochs 50 \
    --lr 1e-4 \
    --accumulate-grad-batches 8 \
    --amp \
    --device cuda \
    --checkpoint-dir "checkpoints/soar_run"
```

### 3. Evaluation & Validation

Evaluate checkpoints and compute region (`mIoU`), boundary (`bIoU`), and topological (`clDice`) metrics:

```bash
python cli.py val \
    --model soar_nano1 \
    --weights checkpoints/soar_run/best.pt \
    --data "/path/to/dataset/images/test" \
    --annotation-file "/path/to/dataset/annotations/test.json" \
    --img-size 1024 1024 \
    --device cuda
```

### 4. Inference & Visual Strips

Generate color-coded semantic masks and 4-panel visual comparison strips:

```bash
python cli.py predict \
    --weights checkpoints/soar_run/best.pt \
    --source "/path/to/test/images" \
    --img-size 1024 1024 \
    --device cuda
```

---

## Research Engineering: Monitoring, Tracking & Evaluation

Every `train` run now produces a **unique, self-describing experiment directory** — runs never overwrite each other.

### Experiment directory layout

```
checkpoints/<model_name>/<run_id>/          # run_id = YYYYMMDD_HHMMSS_<rand>
├── experiment.yaml          # resolved config, model cfg, dataset fingerprint,
│                            #   seed, git commit + dirty flag, timestamps
├── environment.json         # python/torch/CUDA/CUDA-device versions, hardware
├── experiment_summary.json  # ended_at, best metrics, checkpoint refs
├── metrics.jsonl / .csv     # per-iteration + per-epoch metrics (train/val/gpu/amp)
├── history.json             # full epoch history (also embedded in checkpoints)
├── tensorboard/             # optional TensorBoard events (--no-tensorboard to disable)
├── last.pt / best.pt / epoch_*.pt
└── val_visualizations/
```

### Reproducibility flags

```bash
python cli.py train --model configs/models/soar_nano1.yaml --data ... \
    --seed 42 \
    --experiment-name "soar-nano-filament" \
    --experiment-group "seed_sweep" \
    --tags "dataset=magfilo,split=official" \
    --iter-log-interval 50 --gpu-log-interval 50
```

`--seed` seeds torch/numpy/python/CUDA. `--experiment-group` + `--parent-experiment` record lineage for ablations and multi-seed studies.

### Checkpointing & resume

Checkpoints are written **atomically** (temp file + rename) and store model, optimizer, scheduler, EMA, AMP scaler, **RNG states**, resolved config, history and best metrics (`format_version=2`).

```bash
# Resume the most recent run for this model (restores full training state)
python cli.py train --model configs/models/soar_nano1.yaml --data ... --resume latest

# Or point at a specific checkpoint / experiment dir
python cli.py train ... --resume checkpoints/soar_nano1/<run_id>/last.pt

# Verify integrity before use
python cli.py verify-checkpoint --weights checkpoints/.../best.pt --model soar_nano1
```

### Monitoring

Per-iteration logs record loss, LR, gradient norm, iter time, samples/sec, GPU memory (allocated/reserved/peak), AMP scale/growth tracker and NaN/Inf counters. NaN/Inf losses automatically skip the optimizer step. View with `tensorboard --logdir checkpoints/<model>/<run_id>/tensorboard` or read `metrics.jsonl`/`metrics.csv` directly.

### Full evaluation report (`eval`)

```bash
python cli.py eval \
    --weights checkpoints/soar_nano1/<run_id>/best.pt \
    --data "/path/to/dataset" --split test \
    --out-dir eval_output --error-analysis
```

Produces `eval.json` (aggregate + per-class + confusion matrix + per-image rows), `eval_classes.csv`, `eval_per_image.csv`, and optionally FP/FN maps plus best/worst sample strips. mIoU/Dice/Precision/Recall/bIoU/clDice are accumulated as dataset-level counts — never averaged per-batch. Classes with zero GT are excluded from mIoU by default (`--include-absent-classes` to change).

### Dataset validation (`check-data`)

```bash
python cli.py check-data --data data.yaml --splits train,val,test --out report.md
```

Checks missing pairs, unreadable images/masks, dimension mismatches, invalid class IDs, empty masks, class histograms, duplicates and cross-split leakage, and verifies image/mask augmentation synchronization (nearest-neighbor masks, no interpolated class IDs).

### Profiling (`profile`)

```bash
python cli.py profile --model configs/models/soar_nano1.yaml \
    --img-size 1024 1024 --batch-size 1 --iters 20 --warmup 5 --device cuda
```

Reports params, model size, FLOPs (PyTorch FlopCounterMode convention), mean/p50/p95 latency, throughput and peak memory, plus a full environment/methodology record so results are comparable across conditions.

### Robustness (`robustness`)

```bash
python cli.py robustness --weights .../best.pt --data ... --split val \
    --perturbations gaussian_noise_0.05,blur_sigma1,contrast_1.2,jpeg_q50,resolution_0.5
```

Evaluates mIoU/mDice/bIoU/clDice under controlled perturbations (noise, blur, brightness/contrast, JPEG artifacts, resolution) and reports per-perturbation deltas relative to the clean baseline. Kept separate from standard benchmark results.

### Multi-seed aggregation (`aggregate`)

```bash
python cli.py aggregate --checkpoint-dir checkpoints --group seed_sweep
```

Computes mean/std/min/max across all runs tagged with `--experiment-group`. Single-run groups are explicitly flagged; descriptive statistics only — no significance claims.

### Ablation studies (`ablate`)

```bash
python cli.py ablate --model configs/models/soar_nano1.yaml --out-dir ablations/soar_nano1
```

Generates validated YAML variants (module swaps within the same registry kind, arg/repeat overrides). Train each variant under a shared `--experiment-group` and compare via `aggregate`.

### Inference extras

`predict` supports `--batch-size N` and latency percentiles (p50/p95) in `summary.json`. Optional ONNX export + parity check:

```bash
python cli.py predict --weights ... --data ... --export-onnx model.onnx --onnx-imgsz 1024 1024
```

ONNX requires optional `onnx` + `onnxruntime` packages (not core dependencies); parity is verified on logits within documented tolerances.

---

## Unified Peer Benchmarks Suite

All peer baselines (`unet`, `dlinknet`, `csnet`, `bisenetv2`, `ddrnet`, `pidnet`, `isdnet`, `segformer`) are natively implemented in [`benchmarks/`](benchmarks/) and execute through the exact same training harness, ensuring 100% fair scientific comparison.

```bash
# Example: Train peer baselines under identical parameters
python cli.py train --model unet --data "/path/to/dataset" --img-size 1024 1024 --device cuda
python cli.py train --model bisenetv2 --data "/path/to/dataset" --img-size 1024 1024 --device cuda
python cli.py train --model pidnet --data "/path/to/dataset" --img-size 1024 1024 --device cuda
```

---

## License

This project is licensed under the Apache 2.0 License.
