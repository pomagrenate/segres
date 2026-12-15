from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Dict, List
import torch
if __package__ is None or not __package__:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    __package__ = "soar"

from .models import build_model, list_models
from .engine.trainer import BaseTrainer
from .engine.validator import BaseValidator
from .engine.predictor import BasePredictor
from .utils import load_checkpoint, verify_checkpoint
from .utils.profiling import profile_inference
from .utils.dataset_check import check_dataset
from .utils.aggregate import collect_group_runs, aggregate_runs, aggregate_experiment_group
from .utils.ablation import generate_ablation_suite, default_suite
from .utils.onnx_export import export_onnx, verify_onnx_parity
from .evaluation.evaluator import evaluate_model, export_evaluation_report
from .evaluation.error_analysis import generate_error_analysis, plot_confusion_matrix
from .evaluation.robustness import run_robustness_evaluation, DEFAULT_PERTURBATIONS
from .data.preprocess_config import PreprocessConfig
from .data import DatasetConfig, SegmentationDataset, collate_fn


def parse_img_size(size_arg) -> tuple[int, int]:
    """Parse image size into (height, width) tuple."""
    if isinstance(size_arg, (list, tuple)):
        return (int(size_arg[0]), int(size_arg[1])) if len(size_arg) >= 2 else (int(size_arg[0]), int(size_arg[0]))
    return (int(size_arg), int(size_arg))


def infer_model_name_and_classes(weights_path: str, model_arg: Optional[str] = None, num_classes_arg: Optional[int] = None) -> tuple[str, int]:
    """Inspect checkpoint and path to deduce model name and number of classes if not given."""
    model_name = model_arg
    num_classes = num_classes_arg

    # Try loading checkpoint header
    p = Path(weights_path)
    if p.is_file():
        try:
            ckpt = torch.load(weights_path, map_location="cpu")
            if isinstance(ckpt, dict):
                if not model_name and "model_name" in ckpt and ckpt["model_name"]:
                    model_name = ckpt["model_name"]
                if num_classes is None and "num_classes" in ckpt and ckpt["num_classes"]:
                    num_classes = int(ckpt["num_classes"])
        except Exception:
            pass

    # Infer model name from filepath if still absent
    if not model_name:
        for known in list_models():
            if known.lower().replace("_", "").replace("-", "") in p.as_posix().lower().replace("_", "").replace("-", ""):
                model_name = known
                break

    if not model_name:
        model_name = "soar"

    if num_classes is None:
        num_classes = 1

    return model_name, num_classes


def parse_args(raw_args: Optional[List[str]] = None):
    """Parse command line arguments supporting both unified and model-first invocation."""
    if raw_args is None:
        raw_args = sys.argv[1:]

    # Handle model-first invocation: e.g. "python cli.py unet train --data ..."
    if len(raw_args) >= 2 and raw_args[0].lower() in [m.lower().replace("_", "").replace("-", "") for m in list_models()]:
        model_name = raw_args[0]
        cmd = raw_args[1]
        remaining = raw_args[2:]
        raw_args = [cmd, "--model", model_name] + remaining

    parser = argparse.ArgumentParser(description="SOAR & Benchmark Suite - Unified Scientific Segmentation")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Command to execute")

    # -------------------------------------------------------------
    # Train command
    # -------------------------------------------------------------
    train_parser = subparsers.add_parser("train", help="Train a segmentation model (SOAR or benchmarks)")
    train_parser.add_argument(
        "--model",
        type=str,
        default="soar",
        help="Model architecture: 'soar', 'unet', 'dlinknet', 'csnet', 'bisenetv2', 'ddrnet', 'pidnet', 'isdnet', 'segformer', or path to YAML config",
    )
    train_parser.add_argument("--data", type=str, required=True, help="Dataset root directory or COCO dataset folder")
    train_parser.add_argument("--imgsz", "--img-size", dest="img_size", type=int, nargs="+", default=[1024, 1024], help="Image resolution (e.g. 1024 or 1024 1024)")
    train_parser.add_argument("--batch", "--batch-size", dest="batch_size", type=int, default=1, help="Physical batch size (default: 1)")
    train_parser.add_argument("--accum-steps", "--accumulate-grad-batches", dest="accumulate_grad_batches", type=int, default=1, help="Gradient accumulation steps")
    train_parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    train_parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    train_parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    train_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Training device: cuda, cuda:N, or cpu (default: cuda with an announced CPU fallback)",
    )
    train_parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    train_parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Base checkpoint directory")
    train_parser.add_argument("--log-interval", type=int, default=10, help="Print a metrics summary every N epochs (default: 10)")
    train_parser.add_argument("--val-split", type=float, default=0.1, help="Validation split ratio if dataset lacks explicit val set")
    train_parser.add_argument("--amp", action="store_true", default=True, help="Enable automatic mixed precision")
    train_parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable automatic mixed precision")
    train_parser.add_argument("--ema", action="store_true", help="Use exponential moving average")
    train_parser.add_argument("--resume", "--weights", dest="resume", type=str, default=None, help="Path to checkpoint to resume training from or initialize weights")
    train_parser.add_argument("--in-channels", type=int, default=3, help="Input image channels")
    train_parser.add_argument("--num-classes", type=int, default=None, help="Number of classes (auto-detected from dataset if omitted)")
    train_parser.add_argument("--annotation-file", type=str, default=None, help="Optional COCO annotation file path")
    train_parser.add_argument("--no-augment", action="store_true", help="Disable data augmentations")
    train_parser.add_argument("--samples", type=int, default=None, help="Subsample dataset to first N samples for quick testing")
    train_parser.add_argument("--preprocess-mode", type=str, default="standard", choices=["minimal", "standard", "native"], help="Preprocessing mode")
    train_parser.add_argument("--loss", type=str, default="soar", choices=["soar", "standard"], help="Loss function: 'soar' (composite) or 'standard' (BCE+Dice)")
    train_parser.add_argument("--cache-ram", action="store_true", default=False, help="Enable full in-memory RAM caching for zero-latency training (bypasses disk reads and rasterization)")
    train_parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility (torch, numpy, python, CUDA)")
    train_parser.add_argument("--experiment-name", type=str, default=None, help="Human-readable experiment name recorded in metadata")
    train_parser.add_argument("--experiment-group", type=str, default=None, help="Experiment group id for multi-run aggregation (e.g. ablations, seeds)")
    train_parser.add_argument("--parent-experiment", type=str, default=None, help="Path or run id of the parent experiment (for ablation lineage)")
    train_parser.add_argument("--tags", type=str, default=None, help="Comma-separated key=value tags recorded in experiment metadata")
    train_parser.add_argument("--iter-log-interval", type=int, default=50, help="Log iteration-level metrics every N iterations")
    train_parser.add_argument("--gpu-log-interval", type=int, default=50, help="Sample GPU memory stats every N iterations")
    train_parser.add_argument("--tensorboard", dest="tensorboard", action="store_true", default=True, help="Enable TensorBoard logging (default: on, auto-disabled if unavailable)")
    train_parser.add_argument("--no-tensorboard", dest="tensorboard", action="store_false", help="Disable TensorBoard logging")
    train_parser.add_argument("--experiment-dir", type=str, default=None, help="Explicit experiment output directory (advanced; default: unique run dir under checkpoint-dir)")

    # -------------------------------------------------------------
    # Validate command
    # -------------------------------------------------------------
    val_parser = subparsers.add_parser("val", help="Validate a segmentation model")
    val_parser.add_argument("--weights", type=str, required=True, help="Path to trained checkpoint (.pt)")
    val_parser.add_argument("--model", type=str, default=None, help="Model architecture (auto-inferred from checkpoint if omitted)")
    val_parser.add_argument("--data", type=str, required=True, help="Dataset root directory")
    val_parser.add_argument("--imgsz", "--img-size", dest="img_size", type=int, nargs="+", default=[1024, 1024], help="Image resolution")
    val_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    val_parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    val_parser.add_argument("--save-dir", type=str, default=None, help="Directory to save validation visualizations")
    val_parser.add_argument("--annotation-file", type=str, default=None, help="Optional COCO annotation file path")
    val_parser.add_argument("--in-channels", type=int, default=3, help="Input channels")
    val_parser.add_argument("--num-classes", type=int, default=None, help="Number of classes (auto-inferred from checkpoint or dataset)")
    val_parser.add_argument("--split", type=str, default=None, help="Dataset split ('val', 'test', 'train'). Auto-detected if omitted.")
    val_parser.add_argument("--cache-ram", action="store_true", default=False, help="Enable in-memory RAM caching for validation dataset")
    val_parser.add_argument("--samples", type=int, default=None, help="Limit validation to first N samples for quick checks")
    val_parser.add_argument("--preprocess-mode", type=str, default="standard", choices=["minimal", "standard", "native"], help="Preprocessing mode matching training pipeline")

    # -------------------------------------------------------------
    # Predict command
    # -------------------------------------------------------------
    predict_parser = subparsers.add_parser("predict", help="Run inference on images")
    predict_parser.add_argument("--weights", type=str, required=True, help="Path to trained checkpoint (.pt)")
    predict_parser.add_argument("--model", type=str, default=None, help="Model architecture (auto-inferred from checkpoint if omitted)")
    predict_parser.add_argument("--data", "--source", dest="data", type=str, required=True, help="Dataset directory or images folder")
    predict_parser.add_argument("--annotation-file", type=str, default=None, help="Optional COCO JSON annotations to evaluate metrics")
    predict_parser.add_argument("--imgsz", "--img-size", dest="img_size", type=int, nargs="+", default=[2048, 2048], help="Inference resolution")
    predict_parser.add_argument("--split", type=str, default="test", help="Dataset split ('test', 'val', 'train')")
    predict_parser.add_argument("--samples", type=int, default=None, help="Limit to first N samples")
    predict_parser.add_argument("--preprocess-mode", type=str, default="standard", choices=["minimal", "standard", "native"], help="Preprocessing mode matching training pipeline")
    predict_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device (cuda/cpu)")
    predict_parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    predict_parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold")
    predict_parser.add_argument("--output-dir", type=str, default=None, help="Output directory (default: predictions/<model_name>)")
    predict_parser.add_argument("--in-channels", type=int, default=3, help="Input channels")
    predict_parser.add_argument("--num-classes", type=int, default=None, help="Number of classes")
    predict_parser.add_argument("--num-vis", type=int, default=10, help="Number of visual strips to save")
    predict_parser.add_argument("--no-vis", action="store_true", help="Disable visual strip generation")
    predict_parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size")
    predict_parser.add_argument("--export-onnx", type=str, default=None, help="Optional: export model to ONNX at given path")
    predict_parser.add_argument("--onnx-imgsz", type=int, nargs=2, default=None, help="Input size for ONNX export/parity check (H W)")

    # -------------------------------------------------------------
    # Eval command (full evaluation report + artifacts)
    # -------------------------------------------------------------
    eval_parser = subparsers.add_parser("eval", help="Run full evaluation and export JSON/CSV report + error-analysis artifacts")
    eval_parser.add_argument("--weights", type=str, required=True, help="Path to trained checkpoint (.pt)")
    eval_parser.add_argument("--model", type=str, default=None, help="Model architecture (auto-inferred)")
    eval_parser.add_argument("--data", type=str, required=True, help="Dataset root directory")
    eval_parser.add_argument("--annotation-file", type=str, default=None)
    eval_parser.add_argument("--imgsz", "--img-size", dest="img_size", type=int, nargs="+", default=[1024, 1024])
    eval_parser.add_argument("--split", type=str, default=None, help="Dataset split (auto-detected)")
    eval_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    eval_parser.add_argument("--workers", type=int, default=2)
    eval_parser.add_argument("--num-classes", type=int, default=None)
    eval_parser.add_argument("--in-channels", type=int, default=3)
    eval_parser.add_argument("--threshold", type=float, default=0.5)
    eval_parser.add_argument("--include-absent-classes", action="store_true", help="Include classes with zero GT in mIoU")
    eval_parser.add_argument("--no-boundary-cldice", action="store_true", help="Skip boundary IoU / clDice (faster)")
    eval_parser.add_argument("--no-per-image", action="store_true", help="Disable per-image metric rows")
    eval_parser.add_argument("--out-dir", type=str, default=None, help="Output dir for report (default: <weights_dir>/eval)")
    eval_parser.add_argument("--error-analysis", action="store_true", help="Generate FP/FN maps and best/worst sample strips")
    eval_parser.add_argument("--error-analysis-k", type=int, default=5, help="Top/bottom K samples for error analysis")
    eval_parser.add_argument("--samples", type=int, default=None)
    eval_parser.add_argument("--preprocess-mode", type=str, default="standard", choices=["minimal", "standard", "native"])
    eval_parser.add_argument("--cache-ram", action="store_true", default=False)

    # -------------------------------------------------------------
    # check-data command
    # -------------------------------------------------------------
    check_parser = subparsers.add_parser("check-data", help="Validate dataset integrity and print a report")
    check_parser.add_argument("--data", type=str, required=True, help="Dataset root directory or YAML")
    check_parser.add_argument("--annotation-file", type=str, default=None)
    check_parser.add_argument("--splits", type=str, default="train,val,test", help="Comma-separated splits to check")
    check_parser.add_argument("--num-classes", type=int, default=None)
    check_parser.add_argument("--max-samples", type=int, default=256, help="Max images content-checked per split")
    check_parser.add_argument("--img-size", type=int, nargs=2, default=[1024, 1024])
    check_parser.add_argument("--out", type=str, default=None, help="Optional path to write report JSON/Markdown")

    # -------------------------------------------------------------
    # profile command
    # -------------------------------------------------------------
    prof_parser = subparsers.add_parser("profile", help="Profile model params/FLOPs/latency/memory")
    prof_parser.add_argument("--model", type=str, default="soar", help="Model name or YAML config")
    prof_parser.add_argument("--weights", type=str, default=None, help="Optional checkpoint to load weights from")
    prof_parser.add_argument("--img-size", type=int, nargs=2, default=[1024, 1024], help="H W")
    prof_parser.add_argument("--in-channels", type=int, default=3)
    prof_parser.add_argument("--num-classes", type=int, default=1)
    prof_parser.add_argument("--batch-size", type=int, default=1)
    prof_parser.add_argument("--device", type=str, default="cpu")
    prof_parser.add_argument("--warmup", type=int, default=5)
    prof_parser.add_argument("--iters", type=int, default=20)
    prof_parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    prof_parser.add_argument("--pipeline", action="store_true", help="Include sigmoid post-processing (end-to-end-ish)")
    prof_parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")

    # -------------------------------------------------------------
    # robustness command
    # -------------------------------------------------------------
    rob_parser = subparsers.add_parser("robustness", help="Evaluate robustness under input perturbations")
    rob_parser.add_argument("--weights", type=str, required=True)
    rob_parser.add_argument("--model", type=str, default=None)
    rob_parser.add_argument("--data", type=str, required=True)
    rob_parser.add_argument("--annotation-file", type=str, default=None)
    rob_parser.add_argument("--imgsz", "--img-size", dest="img_size", type=int, nargs="+", default=[1024, 1024])
    rob_parser.add_argument("--split", type=str, default=None)
    rob_parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    rob_parser.add_argument("--workers", type=int, default=2)
    rob_parser.add_argument("--num-classes", type=int, default=None)
    rob_parser.add_argument("--in-channels", type=int, default=3)
    rob_parser.add_argument("--threshold", type=float, default=0.5)
    rob_parser.add_argument("--perturbations", type=str, default=None, help="Comma-separated subset of: gaussian_noise_0.05,gaussian_noise_0.10,blur_sigma1,brightness_1.2,brightness_0.8,contrast_1.2,jpeg_q50,jpeg_q10,resolution_0.5,resolution_0.25")
    rob_parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    rob_parser.add_argument("--samples", type=int, default=None)
    rob_parser.add_argument("--preprocess-mode", type=str, default="standard", choices=["minimal", "standard", "native"])

    # -------------------------------------------------------------
    # aggregate command
    # -------------------------------------------------------------
    agg_parser = subparsers.add_parser("aggregate", help="Aggregate multi-run experiment metrics (mean/std/min/max)")
    agg_parser.add_argument("--checkpoint-dir", type=str, required=True, help="Checkpoint root containing experiment dirs")
    agg_parser.add_argument("--group", type=str, required=True, help="experiment_group value to aggregate")
    agg_parser.add_argument("--runs", type=str, default=None, help="Optional comma-separated explicit run dirs (overrides --group scan)")
    agg_parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")

    # -------------------------------------------------------------
    # verify-checkpoint command
    # -------------------------------------------------------------
    vckpt_parser = subparsers.add_parser("verify-checkpoint", help="Validate checkpoint file integrity")
    vckpt_parser.add_argument("--weights", type=str, required=True)
    vckpt_parser.add_argument("--model", type=str, default=None)
    vckpt_parser.add_argument("--num-classes", type=int, default=None)

    # -------------------------------------------------------------
    # ablate command (generate ablation config variants)
    # -------------------------------------------------------------
    ablate_parser = subparsers.add_parser("ablate", help="Generate ablation variant model configs from a base YAML")
    ablate_parser.add_argument("--model", type=str, required=True, help="Base model YAML (e.g. configs/models/soar_nano1.yaml)")
    ablate_parser.add_argument("--out-dir", type=str, required=True, help="Directory to write variant YAMLs")
    ablate_parser.add_argument("--suite", type=str, default=None, help="JSON file describing the ablation suite (default: built-in starter suite)")

    return parser.parse_args(raw_args)


def train(args):
    """Execute model training via unified BaseTrainer."""
    img_size = parse_img_size(args.img_size)

    # Resolve dataset to auto-detect number of classes if not given
    cfg = None
    try:
        cfg = DatasetConfig.resolve(args.data, annotation_file=args.annotation_file)
    except Exception:
        pass

    num_classes = args.num_classes
    if num_classes is None:
        if cfg and cfg.nc:
            num_classes = cfg.nc
        else:
            num_classes = 1

    print("=" * 70)
    print(f"Starting Unified Training Run")
    print(f"  - Model:         {args.model}")
    print(f"  - Dataset:       {args.data}")
    print(f"  - Resolution:    {img_size[0]}x{img_size[1]}")
    print(f"  - Classes:       {num_classes}")
    print(f"  - Epochs:        {args.epochs}")
    print(f"  - Batch Size:    {args.batch_size} (Grad Accum: {args.accumulate_grad_batches})")
    print(f"  - Device Req.:   {args.device}")
    print(f"  - Mixed Prec.:   {args.amp}")
    print(f"  - Loss Type:     {args.loss}")
    print(f"  - Log Interval:  Every {max(1, args.log_interval)} epoch(s)")
    print(f"  - Samples:       {args.samples if args.samples is not None else 'All'}")
    print(f"  - RAM Caching:   {getattr(args, 'cache_ram', False)}")
    print("=" * 70)

    # Build preprocessing config
    if args.preprocess_mode == "minimal":
        preprocess_config = PreprocessConfig.minimal()
    elif args.preprocess_mode == "native":
        preprocess_config = PreprocessConfig.native_resolution()
    else:
        preprocess_config = PreprocessConfig.standard_training(img_size=img_size)

    if args.no_augment and preprocess_config is not None:
        preprocess_config.geometric.flip_horizontal = False
        preprocess_config.geometric.flip_vertical = False
        preprocess_config.geometric.rotate = False

    trainer = BaseTrainer(
        model_cfg=args.model,
        data_root=args.data,
        img_size=img_size,
        batch_size=args.batch_size,
        accumulate_grad_batches=args.accumulate_grad_batches,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
        log_interval=args.log_interval,
        val_split=args.val_split,
        num_workers=args.workers,
        use_amp=args.amp,
        use_ema=args.ema,
        resume=args.resume,
        in_channels=args.in_channels,
        num_classes=num_classes,
        preprocess_config=preprocess_config,
        annotation_file=args.annotation_file,
        augment=(not args.no_augment),
        samples=args.samples,
        loss=args.loss,
        cache_ram=getattr(args, "cache_ram", False),
        seed=getattr(args, "seed", None),
        experiment_name=getattr(args, "experiment_name", None),
        experiment_group=getattr(args, "experiment_group", None),
        parent_experiment=getattr(args, "parent_experiment", None),
        tags=_parse_tags(getattr(args, "tags", None)),
        iter_log_interval=getattr(args, "iter_log_interval", 50),
        gpu_log_interval=getattr(args, "gpu_log_interval", 50),
        tensorboard=getattr(args, "tensorboard", True),
        experiment_dir=getattr(args, "experiment_dir", None),
    )

    trainer.train()
    print("[Done] Training completed successfully!")


def validate(args):
    """Execute validation evaluation using BaseValidator."""
    img_size = parse_img_size(args.img_size)
    model_name, num_classes = infer_model_name_and_classes(args.weights, args.model, args.num_classes)

    print(f"Validating Model: {model_name} (Classes: {num_classes})")
    print(f"Weights: {args.weights} | Data: {args.data}")

    model = build_model(
        model=model_name,
        in_channels=args.in_channels,
        num_classes=num_classes,
        verbose=True,
    )
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    load_checkpoint(args.weights, model, device=str(device))

    if getattr(args, "preprocess_mode", "standard") == "minimal":
        preprocess_config = PreprocessConfig.minimal()
    elif getattr(args, "preprocess_mode", "standard") == "native":
        preprocess_config = PreprocessConfig.native_resolution()
    else:
        preprocess_config = PreprocessConfig.standard_validation(img_size=img_size)

    validator = BaseValidator(
        model=model,
        data_root=args.data,
        annotation_file=args.annotation_file,
        img_size=img_size,
        device=args.device,
        num_workers=args.workers,
        save_dir=args.save_dir,
        num_classes=num_classes,
        preprocess_config=preprocess_config,
        cache_ram=getattr(args, "cache_ram", False),
        samples=getattr(args, "samples", None),
    )

    split = getattr(args, "split", None)
    if not split:
        data_str = str(args.data).lower()
        ann_str = str(args.annotation_file).lower() if args.annotation_file else ""
        if "test" in ann_str or "test" in data_str:
            split = "test"
        else:
            split = "val"

    validator.setup_data(split=split)
    validator.validate()
    validator.print_results()

    if args.save_dir:
        validator.save_visualizations(num_samples=4)
        print(f"Visualizations saved to {args.save_dir}")


def predict(args):
    """Execute prediction pipeline using BasePredictor."""
    img_size = parse_img_size(args.img_size)
    model_name, num_classes = infer_model_name_and_classes(args.weights, args.model, args.num_classes)

    output_dir = args.output_dir or f"predictions/{model_name}"

    print(f"Running Inference: {model_name} (Classes: {num_classes})")
    print(f"Weights: {args.weights} -> Output: {output_dir}")

    model = build_model(
        model=model_name,
        in_channels=args.in_channels,
        num_classes=num_classes,
        verbose=False,
    )
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    load_checkpoint(args.weights, model, device=str(device))

    if getattr(args, "preprocess_mode", "standard") == "minimal":
        preprocess_config = PreprocessConfig.minimal()
    elif getattr(args, "preprocess_mode", "standard") == "native":
        preprocess_config = PreprocessConfig.native_resolution()
    else:
        preprocess_config = PreprocessConfig.standard_validation(img_size=img_size)

    predictor = BasePredictor(
        model=model,
        data_root=args.data,
        annotation_file=args.annotation_file,
        img_size=img_size,
        num_classes=num_classes,
        device=args.device,
        num_workers=args.workers,
        threshold=args.threshold,
        output_dir=output_dir,
        weights_name=Path(args.weights).stem,
        preprocess_config=preprocess_config,
        batch_size=getattr(args, "batch_size", 1),
    )

    predictor.setup_data(split=args.split, samples=args.samples)
    save_vis = not args.no_vis
    summary = predictor.predict(save_vis=save_vis, num_vis=args.num_vis)
    print(f"[Done] Inference finished: Processed {summary['samples_processed']} images in {output_dir}")

    export_path = getattr(args, "export_onnx", None)
    if export_path:
        imgsz = getattr(args, "onnx_imgsz", None) or img_size
        try:
            export_onnx(model, export_path, img_size=tuple(imgsz), in_channels=args.in_channels)
            parity = verify_onnx_parity(model, export_path, img_size=tuple(imgsz), in_channels=args.in_channels, device=str(device))
            print(f"[ONNX] Exported to {export_path} | Max logit diff: {parity['max_abs_diff']:.6f} "
                  f"({'PASS' if parity['ok'] else 'FAIL'})")
        except RuntimeError as e:
            print(f"[ONNX] Skipped: {e}")


def _parse_tags(tags_arg) -> Optional[Dict[str, str]]:
    """Parse 'k=v,k2=v2' tag string (or pass through dict) into a dict."""
    if tags_arg is None:
        return None
    if isinstance(tags_arg, dict):
        return dict(tags_arg)
    out: Dict[str, str] = {}
    for part in str(tags_arg).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            out[part] = "true"
    return out or None


def _build_eval_loader(args, split: str, img_size, num_classes: int, num_workers: Optional[int] = None):
    """Build a non-augmented DataLoader for evaluation/robustness commands."""
    if getattr(args, "preprocess_mode", "standard") == "minimal":
        prep_cfg = PreprocessConfig.minimal()
    elif getattr(args, "preprocess_mode", "standard") == "native":
        prep_cfg = PreprocessConfig.native_resolution()
    else:
        prep_cfg = PreprocessConfig.standard_validation(img_size=img_size)

    dataset = SegmentationDataset(
        data_root=str(args.data),
        split=split,
        img_size=img_size,
        num_classes=num_classes,
        annotation_file=getattr(args, "annotation_file", None),
        augment=False,
        use_cache=True,
        auto=False,
        preprocess_config=prep_cfg,
        cache_ram=getattr(args, "cache_ram", False),
        samples=getattr(args, "samples", None),
    )
    if getattr(args, "cache_ram", False):
        dataset.preload_cache(verbose=True)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers if num_workers is not None else getattr(args, "workers", 2),
        pin_memory=(torch.device(args.device).type == "cuda"),
        collate_fn=collate_fn,
        drop_last=False,
    )
    return loader, dataset


def _resolve_split(args) -> str:
    split = getattr(args, "split", None)
    if split:
        return split
    data_str = str(args.data).lower()
    ann_str = str(args.annotation_file).lower() if getattr(args, "annotation_file", None) else ""
    if "test" in ann_str or "test" in data_str:
        return "test"
    return "val"


def eval_cmd(args):
    """Full evaluation: JSON/CSV report + optional error-analysis artifacts."""
    img_size = parse_img_size(args.img_size)
    model_name, num_classes = infer_model_name_and_classes(args.weights, args.model, args.num_classes)
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    model = build_model(model=model_name, in_channels=args.in_channels, num_classes=num_classes, verbose=False)
    load_checkpoint(args.weights, model, device=str(device))

    split = _resolve_split(args)
    loader, dataset = _build_eval_loader(args, split, img_size, num_classes)
    class_names = getattr(dataset, "class_names", None) or {}

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.weights).parent / "eval"
    report = evaluate_model(
        model=model,
        dataloader=loader,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
        threshold=args.threshold,
        include_absent_classes=args.include_absent_classes,
        compute_boundary_cldice=not args.no_boundary_cldice,
        per_image=not args.no_per_image,
        desc=f"Eval[{split}]",
    )
    written = export_evaluation_report(report, out_dir, prefix="eval", include_per_image=not args.no_per_image)
    agg = report.get("aggregate", {})
    print(f"[Eval] Split={split} mIoU={agg.get('miou', 0):.4f} mDice={agg.get('mdice', 0):.4f} "
          f"Precision={agg.get('precision', 0):.4f} Recall={agg.get('recall', 0):.4f}")
    for k, v in written.items():
        print(f"  {k}: {v}")

    if getattr(args, "error_analysis", False):
        ea_dir = out_dir / "error_analysis"
        summary = generate_error_analysis(
            model=model,
            dataloader=loader,
            device=device,
            num_classes=num_classes,
            class_names=class_names,
            out_dir=ea_dir,
            top_k=args.error_analysis_k,
            bottom_k=args.error_analysis_k,
            threshold=args.threshold,
            desc="Error analysis",
        )
        if report.get("confusion_matrix") is not None:
            plot_confusion_matrix(report["confusion_matrix"], out_dir / "confusion_matrix.png",
                                  class_names=list(class_names.values()) if class_names else None)
        print(f"[ErrorAnalysis] Artifacts written to {ea_dir} (worst mIoU={summary.get('worst_miou')})")


def check_data_cmd(args):
    """Dataset integrity validation."""
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    report = check_dataset(
        args.data,
        annotation_file=args.annotation_file,
        splits=splits,
        num_classes=args.num_classes,
        max_samples_per_split=args.max_samples,
        img_size=tuple(args.img_size),
        verbose=True,
    )
    print(report.to_markdown())
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix == ".json":
            import json as _json
            out.write_text(_json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        else:
            out.write_text(report.to_markdown(), encoding="utf-8")
        print(f"Report written to {out}")
    # non-zero exit on hard errors? keep exit 0; warnings are printed.


def profile_cmd(args):
    """Model profiling: params/FLOPs/latency/memory."""
    model = build_model(model=args.model, in_channels=args.in_channels,
                        num_classes=args.num_classes, verbose=True)
    if args.weights:
        device = torch.device("cpu")
        load_checkpoint(args.weights, model, device=str(device))
    report = profile_inference(
        model=model,
        img_size=tuple(args.img_size),
        in_channels=args.in_channels,
        batch_size=args.batch_size,
        device=args.device,
        warmup_iters=args.warmup,
        measure_iters=args.iters,
        precision=args.precision,
        model_only=not args.pipeline,
    )
    import json as _json
    print(_json.dumps(report, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(_json.dumps(report, indent=2), encoding="utf-8")
        print(f"Profile written to {args.out}")


def robustness_cmd(args):
    """Robustness evaluation under input perturbations."""
    img_size = parse_img_size(args.img_size)
    model_name, num_classes = infer_model_name_and_classes(args.weights, args.model, args.num_classes)
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")

    model = build_model(model=model_name, in_channels=args.in_channels, num_classes=num_classes, verbose=False)
    load_checkpoint(args.weights, model, device=str(device))

    split = _resolve_split(args)
    loader, dataset = _build_eval_loader(args, split, img_size, num_classes)
    class_names = getattr(dataset, "class_names", None) or {}

    if args.perturbations:
        names = [s.strip() for s in args.perturbations.split(",") if s.strip()]
        perturbations = {n: DEFAULT_PERTURBATIONS[n] for n in names if n in DEFAULT_PERTURBATIONS}
        missing = [n for n in names if n not in DEFAULT_PERTURBATIONS]
        if missing:
            print(f"[Robustness] Unknown perturbations skipped: {missing}. Available: {list(DEFAULT_PERTURBATIONS)}")
    else:
        perturbations = DEFAULT_PERTURBATIONS

    result = run_robustness_evaluation(
        model=model,
        dataloader=loader,
        device=device,
        num_classes=num_classes,
        class_names=class_names,
        perturbations=perturbations,
        threshold=args.threshold,
        per_image=False,
        desc_prefix=f"Robustness[{split}]",
    )
    import json as _json
    print(_json.dumps(result, indent=2, default=str)[:4000])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(_json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"Robustness report written to {args.out}")


def aggregate_cmd(args):
    """Aggregate multi-run experiment metrics."""
    if args.runs:
        run_dirs = [Path(p) for p in args.runs.split(",") if p.strip()]
        runs = collect_group_runs(args.checkpoint_dir, run_dirs=run_dirs)
        agg = aggregate_runs(runs)
    else:
        agg = aggregate_experiment_group(args.checkpoint_dir, args.group, out_path=args.out)
    import json as _json
    print(_json.dumps(agg, indent=2, default=str))
    if args.runs and args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(_json.dumps(agg, indent=2, default=str), encoding="utf-8")


def verify_checkpoint_cmd(args):
    """Validate checkpoint integrity."""
    report = verify_checkpoint(args.weights, model=args.model)
    import json as _json
    print(_json.dumps(report, indent=2, default=str))
    if not report.get("ok"):
        sys.exit(1)


def ablate_cmd(args):
    """Generate ablation variant model configs."""
    from .utils.ablation import generate_ablation_suite, default_suite
    import json as _json

    if args.suite:
        suite = _json.loads(Path(args.suite).read_text(encoding="utf-8"))
    else:
        suite = default_suite()

    records = generate_ablation_suite(args.model, suite, out_dir=args.out_dir)
    for rec in records:
        print(f"  {rec['name']:<20} -> {rec['yaml_path']}  ({rec.get('description', '')})")
    print(f"[Ablate] Wrote {len(records)} variant configs to {args.out_dir}")
    print("Train each with: python -m soar.cli train --model <variant.yaml> "
          "--experiment-group <group> --parent-experiment <parent_run_dir>")


def main():
    """Main entry point."""
    args = parse_args()
    if args.command == "train":
        train(args)
    elif args.command == "val":
        validate(args)
    elif args.command == "predict":
        predict(args)
    elif args.command == "eval":
        eval_cmd(args)
    elif args.command == "check-data":
        check_data_cmd(args)
    elif args.command == "profile":
        profile_cmd(args)
    elif args.command == "robustness":
        robustness_cmd(args)
    elif args.command == "aggregate":
        aggregate_cmd(args)
    elif args.command == "verify-checkpoint":
        verify_checkpoint_cmd(args)
    elif args.command == "ablate":
        ablate_cmd(args)
    else:
        print(f"Unknown command: {args.command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
