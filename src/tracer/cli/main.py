"""Command-line entrypoint for tracer."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict

from tracer import __version__

CORE_PACKAGES = ("numpy", "pandas", "PIL", "pydantic", "yaml", "sklearn", "scipy")
VISION_PACKAGES = (
    "torch",
    "torchvision",
    "efficientnet_pytorch",
    "timm",
    "diffusers",
    "transformers",
    "lpips",
)


def check_environment() -> dict[str, object]:
    """Inspect Python runtime and installed core/optional packages."""
    return {
        "tracer_version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "core_packages": {
            pkg: importlib.util.find_spec(pkg) is not None for pkg in CORE_PACKAGES
        },
        "vision_packages": {
            pkg: importlib.util.find_spec(pkg) is not None for pkg in VISION_PACKAGES
        },
    }


def _print_doctor_report() -> int:
    """Print an environment readiness summary and return exit status."""
    info = check_environment()
    print(f"tracer {info['tracer_version']} (Python {info['python']} on {info['platform']})")
    print("Core CPU packages:")
    missing_core = False
    for pkg, available in info["core_packages"].items():
        status = "ok" if available else "missing"
        if not available:
            missing_core = True
        print(f"  - {pkg}: {status}")

    print("Optional vision/GPU packages:")
    for pkg, available in info["vision_packages"].items():
        status = "ok" if available else "not installed"
        print(f"  - {pkg}: {status}")

    return 1 if missing_core else 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="tracer",
        description="Detection and protection toolkit for laundered and synthetic images.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("doctor", help="Check Python and package availability.")

    prep_p = subparsers.add_parser(
        "prepare",
        help="Prepare real photos (crop to 8x), merge manifests, and build robustness variants.",
    )
    prep_p.add_argument("--out", required=True, help="Output manifest path (.jsonl/.json/.csv).")
    prep_p.add_argument("--real-dir", default=None, help="Folder of unedited real photos.")
    prep_p.add_argument("--real-out-dir", default=None, help="Destination for 8x-cropped PNGs.")
    prep_p.add_argument("--contributor", default=None, help="Contributor name for real photos.")
    prep_p.add_argument(
        "--extra-manifest",
        action="append",
        default=[],
        help="Existing LaunderLab or synthetic manifest to merge (repeatable).",
    )
    prep_p.add_argument(
        "--postprocess-out-dir",
        default=None,
        help="If set, generate JPEG-90 and downscale-0.5 test copies here.",
    )
    prep_p.add_argument("--root-dir", default=None, help="Base folder for relative file paths.")

    split_p = subparsers.add_parser("split", help="Assign leak-free splits to a manifest.")
    split_p.add_argument("--manifest", required=True, help="Input manifest (.jsonl/.json/.csv).")
    split_p.add_argument("--out", required=True, help="Output manifest with splits assigned.")
    split_p.add_argument("--config", default=None, help="Optional YAML detection config path.")
    split_p.add_argument(
        "--require-unseen-camera",
        action="store_true",
        help="Fail if test split contains no camera unseen in train.",
    )

    extract_p = subparsers.add_parser("extract", help="Extract detection features to CSV.")
    extract_p.add_argument("--manifest", required=True, help="Input manifest path.")
    extract_p.add_argument("--out", required=True, help="Output CSV path for extracted features.")
    extract_p.add_argument("--config", default=None, help="Optional YAML detection config path.")
    extract_p.add_argument("--root-dir", default=None, help="Base folder for relative image paths.")
    extract_p.add_argument("--skip-base", action="store_true", help="Skip EfficientNet-B4 scoring.")
    extract_p.add_argument("--skip-echo", action="store_true", help="Skip frozen-VAE Echo probe.")
    extract_p.add_argument("--skip-spectral", action="store_true", help="Skip FFT spectral step.")

    precheck_p = subparsers.add_parser("precheck", help="Run Section 5.2 one-day pre-check.")
    precheck_p.add_argument("--manifest", required=True, help="Pilot manifest path.")
    precheck_p.add_argument("--features", required=True, help="Extracted features CSV path.")
    precheck_p.add_argument("--echo-col", default="echo_mean_abs", help="Echo column name.")

    eval_p = subparsers.add_parser("evaluate", help="Fit fusion on fusion split and run ablation.")
    eval_p.add_argument("--features", required=True, help="Extracted features CSV path.")
    eval_p.add_argument("--out", required=True, help="Output ablation CSV report path.")
    eval_p.add_argument("--model-out", default=None, help="Optional fitted detector .joblib path.")
    eval_p.add_argument("--config", default=None, help="Optional YAML detection config path.")

    pred_p = subparsers.add_parser("predict", help="Run detection on a single image.")
    pred_p.add_argument("--image", required=True, help="Path to image file.")
    pred_p.add_argument("--model", default=None, help="Fitted fusion detector .joblib path.")
    pred_p.add_argument("--config", default=None, help="Optional YAML detection config path.")
    pred_p.add_argument("--skip-base", action="store_true", help="Skip EfficientNet-B4 scoring.")
    pred_p.add_argument("--skip-echo", action="store_true", help="Skip frozen-VAE Echo probe.")
    pred_p.add_argument("--skip-spectral", action="store_true", help="Skip FFT spectral step.")

    train_p = subparsers.add_parser(
        "train-base",
        help="Train Stage 1 or Stage 2 EfficientNet-B4 base detector on the train split.",
    )
    train_p.add_argument("--manifest", required=True, help="Split manifest path.")
    train_p.add_argument(
        "--stage",
        choices=("real_vs_synthetic", "fully_synth_vs_laundered"),
        required=True,
        help="Which base detector stage to train.",
    )
    train_p.add_argument("--out", default=None, help="Output .pth checkpoint path.")
    train_p.add_argument("--root-dir", default=None, help="Base folder for relative image paths.")
    train_p.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    train_p.add_argument("--batch-size", type=int, default=32, help="Patch mini-batch size.")
    train_p.add_argument("--patches-per-image", type=int, default=16, help="Patches per image.")
    train_p.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate.")
    train_p.add_argument("--device", default="cuda:0", help="Training device (cuda:0 or cpu).")
    train_p.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize EfficientNet-B4 without ImageNet pretrained weights.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tracer CLI."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "doctor":
        return _print_doctor_report()

    if args.command == "prepare":
        from tracer.detection.pipeline import prepare_dataset_manifest

        manifest = prepare_dataset_manifest(
            args.out,
            real_dir=args.real_dir,
            real_out_dir=args.real_out_dir,
            contributor=args.contributor,
            extra_manifests=args.extra_manifest,
            postprocess_out_dir=args.postprocess_out_dir,
            root_dir=args.root_dir,
        )
        print(json.dumps({"records": len(manifest), "output": args.out}, indent=2))
        return 0

    if args.command == "split":
        from tracer.detection.config import load_detection_config
        from tracer.detection.pipeline import split_manifest_file

        cfg = load_detection_config(args.config)
        summary = split_manifest_file(
            args.manifest,
            args.out,
            cfg,
            require_unseen_test_camera=args.require_unseen_camera,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "extract":
        from tracer.detection.config import load_detection_config
        from tracer.detection.pipeline import extract_features_from_manifest

        cfg = load_detection_config(args.config)
        out_path = extract_features_from_manifest(
            args.manifest,
            args.out,
            cfg,
            run_base=not args.skip_base,
            run_echo=not args.skip_echo,
            run_spectral=not args.skip_spectral,
            root_dir=args.root_dir,
        )
        print(f"Extracted features written to {out_path}")
        return 0

    if args.command == "precheck":
        from tracer.detection.pipeline import run_precheck_from_files

        report = run_precheck_from_files(
            args.manifest, args.features, echo_score_col=args.echo_col
        )
        print(json.dumps(asdict(report), indent=2))
        return 0

    if args.command == "evaluate":
        from tracer.detection.config import load_detection_config
        from tracer.detection.pipeline import run_evaluation_from_files

        cfg = load_detection_config(args.config)
        df = run_evaluation_from_files(
            args.features,
            args.out,
            cfg,
            model_output_path=args.model_out,
        )
        print(df.to_string(index=False))
        return 0

    if args.command == "predict":
        from tracer.detection.config import load_detection_config
        from tracer.detection.pipeline import predict_single_image

        cfg = load_detection_config(args.config)
        result = predict_single_image(
            args.image,
            cfg,
            model_path=args.model,
            run_base=not args.skip_base,
            run_echo=not args.skip_echo,
            run_spectral=not args.skip_spectral,
        )
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "train-base":
        from tracer.detection.pipeline import train_base_from_manifest

        history = train_base_from_manifest(
            args.manifest,
            stage=args.stage,
            output_checkpoint=args.out,
            root_dir=args.root_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patches_per_image=args.patches_per_image,
            lr=args.lr,
            device=args.device,
            pretrained_backbone=not args.no_pretrained,
        )
        print(json.dumps(history, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
