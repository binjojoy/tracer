"""End-to-end detection pipeline orchestration (split, extract, precheck, evaluate, predict)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image

from tracer.common.dataset_prep import (
    build_postprocess_variants,
    merge_manifests,
    prepare_real_directory,
)
from tracer.common.image_prep import validate_nuisance_balance
from tracer.common.manifest import DatasetManifest, ManifestRecord, load_manifest, save_manifest
from tracer.common.splitting import assign_splits, verify_no_leakage
from tracer.detection.config import DetectionConfig
from tracer.detection.echo_probe import DiffusersVAEProbe, EchoExtractor
from tracer.detection.evaluation import (
    PrecheckReport,
    ablation_to_dataframe,
    evaluate_precheck,
    run_ablation_suite,
)
from tracer.detection.fusion import AblationMode, EchoFusedDetector
from tracer.detection.models.patch_detector import DetectorStage, PatchEfficientNetDetector
from tracer.detection.models.trainer import BaseTrainConfig, train_base_detector
from tracer.detection.spectral import extract_spectral_features


def _resolve_image_path(record: ManifestRecord, base_dir: Path) -> Path:
    """Resolve `record.file_path` relative to `base_dir` if not absolute."""
    if not record.file_path:
        raise ValueError(f"Manifest record {record.image_id!r} has no `file_path`.")
    candidate = Path(record.file_path)
    return candidate if candidate.is_absolute() else (base_dir / candidate)


def split_manifest_file(
    input_manifest: str | Path,
    output_manifest: str | Path,
    config: DetectionConfig,
    *,
    require_unseen_test_camera: bool = False,
) -> dict[str, Any]:
    """Load a manifest, assign leak-free splits, verify constraints, and save."""
    manifest = load_manifest(input_manifest)
    split_cfg = config.splitting.to_split_config()
    assigned = assign_splits(manifest.records, split_cfg)
    verify_no_leakage(
        assigned,
        split_cfg,
        require_unseen_test_camera=require_unseen_test_camera,
    )
    nuisance = validate_nuisance_balance(assigned)
    save_manifest(DatasetManifest(records=assigned), output_manifest)

    counts = Counter(r.split or "excluded" for r in assigned)
    return {
        "total_records": len(assigned),
        "split_counts": dict(counts),
        "nuisance_balanced": nuisance.is_balanced,
        "nuisance_warnings": nuisance.warnings,
        "output_manifest": str(output_manifest),
    }


def _build_base_detectors(
    config: DetectionConfig,
) -> tuple[PatchEfficientNetDetector, PatchEfficientNetDetector]:
    """Instantiate Stage 1 and Stage 2 base detectors from config."""
    bcfg = config.base_detector
    stage1 = PatchEfficientNetDetector(
        stage="real_vs_synthetic",
        checkpoint_path=bcfg.stage1_checkpoint,
        device=bcfg.device,
        m_top=bcfg.m_top,
        num_patches=bcfg.num_patches,
        patch_size=bcfg.patch_size,
        seed=bcfg.seed,
        batch_size=bcfg.batch_size,
    )
    stage2 = PatchEfficientNetDetector(
        stage="fully_synth_vs_laundered",
        checkpoint_path=bcfg.stage2_checkpoint,
        device=bcfg.device,
        m_top=bcfg.m_top,
        num_patches=bcfg.num_patches,
        patch_size=bcfg.patch_size,
        seed=bcfg.seed,
        batch_size=bcfg.batch_size,
    )
    return stage1, stage2


def _build_echo_extractor(config: DetectionConfig) -> EchoExtractor:
    """Instantiate configured frozen-VAE probes and EchoExtractor."""
    ecfg = config.echo
    probes = {
        item.name: DiffusersVAEProbe(item.to_probe_config())
        for item in ecfg.probes
    }
    return EchoExtractor(
        probes=probes,
        primary_probe=ecfg.primary_probe,
        num_crops=ecfg.num_crops,
        crop_size=ecfg.crop_size,
        seed=ecfg.seed,
        use_lpips=ecfg.use_lpips,
    )


def extract_features_from_manifest(
    manifest_path: str | Path,
    output_csv: str | Path,
    config: DetectionConfig,
    *,
    run_base: bool = True,
    run_echo: bool = True,
    run_spectral: bool = True,
    root_dir: str | Path | None = None,
) -> Path:
    """Extract requested feature branches for every record in a manifest and write CSV."""
    manifest_p = Path(manifest_path)
    base_dir = Path(root_dir) if root_dir is not None else manifest_p.parent
    manifest = load_manifest(manifest_p)

    stage1_det, stage2_det = _build_base_detectors(config) if run_base else (None, None)
    echo_ext = _build_echo_extractor(config) if run_echo else None
    scfg = config.spectral

    rows: list[dict[str, Any]] = []
    for record in manifest.records:
        img_path = _resolve_image_path(record, base_dir)
        row: dict[str, Any] = {
            "image_id": record.image_id,
            "class": record.label_class,
            "split": record.split or "",
            "parent_image_id": record.parent_image_id,
            "postprocess": record.postprocess or "clean",
            "generator": record.generator or "",
            "strength": "" if record.strength is None else record.strength,
            "camera_model": record.camera_model or "",
        }

        with Image.open(img_path) as handle:
            rgb_img = handle.convert("RGB")
            if stage1_det is not None and stage2_det is not None:
                row["base_stage1"] = stage1_det.score_image(rgb_img).score
                row["base_stage2"] = stage2_det.score_image(rgb_img).score
            if echo_ext is not None:
                echo_res = echo_ext.extract(rgb_img)
                row.update(echo_res.features)
                row["probe_vae_guess"] = echo_res.probe_vae_guess or ""
            if run_spectral:
                spec_res = extract_spectral_features(
                    rgb_img,
                    crop_size=scfg.crop_size,
                    num_radial_bins=scfg.num_radial_bins,
                    use_hann_window=scfg.use_hann_window,
                )
                row.update(spec_res.features)

        rows.append(row)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path


def _df_rows_to_feature_dicts(df: pd.DataFrame, feature_cols: list[str]) -> list[dict[str, float]]:
    """Extract numeric feature dicts for selected columns from a DataFrame."""
    return [
        {col: float(val) for col, val in zip(feature_cols, vals)}
        for vals in df[feature_cols].to_numpy(dtype=float)
    ]


def run_precheck_from_files(
    manifest_path: str | Path,
    features_csv: str | Path,
    *,
    echo_score_col: str = "echo_mean_abs",
) -> PrecheckReport:
    """Load manifest and extracted features CSV and evaluate the Section 5.2 pre-check."""
    manifest = load_manifest(manifest_path)
    df = pd.read_csv(features_csv)
    if echo_score_col not in df.columns:
        raise KeyError(f"Echo column {echo_score_col!r} not found in {features_csv}.")

    echo_scores = {
        str(row["image_id"]): float(row[echo_score_col]) for _, row in df.iterrows()
    }
    spectral_cols = [c for c in df.columns if c.startswith("spectral_")]
    spectral_map = None
    if spectral_cols:
        spectral_map = {
            str(row["image_id"]): {col: float(row[col]) for col in spectral_cols}
            for _, row in df.iterrows()
        }

    return evaluate_precheck(
        manifest.records,
        echo_scores,
        spectral_features_by_id=spectral_map,
    )


def _available_ablation_modes(feature_cols: list[str]) -> list[AblationMode]:
    """Determine runnable ablation rows based on extracted feature columns."""
    has_echo = any(c.startswith("echo_") for c in feature_cols)
    has_spectral = any(c.startswith("spectral_") for c in feature_cols)
    modes: list[AblationMode] = ["row0_raw_base", "row1_base_calibrated"]
    if has_echo:
        modes.append("row2_base_echo")
    if has_spectral:
        modes.append("row3_base_spectral")
    if has_echo and has_spectral:
        modes.append("row4_base_echo_spectral")
    return modes


def _build_test_slices(
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    stage: str,
    stress_strengths: list[float],
    train_cameras: set[str],
) -> dict[str, tuple[list[dict[str, float]], list[int], list[str]]]:
    """Slice test rows into clean, postprocess, SDXL, unseen-camera, partial, and stress sets."""
    slices: dict[str, tuple[list[dict[str, float]], list[int], list[str]]] = {}

    if stage == "stage2":
        working = test_df[test_df["class"].isin(["laundered", "synthetic"])].reset_index(drop=True)
    else:
        working = test_df.reset_index(drop=True)

    if working.empty:
        return slices

    strength_num = (
        pd.to_numeric(working["strength"], errors="coerce")
        if "strength" in working.columns
        else pd.Series([float("nan")] * len(working))
    )
    stress_mask = (
        strength_num.isin(stress_strengths)
        if stress_strengths
        else pd.Series([False] * len(working))
    )
    main_df = working[~stress_mask].reset_index(drop=True)

    def _labels(sub: pd.DataFrame) -> list[int]:
        if stage == "stage1":
            return [0 if c == "real" else 1 for c in sub["class"]]
        return [1 if c == "laundered" else 0 for c in sub["class"]]

    def _add_slice(name: str, sub: pd.DataFrame) -> None:
        if sub.empty:
            return
        y_vals = _labels(sub)
        if len(set(y_vals)) < 2:
            return
        slices[name] = (
            _df_rows_to_feature_dicts(sub, feature_cols),
            y_vals,
            [str(g) for g in sub["parent_image_id"]],
        )

    # Main average strictly excludes stress strengths (s >= 0.30)
    _add_slice("all_test", main_df)

    main_strength = (
        pd.to_numeric(main_df["strength"], errors="coerce")
        if "strength" in main_df.columns
        else pd.Series([float("nan")] * len(main_df))
    )
    if "postprocess" in main_df.columns:
        for pp in sorted({str(v) for v in main_df["postprocess"].dropna().unique()}):
            _add_slice(f"postprocess:{pp}", main_df[main_df["postprocess"] == pp])

        clean_mask = main_df["postprocess"].fillna("clean") == "clean"
        if stage == "stage1":
            s0_keep = clean_mask & ((main_df["class"] != "laundered") | (main_strength == 0.0))
        else:
            s0_keep = clean_mask & ((main_df["class"] == "synthetic") | (main_strength == 0.0))
        _add_slice("clean_s0", main_df[s0_keep])

    partial_mask = main_strength.isin([0.05, 0.10, 0.20])
    if partial_mask.any():
        baseline_cls = "real" if stage == "stage1" else "synthetic"
        _add_slice("partial_laundering", main_df[partial_mask | (main_df["class"] == baseline_cls)])

    if "generator" in main_df.columns:
        sdxl_mask = main_df["generator"].fillna("").str.lower().str.contains("sdxl")
        if sdxl_mask.any():
            baseline_cls = "real" if stage == "stage1" else "synthetic"
            _add_slice("held_out:sdxl", main_df[sdxl_mask | (main_df["class"] == baseline_cls)])

    if "camera_model" in main_df.columns and train_cameras:
        cams = main_df["camera_model"].fillna("").astype(str)
        unseen_cam_mask = (cams != "") & (~cams.isin(train_cameras))
        if unseen_cam_mask.any():
            synth_mask = main_df["class"] == "synthetic"
            _add_slice("held_out:camera", main_df[unseen_cam_mask | synth_mask])

    if stress_mask.any():
        baseline_cls = "real" if stage == "stage1" else "synthetic"
        _add_slice("stress", working[stress_mask | (working["class"] == baseline_cls)])

    return slices


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    if df.empty:
        return "_No rows_"
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                cells.append("" if pd.isna(val) else f"{val:.4f}")
            else:
                cells.append("" if pd.isna(val) else str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_markdown_report(
    report_df: pd.DataFrame,
    detector: EchoFusedDetector,
    md_path: Path,
) -> None:
    """Write a readable Markdown report with Stage 1/2 tables and fusion coefficients."""
    sections: list[str] = ["# Detection Ablation & Fusion Report", ""]
    for stage_name in ("stage1", "stage2"):
        sub = report_df[report_df["stage"] == stage_name]
        if sub.empty:
            continue
        sections.append(f"## {stage_name.upper()} Ablation")
        sections.append("")
        sections.append(_dataframe_to_markdown(sub))
        sections.append("")

    if detector.stage1_model is not None:
        sections.append("## Stage 1 Fusion Coefficients")
        sections.append("")
        for feat, coef in sorted(
            detector.stage1_model.coefficients().items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        ):
            sections.append(f"- `{feat}`: `{coef:+.4f}`")
        sections.append("")

    if detector.stage2_model is not None:
        sections.append("## Stage 2 Fusion Coefficients")
        sections.append("")
        for feat, coef in sorted(
            detector.stage2_model.coefficients().items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        ):
            sections.append(f"- `{feat}`: `{coef:+.4f}`")
        sections.append("")

    md_path.write_text("\n".join(sections), encoding="utf-8")


def run_evaluation_from_files(
    features_csv: str | Path,
    output_report_csv: str | Path,
    config: DetectionConfig,
    *,
    model_output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fit fusion models on `fusion` split, run Stage 1 & 2 ablations on `test`, and save."""
    df = pd.read_csv(features_csv)
    feature_cols = [
        c
        for c in df.columns
        if c in ("base_stage1", "base_stage2")
        or c.startswith("echo_")
        or c.startswith("spectral_")
    ]
    if "base_stage1" not in feature_cols:
        raise KeyError("Features CSV must include `base_stage1` for Stage 1 evaluation.")

    train_df = df[df["split"] == "train"]
    train_cameras = (
        {str(v) for v in train_df["camera_model"].dropna().astype(str) if str(v)}
        if "camera_model" in df.columns
        else set()
    )

    fusion_df = df[df["split"] == "fusion"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if fusion_df.empty or test_df.empty:
        raise ValueError("Features CSV must contain non-empty `fusion` and `test` splits.")

    fusion_rows = _df_rows_to_feature_dicts(fusion_df, feature_cols)
    fusion_y1 = [0 if c == "real" else 1 for c in fusion_df["class"]]
    s1_slices = _build_test_slices(
        test_df,
        feature_cols,
        stage="stage1",
        stress_strengths=config.splitting.stress_strengths,
        train_cameras=train_cameras,
    )
    if not s1_slices:
        raise ValueError("Test split has no two-class Stage 1 evaluation slices.")

    modes = _available_ablation_modes(feature_cols)
    all_results = run_ablation_suite(
        fusion_rows,
        fusion_y1,
        s1_slices,
        base_col="base_stage1",
        stage_name="stage1",
        modes=modes,
        raw_is_logit=config.fusion.raw_is_logit,
        c_reg=config.fusion.c_reg,
        seed=config.evaluation.seed,
        n_boot=config.evaluation.n_boot,
    )

    s2_mask = [c in ("laundered", "synthetic") for c in fusion_df["class"]]
    y2 = [1 if c == "laundered" else 0 for c in fusion_df["class"]]
    has_stage2 = "base_stage2" in feature_cols and len({val for val, keep in zip(y2, s2_mask) if keep}) == 2
    if has_stage2:
        s2_fusion_df = fusion_df[s2_mask].reset_index(drop=True)
        s2_fusion_rows = _df_rows_to_feature_dicts(s2_fusion_df, feature_cols)
        s2_fusion_y = [1 if c == "laundered" else 0 for c in s2_fusion_df["class"]]
        s2_slices = _build_test_slices(
            test_df,
            feature_cols,
            stage="stage2",
            stress_strengths=config.splitting.stress_strengths,
            train_cameras=train_cameras,
        )
        if s2_slices:
            all_results.extend(
                run_ablation_suite(
                    s2_fusion_rows,
                    s2_fusion_y,
                    s2_slices,
                    base_col="base_stage2",
                    stage_name="stage2",
                    modes=modes,
                    raw_is_logit=config.fusion.raw_is_logit,
                    c_reg=config.fusion.c_reg,
                    seed=config.evaluation.seed,
                    n_boot=config.evaluation.n_boot,
                )
            )

    report_df = ablation_to_dataframe(all_results)
    out_path = Path(output_report_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(out_path, index=False)

    mode = config.fusion.mode
    if mode not in modes:
        mode = modes[-1]

    detector = EchoFusedDetector(
        mode=mode,
        c_reg=config.fusion.c_reg,
        seed=config.evaluation.seed,
        raw_is_logit=config.fusion.raw_is_logit,
        thresholds=config.fusion.to_thresholds(),
    ).fit(
        fusion_rows,
        fusion_y1,
        stage2_mask=s2_mask if has_stage2 else None,
        y_stage2=y2 if has_stage2 else None,
    )

    _write_markdown_report(report_df, detector, out_path.with_suffix(".md"))

    if model_output_path is not None:
        model_path = Path(model_output_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(detector, model_path)

    return report_df


def prepare_dataset_manifest(
    output_manifest: str | Path,
    *,
    real_dir: str | Path | None = None,
    real_out_dir: str | Path | None = None,
    contributor: str | None = None,
    extra_manifests: Sequence[str | Path] = (),
    postprocess_out_dir: str | Path | None = None,
    jpeg_qualities: Sequence[int] = (90,),
    downscale_factor: float | None = 0.5,
    root_dir: str | Path | None = None,
) -> DatasetManifest:
    """Ingest real photos, merge existing manifests, and optionally build postprocess variants."""
    manifests: list[DatasetManifest] = []
    out_p = Path(output_manifest)
    base_dir = Path(root_dir) if root_dir is not None else out_p.parent

    if real_dir is not None:
        target_real_dir = (
            Path(real_out_dir) if real_out_dir is not None else (base_dir / "prepared_real")
        )
        real_records = prepare_real_directory(
            real_dir,
            target_real_dir,
            contributor=contributor,
            root_dir=base_dir,
        )
        manifests.append(DatasetManifest(records=real_records))

    for m_path in extra_manifests:
        manifests.append(load_manifest(m_path))

    merged = merge_manifests(manifests)

    if postprocess_out_dir is not None and merged.records:
        variants = build_postprocess_variants(
            merged.records,
            postprocess_out_dir,
            root_dir=base_dir,
            jpeg_qualities=jpeg_qualities,
            downscale_factor=downscale_factor,
            only_splits=None,
        )
        merged = merge_manifests([merged, DatasetManifest(records=variants)])

    save_manifest(merged, out_p)
    return merged


def train_base_from_manifest(
    manifest_path: str | Path,
    *,
    stage: DetectorStage,
    output_checkpoint: str | Path | None = None,
    root_dir: str | Path | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    patches_per_image: int = 16,
    lr: float = 1e-4,
    device: str = "cuda:0",
    pretrained_backbone: bool = True,
    seed: int = 42,
) -> list[dict[str, float | int]]:
    """Train Stage 1 or Stage 2 EfficientNet-B4 from a split manifest."""
    manifest_p = Path(manifest_path)
    base_dir = Path(root_dir) if root_dir is not None else manifest_p.parent
    manifest = load_manifest(manifest_p)
    cfg = BaseTrainConfig(
        stage=stage,
        epochs=epochs,
        batch_size=batch_size,
        patches_per_image=patches_per_image,
        lr=lr,
        device=device,
        pretrained_backbone=pretrained_backbone,
        seed=seed,
    )
    history = train_base_detector(
        manifest.records,
        root_dir=base_dir,
        output_checkpoint=output_checkpoint,
        config=cfg,
    )
    return [
        {
            "epoch": item.epoch,
            "loss": item.loss,
            "accuracy": item.accuracy,
            "num_patches": item.num_patches,
        }
        for item in history
    ]


def predict_single_image(
    image_path: str | Path,
    config: DetectionConfig,
    *,
    model_path: str | Path | None = None,
    run_base: bool = True,
    run_echo: bool = True,
    run_spectral: bool = True,
) -> dict[str, Any]:
    """Extract features for a single image and run fitted fusion verdict if `model_path` exists."""
    features: dict[str, float] = {}
    probe_guess: str | None = None
    radial_profile: list[float] | None = None
    patch_score_summary: dict[str, float] | None = None

    with Image.open(image_path) as handle:
        rgb_img = handle.convert("RGB")
        if run_base:
            s1, s2 = _build_base_detectors(config)
            s1_res = s1.score_image(rgb_img)
            s2_res = s2.score_image(rgb_img)
            features["base_stage1"] = s1_res.score
            features["base_stage2"] = s2_res.score
            patch_score_summary = {
                "stage1_mean": float(np.mean(s1_res.patch_scores)),
                "stage1_p90": float(np.percentile(s1_res.patch_scores, 90)),
                "stage2_mean": float(np.mean(s2_res.patch_scores)),
                "stage2_p90": float(np.percentile(s2_res.patch_scores, 90)),
            }
        if run_echo:
            echo_res = _build_echo_extractor(config).extract(rgb_img)
            features.update(echo_res.features)
            probe_guess = echo_res.probe_vae_guess
        if run_spectral:
            spec_res = extract_spectral_features(
                rgb_img,
                crop_size=config.spectral.crop_size,
                num_radial_bins=config.spectral.num_radial_bins,
                use_hann_window=config.spectral.use_hann_window,
            )
            features.update(spec_res.features)
            radial_profile = spec_res.radial_profile

    output: dict[str, Any] = {
        "image_path": str(image_path),
        "patch_score_summary": patch_score_summary,
        "probe_vae_guess": probe_guess,
        "radial_profile": radial_profile,
        "features": features,
    }

    if model_path is not None:
        detector: EchoFusedDetector = joblib.load(model_path)
        verdict = detector.predict_one(features)
        output["verdict"] = {
            "label": verdict.label,
            "confidence": verdict.confidence,
            "stage1_prob": verdict.stage1_prob,
            "stage2_prob": verdict.stage2_prob,
            "stage2_label": verdict.stage2_label,
            "uncertain": verdict.uncertain,
            "needs_review": verdict.needs_review,
            "branch_probs": verdict.branch_probs,
            "evidence_contributions": verdict.evidence_contributions,
        }

    return output
