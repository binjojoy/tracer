"""Shared dataset, manifest, image preprocessing, and splitting utilities."""

from __future__ import annotations

from tracer.common.dataset_prep import (
    build_postprocess_variants,
    merge_manifests,
    prepare_real_directory,
)
from tracer.common.image_prep import (
    NuisanceReport,
    compute_sha256,
    crop_to_multiple_of_8,
    extract_camera_model,
    make_downscale_variant,
    save_jpeg_variant,
    validate_nuisance_balance,
)
from tracer.common.manifest import (
    DatasetManifest,
    ImageClass,
    ManifestRecord,
    SplitName,
    from_launderlab_dict,
    load_manifest,
    make_family_id,
    save_manifest,
)
from tracer.common.splitting import (
    LeakageError,
    SplitConfig,
    assign_splits,
    verify_no_leakage,
)

__all__ = [
    "DatasetManifest",
    "ImageClass",
    "LeakageError",
    "ManifestRecord",
    "NuisanceReport",
    "SplitConfig",
    "SplitName",
    "assign_splits",
    "build_postprocess_variants",
    "compute_sha256",
    "crop_to_multiple_of_8",
    "extract_camera_model",
    "from_launderlab_dict",
    "load_manifest",
    "make_downscale_variant",
    "make_family_id",
    "merge_manifests",
    "prepare_real_directory",
    "save_jpeg_variant",
    "save_manifest",
    "validate_nuisance_balance",
    "verify_no_leakage",
]
