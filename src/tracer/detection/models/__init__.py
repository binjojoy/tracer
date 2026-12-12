"""Backbone detector models."""

from __future__ import annotations

from tracer.detection.models.architectures import (
    EfficientNetB4,
    EfficientNetGen,
    FeatureExtractor,
)
from tracer.detection.models.patch_detector import (
    DEFAULT_CHECKPOINT_FILENAMES,
    DetectorStage,
    FullySynthvsLaunderedDetector,
    PatchEfficientNetDetector,
    PatchScoreResult,
    RealvsSyntheticDetector,
    extract_random_patches,
    normalize_checkpoint_state,
)

__all__ = [
    "DEFAULT_CHECKPOINT_FILENAMES",
    "DetectorStage",
    "EfficientNetB4",
    "EfficientNetGen",
    "FeatureExtractor",
    "FullySynthvsLaunderedDetector",
    "PatchEfficientNetDetector",
    "PatchScoreResult",
    "RealvsSyntheticDetector",
    "extract_random_patches",
    "normalize_checkpoint_state",
]
