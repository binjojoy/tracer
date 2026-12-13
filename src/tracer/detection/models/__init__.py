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
from tracer.detection.models.trainer import (
    BaseTrainConfig,
    PatchTrainingDataset,
    TrainEpochStats,
    filter_records_for_stage,
    train_base_detector,
)

__all__ = [
    "BaseTrainConfig",
    "DEFAULT_CHECKPOINT_FILENAMES",
    "DetectorStage",
    "EfficientNetB4",
    "EfficientNetGen",
    "FeatureExtractor",
    "FullySynthvsLaunderedDetector",
    "PatchEfficientNetDetector",
    "PatchScoreResult",
    "PatchTrainingDataset",
    "RealvsSyntheticDetector",
    "TrainEpochStats",
    "extract_random_patches",
    "filter_records_for_stage",
    "normalize_checkpoint_state",
    "train_base_detector",
]
