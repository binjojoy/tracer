"""Leakage-free dataset splitting and verification (Section 5.1.1)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal

from tracer.common.manifest import ManifestRecord, SplitName


class LeakageError(ValueError):
    """Raised when dataset splits violate family, camera, generator, or strength rules."""


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Configuration for 3-rule leakage-free dataset splitting."""

    train_ratio: float = 0.6
    fusion_ratio: float = 0.2
    test_ratio: float = 0.2
    protocol: Literal["A", "B"] = "A"
    held_out_generators: tuple[str, ...] = ("sdxl",)
    held_out_strengths: tuple[float, ...] = (0.05, 0.20)
    stress_strengths: tuple[float, ...] = (0.30, 0.50)
    held_out_cameras: tuple[str, ...] = ()
    held_out_contributors: tuple[str, ...] = ()
    seed: int = 42
    strength_tol: float = 1e-6

    def __post_init__(self) -> None:
        total = self.train_ratio + self.fusion_ratio + self.test_ratio
        if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f} "
                f"({self.train_ratio}, {self.fusion_ratio}, {self.test_ratio})."
            )
        if min(self.train_ratio, self.fusion_ratio, self.test_ratio) < 0.0:
            raise ValueError("Split ratios must be non-negative.")


def _matches_any_token(value: str | None, tokens: tuple[str, ...]) -> bool:
    """Case-insensitive substring check against configured tokens."""
    if not value or not tokens:
        return False
    lowered = value.lower()
    return any(token.lower() in lowered for token in tokens if token)


def _matches_any_strength(
    strength: float | None, targets: tuple[float, ...], tol: float
) -> bool:
    """Floating-point tolerant check against strength targets."""
    if strength is None or not targets:
        return False
    return any(math.isclose(strength, target, abs_tol=tol) for target in targets)


def _is_test_only_record(record: ManifestRecord, config: SplitConfig) -> bool:
    """Return True if a record's generator or strength is forbidden in train/fusion."""
    if _matches_any_token(record.generator, config.held_out_generators):
        return True
    if _matches_any_strength(record.strength, config.stress_strengths, config.strength_tol):
        return True
    if config.protocol == "A" and _matches_any_strength(
        record.strength, config.held_out_strengths, config.strength_tol
    ):
        return True
    return False


def _family_forced_to_test(
    family_records: list[ManifestRecord], config: SplitConfig
) -> bool:
    """Return True if a family must be placed exclusively in the test split."""
    for record in family_records:
        if _matches_any_token(record.camera_model, config.held_out_cameras):
            return True
        if _matches_any_token(record.contributor, config.held_out_contributors):
            return True
    return all(_is_test_only_record(record, config) for record in family_records)


def assign_splits(
    records: Iterable[ManifestRecord],
    config: SplitConfig | None = None,
) -> list[ManifestRecord]:
    """Assign `train`, `fusion`, and `test` splits without source-family leakage.

    Records belonging to `train` or `fusion` families that use held-out generators
    or strengths are given `split=None` so they neither enter `train`/`fusion` nor
    leak a training source photo into `test`.
    """
    cfg = config or SplitConfig()
    record_list = [record.model_copy() for record in records]
    if not record_list:
        return []

    families: dict[str, list[ManifestRecord]] = defaultdict(list)
    for record in record_list:
        families[record.parent_image_id].append(record)

    family_ids = sorted(families.keys())
    family_split: dict[str, SplitName] = {}
    assignable_ids: list[str] = []

    for fam_id in family_ids:
        if _family_forced_to_test(families[fam_id], cfg):
            family_split[fam_id] = "test"
        else:
            assignable_ids.append(fam_id)

    rng = random.Random(cfg.seed)
    rng.shuffle(assignable_ids)

    total_families = len(family_ids)
    forced_test_count = total_families - len(assignable_ids)
    desired_test = round(total_families * cfg.test_ratio)
    remaining_test = max(0, min(len(assignable_ids), desired_test - forced_test_count))

    remaining_pool = len(assignable_ids) - remaining_test
    train_fusion_sum = cfg.train_ratio + cfg.fusion_ratio
    if remaining_pool > 0 and train_fusion_sum > 0:
        n_train = round(remaining_pool * (cfg.train_ratio / train_fusion_sum))
        n_train = min(remaining_pool, max(0, n_train))
    else:
        n_train = 0
    n_fusion = remaining_pool - n_train

    for idx, fam_id in enumerate(assignable_ids):
        if idx < n_train:
            family_split[fam_id] = "train"
        elif idx < n_train + n_fusion:
            family_split[fam_id] = "fusion"
        else:
            family_split[fam_id] = "test"

    for record in record_list:
        base_split = family_split[record.parent_image_id]
        if base_split in ("train", "fusion") and _is_test_only_record(record, cfg):
            record.split = None
        else:
            record.split = base_split

    return record_list


def verify_no_leakage(
    records: Iterable[ManifestRecord],
    config: SplitConfig | None = None,
    *,
    require_unseen_test_camera: bool = False,
) -> None:
    """Validate that assigned splits obey family, camera, generator, and strength rules."""
    cfg = config or SplitConfig()
    family_splits: dict[str, set[SplitName]] = defaultdict(set)
    train_cameras: set[str] = set()
    test_cameras: set[str] = set()

    for record in records:
        if record.split is None:
            continue

        family_splits[record.parent_image_id].add(record.split)

        if record.split in ("train", "fusion"):
            if _matches_any_token(record.generator, cfg.held_out_generators):
                raise LeakageError(
                    f"Held-out generator {record.generator!r} found in {record.split} "
                    f"(image_id={record.image_id})."
                )
            if _matches_any_strength(record.strength, cfg.stress_strengths, cfg.strength_tol):
                raise LeakageError(
                    f"Stress strength {record.strength} found in {record.split} "
                    f"(image_id={record.image_id})."
                )
            if cfg.protocol == "A" and _matches_any_strength(
                record.strength, cfg.held_out_strengths, cfg.strength_tol
            ):
                raise LeakageError(
                    f"Held-out strength {record.strength} found in {record.split} under "
                    f"Protocol A (image_id={record.image_id})."
                )
            if _matches_any_token(record.camera_model, cfg.held_out_cameras):
                raise LeakageError(
                    f"Held-out camera {record.camera_model!r} found in {record.split} "
                    f"(image_id={record.image_id})."
                )
            if _matches_any_token(record.contributor, cfg.held_out_contributors):
                raise LeakageError(
                    f"Held-out contributor {record.contributor!r} found in {record.split} "
                    f"(image_id={record.image_id})."
                )

        if record.camera_model:
            if record.split == "train":
                train_cameras.add(record.camera_model)
            elif record.split == "test":
                test_cameras.add(record.camera_model)

    for fam_id, splits in family_splits.items():
        if len(splits) > 1:
            raise LeakageError(
                f"Source family {fam_id!r} spans multiple splits: {sorted(splits)}."
            )

    if require_unseen_test_camera and test_cameras and not (test_cameras - train_cameras):
        raise LeakageError(
            "Test split contains no unseen camera relative to train split: "
            f"test_cameras={sorted(test_cameras)}."
        )
