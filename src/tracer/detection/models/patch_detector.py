"""Two-stage patch-based EfficientNet-B4 base detector (Section 5.1.2).

Adapted from polimi-ispl/synthetic-image-detection (MIT License, Copyright (c) 2024 ISPL).
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile

from tracer.detection.models.architectures import EfficientNetB4, FeatureExtractor

ImageFile.LOAD_TRUNCATED_IMAGES = True

DetectorStage = Literal["real_vs_synthetic", "fully_synth_vs_laundered"]

DEFAULT_CHECKPOINT_FILENAMES: dict[DetectorStage, str] = {
    "real_vs_synthetic": "synth_vs_real.pth",
    "fully_synth_vs_laundered": "fully-synth_vs_laundered.pth",
}


@dataclass(frozen=True, slots=True)
class PatchScoreResult:
    """Base detector output with aggregated score and individual patch logits."""

    score: float
    patch_scores: np.ndarray
    top_m: int


def normalize_checkpoint_state(state_tmp: dict[str, object]) -> OrderedDict[str, torch.Tensor]:
    """Normalize ISPL checkpoint dicts with or without the `'net'` / `'model.'` wrapper."""
    if "net" in state_tmp and isinstance(state_tmp["net"], dict):
        return OrderedDict(state_tmp["net"])  # type: ignore[arg-type]

    wrapped: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, val in state_tmp.items():
        if isinstance(val, torch.Tensor):
            wrapped[f"model.{key}"] = val
    return wrapped


def _prepare_rgb_array(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Load and coerce an input image to uint8 RGB array (H, W, 3)."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as handle:
            arr = np.asarray(handle.convert("RGB"), dtype=np.uint8)
        return arr
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 2D or 3-channel image array, got shape {arr.shape}.")
    return arr.astype(np.uint8, copy=False)


def _upscale_if_smaller(arr: np.ndarray, min_side: int = 256) -> np.ndarray:
    """Match ISPL `SmallestMaxSize(256)` behavior when either dimension is under 256px."""
    height, width = arr.shape[:2]
    if height >= min_side and width >= min_side:
        return arr

    scale = min_side / float(min(height, width))
    new_w = max(min_side, int(round(width * scale)))
    new_h = max(min_side, int(round(height * scale)))
    resized = Image.fromarray(arr).resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8)


def extract_random_patches(
    arr: np.ndarray,
    *,
    num_patches: int = 800,
    patch_size: int = 96,
    seed: int = 21,
    min_side: int = 256,
) -> list[np.ndarray]:
    """Extract random square patches matching the base paper's seeded sampling."""
    rng = random.Random(seed)
    working = _upscale_if_smaller(arr, min_side=max(min_side, patch_size))
    height, width = working.shape[:2]
    max_top = height - patch_size
    max_left = width - patch_size

    patches: list[np.ndarray] = []
    for _ in range(num_patches):
        top = rng.randint(0, max_top) if max_top > 0 else 0
        left = rng.randint(0, max_left) if max_left > 0 else 0
        patches.append(working[top : top + patch_size, left : left + patch_size])
    return patches


class PatchEfficientNetDetector:
    """Two-stage EfficientNet-B4 patch classifier from Mandelli et al. (2024)."""

    def __init__(
        self,
        *,
        stage: DetectorStage = "real_vs_synthetic",
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
        m_top: int = 600,
        num_patches: int = 800,
        patch_size: int = 96,
        seed: int = 21,
        batch_size: int = 200,
        net: nn.Module | None = None,
    ) -> None:
        if m_top <= 0 or m_top > num_patches:
            raise ValueError(f"m_top must be in [1, {num_patches}], got {m_top}.")

        self.stage = stage
        self.m_top = m_top
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.seed = seed
        self.batch_size = batch_size
        self.device = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")
        self.normalizer = FeatureExtractor.get_normalizer()

        if net is not None:
            self.net = net.eval().to(self.device)
            self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
            return

        if checkpoint_path is None:
            checkpoint_path = Path("checkpoints") / DEFAULT_CHECKPOINT_FILENAMES[stage]
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {self.checkpoint_path}. "
                "Download the weights listed in the polimi-ispl/synthetic-image-detection README."
            )

        model = EfficientNetB4(n_classes=2, pretrained=False).eval().to(self.device)
        raw_state = torch.load(self.checkpoint_path, map_location="cpu")
        normalized_state = normalize_checkpoint_state(raw_state)
        model.load_state_dict(normalized_state, strict=True)
        self.net = model

    def score_image(self, image: Image.Image | np.ndarray | str | Path) -> PatchScoreResult:
        """Compute image-level base logit score and raw per-patch positive-class logits."""
        arr = _prepare_rgb_array(image)
        patches = extract_random_patches(
            arr,
            num_patches=self.num_patches,
            patch_size=self.patch_size,
            seed=self.seed,
        )

        tensors = [
            self.normalizer(
                torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float().div_(255.0)
            )
            for patch in patches
        ]
        batch_tensor = torch.stack(tensors, dim=0)

        logits_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, batch_tensor.shape[0], self.batch_size):
                chunk = batch_tensor[start : start + self.batch_size].to(self.device)
                logits = self.net(chunk)
                logits_chunks.append(logits[:, 1].detach().cpu())

        patch_scores = torch.cat(logits_chunks, dim=0)
        sorted_scores, _ = torch.sort(patch_scores)
        agg_score = float(torch.mean(sorted_scores[-self.m_top :]).item())
        return PatchScoreResult(
            score=agg_score,
            patch_scores=patch_scores.numpy(),
            top_m=self.m_top,
        )


class RealvsSyntheticDetector(PatchEfficientNetDetector):
    """Stage 1 wrapper: score > 0 indicates synthetic, < 0 indicates real."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
        M: int = 600,
        net: nn.Module | None = None,
    ) -> None:
        super().__init__(
            stage="real_vs_synthetic",
            checkpoint_path=checkpoint_path,
            device=device,
            m_top=M,
            net=net,
        )


class FullySynthvsLaunderedDetector(PatchEfficientNetDetector):
    """Stage 2 wrapper: score > 0 indicates laundered, < 0 indicates fully synthetic."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cuda:0",
        M: int = 600,
        net: nn.Module | None = None,
    ) -> None:
        super().__init__(
            stage="fully_synth_vs_laundered",
            checkpoint_path=checkpoint_path,
            device=device,
            m_top=M,
            net=net,
        )
