"""Training loop for the two-stage EfficientNet-B4 base detector (Section 5.1.2)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tracer.common.manifest import ManifestRecord
from tracer.detection.models.architectures import EfficientNetB4, FeatureExtractor
from tracer.detection.models.patch_detector import (
    DEFAULT_CHECKPOINT_FILENAMES,
    DetectorStage,
    _prepare_rgb_array,
    _upscale_if_smaller,
)


@dataclass(frozen=True, slots=True)
class BaseTrainConfig:
    """Hyperparameters for training Stage 1 or Stage 2 EfficientNet-B4."""

    stage: DetectorStage = "real_vs_synthetic"
    epochs: int = 5
    batch_size: int = 32
    patches_per_image: int = 16
    patch_size: int = 96
    lr: float = 1e-4
    weight_decay: float = 1e-4
    device: str = "cuda:0"
    pretrained_backbone: bool = True
    seed: int = 42
    num_workers: int = 0


@dataclass(frozen=True, slots=True)
class TrainEpochStats:
    """Per-epoch training loss and accuracy summary."""

    epoch: int
    loss: float
    accuracy: float
    num_patches: int


def filter_records_for_stage(
    records: Sequence[ManifestRecord],
    stage: DetectorStage,
    *,
    split: str = "train",
) -> list[tuple[ManifestRecord, int]]:
    """Select `(record, binary_label)` pairs for Stage 1 or Stage 2 training."""
    pairs: list[tuple[ManifestRecord, int]] = []
    for record in records:
        if record.split != split or not record.file_path:
            continue
        if stage == "real_vs_synthetic":
            label = 0 if record.label_class == "real" else 1
            pairs.append((record, label))
        else:
            if record.label_class == "synthetic":
                pairs.append((record, 0))
            elif record.label_class == "laundered":
                pairs.append((record, 1))
    return pairs


class PatchTrainingDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset sampling random `patch_size x patch_size` crops per training image."""

    def __init__(
        self,
        samples: Sequence[tuple[Path, int]],
        *,
        patches_per_image: int = 16,
        patch_size: int = 96,
        seed: int = 42,
    ) -> None:
        if not samples:
            raise ValueError("samples must not be empty.")
        self.samples = list(samples)
        self.patches_per_image = patches_per_image
        self.patch_size = patch_size
        self.rng = random.Random(seed)
        self.normalizer = FeatureExtractor.get_normalizer()

    def __len__(self) -> int:
        return len(self.samples) * self.patches_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index // self.patches_per_image]
        with Image.open(img_path) as handle:
            arr = _prepare_rgb_array(handle)

        arr = _upscale_if_smaller(arr, min_side=max(256, self.patch_size))
        height, width = arr.shape[:2]
        max_top = height - self.patch_size
        max_left = width - self.patch_size
        top = self.rng.randint(0, max_top) if max_top > 0 else 0
        left = self.rng.randint(0, max_left) if max_left > 0 else 0
        patch = arr[top : top + self.patch_size, left : left + self.patch_size]

        tensor = self.normalizer(
            torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1).float().div_(255.0)
        )
        return tensor, label


def train_base_detector(
    records: Sequence[ManifestRecord],
    *,
    root_dir: str | Path,
    output_checkpoint: str | Path | None = None,
    config: BaseTrainConfig | None = None,
    net: nn.Module | None = None,
) -> list[TrainEpochStats]:
    """Train Stage 1 or Stage 2 EfficientNet-B4 on `train` split and save checkpoint."""
    cfg = config or BaseTrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    base_dir = Path(root_dir)
    labeled_records = filter_records_for_stage(records, cfg.stage, split="train")
    if not labeled_records:
        raise ValueError(f"No `train` split records found for stage={cfg.stage!r}.")

    labels = {lbl for _, lbl in labeled_records}
    if len(labels) < 2:
        raise ValueError(
            f"Training stage={cfg.stage!r} requires both class 0 and class 1 samples."
        )

    samples = [
        (
            Path(rec.file_path) if Path(rec.file_path).is_absolute() else (base_dir / rec.file_path),
            lbl,
        )
        for rec, lbl in labeled_records
        if rec.file_path
    ]

    dataset = PatchTrainingDataset(
        samples,
        patches_per_image=cfg.patches_per_image,
        patch_size=cfg.patch_size,
        seed=cfg.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )

    device = (
        torch.device(cfg.device)
        if torch.cuda.is_available() and cfg.device.startswith("cuda")
        else torch.device("cpu")
    )
    model = (
        net
        if net is not None
        else EfficientNetB4(n_classes=2, pretrained=cfg.pretrained_backbone)
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    history: list[TrainEpochStats] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        seen = 0

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device, dtype=torch.long)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            total_loss += float(loss.item()) * batch_n
            preds = logits.argmax(dim=1)
            correct += int((preds == batch_y).sum().item())
            seen += batch_n

        history.append(
            TrainEpochStats(
                epoch=epoch,
                loss=total_loss / max(1, seen),
                accuracy=correct / max(1, seen),
                num_patches=seen,
            )
        )

    ckpt_path = (
        Path(output_checkpoint)
        if output_checkpoint is not None
        else Path("checkpoints") / DEFAULT_CHECKPOINT_FILENAMES[cfg.stage]
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net": model.state_dict(), "stage": cfg.stage}, ckpt_path)
    return history
