"""Unit tests for base detector training and checkpoint reload."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from tracer.common.manifest import ManifestRecord
from tracer.detection.models.patch_detector import PatchEfficientNetDetector
from tracer.detection.models.trainer import (
    BaseTrainConfig,
    filter_records_for_stage,
    train_base_detector,
)


class _TinyTrainNet(nn.Module):
    """Lightweight CNN stub matching EfficientNetB4's `(B, 3, 96, 96) -> (B, 2)` interface."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(3, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrainerTests(unittest.TestCase):
    """Verify Stage 1 and Stage 2 training loops and checkpoint compatibility."""

    def test_filter_records_for_stage(self) -> None:
        records = [
            ManifestRecord(
                image_id="r1",
                sha256="a" * 64,
                label_class="real",
                parent_image_id="fam_1",
                size=(128, 128),
                format="PNG",
                split="train",
                file_path="r1.png",
            ),
            ManifestRecord(
                image_id="l1",
                sha256="b" * 64,
                label_class="laundered",
                parent_image_id="fam_1",
                strength=0.0,
                size=(128, 128),
                format="PNG",
                split="train",
                file_path="l1.png",
            ),
            ManifestRecord(
                image_id="s1",
                sha256="c" * 64,
                label_class="synthetic",
                parent_image_id="fam_2",
                size=(128, 128),
                format="PNG",
                split="train",
                file_path="s1.png",
            ),
            ManifestRecord(
                image_id="t1",
                sha256="d" * 64,
                label_class="real",
                parent_image_id="fam_3",
                size=(128, 128),
                format="PNG",
                split="test",
                file_path="t1.png",
            ),
        ]
        s1 = filter_records_for_stage(records, "real_vs_synthetic")
        self.assertEqual([(r.image_id, lbl) for r, lbl in s1], [("r1", 0), ("l1", 1), ("s1", 1)])

        s2 = filter_records_for_stage(records, "fully_synth_vs_laundered")
        self.assertEqual([(r.image_id, lbl) for r, lbl in s2], [("l1", 1), ("s1", 0)])

    def test_train_base_detector_saves_reloadable_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records: list[ManifestRecord] = []
            for idx, (cls_name, val) in enumerate((("real", 20), ("laundered", 230))):
                img_path = root / f"{cls_name}.png"
                Image.fromarray(np.full((128, 128, 3), val, dtype=np.uint8)).save(img_path)
                records.append(
                    ManifestRecord(
                        image_id=f"{cls_name}_{idx}",
                        sha256=f"{idx:064x}",
                        label_class=cls_name,  # type: ignore[arg-type]
                        parent_image_id=f"fam_{idx}",
                        size=(128, 128),
                        format="PNG",
                        split="train",
                        file_path=f"{cls_name}.png",
                    )
                )

            ckpt = root / "stage1.pth"
            model = _TinyTrainNet()
            cfg = BaseTrainConfig(
                stage="real_vs_synthetic",
                epochs=2,
                batch_size=4,
                patches_per_image=4,
                device="cpu",
                pretrained_backbone=False,
            )
            history = train_base_detector(
                records, root_dir=root, output_checkpoint=ckpt, config=cfg, net=model
            )
            self.assertEqual(len(history), 2)
            self.assertTrue(ckpt.exists())

            # Reload saved state_dict into PatchEfficientNetDetector
            reloaded = _TinyTrainNet()
            payload = torch.load(ckpt, map_location="cpu")
            reloaded.load_state_dict(payload["net"], strict=True)
            detector = PatchEfficientNetDetector(
                device="cpu", num_patches=4, m_top=3, net=reloaded
            )
            res = detector.score_image(root / "real.png")
            self.assertIsInstance(res.score, float)


if __name__ == "__main__":
    unittest.main()
