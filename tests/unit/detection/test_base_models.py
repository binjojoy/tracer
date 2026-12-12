"""Unit tests for ported base-paper EfficientNet-B4 patch detector."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from tracer.detection.models.patch_detector import (
    FullySynthvsLaunderedDetector,
    PatchEfficientNetDetector,
    RealvsSyntheticDetector,
    extract_random_patches,
    normalize_checkpoint_state,
)


class _DummyPatchNet(nn.Module):
    """Lightweight stub returning patch-brightness-based 2-class logits."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = x.mean(dim=(1, 2, 3))
        return torch.stack([-means, means], dim=1)


class BaseModelTests(unittest.TestCase):
    """Verify patch extraction, checkpoint normalization, and top-M scoring."""

    def test_extract_random_patches_upscales_small_images_and_is_deterministic(self) -> None:
        small = np.full((128, 160, 3), 128, dtype=np.uint8)
        patches_a = extract_random_patches(small, num_patches=10, patch_size=96, seed=21)
        patches_b = extract_random_patches(small, num_patches=10, patch_size=96, seed=21)

        self.assertEqual(len(patches_a), 10)
        self.assertEqual(patches_a[0].shape, (96, 96, 3))
        self.assertTrue(np.array_equal(patches_a[0], patches_b[0]))

    def test_normalize_checkpoint_state_handles_both_formats(self) -> None:
        tensor = torch.zeros(2)
        with_net = normalize_checkpoint_state({"net": {"classifier.weight": tensor}})
        self.assertIn("classifier.weight", with_net)

        raw = normalize_checkpoint_state({"classifier.weight": tensor})
        self.assertIn("model.classifier.weight", raw)

    def test_patch_detector_scores_rgb_gray_and_rgba_with_top_m(self) -> None:
        detector = PatchEfficientNetDetector(
            device="cpu",
            num_patches=20,
            m_top=15,
            batch_size=8,
            net=_DummyPatchNet(),
        )

        rgb = np.random.default_rng(5).integers(0, 255, size=(300, 300, 3), dtype=np.uint8)
        res = detector.score_image(rgb)
        self.assertEqual(res.patch_scores.shape, (20,))
        expected_top_m = float(np.mean(np.sort(res.patch_scores)[-15:]))
        self.assertAlmostEqual(res.score, expected_top_m, places=6)

        gray = rgb[:, :, 0]
        rgba = np.dstack([rgb, np.full((300, 300), 255, dtype=np.uint8)])
        self.assertEqual(detector.score_image(gray).patch_scores.shape, (20,))
        self.assertEqual(detector.score_image(rgba).patch_scores.shape, (20,))

    def test_stage_wrappers_raise_helpful_error_when_checkpoint_missing(self) -> None:
        with self.assertRaises(FileNotFoundError):
            RealvsSyntheticDetector(checkpoint_path="checkpoints/does_not_exist_stage1.pth")
        with self.assertRaises(FileNotFoundError):
            FullySynthvsLaunderedDetector(checkpoint_path="checkpoints/does_not_exist_stage2.pth")


if __name__ == "__main__":
    unittest.main()
