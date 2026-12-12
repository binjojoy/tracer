"""Unit tests for 3-rule leakage-free dataset splitting."""

from __future__ import annotations

import unittest

from tracer.common.manifest import ManifestRecord
from tracer.common.splitting import (
    LeakageError,
    SplitConfig,
    assign_splits,
    verify_no_leakage,
)


def _build_dataset() -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    cameras = ["Pixel 8", "iPhone 15", "Sony A7", "Canon R6", "Nikon Z6"]
    contributors = ["u1", "u2", "u3", "u4", "u5"]

    for idx in range(10):
        fam = f"fam_{idx:016d}"
        cam = cameras[idx % len(cameras)]
        contrib = contributors[idx % len(contributors)]

        records.append(
            ManifestRecord(
                image_id=f"real_{idx}",
                sha256=f"{idx:064x}",
                label_class="real",
                parent_image_id=fam,
                contributor=contrib,
                camera_model=cam,
                generator="camera",
                size=(512, 512),
                format="PNG",
            )
        )
        for strength, steps in ((0.0, 0), (0.05, 1), (0.10, 2), (0.20, 4), (0.30, 6)):
            records.append(
                ManifestRecord(
                    image_id=f"laund_{idx}_{strength}",
                    sha256=f"{idx + 100:064x}",
                    label_class="laundered",
                    parent_image_id=fam,
                    contributor=contrib,
                    camera_model=cam,
                    generator="sd15_img2img" if strength > 0 else "sd15_vae",
                    strength=strength,
                    denoising_steps=steps,
                    size=(512, 512),
                    format="PNG",
                )
            )
        # Held-out SDXL laundered variant
        records.append(
            ManifestRecord(
                image_id=f"laund_sdxl_{idx}",
                sha256=f"{idx + 200:064x}",
                label_class="laundered",
                parent_image_id=fam,
                contributor=contrib,
                camera_model=cam,
                generator="sdxl_vae",
                strength=0.0,
                denoising_steps=0,
                size=(512, 512),
                format="PNG",
            )
        )

    # Synthetic samples (SD 1.5 + held-out SDXL)
    for idx in range(5):
        gen = "sdxl" if idx == 4 else "sd15"
        records.append(
            ManifestRecord(
                image_id=f"synth_{idx}",
                sha256=f"{idx + 300:064x}",
                label_class="synthetic",
                parent_image_id=f"synth_fam_{idx:016d}",
                generator=gen,
                size=(512, 512),
                format="PNG",
            )
        )
    return records


class SplittingTests(unittest.TestCase):
    """Verify source-family, camera, generator, and strength isolation."""

    def test_protocol_a_prevents_all_leakage(self) -> None:
        cfg = SplitConfig(held_out_cameras=("Nikon Z6",), protocol="A", seed=7)
        assigned = assign_splits(_build_dataset(), cfg)

        verify_no_leakage(assigned, cfg, require_unseen_test_camera=True)

        # Held-out camera records must all be in test
        nikon_splits = {r.split for r in assigned if r.camera_model == "Nikon Z6"}
        self.assertEqual(nikon_splits, {"test"})

        # Held-out strengths (0.05, 0.20), stress (0.30), and SDXL must never appear in train/fusion
        for record in assigned:
            if record.split in ("train", "fusion"):
                self.assertNotIn(record.strength, (0.05, 0.20, 0.30, 0.50))
                self.assertNotIn("sdxl", (record.generator or "").lower())

        # Verify some held-out/test records exist in test
        test_strengths = {r.strength for r in assigned if r.split == "test"}
        self.assertTrue({0.0, 0.05, 0.10, 0.20, 0.30}.issubset(test_strengths))

    def test_protocol_b_allows_partial_strengths_in_train_but_blocks_stress(self) -> None:
        cfg = SplitConfig(protocol="B", seed=7)
        assigned = assign_splits(_build_dataset(), cfg)
        verify_no_leakage(assigned, cfg)

        train_strengths = {r.strength for r in assigned if r.split == "train"}
        self.assertIn(0.05, train_strengths)
        self.assertIn(0.20, train_strengths)
        self.assertNotIn(0.30, train_strengths)

    def test_verify_no_leakage_detects_family_split_violation(self) -> None:
        bad = [
            ManifestRecord(
                image_id="r1",
                sha256="a" * 64,
                label_class="real",
                parent_image_id="fam_1",
                size=(512, 512),
                format="PNG",
                split="train",
            ),
            ManifestRecord(
                image_id="l1",
                sha256="b" * 64,
                label_class="laundered",
                parent_image_id="fam_1",
                strength=0.0,
                size=(512, 512),
                format="PNG",
                split="test",
            ),
        ]
        with self.assertRaises(LeakageError):
            verify_no_leakage(bad)

    def test_verify_no_leakage_detects_sdxl_in_train(self) -> None:
        bad = [
            ManifestRecord(
                image_id="s1",
                sha256="c" * 64,
                label_class="synthetic",
                parent_image_id="fam_sdxl",
                generator="sdxl",
                size=(512, 512),
                format="PNG",
                split="train",
            )
        ]
        with self.assertRaises(LeakageError):
            verify_no_leakage(bad)


if __name__ == "__main__":
    unittest.main()
