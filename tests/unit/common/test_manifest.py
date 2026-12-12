"""Unit tests for dataset manifest schema, IO, and LaunderLab adapter."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tracer.common.manifest import (
    DatasetManifest,
    ManifestRecord,
    from_launderlab_dict,
    load_manifest,
    make_family_id,
    save_manifest,
)


def _sample_records() -> list[ManifestRecord]:
    sha = "a" * 64
    fam = make_family_id(sha)
    return [
        ManifestRecord(
            image_id="real_001",
            sha256=sha,
            label_class="real",
            parent_image_id=fam,
            contributor="alice",
            camera_model="Pixel 8",
            licence="CC-BY-4.0",
            generator="camera",
            size=(512, 512),
            format="PNG",
            split="train",
        ),
        ManifestRecord(
            image_id="laund_001_s0",
            sha256="b" * 64,
            label_class="laundered",
            parent_image_id=fam,
            contributor="alice",
            camera_model="Pixel 8",
            generator="sd15_vae",
            vae_name="stabilityai/sd-vae-ft-mse",
            strength=0.0,
            denoising_steps=0,
            precision="fp16",
            latent_mode="mean",
            seed=123,
            size=(512, 512),
            format="PNG",
            split="train",
        ),
    ]


class ManifestTests(unittest.TestCase):
    """Verify manifest serialization, parsing, and adapters."""

    def test_make_family_id_matches_launderlab_prefix(self) -> None:
        fam = make_family_id("ABCDEF0123456789" + "0" * 48)
        self.assertEqual(fam, "fam_abcdef0123456789")

    def test_roundtrip_jsonl_json_csv(self) -> None:
        manifest = DatasetManifest(records=_sample_records())
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for ext in ("jsonl", "json", "csv"):
                target = tmp_dir / f"manifest.{ext}"
                save_manifest(manifest, target)
                loaded = load_manifest(target)
                self.assertEqual(len(loaded), 2)
                self.assertEqual(loaded.records[0].image_id, "real_001")
                self.assertEqual(loaded.records[1].strength, 0.0)
                self.assertEqual(loaded.records[1].size, (512, 512))
                self.assertEqual(loaded.records[0].label_class, "real")

    def test_from_launderlab_dict_maps_fields(self) -> None:
        row = {
            "image_id": "img_10",
            "sha256": "c" * 64,
            "parent_id": "fam_cccccccccccccccc",
            "profile": "sd15_img2img",
            "strength": 0.10,
            "denoising_steps": 2,
            "width": 512,
            "height": 512,
            "format": "png",
            "output_path": "jobs/job_001/img_10.png",
        }
        record = from_launderlab_dict(row)
        self.assertEqual(record.parent_image_id, "fam_cccccccccccccccc")
        self.assertEqual(record.label_class, "laundered")
        self.assertEqual(record.generator, "sd15_img2img")
        self.assertEqual(record.size, (512, 512))
        self.assertEqual(record.format, "PNG")
        self.assertEqual(record.file_path, "jobs/job_001/img_10.png")


if __name__ == "__main__":
    unittest.main()
