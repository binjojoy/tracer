"""Unit tests for dataset preparation and postprocess variant generation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tracer.common.dataset_prep import (
    build_postprocess_variants,
    merge_manifests,
    prepare_real_directory,
)
from tracer.common.image_prep import EXIF_TAG_MAKE, EXIF_TAG_MODEL
from tracer.common.manifest import DatasetManifest


class DatasetPrepTests(unittest.TestCase):
    """Verify real-photo ingestion, EXIF preservation, and variant generation."""

    def test_prepare_real_directory_and_build_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            prep_dir = root / "prepared_real"

            img = Image.new("RGB", (67, 75), color=(40, 80, 120))
            exif = img.getexif()
            exif[EXIF_TAG_MAKE] = "Sony"
            exif[EXIF_TAG_MODEL] = "A7IV"
            img.save(raw_dir / "shot1.jpg", format="JPEG", exif=exif)

            records = prepare_real_directory(
                raw_dir,
                prep_dir,
                contributor="greg",
                licence="CC0",
                root_dir=root,
            )
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertEqual(rec.camera_model, "Sony A7IV")
            self.assertEqual(rec.size, (64, 72))
            self.assertEqual(rec.format, "PNG")
            self.assertEqual(rec.contributor, "greg")

            rec.split = "test"
            variants = build_postprocess_variants(
                [rec],
                root / "postprocess",
                root_dir=root,
                jpeg_qualities=(90,),
                downscale_factor=0.5,
                only_splits=("test",),
            )
            self.assertEqual(len(variants), 2)
            self.assertEqual({v.postprocess for v in variants}, {"jpeg_90", "downscale_0.5"})
            self.assertEqual({v.parent_image_id for v in variants}, {rec.parent_image_id})

            merged = merge_manifests([DatasetManifest(records=[rec]), DatasetManifest(records=variants)])
            self.assertEqual(len(merged), 3)


if __name__ == "__main__":
    unittest.main()
