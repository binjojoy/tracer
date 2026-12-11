"""Unit tests for image preparation, EXIF extraction, and nuisance balance."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from tracer.common.image_prep import (
    EXIF_TAG_MAKE,
    EXIF_TAG_MODEL,
    compute_sha256,
    crop_to_multiple_of_8,
    extract_camera_model,
    make_downscale_variant,
    save_jpeg_variant,
    validate_nuisance_balance,
)
from tracer.common.manifest import ManifestRecord


def _make_record(
    image_id: str, label_class: str, fmt: str = "PNG", size: tuple[int, int] = (512, 512)
) -> ManifestRecord:
    return ManifestRecord(
        image_id=image_id,
        sha256="d" * 64,
        label_class=label_class,  # type: ignore[arg-type]
        parent_image_id=f"fam_{image_id}",
        size=size,
        format=fmt,
    )


class ImagePrepTests(unittest.TestCase):
    """Verify crop-to-8, EXIF parsing, post-processing, and nuisance checks."""

    def test_crop_to_multiple_of_8_does_not_resize(self) -> None:
        img = Image.new("RGB", (517, 523), color=(10, 20, 30))
        cropped = crop_to_multiple_of_8(img)
        self.assertEqual(cropped.size, (512, 520))

    def test_crop_to_multiple_of_8_rejects_tiny_image(self) -> None:
        img = Image.new("RGB", (7, 16))
        with self.assertRaises(ValueError):
            crop_to_multiple_of_8(img)

    def test_extract_camera_model_from_exif(self) -> None:
        img = Image.new("RGB", (64, 64))
        exif = img.getexif()
        exif[EXIF_TAG_MAKE] = "Google"
        exif[EXIF_TAG_MODEL] = "Pixel 8"

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.jpg"
            img.save(path, format="JPEG", exif=exif)
            self.assertEqual(extract_camera_model(path), "Google Pixel 8")
            self.assertEqual(len(compute_sha256(path)), 64)

    def test_extract_camera_model_avoids_duplicate_make(self) -> None:
        img = Image.new("RGB", (32, 32))
        exif = img.getexif()
        exif[EXIF_TAG_MAKE] = "Canon"
        exif[EXIF_TAG_MODEL] = "Canon EOS R5"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "canon.jpg"
            img.save(path, format="JPEG", exif=exif)
            self.assertEqual(extract_camera_model(path), "Canon EOS R5")

    def test_jpeg_and_downscale_variants(self) -> None:
        img = Image.new("RGBA", (64, 48), color=(255, 0, 0, 128))
        with tempfile.TemporaryDirectory() as tmp:
            out_path = save_jpeg_variant(img, Path(tmp) / "q90.jpg", quality=90)
            self.assertTrue(out_path.exists())
            with Image.open(out_path) as loaded:
                self.assertEqual(loaded.format, "JPEG")
                self.assertEqual(loaded.size, (64, 48))

        downscaled = make_downscale_variant(img, scale=0.5)
        self.assertEqual(downscaled.size, (32, 24))

    def test_validate_nuisance_balance_catches_format_and_size_leaks(self) -> None:
        balanced = [
            _make_record("r1", "real", fmt="PNG", size=(512, 512)),
            _make_record("l1", "laundered", fmt="PNG", size=(512, 512)),
            _make_record("s1", "synthetic", fmt="PNG", size=(512, 512)),
        ]
        self.assertTrue(validate_nuisance_balance(balanced).is_balanced)

        mismatched = [
            _make_record("r1", "real", fmt="JPEG", size=(1024, 1024)),
            _make_record("s1", "synthetic", fmt="PNG", size=(512, 512)),
        ]
        report = validate_nuisance_balance(mismatched)
        self.assertFalse(report.is_balanced)
        self.assertEqual(len(report.warnings), 2)


if __name__ == "__main__":
    unittest.main()
