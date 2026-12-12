"""Image preparation, EXIF inspection, and nuisance-balance checks."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

from tracer.common.manifest import ManifestRecord

EXIF_TAG_MAKE = 271
EXIF_TAG_MODEL = 272


def compute_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute the lowercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_exif_text(value: object) -> str:
    """Normalize raw EXIF string/bytes values."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="ignore")
    else:
        text = str(value)
    return text.replace("\x00", "").strip()


def extract_camera_model(source: Image.Image | str | Path) -> str | None:
    """Extract normalized `<Make> <Model>` from EXIF metadata, or `None` if absent."""
    if isinstance(source, Image.Image):
        exif = source.getexif()
        make = _clean_exif_text(exif.get(EXIF_TAG_MAKE))
        model = _clean_exif_text(exif.get(EXIF_TAG_MODEL))
    else:
        with Image.open(source) as img:
            exif = img.getexif()
            make = _clean_exif_text(exif.get(EXIF_TAG_MAKE))
            model = _clean_exif_text(exif.get(EXIF_TAG_MODEL))

    if not make and not model:
        return None
    if make and model:
        if model.lower().startswith(make.lower()):
            return model
        return f"{make} {model}"
    return model or make


def crop_to_multiple_of_8(
    image: Image.Image,
    *,
    center: bool = True,
    apply_exif_orientation: bool = True,
) -> Image.Image:
    """Crop an image to multiples of 8 pixels without resizing."""
    working = ImageOps.exif_transpose(image) if apply_exif_orientation else image
    width, height = working.size
    target_w = (width // 8) * 8
    target_h = (height // 8) * 8
    if target_w < 8 or target_h < 8:
        raise ValueError(
            f"Image dimensions {(width, height)} are too small to crop to a multiple of 8."
        )

    if target_w == width and target_h == height:
        return working.copy()

    left = (width - target_w) // 2 if center else 0
    top = (height - target_h) // 2 if center else 0
    return working.crop((left, top, left + target_w, top + target_h))


def save_jpeg_variant(
    image: Image.Image,
    output_path: str | Path,
    *,
    quality: int = 90,
) -> Path:
    """Save an RGB JPEG copy at the requested quality for post-processing tests."""
    if not 1 <= quality <= 100:
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    rgb.save(dest, format="JPEG", quality=quality)
    return dest


def make_downscale_variant(
    image: Image.Image,
    *,
    scale: float = 0.5,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Create a downscaled copy for the explicit resize robustness evaluation."""
    if not 0.0 < scale < 1.0:
        raise ValueError(f"Downscale factor must be in (0, 1), got {scale}")
    new_w = max(1, int(round(image.width * scale)))
    new_h = max(1, int(round(image.height * scale)))
    return image.resize((new_w, new_h), resample=resample)


@dataclass(slots=True)
class NuisanceReport:
    """Summary of format and size parity across dataset classes."""

    formats_by_class: dict[str, set[str]]
    size_ranges_by_class: dict[str, tuple[tuple[int, int], tuple[int, int]]]
    warnings: list[str] = field(default_factory=list)

    @property
    def is_balanced(self) -> bool:
        """True when no format or size-range leakage warnings were detected."""
        return len(self.warnings) == 0


def validate_nuisance_balance(records: Iterable[ManifestRecord]) -> NuisanceReport:
    """Check whether image formats and size ranges are matched across classes."""
    formats_by_class: dict[str, set[str]] = defaultdict(set)
    widths_by_class: dict[str, list[int]] = defaultdict(list)
    heights_by_class: dict[str, list[int]] = defaultdict(list)

    for record in records:
        cls_name = record.label_class
        formats_by_class[cls_name].add(record.format.upper())
        widths_by_class[cls_name].append(record.size[0])
        heights_by_class[cls_name].append(record.size[1])

    size_ranges_by_class: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
    for cls_name, widths in widths_by_class.items():
        heights = heights_by_class[cls_name]
        size_ranges_by_class[cls_name] = (
            (min(widths), min(heights)),
            (max(widths), max(heights)),
        )

    warnings: list[str] = []
    class_names = sorted(formats_by_class.keys())
    if len(class_names) > 1:
        reference_formats = formats_by_class[class_names[0]]
        for cls_name in class_names[1:]:
            if formats_by_class[cls_name] != reference_formats:
                warnings.append(
                    "File format mismatch across classes: "
                    + ", ".join(f"{c}={sorted(formats_by_class[c])}" for c in class_names)
                )
                break

        # Check pairwise overlap of width/height intervals across classes
        for idx, left_cls in enumerate(class_names):
            left_min, left_max = size_ranges_by_class[left_cls]
            for right_cls in class_names[idx + 1 :]:
                right_min, right_max = size_ranges_by_class[right_cls]
                w_overlap = min(left_max[0], right_max[0]) >= max(left_min[0], right_min[0])
                h_overlap = min(left_max[1], right_max[1]) >= max(left_min[1], right_min[1])
                if not (w_overlap and h_overlap):
                    warnings.append(
                        f"Disjoint size ranges between {left_cls} "
                        f"({left_min}..{left_max}) and {right_cls} ({right_min}..{right_max})"
                    )

    return NuisanceReport(
        formats_by_class=dict(formats_by_class),
        size_ranges_by_class=size_ranges_by_class,
        warnings=warnings,
    )
