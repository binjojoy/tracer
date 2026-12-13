"""Dataset ingestion, real-photo preparation, and robustness variant builders."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from tracer.common.image_prep import (
    compute_sha256,
    crop_to_multiple_of_8,
    extract_camera_model,
    make_downscale_variant,
    save_jpeg_variant,
)
from tracer.common.manifest import (
    DatasetManifest,
    ManifestRecord,
    make_family_id,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def prepare_real_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    contributor: str | None = None,
    licence: str | None = None,
    source_url: str | None = None,
    output_format: str = "PNG",
    jpeg_quality: int = 95,
    root_dir: str | Path | None = None,
) -> list[ManifestRecord]:
    """Ingest unedited real photos: extract EXIF camera, crop to 8x without resizing, and catalog."""
    src_root = Path(input_dir)
    dst_root = Path(output_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    rel_base = Path(root_dir) if root_dir is not None else dst_root.parent
    fmt = output_format.upper()
    ext = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"

    image_paths = sorted(
        p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    records: list[ManifestRecord] = []

    for idx, src_path in enumerate(image_paths):
        camera = extract_camera_model(src_path)
        with Image.open(src_path) as handle:
            cropped = crop_to_multiple_of_8(handle).convert("RGB")

        out_name = f"{src_path.stem}_{idx:04d}{ext}"
        out_path = dst_root / out_name
        if fmt == "JPEG":
            save_jpeg_variant(cropped, out_path, quality=jpeg_quality)
        else:
            cropped.save(out_path, format=fmt)

        sha = compute_sha256(out_path)
        fam_id = make_family_id(sha)
        try:
            stored_path = str(out_path.relative_to(rel_base))
        except ValueError:
            stored_path = str(out_path)

        records.append(
            ManifestRecord(
                image_id=f"real_{sha[:12]}",
                sha256=sha,
                label_class="real",
                parent_image_id=fam_id,
                contributor=contributor,
                camera_model=camera,
                source_url=source_url,
                licence=licence,
                generator="camera",
                size=cropped.size,
                format=fmt,
                file_path=stored_path,
                postprocess="clean",
            )
        )

    return records


def build_postprocess_variants(
    records: Iterable[ManifestRecord],
    output_dir: str | Path,
    *,
    root_dir: str | Path,
    jpeg_qualities: Sequence[int] = (90,),
    downscale_factor: float | None = 0.5,
    only_splits: Sequence[str] | None = ("test",),
) -> list[ManifestRecord]:
    """Generate JPEG and downscale robustness copies while preserving parent family and split."""
    base_dir = Path(root_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    generated: list[ManifestRecord] = []

    for record in records:
        if only_splits is not None and record.split not in only_splits:
            continue
        if (record.postprocess or "clean").lower() != "clean":
            continue
        if not record.file_path:
            continue

        src_path = Path(record.file_path)
        if not src_path.is_absolute():
            src_path = base_dir / src_path
        if not src_path.exists():
            continue

        with Image.open(src_path) as handle:
            rgb = handle.convert("RGB")

            for quality in jpeg_qualities:
                pp_tag = f"jpeg_{quality}"
                dest = out_root / pp_tag / f"{record.image_id}.jpg"
                save_jpeg_variant(rgb, dest, quality=quality)
                sha = compute_sha256(dest)
                try:
                    rel_path = str(dest.relative_to(base_dir))
                except ValueError:
                    rel_path = str(dest)

                generated.append(
                    record.model_copy(
                        update={
                            "image_id": f"{record.image_id}_{pp_tag}",
                            "sha256": sha,
                            "format": "JPEG",
                            "file_path": rel_path,
                            "postprocess": pp_tag,
                        }
                    )
                )

            if downscale_factor is not None:
                pp_tag = f"downscale_{downscale_factor}"
                scaled = make_downscale_variant(rgb, scale=downscale_factor)
                fmt = record.format.upper()
                ext = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"
                dest = out_root / pp_tag / f"{record.image_id}{ext}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                scaled.save(dest, format=fmt)
                sha = compute_sha256(dest)
                try:
                    rel_path = str(dest.relative_to(base_dir))
                except ValueError:
                    rel_path = str(dest)

                generated.append(
                    record.model_copy(
                        update={
                            "image_id": f"{record.image_id}_{pp_tag}",
                            "sha256": sha,
                            "size": scaled.size,
                            "file_path": rel_path,
                            "postprocess": pp_tag,
                        }
                    )
                )

    return generated


def merge_manifests(manifests: Sequence[DatasetManifest]) -> DatasetManifest:
    """Merge multiple manifests, deduplicating by `image_id` while preserving order."""
    seen: set[str] = set()
    merged: list[ManifestRecord] = []
    for manifest in manifests:
        for record in manifest.records:
            if record.image_id in seen:
                continue
            seen.add(record.image_id)
            merged.append(record)
    return DatasetManifest(records=merged)
