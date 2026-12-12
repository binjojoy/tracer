"""Dataset manifest schema, serialization, and LaunderLab adapter utilities."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ImageClass = Literal["real", "laundered", "synthetic"]
SplitName = Literal["train", "fusion", "test"]


def make_family_id(sha256_hex: str) -> str:
    """Create a deterministic family ID matching LaunderLab's `fam_<sha256[:16]>` convention."""
    cleaned = sha256_hex.strip().lower()
    if len(cleaned) < 16:
        raise ValueError("sha256_hex must be at least 16 hex characters.")
    return f"fam_{cleaned[:16]}"


def _parse_size(value: Any) -> tuple[int, int]:
    """Parse `(width, height)` from a tuple, list, or `'WxH'` string."""
    if isinstance(value, str):
        parts = value.lower().replace(" ", "").split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid size string: {value!r}")
        width, height = int(parts[0]), int(parts[1])
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        width, height = int(value[0]), int(value[1])
    else:
        raise ValueError(f"Unsupported size value: {value!r}")

    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {(width, height)}")
    return (width, height)


class ManifestRecord(BaseModel):
    """Single image entry following Section 5.1.1 of the echo-fused detection spec."""

    model_config = ConfigDict(populate_by_name=True, str_strip_whitespace=True)

    image_id: str = Field(..., min_length=1)
    sha256: str = Field(..., min_length=16)
    label_class: ImageClass = Field(..., alias="class")
    parent_image_id: str = Field(..., min_length=1)
    contributor: str | None = None
    camera_model: str | None = None
    source_url: str | None = None
    licence: str | None = None
    generator: str | None = None
    vae_name: str | None = None
    strength: float | None = Field(default=None, ge=0.0, le=1.0)
    denoising_steps: int | None = Field(default=None, ge=0)
    precision: str | None = None
    latent_mode: str | None = None
    seed: int | None = None
    size: tuple[int, int]
    format: str = Field(..., min_length=1)
    split: SplitName | None = None
    creation_time: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Optional operational metadata
    file_path: str | None = None
    postprocess: str | None = None

    @field_validator("sha256")
    @classmethod
    def _normalize_sha256(cls, value: str) -> str:
        return value.lower()

    @field_validator("format")
    @classmethod
    def _normalize_format(cls, value: str) -> str:
        return value.upper()

    @field_validator("size", mode="before")
    @classmethod
    def _validate_size(cls, value: Any) -> tuple[int, int]:
        return _parse_size(value)

    def to_flat_dict(self) -> dict[str, Any]:
        """Serialize to a JSON/CSV-friendly dict using the `'class'` field name."""
        data = self.model_dump(by_alias=True, mode="json")
        data["size"] = f"{self.size[0]}x{self.size[1]}"
        return data


class DatasetManifest(BaseModel):
    """Collection of manifest records with convenience query helpers."""

    records: list[ManifestRecord] = Field(default_factory=list)

    def __len__(self) -> int:
        return len(self.records)

    def by_split(self, split: SplitName) -> list[ManifestRecord]:
        """Return records assigned to a given split."""
        return [record for record in self.records if record.split == split]

    def by_class(self, label_class: ImageClass) -> list[ManifestRecord]:
        """Return records matching a given image class."""
        return [record for record in self.records if record.label_class == label_class]


def from_launderlab_dict(raw: dict[str, Any]) -> ManifestRecord:
    """Adapt a LaunderLab manifest row (which may use `parent_id` or `profile`) into `ManifestRecord`."""
    mapped = dict(raw)
    if "parent_image_id" not in mapped and "parent_id" in mapped:
        mapped["parent_image_id"] = mapped.pop("parent_id")
    if "label_class" not in mapped and "class" not in mapped:
        if mapped.get("strength") is not None:
            mapped["class"] = "laundered"
        elif mapped.get("prompt"):
            mapped["class"] = "synthetic"
        else:
            mapped["class"] = "real"
    if "generator" not in mapped and "profile" in mapped:
        mapped["generator"] = mapped.get("profile")
    if "size" not in mapped and "width" in mapped and "height" in mapped:
        mapped["size"] = (mapped.pop("width"), mapped.pop("height"))
    if "file_path" not in mapped and "output_path" in mapped:
        mapped["file_path"] = mapped.get("output_path")
    return ManifestRecord.model_validate(mapped)


def _clean_csv_row(row: dict[str, str]) -> dict[str, Any]:
    """Convert empty CSV strings to None so optional typed fields validate cleanly."""
    cleaned: dict[str, Any] = {}
    for key, value in row.items():
        if value == "":
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def load_manifest(path: str | Path) -> DatasetManifest:
    """Load a manifest from `.jsonl`, `.json`, or `.csv`."""
    manifest_path = Path(path)
    suffix = manifest_path.suffix.lower()

    if suffix == ".jsonl":
        records = [
            ManifestRecord.model_validate_json(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return DatasetManifest(records=records)

    if suffix == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "records" in payload:
            return DatasetManifest.model_validate(payload)
        if isinstance(payload, list):
            return DatasetManifest(
                records=[ManifestRecord.model_validate(item) for item in payload]
            )
        raise ValueError(f"Unsupported JSON manifest structure in {manifest_path}")

    if suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            records = [
                ManifestRecord.model_validate(_clean_csv_row(row)) for row in reader
            ]
        return DatasetManifest(records=records)

    raise ValueError(f"Unsupported manifest extension: {manifest_path.suffix!r}")


def save_manifest(manifest: DatasetManifest, path: str | Path) -> Path:
    """Save a manifest to `.jsonl`, `.json`, or `.csv`."""
    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = manifest_path.suffix.lower()

    if suffix == ".jsonl":
        lines = [
            json.dumps(record.model_dump(by_alias=True, mode="json"))
            for record in manifest.records
        ]
        content = "\n".join(lines) + ("\n" if lines else "")
        manifest_path.write_text(content, encoding="utf-8")
        return manifest_path

    if suffix == ".json":
        payload = {
            "records": [
                record.model_dump(by_alias=True, mode="json") for record in manifest.records
            ]
        }
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return manifest_path

    if suffix == ".csv":
        fieldnames = [
            "image_id",
            "sha256",
            "class",
            "parent_image_id",
            "contributor",
            "camera_model",
            "source_url",
            "licence",
            "generator",
            "vae_name",
            "strength",
            "denoising_steps",
            "precision",
            "latent_mode",
            "seed",
            "size",
            "format",
            "split",
            "creation_time",
            "file_path",
            "postprocess",
        ]
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in manifest.records:
                writer.writerow(record.to_flat_dict())
        return manifest_path

    raise ValueError(f"Unsupported manifest extension: {manifest_path.suffix!r}")
