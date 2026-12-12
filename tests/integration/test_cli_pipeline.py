"""End-to-end integration test for split -> extract -> precheck -> evaluate -> predict CLI."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tracer.cli.main import main
from tracer.common.image_prep import compute_sha256
from tracer.common.manifest import DatasetManifest, ManifestRecord, save_manifest


class CliPipelineIntegrationTests(unittest.TestCase):
    """Exercise the CLI workflow on synthetic PNG images on disk."""

    def test_end_to_end_cli_workflow(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            img_dir.mkdir()

            records: list[ManifestRecord] = []
            y_coords, x_coords = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
            grid_wave = 0.08 * np.cos(2.0 * np.pi * x_coords / 8.0)

            for idx in range(10):
                fam = f"fam_{idx:016d}"
                # Real image
                real_arr = np.clip(rng.normal(0.5, 0.1, size=(64, 64, 3)), 0.0, 1.0)
                real_path = img_dir / f"real_{idx}.png"
                Image.fromarray((real_arr * 255).astype(np.uint8)).save(real_path)
                records.append(
                    ManifestRecord(
                        image_id=f"real_{idx}",
                        sha256=compute_sha256(real_path),
                        label_class="real",
                        parent_image_id=fam,
                        camera_model="CamB" if idx >= 8 else "CamA",
                        generator="camera",
                        size=(64, 64),
                        format="PNG",
                        file_path=f"images/real_{idx}.png",
                    )
                )

                # Laundered image (with faint 1/8 periodic grid)
                laund_arr = np.clip(
                    rng.normal(0.5, 0.05, size=(64, 64, 3)) + grid_wave[..., None],
                    0.0,
                    1.0,
                )
                laund_path = img_dir / f"laund_{idx}.png"
                Image.fromarray((laund_arr * 255).astype(np.uint8)).save(laund_path)
                records.append(
                    ManifestRecord(
                        image_id=f"laund_{idx}",
                        sha256=compute_sha256(laund_path),
                        label_class="laundered",
                        parent_image_id=fam,
                        camera_model="CamB" if idx >= 8 else "CamA",
                        generator="sd15_vae",
                        strength=0.0,
                        size=(64, 64),
                        format="PNG",
                        file_path=f"images/laund_{idx}.png",
                    )
                )

                # Fully synthetic image
                synth_arr = np.clip(
                    rng.normal(0.5, 0.05, size=(64, 64, 3)) + grid_wave[..., None],
                    0.0,
                    1.0,
                )
                synth_path = img_dir / f"synth_{idx}.png"
                Image.fromarray((synth_arr * 255).astype(np.uint8)).save(synth_path)
                records.append(
                    ManifestRecord(
                        image_id=f"synth_{idx}",
                        sha256=compute_sha256(synth_path),
                        label_class="synthetic",
                        parent_image_id=f"synth_fam_{idx:016d}",
                        generator="sd15",
                        size=(64, 64),
                        format="PNG",
                        file_path=f"images/synth_{idx}.png",
                    )
                )

            raw_manifest = root / "raw_manifest.jsonl"
            split_manifest = root / "split_manifest.jsonl"
            features_csv = root / "features.csv"
            report_csv = root / "ablation.csv"
            model_path = root / "fusion.joblib"
            save_manifest(DatasetManifest(records=records), raw_manifest)

            # 1. Split via CLI
            self.assertEqual(
                main(
                    [
                        "split",
                        "--manifest",
                        str(raw_manifest),
                        "--out",
                        str(split_manifest),
                        "--config",
                        "configs/detection/default.yaml",
                    ]
                ),
                0,
            )
            self.assertTrue(split_manifest.exists())

            # 2. Extract spectral features via CLI (skipping GPU base/echo)
            self.assertEqual(
                main(
                    [
                        "extract",
                        "--manifest",
                        str(split_manifest),
                        "--out",
                        str(features_csv),
                        "--config",
                        "configs/detection/default.yaml",
                        "--skip-base",
                        "--skip-echo",
                    ]
                ),
                0,
            )
            self.assertTrue(features_csv.exists())

            # Inject synthetic base_stage1/base_stage2/echo_mean_abs columns to test full downstream CLI
            df = pd.read_csv(features_csv)
            df["base_stage1"] = np.where(df["class"] == "real", -1.5, 1.5)
            df["base_stage2"] = np.where(df["class"] == "laundered", 1.2, -1.2)
            df["echo_mean_abs"] = np.where(df["class"] == "real", 0.09, 0.01)
            df.to_csv(features_csv, index=False)

            # 3. Precheck via CLI
            self.assertEqual(
                main(
                    [
                        "precheck",
                        "--manifest",
                        str(split_manifest),
                        "--features",
                        str(features_csv),
                    ]
                ),
                0,
            )

            # 4. Evaluate ablation + save fitted fusion detector via CLI
            self.assertEqual(
                main(
                    [
                        "evaluate",
                        "--features",
                        str(features_csv),
                        "--out",
                        str(report_csv),
                        "--model-out",
                        str(model_path),
                        "--config",
                        "configs/detection/default.yaml",
                    ]
                ),
                0,
            )
            self.assertTrue(report_csv.exists())
            self.assertTrue(model_path.exists())
            report_df = pd.read_csv(report_csv)
            self.assertEqual(sorted(report_df["row"].unique().tolist()), [0, 1, 2, 3, 4])

            # 5. Single-image spectral extraction via CLI predict (without GPU models)
            self.assertEqual(
                main(
                    [
                        "predict",
                        "--image",
                        str(img_dir / "real_0.png"),
                        "--skip-base",
                        "--skip-echo",
                    ]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
