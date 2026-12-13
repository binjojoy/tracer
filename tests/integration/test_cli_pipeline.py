"""End-to-end integration test for prepare -> split -> extract -> precheck -> evaluate -> predict."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tracer.cli.main import main
from tracer.common.image_prep import compute_sha256
from tracer.common.manifest import DatasetManifest, ManifestRecord, load_manifest, save_manifest


class CliPipelineIntegrationTests(unittest.TestCase):
    """Exercise the CLI workflow on synthetic PNG images on disk."""

    def test_end_to_end_cli_workflow(self) -> None:
        rng = np.random.default_rng(123)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_real_dir = root / "raw_real"
            raw_real_dir.mkdir()
            img_dir = root / "images"
            img_dir.mkdir()

            for idx in range(10):
                real_arr = np.clip(rng.normal(0.5, 0.1, size=(67, 69, 3)), 0.0, 1.0)
                Image.fromarray((real_arr * 255).astype(np.uint8)).save(
                    raw_real_dir / f"cam_{idx}.png"
                )

            real_only_manifest = root / "real_manifest.jsonl"
            self.assertEqual(
                main(
                    [
                        "prepare",
                        "--real-dir",
                        str(raw_real_dir),
                        "--real-out-dir",
                        str(root / "prepared_real"),
                        "--contributor",
                        "tester",
                        "--out",
                        str(real_only_manifest),
                        "--root-dir",
                        str(root),
                    ]
                ),
                0,
            )
            real_records = load_manifest(real_only_manifest).records
            self.assertEqual(len(real_records), 10)

            y_coords, x_coords = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
            grid_wave = 0.08 * np.cos(2.0 * np.pi * x_coords / 8.0)

            derived_records: list[ManifestRecord] = []
            for idx, real_rec in enumerate(real_records):
                fam = real_rec.parent_image_id

                # Laundered variant sharing the prepared real photo's parent_image_id
                laund_arr = np.clip(
                    rng.normal(0.5, 0.05, size=(64, 64, 3)) + grid_wave[..., None],
                    0.0,
                    1.0,
                )
                laund_path = img_dir / f"laund_{idx}.png"
                Image.fromarray((laund_arr * 255).astype(np.uint8)).save(laund_path)
                derived_records.append(
                    ManifestRecord(
                        image_id=f"laund_{idx}",
                        sha256=compute_sha256(laund_path),
                        label_class="laundered",
                        parent_image_id=fam,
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
                derived_records.append(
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

            extra_manifest = root / "extra_manifest.jsonl"
            merged_manifest = root / "raw_manifest.jsonl"
            split_manifest = root / "split_manifest.jsonl"
            features_csv = root / "features.csv"
            report_csv = root / "ablation.csv"
            model_path = root / "fusion.joblib"
            save_manifest(DatasetManifest(records=derived_records), extra_manifest)

            # 1. Merge prepared real + laundered/synthetic manifests via CLI
            self.assertEqual(
                main(
                    [
                        "prepare",
                        "--extra-manifest",
                        str(real_only_manifest),
                        "--extra-manifest",
                        str(extra_manifest),
                        "--out",
                        str(merged_manifest),
                        "--root-dir",
                        str(root),
                    ]
                ),
                0,
            )
            self.assertTrue(merged_manifest.exists())

            # 2. Split via CLI
            self.assertEqual(
                main(
                    [
                        "split",
                        "--manifest",
                        str(merged_manifest),
                        "--out",
                        str(split_manifest),
                        "--config",
                        "configs/detection/default.yaml",
                    ]
                ),
                0,
            )
            self.assertTrue(split_manifest.exists())

            # 3. Extract spectral features via CLI (skipping GPU base/echo)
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

            # 4. Precheck via CLI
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

            # 5. Evaluate ablation (Stage 1 + Stage 2 + Markdown report) + save fitted detector
            fast_cfg = root / "fast_eval.yaml"
            fast_cfg.write_text("evaluation:\n  n_boot: 25\n  seed: 42\n", encoding="utf-8")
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
                        str(fast_cfg),
                    ]
                ),
                0,
            )
            self.assertTrue(report_csv.exists())
            self.assertTrue(report_csv.with_suffix(".md").exists())
            self.assertTrue(model_path.exists())
            report_df = pd.read_csv(report_csv)
            self.assertEqual(sorted(report_df["row"].unique().tolist()), [0, 1, 2, 3, 4])
            self.assertEqual(sorted(report_df["stage"].unique().tolist()), ["stage1", "stage2"])

            # 6. Single-image spectral extraction via CLI predict (without GPU models)
            sample_img = root / str(real_records[0].file_path)
            self.assertEqual(
                main(
                    [
                        "predict",
                        "--image",
                        str(sample_img),
                        "--skip-base",
                        "--skip-echo",
                    ]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
