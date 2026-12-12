"""Unit tests for fusion model, decision rule, pre-check, and ablation suite."""

from __future__ import annotations

import unittest

import numpy as np

from tracer.common.manifest import ManifestRecord
from tracer.detection.evaluation import (
    ablation_to_dataframe,
    bootstrap_auc_ci,
    compute_binary_metrics,
    evaluate_precheck,
    run_ablation_suite,
)
from tracer.detection.fusion import DecisionThresholds, EchoFusedDetector


def _synthetic_feature_dataset(
    n_per_class: int = 30, seed: int = 42
) -> tuple[list[dict[str, float]], list[int], list[bool], list[int], list[str]]:
    """Build synthetic 3-class feature vectors (real, laundered, synthetic)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float]] = []
    y1: list[int] = []
    s2_mask: list[bool] = []
    y2: list[int] = []
    groups: list[str] = []

    for idx in range(n_per_class):
        # Real
        rows.append(
            {
                "base_stage1": float(rng.uniform(0.05, 0.35)),
                "base_stage2": float(rng.uniform(0.3, 0.7)),
                "echo_mean_abs": float(rng.uniform(0.06, 0.12)),
                "spectral_grid8_mean_peak": float(rng.uniform(-0.1, 0.2)),
            }
        )
        y1.append(0)
        s2_mask.append(False)
        y2.append(0)
        groups.append(f"fam_{idx}")

        # Laundered (Stage 1 positive, Stage 2 positive)
        rows.append(
            {
                "base_stage1": float(rng.uniform(0.60, 0.92)),
                "base_stage2": float(rng.uniform(0.65, 0.95)),
                "echo_mean_abs": float(rng.uniform(0.005, 0.025)),
                "spectral_grid8_mean_peak": float(rng.uniform(0.8, 1.5)),
            }
        )
        y1.append(1)
        s2_mask.append(True)
        y2.append(1)
        groups.append(f"fam_{idx}")

        # Fully synthetic (Stage 1 positive, Stage 2 negative)
        rows.append(
            {
                "base_stage1": float(rng.uniform(0.70, 0.98)),
                "base_stage2": float(rng.uniform(0.05, 0.35)),
                "echo_mean_abs": float(rng.uniform(0.005, 0.025)),
                "spectral_grid8_mean_peak": float(rng.uniform(0.9, 1.6)),
            }
        )
        y1.append(1)
        s2_mask.append(True)
        y2.append(0)
        groups.append(f"synth_{idx}")

    return rows, y1, s2_mask, y2, groups


class FusionAndEvalTests(unittest.TestCase):
    """Verify 6-step decision rule, metrics, pre-check, and 5-row ablation suite."""

    def test_decision_rule_thresholds_and_disagreement(self) -> None:
        rows, y1, s2_mask, y2, _ = _synthetic_feature_dataset(n_per_class=25, seed=9)
        detector = EchoFusedDetector(
            mode="row4_base_echo_spectral",
            thresholds=DecisionThresholds(
                tau_lo=0.35, tau_hi=0.65, stage2_threshold=0.5, disagreement_threshold=0.45
            ),
        ).fit(rows, y1, stage2_mask=s2_mask, y_stage2=y2)

        real_verdict = detector.predict_one(
            {
                "base_stage1": 0.10,
                "base_stage2": 0.50,
                "echo_mean_abs": 0.10,
                "spectral_grid8_mean_peak": 0.0,
            }
        )
        self.assertEqual(real_verdict.label, "Real")
        self.assertIsNone(real_verdict.stage2_prob)
        self.assertFalse(real_verdict.needs_review)

        laund_verdict = detector.predict_one(
            {
                "base_stage1": 0.90,
                "base_stage2": 0.90,
                "echo_mean_abs": 0.01,
                "spectral_grid8_mean_peak": 1.3,
            }
        )
        self.assertEqual(laund_verdict.label, "Laundered")
        self.assertIsNotNone(laund_verdict.stage2_prob)

        # Conflicting branches: base says real (0.05), echo+spectral say synthetic
        conflict_verdict = detector.predict_one(
            {
                "base_stage1": 0.02,
                "base_stage2": 0.85,
                "echo_mean_abs": 0.005,
                "spectral_grid8_mean_peak": 1.6,
            }
        )
        self.assertTrue(conflict_verdict.needs_review)
        self.assertEqual(conflict_verdict.label, "Needs review")

    def test_binary_metrics_and_cluster_bootstrap(self) -> None:
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_prob = [0.1, 0.2, 0.25, 0.3, 0.7, 0.8, 0.85, 0.95]
        groups = ["g1", "g2", "g3", "g4", "g1", "g2", "g3", "g4"]

        metrics = compute_binary_metrics(y_true, y_prob)
        self.assertEqual(metrics.auc, 1.0)
        self.assertEqual(metrics.balanced_acc_fixed, 1.0)
        self.assertEqual(metrics.tpr_at_1pct_fpr, 1.0)
        self.assertGreaterEqual(metrics.ece, 0.0)

        mean_auc, low, high = bootstrap_auc_ci(y_true, y_prob, group_ids=groups, n_boot=50)
        self.assertEqual(mean_auc, 1.0)
        self.assertLessEqual(low, high)

    def test_precheck_passes_clean_echo_and_catches_jpeg_confound(self) -> None:
        rng = np.random.default_rng(3)
        records: list[ManifestRecord] = []
        echo_scores: dict[str, float] = {}
        spectral_rows: dict[str, dict[str, float]] = {}

        for idx in range(20):
            # Clean real + JPEG-90 real
            for pp, err_base, spec_peak in (
                ("clean", 0.09, 0.0),
                ("jpeg_90", 0.08, 2.5),
            ):
                rid = f"real_{pp}_{idx}"
                records.append(
                    ManifestRecord(
                        image_id=rid,
                        sha256=f"{idx:064x}",
                        label_class="real",
                        parent_image_id=f"fam_{idx}",
                        size=(512, 512),
                        format="PNG",
                        postprocess=pp,
                    )
                )
                echo_scores[rid] = float(err_base + rng.uniform(0.0, 0.01))
                spectral_rows[rid] = {"spectral_grid8_mean_peak": spec_peak + float(rng.normal(0, 0.05))}

            # Clean laundered + JPEG-90 laundered
            for pp, err_base in (("clean", 0.01), ("jpeg_90", 0.015)):
                lid = f"laund_{pp}_{idx}"
                records.append(
                    ManifestRecord(
                        image_id=lid,
                        sha256=f"{idx + 100:064x}",
                        label_class="laundered",
                        parent_image_id=f"fam_{idx}",
                        strength=0.0,
                        size=(512, 512),
                        format="PNG",
                        postprocess=pp,
                    )
                )
                echo_scores[lid] = float(err_base + rng.uniform(0.0, 0.01))
                spectral_rows[lid] = {"spectral_grid8_mean_peak": 1.2}

        report = evaluate_precheck(records, echo_scores, spectral_features_by_id=spectral_rows)
        self.assertTrue(report.build_echo)
        self.assertFalse(report.build_spectral)
        self.assertIsNotNone(report.spectral_jpeg_confound_auc)
        self.assertGreater(report.spectral_jpeg_confound_auc or 0.0, 0.9)

    def test_ablation_suite_produces_all_five_rows(self) -> None:
        fusion_rows, fusion_y1, _, _, _ = _synthetic_feature_dataset(n_per_class=20, seed=1)
        test_rows, test_y1, _, _, test_groups = _synthetic_feature_dataset(n_per_class=15, seed=2)

        results = run_ablation_suite(
            fusion_rows,
            fusion_y1,
            {"clean": (test_rows, test_y1, test_groups)},
            base_col="base_stage1",
            n_boot=30,
        )
        df = ablation_to_dataframe(results)
        self.assertEqual(len(df), 5)
        self.assertEqual(list(df["row"]), [0, 1, 2, 3, 4])
        self.assertGreater(float(df.loc[df["row"] == 4, "auc"].iloc[0]), 0.95)


if __name__ == "__main__":
    unittest.main()
