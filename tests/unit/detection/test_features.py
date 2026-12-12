"""Unit tests for spectral and echo feature extractors."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from tracer.detection.echo import select_probe_vae_guess, summarize_echo_residual
from tracer.detection.spectral import extract_spectral_features


class SpectralTests(unittest.TestCase):
    """Verify high-pass FFT radial profile and 1/8-grid peak extraction."""

    def test_extracts_16_radial_bins_and_8_grid_peaks(self) -> None:
        rng = np.random.default_rng(1)
        img = Image.fromarray((rng.uniform(0.2, 0.8, size=(128, 128, 3)) * 255).astype(np.uint8))
        res = extract_spectral_features(img, crop_size=128)
        self.assertEqual(len(res.radial_profile), 16)
        self.assertEqual(len(res.grid_peak_ratios), 8)
        self.assertEqual(len(res.features), 27)

    def test_detects_injected_period_8_grid_signal(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.normal(0.5, 0.05, size=(128, 128)).astype(np.float32)

        y_idx, x_idx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
        periodic = base + 0.12 * np.cos(2.0 * np.pi * x_idx / 8.0) + 0.12 * np.cos(
            2.0 * np.pi * y_idx / 8.0
        )

        clean_res = extract_spectral_features(np.clip(base, 0.0, 1.0), crop_size=128)
        grid_res = extract_spectral_features(np.clip(periodic, 0.0, 1.0), crop_size=128)

        self.assertGreater(
            grid_res.features["spectral_axis_x_peak_1_8"],
            clean_res.features["spectral_axis_x_peak_1_8"] + 0.5,
        )
        self.assertGreater(
            grid_res.features["spectral_axis_y_peak_1_8"],
            clean_res.features["spectral_axis_y_peak_1_8"] + 0.5,
        )


class EchoTests(unittest.TestCase):
    """Verify residual statistics and probe VAE selection."""

    def test_summarize_echo_residual_distinguishes_small_vs_large_error(self) -> None:
        rng = np.random.default_rng(11)
        crop = rng.uniform(0.1, 0.9, size=(64, 64, 3)).astype(np.float32)

        laundered_recon = np.clip(crop + rng.normal(0.0, 0.005, size=crop.shape), 0.0, 1.0)
        real_recon = np.clip(crop + rng.normal(0.0, 0.08, size=crop.shape), 0.0, 1.0)

        laund_stats = summarize_echo_residual([crop], [laundered_recon], lpips_scores=[0.02])
        real_stats = summarize_echo_residual([crop], [real_recon], lpips_scores=[0.25])

        self.assertLess(laund_stats["echo_mean_abs"], real_stats["echo_mean_abs"])
        self.assertLess(laund_stats["echo_p90_abs"], real_stats["echo_p90_abs"])
        self.assertEqual(laund_stats["echo_lpips_mean"], 0.02)
        self.assertIn("echo_smooth_abs", laund_stats)
        self.assertIn("echo_textured_abs", laund_stats)

    def test_select_probe_vae_guess_picks_lowest_error(self) -> None:
        guess = select_probe_vae_guess({"sd15_vae": 0.012, "sd21_vae": 0.031})
        self.assertEqual(guess, "sd15_vae")
        self.assertIsNone(select_probe_vae_guess({}))


if __name__ == "__main__":
    unittest.main()
