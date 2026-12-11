"""Unit tests for the frozen-VAE Echo probe runner."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from tracer.detection.echo_probe import (
    DiffusersVAEProbe,
    EchoExtractor,
    VAEProbeConfig,
    extract_fixed_crops,
)


class _DummyVAE(nn.Module):
    """Minimal AutoencoderKL-compatible mock scaling residual noise by `attenuation`."""

    def __init__(self, attenuation: float) -> None:
        super().__init__()
        self.attenuation = attenuation
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(scaling_factor=0.18215)

    def encode(self, x: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=x * self.attenuation))

    def decode(self, z: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(sample=z)


class _DummyLPIPS:
    """Deterministic LPIPS-like callable returning mean squared difference per crop."""

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return ((x - y) ** 2).mean(dim=(1, 2, 3))


class EchoProbeTests(unittest.TestCase):
    """Verify crop extraction, frozen VAE batching, and multi-probe selection."""

    def test_extract_fixed_crops_preserves_resolution_and_multiple_of_8(self) -> None:
        large = np.random.default_rng(1).integers(0, 255, size=(600, 700, 3), dtype=np.uint8)
        crops = extract_fixed_crops(large, num_crops=8, crop_size=512, seed=21)
        self.assertEqual(len(crops), 8)
        self.assertEqual(crops[0].shape, (512, 512, 3))

        exact_small = np.zeros((128, 144, 3), dtype=np.uint8)
        exact_crops = extract_fixed_crops(exact_small, num_crops=8, crop_size=512, seed=21)
        self.assertEqual(len(exact_crops), 1)
        self.assertEqual(exact_crops[0].shape, (128, 144, 3))

        small = np.zeros((133, 149, 3), dtype=np.uint8)
        small_crops = extract_fixed_crops(small, num_crops=8, crop_size=512, seed=21)
        self.assertEqual(len(small_crops), 8)
        self.assertEqual(small_crops[0].shape, (128, 144, 3))

    def test_diffusers_vae_probe_freezes_params_and_reconstructs(self) -> None:
        vae = _DummyVAE(attenuation=0.9)
        probe = DiffusersVAEProbe(
            VAEProbeConfig(name="sd15_vae", model_id="mock/vae", device="cpu", batch_size=2),
            vae_model=vae,
        )
        self.assertFalse(vae.dummy_param.requires_grad)

        batch = np.full((3, 64, 64, 3), 0.75, dtype=np.float32)
        recon = probe.reconstruct_batch(batch)
        self.assertEqual(recon.shape, (3, 64, 64, 3))
        # 0.75 -> 0.5 in [-1, 1] -> * 0.9 = 0.45 -> back to [0, 1] = 0.725
        self.assertTrue(np.allclose(recon, 0.725, atol=1e-4))

    def test_echo_extractor_runs_multiple_probes_and_picks_closest_vae(self) -> None:
        probe_sd15 = DiffusersVAEProbe(
            VAEProbeConfig(name="sd15_vae", model_id="mock/sd15", device="cpu"),
            vae_model=_DummyVAE(attenuation=0.98),
        )
        probe_sd21 = DiffusersVAEProbe(
            VAEProbeConfig(name="sd21_vae", model_id="mock/sd21", device="cpu"),
            vae_model=_DummyVAE(attenuation=0.70),
        )

        extractor = EchoExtractor(
            probes={"sd15_vae": probe_sd15, "sd21_vae": probe_sd21},
            primary_probe="sd15_vae",
            num_crops=4,
            crop_size=64,
            use_lpips=True,
            lpips_model=_DummyLPIPS(),
        )
        img = np.random.default_rng(3).integers(20, 235, size=(128, 128, 3), dtype=np.uint8)
        result = extractor.extract(img)

        self.assertEqual(result.probe_vae_guess, "sd15_vae")
        self.assertIn("echo_mean_abs", result.features)
        self.assertIn("echo_lpips_mean", result.features)
        self.assertIn("echo_sd21_vae_mean_abs", result.features)
        self.assertLess(result.features["echo_mean_abs"], result.features["echo_sd21_vae_mean_abs"])


if __name__ == "__main__":
    unittest.main()
