"""Frozen-VAE Echo probe runner (Section 5.1.3)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import torch
from PIL import Image

from tracer.detection.echo import (
    EchoResult,
    select_probe_vae_guess,
    summarize_echo_residual,
)


class VAEBackend(Protocol):
    """Minimal protocol for a frozen VAE capable of encoding and decoding crops."""

    def reconstruct_batch(self, crops_01: np.ndarray) -> np.ndarray:
        """Reconstruct a float32 batch (N, H, W, 3) in [0, 1] via latent mean."""


def _load_rgb_uint8(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Load an image source as an RGB uint8 array without resizing."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as handle:
            return np.asarray(handle.convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected 2D or 3-channel image array, got shape {arr.shape}.")

    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if float(np.max(arr)) <= 1.5 else 1.0
        return np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
    return arr.astype(np.uint8, copy=False)


def extract_fixed_crops(
    image: Image.Image | np.ndarray | str | Path,
    *,
    num_crops: int = 8,
    crop_size: int = 512,
    seed: int = 21,
) -> list[np.ndarray]:
    """Extract fixed-size crops aligned to multiples of 8 without resizing."""
    if num_crops <= 0:
        raise ValueError(f"num_crops must be positive, got {num_crops}.")
    if crop_size < 8 or crop_size % 8 != 0:
        raise ValueError(f"crop_size must be a multiple of 8 >= 8, got {crop_size}.")

    arr = _load_rgb_uint8(image)
    height, width = arr.shape[:2]
    eff_h = (min(height, crop_size) // 8) * 8
    eff_w = (min(width, crop_size) // 8) * 8
    if eff_h < 8 or eff_w < 8:
        raise ValueError(
            f"Image dimensions {(width, height)} are too small for 8x-aligned VAE crops."
        )

    max_top = height - eff_h
    max_left = width - eff_w
    if max_top == 0 and max_left == 0:
        return [arr[:eff_h, :eff_w]]

    rng = random.Random(seed)
    crops: list[np.ndarray] = []
    for _ in range(num_crops):
        top = rng.randint(0, max_top) if max_top > 0 else 0
        left = rng.randint(0, max_left) if max_left > 0 else 0
        crops.append(arr[top : top + eff_h, left : left + eff_w])
    return crops


@dataclass(frozen=True, slots=True)
class VAEProbeConfig:
    """Configuration for loading a frozen Hugging Face / Diffusers AutoencoderKL."""

    name: str
    model_id: str
    subfolder: str | None = None
    revision: str | None = None
    device: str = "cuda:0"
    precision: str = "fp16"
    batch_size: int = 4


class DiffusersVAEProbe:
    """Frozen Diffusers AutoencoderKL probe computing latent-mean reconstructions."""

    def __init__(
        self,
        config: VAEProbeConfig,
        *,
        vae_model: Any | None = None,
    ) -> None:
        self.config = config
        self.device = (
            torch.device(config.device)
            if torch.cuda.is_available() and config.device.startswith("cuda")
            else torch.device("cpu")
        )
        use_fp16 = config.precision.lower() == "fp16" and self.device.type == "cuda"
        self.dtype = torch.float16 if use_fp16 else torch.float32

        if vae_model is not None:
            self.vae = vae_model.to(device=self.device, dtype=self.dtype).eval()
        else:
            try:
                from diffusers import AutoencoderKL
            except ImportError as exc:
                raise ImportError(
                    "diffusers is required for DiffusersVAEProbe. "
                    "Install it with: pip install 'tracer[vision]' (or pip install diffusers)."
                ) from exc

            load_kwargs: dict[str, Any] = {"torch_dtype": self.dtype}
            if config.subfolder:
                load_kwargs["subfolder"] = config.subfolder
            if config.revision:
                load_kwargs["revision"] = config.revision

            self.vae = (
                AutoencoderKL.from_pretrained(config.model_id, **load_kwargs)
                .to(self.device)
                .eval()
            )

        for param in self.vae.parameters():
            param.requires_grad_(False)

    def reconstruct_batch(self, crops_01: np.ndarray) -> np.ndarray:
        """Encode via latent mean and decode a float32 batch (N, H, W, 3) in [0, 1]."""
        if crops_01.ndim != 4 or crops_01.shape[-1] != 3:
            raise ValueError(f"Expected batch shape (N, H, W, 3), got {crops_01.shape}.")

        tensor_nchw = (
            torch.from_numpy(np.ascontiguousarray(crops_01))
            .permute(0, 3, 1, 2)
            .to(dtype=self.dtype)
        )
        # AutoencoderKL expects inputs in [-1, 1]
        tensor_norm = tensor_nchw.mul(2.0).sub(1.0)
        scaling = float(getattr(getattr(self.vae, "config", None), "scaling_factor", 0.18215))

        recons: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, tensor_norm.shape[0], self.config.batch_size):
                batch = tensor_norm[start : start + self.config.batch_size].to(self.device)
                posterior = self.vae.encode(batch).latent_dist
                latents = posterior.mean * scaling
                decoded = self.vae.decode(latents / scaling).sample
                decoded_01 = decoded.clamp(-1.0, 1.0).add(1.0).mul(0.5)
                recons.append(decoded_01.permute(0, 2, 3, 1).float().cpu().numpy())

        return np.concatenate(recons, axis=0)


class EchoExtractor:
    """Extract Section 5.1.3 echo features using one primary probe VAE and optional extras."""

    def __init__(
        self,
        probes: Mapping[str, VAEBackend],
        *,
        primary_probe: str | None = None,
        num_crops: int = 8,
        crop_size: int = 512,
        seed: int = 21,
        use_lpips: bool = False,
        lpips_net: str = "alex",
        lpips_model: Any | None = None,
    ) -> None:
        if not probes:
            raise ValueError("probes mapping must contain at least one probe VAE.")
        self.probes = dict(probes)
        self.primary_probe = primary_probe or next(iter(self.probes))
        if self.primary_probe not in self.probes:
            raise KeyError(f"primary_probe {self.primary_probe!r} not found in probes.")
        self.num_crops = num_crops
        self.crop_size = crop_size
        self.seed = seed

        self._lpips = lpips_model
        if use_lpips and self._lpips is None:
            try:
                import lpips
            except ImportError as exc:
                raise ImportError(
                    "lpips is required when use_lpips=True. "
                    "Install it with: pip install 'tracer[vision]' (or pip install lpips)."
                ) from exc
            self._lpips = lpips.LPIPS(net=lpips_net).eval()

    def _compute_lpips(self, crops_01: np.ndarray, recon_01: np.ndarray) -> list[float] | None:
        """Compute per-crop LPIPS scores if an LPIPS model is configured."""
        if self._lpips is None:
            return None

        x_t = torch.from_numpy(crops_01).permute(0, 3, 1, 2).float().mul(2.0).sub(1.0)
        y_t = torch.from_numpy(recon_01).permute(0, 3, 1, 2).float().mul(2.0).sub(1.0)
        with torch.inference_mode():
            distances = self._lpips(x_t, y_t).reshape(-1).detach().cpu().numpy()
        return [float(val) for val in distances]

    def extract(self, image: Image.Image | np.ndarray | str | Path) -> EchoResult:
        """Run frozen-VAE reconstruction(s) on fixed crops and summarize residual stats."""
        crops_uint8 = extract_fixed_crops(
            image,
            num_crops=self.num_crops,
            crop_size=self.crop_size,
            seed=self.seed,
        )
        crops_01 = np.stack([c.astype(np.float32) / 255.0 for c in crops_uint8], axis=0)

        probe_errors: dict[str, float] = {}
        features: dict[str, float] = {}

        for probe_name, probe in self.probes.items():
            recon_01 = probe.reconstruct_batch(crops_01)
            lpips_scores = (
                self._compute_lpips(crops_01, recon_01)
                if probe_name == self.primary_probe
                else None
            )
            stats = summarize_echo_residual(
                list(crops_01),
                list(recon_01),
                lpips_scores=lpips_scores,
                prefix="echo" if probe_name == self.primary_probe else f"echo_{probe_name}",
            )
            mean_key = (
                "echo_mean_abs"
                if probe_name == self.primary_probe
                else f"echo_{probe_name}_mean_abs"
            )
            probe_errors[probe_name] = stats[mean_key]
            features.update(stats)

        return EchoResult(
            features=features,
            probe_vae_guess=select_probe_vae_guess(probe_errors),
        )
