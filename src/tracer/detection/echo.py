"""Echo reconstruction-residual feature helpers (Section 5.1.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True, slots=True)
class EchoResult:
    """Summary statistics from one or more frozen-VAE reconstruction residuals."""

    features: dict[str, float]
    probe_vae_guess: str | None = None


def _to_rgb_float(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert an image or array to float32 in [0, 1] with shape (H, W, C)."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def _local_gradient_magnitude(arr: np.ndarray) -> np.ndarray:
    """Compute simple finite-difference gradient magnitude to separate smooth vs textured pixels."""
    gray = np.mean(arr, axis=-1)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return gx + gy


def summarize_echo_residual(
    original_crops: Sequence[Image.Image | np.ndarray],
    reconstructed_crops: Sequence[Image.Image | np.ndarray],
    *,
    lpips_scores: Sequence[float] | None = None,
    prefix: str = "echo",
) -> dict[str, float]:
    """Summarize residual `r = x - x_hat` across crops (mean, median, p90, smooth/textured, LPIPS)."""
    if not original_crops or len(original_crops) != len(reconstructed_crops):
        raise ValueError("original_crops and reconstructed_crops must be non-empty and equal length.")
    if lpips_scores is not None and len(lpips_scores) != len(original_crops):
        raise ValueError("lpips_scores length must match original_crops length.")

    all_abs: list[np.ndarray] = []
    smooth_vals: list[np.ndarray] = []
    textured_vals: list[np.ndarray] = []

    for orig, recon in zip(original_crops, reconstructed_crops):
        x = _to_rgb_float(orig)
        x_hat = _to_rgb_float(recon)
        if x.shape != x_hat.shape:
            raise ValueError(f"Crop shape mismatch: {x.shape} vs {x_hat.shape}")

        abs_err = np.mean(np.abs(x - x_hat), axis=-1)
        grad = _local_gradient_magnitude(x)
        grad_thresh = float(np.median(grad))

        all_abs.append(abs_err.ravel())
        smooth_mask = grad <= grad_thresh
        textured_mask = grad > grad_thresh
        if np.any(smooth_mask):
            smooth_vals.append(abs_err[smooth_mask])
        if np.any(textured_mask):
            textured_vals.append(abs_err[textured_mask])

    flat_abs = np.concatenate(all_abs)
    smooth_flat = np.concatenate(smooth_vals) if smooth_vals else flat_abs
    textured_flat = np.concatenate(textured_vals) if textured_vals else flat_abs

    smooth_mean = float(np.mean(smooth_flat))
    textured_mean = float(np.mean(textured_flat))

    summary: dict[str, float] = {
        f"{prefix}_mean_abs": float(np.mean(flat_abs)),
        f"{prefix}_median_abs": float(np.median(flat_abs)),
        f"{prefix}_p90_abs": float(np.percentile(flat_abs, 90)),
        f"{prefix}_std_abs": float(np.std(flat_abs)),
        f"{prefix}_smooth_abs": smooth_mean,
        f"{prefix}_textured_abs": textured_mean,
        f"{prefix}_textured_smooth_ratio": textured_mean / max(smooth_mean, 1e-6),
    }

    if lpips_scores is not None:
        lp = np.asarray(lpips_scores, dtype=np.float64)
        summary[f"{prefix}_lpips_mean"] = float(np.mean(lp))
        summary[f"{prefix}_lpips_min"] = float(np.min(lp))

    return summary


def select_probe_vae_guess(probe_errors: Mapping[str, float]) -> str | None:
    """Return the probe VAE name with the lowest reconstruction error."""
    if not probe_errors:
        return None
    return min(probe_errors.items(), key=lambda item: item[1])[0]
