"""Spectral feature extraction from high-pass 2D FFT residuals (Section 5.1.4)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True, slots=True)
class SpectralResult:
    """Extracted spectral feature vector and explainable radial/grid summaries."""

    features: dict[str, float]
    radial_profile: list[float]
    grid_peak_ratios: dict[str, float]


def _to_grayscale_float(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert an image or array to a 2D float32 array scaled to [0, 1]."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        return arr

    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            # ITU-R BT.601 luminance weights
            arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}.")
    if arr.max() > 1.5:
        arr = arr / 255.0
    return arr


def _center_crop_no_resize(arr: np.ndarray, max_size: int | None) -> np.ndarray:
    """Optionally take a centered crop without ever resizing."""
    if max_size is None:
        return arr
    height, width = arr.shape
    target_h = min(height, max_size)
    target_w = min(width, max_size)
    top = (height - target_h) // 2
    left = (width - target_w) // 2
    return arr[top : top + target_h, left : left + target_w]


def high_pass_residual(gray: np.ndarray) -> np.ndarray:
    """Compute a 3x3 Laplacian high-pass residual to suppress low-frequency content."""
    if gray.shape[0] < 8 or gray.shape[1] < 8:
        raise ValueError(f"Image too small for spectral residual: {gray.shape}")
    padded = np.pad(gray, pad_width=1, mode="reflect")
    center = padded[1:-1, 1:-1]
    residual = (
        4.0 * center
        - padded[:-2, 1:-1]
        - padded[2:, 1:-1]
        - padded[1:-1, :-2]
        - padded[1:-1, 2:]
    )
    return residual - float(np.mean(residual))


def _axis_peak_ratio(
    log_power: np.ndarray,
    *,
    axis: str,
    harmonic_k: int,
    peak_radius: int = 1,
    neighbor_radius: int = 6,
) -> float:
    """Measure power at +/- (k / 8) along one axis relative to neighbor median."""
    height, width = log_power.shape
    cy, cx = height // 2, width // 2
    dim = width if axis == "x" else height
    center_idx = cx if axis == "x" else cy

    offsets = [-round(harmonic_k * dim / 8.0)]
    if harmonic_k < 4:
        offsets.append(round(harmonic_k * dim / 8.0))

    scores: list[float] = []
    for offset in offsets:
        target = center_idx + offset
        if target < 0 or target >= dim:
            continue

        if axis == "x":
            y0, y1 = max(0, cy - peak_radius), min(height, cy + peak_radius + 1)
            x0, x1 = max(0, target - peak_radius), min(width, target + peak_radius + 1)
            ny0, ny1 = max(0, cy - neighbor_radius), min(height, cy + neighbor_radius + 1)
            nx0, nx1 = max(0, target - neighbor_radius), min(width, target + neighbor_radius + 1)
        else:
            y0, y1 = max(0, target - peak_radius), min(height, target + peak_radius + 1)
            x0, x1 = max(0, cx - peak_radius), min(width, cx + peak_radius + 1)
            ny0, ny1 = max(0, target - neighbor_radius), min(height, target + neighbor_radius + 1)
            nx0, nx1 = max(0, cx - neighbor_radius), min(width, cx + neighbor_radius + 1)

        peak_val = float(np.max(log_power[y0:y1, x0:x1]))

        patch = log_power[ny0:ny1, nx0:nx1].copy()
        mask = np.ones(patch.shape, dtype=bool)
        mask[(y0 - ny0) : (y1 - ny0), (x0 - nx0) : (x1 - nx0)] = False
        neighbors = patch[mask]
        if neighbors.size == 0:
            continue
        baseline = float(np.median(neighbors))
        scores.append(peak_val - baseline)

    return float(np.mean(scores)) if scores else 0.0


def extract_spectral_features(
    image: Image.Image | np.ndarray,
    *,
    crop_size: int | None = 512,
    num_radial_bins: int = 16,
    use_hann_window: bool = True,
) -> SpectralResult:
    """Extract 16 radial bins + 1/8-grid axis peak ratios from the 2D FFT spectrum."""
    gray = _center_crop_no_resize(_to_grayscale_float(image), crop_size)
    residual = high_pass_residual(gray)

    if use_hann_window:
        win_y = np.hanning(residual.shape[0]).astype(np.float32)
        win_x = np.hanning(residual.shape[1]).astype(np.float32)
        residual = residual * np.outer(win_y, win_x)

    spectrum = np.fft.fftshift(np.fft.fft2(residual))
    magnitude = np.abs(spectrum)
    log_power = np.log1p(magnitude * magnitude)

    # Radial frequency coordinates in cycles/pixel normalized to Nyquist (0.5 -> 1.0)
    fy = np.fft.fftshift(np.fft.fftfreq(residual.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(residual.shape[1]))
    grid_y, grid_x = np.meshgrid(fy, fx, indexing="ij")
    radius = np.sqrt(grid_x * grid_x + grid_y * grid_y) / 0.5

    bin_edges = np.linspace(0.0, 1.0, num_radial_bins + 1)
    radial_profile: list[float] = []
    features: dict[str, float] = {}

    for idx in range(num_radial_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == num_radial_bins - 1:
            mask = (radius >= low) & (radius <= high)
        else:
            mask = (radius >= low) & (radius < high)
        mean_val = float(np.mean(log_power[mask])) if np.any(mask) else 0.0
        radial_profile.append(mean_val)
        features[f"spectral_radial_{idx:02d}"] = mean_val

    grid_peak_ratios: dict[str, float] = {}
    for axis in ("x", "y"):
        for harmonic_k in (1, 2, 3, 4):
            key = f"spectral_axis_{axis}_peak_{harmonic_k}_8"
            val = _axis_peak_ratio(log_power, axis=axis, harmonic_k=harmonic_k)
            features[key] = val
            grid_peak_ratios[key] = val

    peak_vals = list(grid_peak_ratios.values())
    features["spectral_grid8_mean_peak"] = float(np.mean(peak_vals))
    features["spectral_grid8_max_peak"] = float(np.max(peak_vals))

    half = num_radial_bins // 2
    low_band = float(np.mean(radial_profile[:half])) if half > 0 else 0.0
    high_band = float(np.mean(radial_profile[half:])) if half < num_radial_bins else 0.0
    features["spectral_high_low_diff"] = high_band - low_band

    return SpectralResult(
        features=features,
        radial_profile=radial_profile,
        grid_peak_ratios=grid_peak_ratios,
    )
