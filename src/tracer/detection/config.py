"""YAML configuration schema and loader for the detection pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from tracer.common.splitting import SplitConfig
from tracer.detection.echo_probe import VAEProbeConfig
from tracer.detection.fusion import AblationMode, DecisionThresholds


class SplittingSettings(BaseModel):
    """Dataset split configuration."""

    train_ratio: float = 0.6
    fusion_ratio: float = 0.2
    test_ratio: float = 0.2
    protocol: Literal["A", "B"] = "A"
    held_out_generators: list[str] = Field(default_factory=lambda: ["sdxl"])
    held_out_strengths: list[float] = Field(default_factory=lambda: [0.05, 0.20])
    stress_strengths: list[float] = Field(default_factory=lambda: [0.30, 0.50])
    held_out_cameras: list[str] = Field(default_factory=list)
    held_out_contributors: list[str] = Field(default_factory=list)
    seed: int = 42

    def to_split_config(self) -> SplitConfig:
        """Convert to immutable `SplitConfig`."""
        return SplitConfig(
            train_ratio=self.train_ratio,
            fusion_ratio=self.fusion_ratio,
            test_ratio=self.test_ratio,
            protocol=self.protocol,
            held_out_generators=tuple(self.held_out_generators),
            held_out_strengths=tuple(self.held_out_strengths),
            stress_strengths=tuple(self.stress_strengths),
            held_out_cameras=tuple(self.held_out_cameras),
            held_out_contributors=tuple(self.held_out_contributors),
            seed=self.seed,
        )


class BaseDetectorSettings(BaseModel):
    """Two-stage EfficientNet-B4 base detector settings."""

    stage1_checkpoint: str = "checkpoints/synth_vs_real.pth"
    stage2_checkpoint: str = "checkpoints/fully-synth_vs_laundered.pth"
    num_patches: int = 800
    m_top: int = 600
    patch_size: int = 96
    batch_size: int = 200
    device: str = "cuda:0"
    seed: int = 21


class EchoProbeItem(BaseModel):
    """Single probe VAE entry."""

    name: str
    model_id: str
    subfolder: str | None = None
    revision: str | None = None
    device: str = "cuda:0"
    precision: str = "fp16"
    batch_size: int = 4

    def to_probe_config(self) -> VAEProbeConfig:
        """Convert to `VAEProbeConfig`."""
        return VAEProbeConfig(
            name=self.name,
            model_id=self.model_id,
            subfolder=self.subfolder,
            revision=self.revision,
            device=self.device,
            precision=self.precision,
            batch_size=self.batch_size,
        )


class EchoSettings(BaseModel):
    """Frozen-VAE echo feature extraction settings."""

    num_crops: int = 8
    crop_size: int = 512
    seed: int = 21
    use_lpips: bool = False
    primary_probe: str = "sd15_vae"
    probes: list[EchoProbeItem] = Field(
        default_factory=lambda: [
            EchoProbeItem(name="sd15_vae", model_id="stabilityai/sd-vae-ft-mse")
        ]
    )


class SpectralSettings(BaseModel):
    """Spectral FFT feature extraction settings."""

    crop_size: int | None = 512
    num_radial_bins: int = 16
    use_hann_window: bool = True


class FusionSettings(BaseModel):
    """Logistic regression fusion and decision threshold settings."""

    mode: AblationMode = "row4_base_echo_spectral"
    c_reg: float = 1.0
    raw_is_logit: bool = True
    tau_lo: float = 0.35
    tau_hi: float = 0.65
    stage2_threshold: float = 0.50
    disagreement_threshold: float = 0.50

    def to_thresholds(self) -> DecisionThresholds:
        """Convert to `DecisionThresholds`."""
        return DecisionThresholds(
            tau_lo=self.tau_lo,
            tau_hi=self.tau_hi,
            stage2_threshold=self.stage2_threshold,
            disagreement_threshold=self.disagreement_threshold,
        )


class EvaluationSettings(BaseModel):
    """Evaluation and bootstrap settings."""

    n_boot: int = 500
    seed: int = 42


class DetectionConfig(BaseModel):
    """Top-level configuration for the detection pipeline."""

    splitting: SplittingSettings = Field(default_factory=SplittingSettings)
    base_detector: BaseDetectorSettings = Field(default_factory=BaseDetectorSettings)
    echo: EchoSettings = Field(default_factory=EchoSettings)
    spectral: SpectralSettings = Field(default_factory=SpectralSettings)
    fusion: FusionSettings = Field(default_factory=FusionSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)


def load_detection_config(path: str | Path | None = None) -> DetectionConfig:
    """Load `DetectionConfig` from YAML, or return defaults when `path` is None."""
    if path is None:
        return DetectionConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return DetectionConfig.model_validate(raw)
