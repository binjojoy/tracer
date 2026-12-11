"""Echo-fused detection modules (base detector, echo, spectral, fusion, evaluation)."""

from __future__ import annotations

from tracer.detection.echo import EchoResult, select_probe_vae_guess, summarize_echo_residual
from tracer.detection.echo_probe import (
    DiffusersVAEProbe,
    EchoExtractor,
    VAEBackend,
    VAEProbeConfig,
    extract_fixed_crops,
)
from tracer.detection.evaluation import (
    ALL_ABLATION_MODES,
    AblationRowResult,
    BinaryMetrics,
    PrecheckReport,
    ablation_to_dataframe,
    bootstrap_auc_ci,
    compute_binary_metrics,
    compute_ece,
    evaluate_precheck,
    run_ablation_suite,
)
from tracer.detection.fusion import (
    AblationMode,
    DecisionThresholds,
    DetectionVerdict,
    EchoFusedDetector,
    StageFusionModel,
    VerdictLabel,
    select_feature_names,
)
from tracer.detection.spectral import (
    SpectralResult,
    extract_spectral_features,
    high_pass_residual,
)

__all__ = [
    "ALL_ABLATION_MODES",
    "AblationMode",
    "AblationRowResult",
    "BinaryMetrics",
    "DecisionThresholds",
    "DetectionVerdict",
    "DiffusersVAEProbe",
    "EchoExtractor",
    "EchoFusedDetector",
    "EchoResult",
    "PrecheckReport",
    "SpectralResult",
    "StageFusionModel",
    "VAEBackend",
    "VAEProbeConfig",
    "VerdictLabel",
    "ablation_to_dataframe",
    "bootstrap_auc_ci",
    "compute_binary_metrics",
    "compute_ece",
    "evaluate_precheck",
    "extract_fixed_crops",
    "extract_spectral_features",
    "high_pass_residual",
    "run_ablation_suite",
    "select_feature_names",
    "select_probe_vae_guess",
    "summarize_echo_residual",
]
