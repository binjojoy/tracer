"""Calibrated logistic regression fusion and two-stage decision rule (Section 5.1.5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

AblationMode = Literal[
    "row0_raw_base",
    "row1_base_calibrated",
    "row2_base_echo",
    "row3_base_spectral",
    "row4_base_echo_spectral",
]

VerdictLabel = Literal["Real", "Laundered", "Fully synthetic", "Needs review"]


def _sigmoid(values: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(values, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def select_feature_names(
    available_columns: Sequence[str],
    mode: AblationMode,
    *,
    base_col: str,
    echo_prefix: str = "echo_",
    spectral_prefix: str = "spectral_",
) -> list[str]:
    """Select ordered feature columns corresponding to an ablation row."""
    if base_col not in available_columns:
        raise KeyError(f"Base score column {base_col!r} not found in feature columns.")

    cols = [base_col]
    include_echo = mode in ("row2_base_echo", "row4_base_echo_spectral")
    include_spectral = mode in ("row3_base_spectral", "row4_base_echo_spectral")

    if include_echo:
        echo_cols = sorted(c for c in available_columns if c.startswith(echo_prefix))
        if not echo_cols:
            raise ValueError(f"Ablation mode {mode!r} requires columns prefixed {echo_prefix!r}.")
        cols.extend(echo_cols)

    if include_spectral:
        spectral_cols = sorted(c for c in available_columns if c.startswith(spectral_prefix))
        if not spectral_cols:
            raise ValueError(
                f"Ablation mode {mode!r} requires columns prefixed {spectral_prefix!r}."
            )
        cols.extend(spectral_cols)

    return cols


def rows_to_matrix(
    rows: Sequence[Mapping[str, float]], feature_names: Sequence[str]
) -> np.ndarray:
    """Convert sequence of feature dicts into a 2D float64 matrix."""
    return np.asarray(
        [[float(row[name]) for name in feature_names] for row in rows],
        dtype=np.float64,
    )


class StageFusionModel:
    """Single-stage predictor supporting raw base scores or L2-regularized logistic fusion."""

    def __init__(
        self,
        feature_names: Sequence[str],
        *,
        is_raw_passthrough: bool = False,
        raw_is_logit: bool = False,
        c_reg: float = 1.0,
        seed: int = 42,
    ) -> None:
        if not feature_names:
            raise ValueError("feature_names must not be empty.")
        self.feature_names = list(feature_names)
        self.is_raw_passthrough = is_raw_passthrough
        self.raw_is_logit = raw_is_logit
        self.c_reg = c_reg
        self.seed = seed
        self._pipeline: Pipeline | None = None

    def fit(self, rows: Sequence[Mapping[str, float]], y: Sequence[int]) -> StageFusionModel:
        """Fit standardized L2 logistic regression on the fusion split."""
        if self.is_raw_passthrough:
            return self

        x_mat = rows_to_matrix(rows, self.feature_names)
        y_arr = np.asarray(y, dtype=np.int64)
        if np.unique(y_arr).size < 2:
            raise ValueError("Fusion fitting requires both negative (0) and positive (1) labels.")

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        C=self.c_reg,
                        max_iter=1000,
                        random_state=self.seed,
                    ),
                ),
            ]
        )
        pipeline.fit(x_mat, y_arr)
        self._pipeline = pipeline
        return self

    def predict_proba(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        """Predict positive-class probabilities for each feature mapping."""
        x_mat = rows_to_matrix(rows, self.feature_names)
        if self.is_raw_passthrough:
            raw = x_mat[:, 0]
            return _sigmoid(raw) if self.raw_is_logit else np.clip(raw, 0.0, 1.0)

        if self._pipeline is None:
            raise RuntimeError("StageFusionModel must be fitted before calling predict_proba.")
        return self._pipeline.predict_proba(x_mat)[:, 1]

    def coefficients(self) -> dict[str, float]:
        """Return standardized logistic regression coefficients per feature."""
        if self.is_raw_passthrough or self._pipeline is None:
            return {self.feature_names[0]: 1.0}
        logreg: LogisticRegression = self._pipeline.named_steps["logreg"]
        coefs = logreg.coef_[0]
        return {name: float(val) for name, val in zip(self.feature_names, coefs)}

    def linear_contributions(self, row: Mapping[str, float]) -> dict[str, float]:
        """Return standardized linear log-odds contribution of each feature for one sample."""
        if self.is_raw_passthrough or self._pipeline is None:
            return {self.feature_names[0]: float(row[self.feature_names[0]])}
        scaler: StandardScaler = self._pipeline.named_steps["scaler"]
        logreg: LogisticRegression = self._pipeline.named_steps["logreg"]
        x_vec = rows_to_matrix([row], self.feature_names)
        z_vec = scaler.transform(x_vec)[0]
        contribs = z_vec * logreg.coef_[0]
        return {name: float(val) for name, val in zip(self.feature_names, contribs)}


@dataclass(frozen=True, slots=True)
class DecisionThresholds:
    """Two-stage decision thresholds from Section 5.1.5."""

    tau_lo: float = 0.35
    tau_hi: float = 0.65
    stage2_threshold: float = 0.50
    disagreement_threshold: float = 0.50

    def __post_init__(self) -> None:
        if not 0.0 <= self.tau_lo <= self.tau_hi <= 1.0:
            raise ValueError(
                f"Thresholds must satisfy 0 <= tau_lo <= tau_hi <= 1, "
                f"got ({self.tau_lo}, {self.tau_hi})."
            )
        if not 0.0 <= self.stage2_threshold <= 1.0:
            raise ValueError("stage2_threshold must be in [0, 1].")
        if self.disagreement_threshold <= 0.0:
            raise ValueError("disagreement_threshold must be positive.")


@dataclass(frozen=True, slots=True)
class DetectionVerdict:
    """Explainable per-image prediction following Section 4.3 & 5.1.5."""

    label: VerdictLabel
    confidence: float
    stage1_prob: float
    stage2_prob: float | None
    stage2_label: Literal["Laundered", "Fully synthetic"] | None
    uncertain: bool
    needs_review: bool
    branch_probs: dict[str, float] = field(default_factory=dict)
    evidence_contributions: dict[str, float] = field(default_factory=dict)


class EchoFusedDetector:
    """Two-stage echo-fused detector combining Base, Echo, and Spectral evidence."""

    def __init__(
        self,
        *,
        mode: AblationMode = "row4_base_echo_spectral",
        stage1_base_col: str = "base_stage1",
        stage2_base_col: str = "base_stage2",
        c_reg: float = 1.0,
        seed: int = 42,
        raw_is_logit: bool = False,
        thresholds: DecisionThresholds | None = None,
    ) -> None:
        self.mode = mode
        self.stage1_base_col = stage1_base_col
        self.stage2_base_col = stage2_base_col
        self.c_reg = c_reg
        self.seed = seed
        self.raw_is_logit = raw_is_logit
        self.thresholds = thresholds or DecisionThresholds()

        self.stage1_model: StageFusionModel | None = None
        self.stage2_model: StageFusionModel | None = None
        self._branch_models: dict[str, StageFusionModel] = {}

    def fit(
        self,
        fusion_rows: Sequence[Mapping[str, float]],
        y_stage1: Sequence[int],
        *,
        stage2_mask: Sequence[bool] | None = None,
        y_stage2: Sequence[int] | None = None,
    ) -> EchoFusedDetector:
        """Fit Stage 1, Stage 2, and diagnostic branch models on the fusion split."""
        if not fusion_rows:
            raise ValueError("fusion_rows must not be empty.")
        available_cols = sorted(fusion_rows[0].keys())
        is_raw = self.mode == "row0_raw_base"

        s1_cols = select_feature_names(available_cols, self.mode, base_col=self.stage1_base_col)
        self.stage1_model = StageFusionModel(
            s1_cols,
            is_raw_passthrough=is_raw,
            raw_is_logit=self.raw_is_logit,
            c_reg=self.c_reg,
            seed=self.seed,
        ).fit(fusion_rows, y_stage1)

        if stage2_mask is not None and y_stage2 is not None:
            s2_rows = [row for row, keep in zip(fusion_rows, stage2_mask) if keep]
            s2_targets = [target for target, keep in zip(y_stage2, stage2_mask) if keep]
            if s2_rows:
                s2_cols = select_feature_names(
                    available_cols, self.mode, base_col=self.stage2_base_col
                )
                self.stage2_model = StageFusionModel(
                    s2_cols,
                    is_raw_passthrough=is_raw,
                    raw_is_logit=self.raw_is_logit,
                    c_reg=self.c_reg,
                    seed=self.seed,
                ).fit(s2_rows, s2_targets)

        # Fit single-branch Stage 1 diagnostic models to detect strong evidence disagreement
        self._branch_models = {}
        branch_groups = {
            "base": [self.stage1_base_col],
            "echo": sorted(c for c in s1_cols if c.startswith("echo_")),
            "spectral": sorted(c for c in s1_cols if c.startswith("spectral_")),
        }
        for branch_name, cols in branch_groups.items():
            if not cols:
                continue
            model = StageFusionModel(
                cols,
                is_raw_passthrough=(branch_name == "base" and is_raw),
                raw_is_logit=self.raw_is_logit,
                c_reg=self.c_reg,
                seed=self.seed,
            ).fit(fusion_rows, y_stage1)
            self._branch_models[branch_name] = model

        return self

    def predict_one(self, row: Mapping[str, float]) -> DetectionVerdict:
        """Apply the 6-step two-stage decision rule to one feature vector."""
        if self.stage1_model is None:
            raise RuntimeError("EchoFusedDetector must be fitted before calling predict_one.")

        p1 = float(self.stage1_model.predict_proba([row])[0])
        branch_probs = {
            name: float(model.predict_proba([row])[0])
            for name, model in self._branch_models.items()
        }

        disagreement = 0.0
        if len(branch_probs) >= 2:
            probs = list(branch_probs.values())
            disagreement = max(probs) - min(probs)
        needs_review = disagreement >= self.thresholds.disagreement_threshold

        uncertain = False
        stage2_prob: float | None = None
        stage2_label: Literal["Laundered", "Fully synthetic"] | None = None

        if p1 < self.thresholds.tau_lo and not needs_review:
            label: VerdictLabel = "Real"
            confidence = 1.0 - p1
        else:
            uncertain = self.thresholds.tau_lo <= p1 <= self.thresholds.tau_hi
            if self.stage2_model is not None:
                stage2_prob = float(self.stage2_model.predict_proba([row])[0])
                stage2_label = (
                    "Laundered"
                    if stage2_prob >= self.thresholds.stage2_threshold
                    else "Fully synthetic"
                )
                confidence = max(stage2_prob, 1.0 - stage2_prob)
            else:
                stage2_label = "Laundered"
                confidence = p1

            if needs_review:
                label = "Needs review"
            elif p1 < self.thresholds.tau_lo:
                label = "Real"
                confidence = 1.0 - p1
            else:
                label = stage2_label

        return DetectionVerdict(
            label=label,
            confidence=float(confidence),
            stage1_prob=p1,
            stage2_prob=stage2_prob,
            stage2_label=stage2_label,
            uncertain=uncertain,
            needs_review=needs_review,
            branch_probs=branch_probs,
            evidence_contributions=self.stage1_model.linear_contributions(row),
        )
