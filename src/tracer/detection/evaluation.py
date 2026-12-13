"""Evaluation metrics, cluster bootstrap CIs, pre-check gate, and ablation suite (Section 5.2)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from tracer.common.manifest import ManifestRecord
from tracer.detection.fusion import (
    AblationMode,
    StageFusionModel,
    select_feature_names,
)

ALL_ABLATION_MODES: tuple[AblationMode, ...] = (
    "row0_raw_base",
    "row1_base_calibrated",
    "row2_base_echo",
    "row3_base_spectral",
    "row4_base_echo_spectral",
)


@dataclass(frozen=True, slots=True)
class BinaryMetrics:
    """Standard binary evaluation metrics required by Section 5.2."""

    auc: float
    balanced_acc_fixed: float
    balanced_acc_best: float
    best_threshold: float
    tpr_at_1pct_fpr: float
    ece: float
    n_samples: int


def compute_ece(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if y_t.size == 0:
        raise ValueError("Cannot compute ECE on empty arrays.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(y_t.size)

    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        if not np.any(mask):
            continue
        acc = float(np.mean(y_t[mask]))
        conf = float(np.mean(y_p[mask]))
        ece += (float(np.sum(mask)) / total) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    fixed_threshold: float = 0.5,
    ece_bins: int = 10,
) -> BinaryMetrics:
    """Compute AUC, balanced accuracy (fixed and best), TPR@1%FPR, and ECE."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if y_t.size != y_p.size or y_t.size == 0:
        raise ValueError("y_true and y_prob must be non-empty and equal length.")
    if np.unique(y_t).size < 2:
        raise ValueError("Binary metrics require both positive and negative examples.")

    auc = float(roc_auc_score(y_t, y_p))
    bal_fixed = float(balanced_accuracy_score(y_t, (y_p >= fixed_threshold).astype(np.int64)))

    fpr, tpr, thresholds = roc_curve(y_t, y_p)
    bal_scores = 0.5 * (tpr + (1.0 - fpr))
    best_idx = int(np.argmax(bal_scores))
    bal_best = float(bal_scores[best_idx])
    best_thresh = float(np.clip(thresholds[best_idx], 0.0, 1.0))

    valid_1pct = tpr[fpr <= 0.01]
    tpr_at_1pct = float(np.max(valid_1pct)) if valid_1pct.size > 0 else 0.0
    ece = compute_ece(y_t, y_p, n_bins=ece_bins)

    return BinaryMetrics(
        auc=auc,
        balanced_acc_fixed=bal_fixed,
        balanced_acc_best=bal_best,
        best_threshold=best_thresh,
        tpr_at_1pct_fpr=tpr_at_1pct,
        ece=ece,
        n_samples=int(y_t.size),
    )


def _fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC AUC via Mann-Whitney U statistic with average tie handling."""
    pos_mask = y_true == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(y_true.size - n_pos)
    ranks = rankdata(y_score, method="average")
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def bootstrap_auc_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    group_ids: Sequence[str] | None = None,
    n_boot: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and confidence interval for ROC AUC via cluster bootstrap over source images."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if y_t.size != y_p.size or y_t.size == 0:
        raise ValueError("y_true and y_prob must be non-empty and equal length.")
    if group_ids is not None and len(group_ids) != y_t.size:
        raise ValueError("group_ids length must match y_true length.")

    rng = np.random.default_rng(seed)
    if group_ids is None:
        clusters = [np.array([idx], dtype=np.int64) for idx in range(y_t.size)]
    else:
        grouped: dict[str, list[int]] = defaultdict(list)
        for idx, gid in enumerate(group_ids):
            grouped[gid].append(idx)
        clusters = [np.asarray(idxs, dtype=np.int64) for idxs in grouped.values()]

    n_clusters = len(clusters)
    aucs: list[float] = []
    for _ in range(n_boot):
        sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
        sample_idx = np.concatenate([clusters[c] for c in sampled_clusters])
        draw_y = y_t[sample_idx]
        n_pos = int(np.sum(draw_y == 1))
        if n_pos == 0 or n_pos == draw_y.size:
            continue
        aucs.append(_fast_roc_auc(draw_y, y_p[sample_idx]))

    if not aucs:
        raise ValueError("Bootstrap failed to produce any two-class resamples.")

    alpha = 0.5 * (1.0 - ci)
    low = float(np.quantile(aucs, alpha))
    high = float(np.quantile(aucs, 1.0 - alpha))
    return (float(np.mean(aucs)), low, high)


@dataclass(frozen=True, slots=True)
class PrecheckReport:
    """Result of the one-day pre-check gating Echo and Spectral branches (Section 5.2)."""

    echo_aucs: dict[str, float]
    spectral_jpeg_confound_auc: float | None
    build_echo: bool
    build_spectral: bool
    notes: list[str] = field(default_factory=list)


def _pairwise_auc(
    records: Sequence[ManifestRecord],
    scores_by_id: Mapping[str, float],
    *,
    neg_class: str,
    pos_class: str,
    postprocess_filter: str,
    higher_is_pos: bool,
) -> float | None:
    """Compute ROC AUC between two classes within a given postprocess subset."""
    y_true: list[int] = []
    y_score: list[float] = []
    for record in records:
        pp = (record.postprocess or "clean").lower()
        if pp != postprocess_filter.lower():
            continue
        if record.image_id not in scores_by_id:
            continue
        if record.label_class == neg_class:
            y_true.append(0)
        elif record.label_class == pos_class:
            y_true.append(1)
        else:
            continue
        raw = float(scores_by_id[record.image_id])
        y_score.append(raw if higher_is_pos else -raw)

    if len(set(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_score))


def evaluate_precheck(
    records: Sequence[ManifestRecord],
    echo_scores_by_id: Mapping[str, float],
    *,
    spectral_features_by_id: Mapping[str, Mapping[str, float]] | None = None,
    higher_echo_is_synthetic: bool = False,
    clean_auc_threshold: float = 0.95,
    jpeg_auc_threshold: float = 0.85,
    jpeg_confound_max_auc: float = 0.85,
    seed: int = 42,
) -> PrecheckReport:
    """Run Section 5.2 one-day pre-check for Echo signal and Spectral JPEG confound."""
    echo_aucs: dict[str, float] = {}
    pairs = (
        ("real_vs_laundered", "real", "laundered"),
        ("real_vs_synthetic", "real", "synthetic"),
        ("laundered_vs_synthetic", "laundered", "synthetic"),
    )
    conditions = ("clean", "jpeg_90", "downscale_0.5")

    for cond in conditions:
        for pair_name, neg_cls, pos_cls in pairs:
            auc = _pairwise_auc(
                records,
                echo_scores_by_id,
                neg_class=neg_cls,
                pos_class=pos_cls,
                postprocess_filter=cond,
                higher_is_pos=higher_echo_is_synthetic,
            )
            if auc is not None:
                echo_aucs[f"{cond}:{pair_name}"] = auc

    notes: list[str] = []
    clean_rl = echo_aucs.get("clean:real_vs_laundered")
    jpeg_rl = echo_aucs.get("jpeg_90:real_vs_laundered")

    build_echo = clean_rl is not None and clean_rl >= clean_auc_threshold
    if clean_rl is None:
        notes.append("Missing clean real-vs-laundered pairs for Echo pre-check.")
    elif clean_rl < clean_auc_threshold:
        notes.append(
            f"Clean real-vs-laundered Echo AUC {clean_rl:.3f} < {clean_auc_threshold:.2f}."
        )
    if jpeg_rl is not None and jpeg_rl < jpeg_auc_threshold:
        build_echo = False
        notes.append(
            f"JPEG-90 real-vs-laundered Echo AUC {jpeg_rl:.3f} < {jpeg_auc_threshold:.2f}."
        )

    spectral_jpeg_auc: float | None = None
    build_spectral = False
    if build_echo and spectral_features_by_id:
        clean_real_rows: list[Mapping[str, float]] = []
        jpeg_real_rows: list[Mapping[str, float]] = []
        for record in records:
            if record.label_class != "real" or record.image_id not in spectral_features_by_id:
                continue
            pp = (record.postprocess or "clean").lower()
            if pp == "clean":
                clean_real_rows.append(spectral_features_by_id[record.image_id])
            elif pp in ("jpeg_90", "jpeg_resave"):
                jpeg_real_rows.append(spectral_features_by_id[record.image_id])

        if len(clean_real_rows) >= 4 and len(jpeg_real_rows) >= 4:
            all_rows = clean_real_rows + jpeg_real_rows
            labels = np.array(
                [0] * len(clean_real_rows) + [1] * len(jpeg_real_rows), dtype=np.int64
            )
            feat_names = sorted(all_rows[0].keys())
            n_splits = min(5, len(clean_real_rows), len(jpeg_real_rows))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            oof_probs = np.zeros(len(all_rows), dtype=np.float64)
            for train_idx, val_idx in cv.split(np.zeros(len(all_rows)), labels):
                model = StageFusionModel(feat_names, seed=seed).fit(
                    [all_rows[i] for i in train_idx],
                    [int(labels[i]) for i in train_idx],
                )
                oof_probs[val_idx] = model.predict_proba([all_rows[i] for i in val_idx])
            spectral_jpeg_auc = float(roc_auc_score(labels, oof_probs))
            build_spectral = spectral_jpeg_auc <= jpeg_confound_max_auc
            if not build_spectral:
                notes.append(
                    f"Spectral features strongly separate clean vs JPEG real photos "
                    f"(AUC={spectral_jpeg_auc:.3f} > {jpeg_confound_max_auc:.2f}); "
                    "risk of detecting JPEG blocks instead of laundering."
                )
        else:
            build_spectral = True
            notes.append("Insufficient JPEG-only real controls to run confound AUC; check manually.")
    elif not build_echo:
        notes.append("Spectral branch skipped because Echo pre-check did not pass.")

    return PrecheckReport(
        echo_aucs=echo_aucs,
        spectral_jpeg_confound_auc=spectral_jpeg_auc,
        build_echo=build_echo,
        build_spectral=build_spectral,
        notes=notes,
    )


@dataclass(frozen=True, slots=True)
class AblationRowResult:
    """Evaluation summary for one ablation row on a named test slice."""

    row_index: int
    mode: AblationMode
    condition: str
    stage: str
    metrics: BinaryMetrics
    auc_ci_low: float | None = None
    auc_ci_high: float | None = None


def run_ablation_suite(
    fusion_rows: Sequence[Mapping[str, float]],
    fusion_y: Sequence[int],
    test_slices: Mapping[str, tuple[Sequence[Mapping[str, float]], Sequence[int], Sequence[str] | None]],
    *,
    base_col: str,
    stage_name: str = "stage1",
    modes: Sequence[AblationMode] = ALL_ABLATION_MODES,
    raw_is_logit: bool = False,
    c_reg: float = 1.0,
    seed: int = 42,
    n_boot: int = 200,
) -> list[AblationRowResult]:
    """Fit each ablation row on the fusion split and evaluate across test conditions."""
    if not fusion_rows:
        raise ValueError("fusion_rows must not be empty.")
    available_cols = sorted(fusion_rows[0].keys())
    results: list[AblationRowResult] = []

    for row_idx, mode in enumerate(modes):
        feat_names = select_feature_names(available_cols, mode, base_col=base_col)
        model = StageFusionModel(
            feat_names,
            is_raw_passthrough=(mode == "row0_raw_base"),
            raw_is_logit=raw_is_logit,
            c_reg=c_reg,
            seed=seed,
        ).fit(fusion_rows, fusion_y)

        for cond_name, (test_rows, test_y, group_ids) in test_slices.items():
            probs = model.predict_proba(test_rows)
            metrics = compute_binary_metrics(test_y, probs)
            ci_low: float | None = None
            ci_high: float | None = None
            if n_boot > 0:
                _, ci_low, ci_high = bootstrap_auc_ci(
                    test_y, probs, group_ids=group_ids, n_boot=n_boot, seed=seed
                )
            results.append(
                AblationRowResult(
                    row_index=row_idx,
                    mode=mode,
                    condition=cond_name,
                    stage=stage_name,
                    metrics=metrics,
                    auc_ci_low=ci_low,
                    auc_ci_high=ci_high,
                )
            )

    return results


def ablation_to_dataframe(results: Sequence[AblationRowResult]) -> pd.DataFrame:
    """Convert ablation results into a tabular DataFrame for reporting."""
    rows = []
    for item in results:
        rows.append(
            {
                "row": item.row_index,
                "mode": item.mode,
                "stage": item.stage,
                "condition": item.condition,
                "n_samples": item.metrics.n_samples,
                "auc": item.metrics.auc,
                "auc_ci_low": item.auc_ci_low,
                "auc_ci_high": item.auc_ci_high,
                "bal_acc_fixed": item.metrics.balanced_acc_fixed,
                "bal_acc_best": item.metrics.balanced_acc_best,
                "best_threshold": item.metrics.best_threshold,
                "tpr_at_1pct_fpr": item.metrics.tpr_at_1pct_fpr,
                "ece": item.metrics.ece,
            }
        )
    return pd.DataFrame(rows)
