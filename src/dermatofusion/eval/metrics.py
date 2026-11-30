"""Statistical metrics: Sun & Xu fast DeLong test, bootstrap CI, pAUC, and policy gates."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute mid-ranks for DeLong structural components."""
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midrank = 0.5 * (i + j - 1) + 1.0
        midranks[i:j] = midrank
        i = j
    result = np.empty(n, dtype=np.float64)
    result[order] = midranks
    return result


def compute_delong_auc_variance(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute AUROC and DeLong V10 / V01 structural components (Sun & Xu 2014)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    m = len(pos)
    n = len(neg)
    if m == 0 or n == 0:
        raise ValueError("DeLong test requires both positive and negative samples.")

    tx = _compute_midrank(pos)
    ty = _compute_midrank(neg)
    tz = _compute_midrank(np.concatenate([pos, neg]))

    auroc = float((np.sum(tz[:m]) - m * (m + 1) / 2.0) / (m * n))
    v10 = (tz[:m] - tx) / n
    v01 = 1.0 - (tz[m:] - ty) / m
    return auroc, v10, v01


class DeLongResult(BaseModel):
    """Paired DeLong ROC comparison result."""

    auc_a: float
    auc_b: float
    diff: float
    z_stat: float
    p_value: float
    ci95_low: float
    ci95_high: float


def delong_roc_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> DeLongResult:
    """Two-sided paired DeLong test comparing AUROC(scores_a) vs AUROC(scores_b)."""
    auc_a, v10_a, v01_a = compute_delong_auc_variance(y_true, scores_a)
    auc_b, v10_b, v01_b = compute_delong_auc_variance(y_true, scores_b)

    m = len(v10_a)
    n = len(v01_a)
    v10 = np.vstack([v10_a, v10_b])
    v01 = np.vstack([v01_a, v01_b])

    sx = np.cov(v10)
    sy = np.cov(v01)
    cov = sx / m + sy / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    diff = auc_a - auc_b

    if var_diff <= 1e-15:
        z_stat = 0.0
        p_value = 1.0
        se = 0.0
    else:
        se = float(np.sqrt(var_diff))
        z_stat = diff / se
        p_value = float(2.0 * norm.sf(abs(z_stat)))

    return DeLongResult(
        auc_a=auc_a,
        auc_b=auc_b,
        diff=diff,
        z_stat=z_stat,
        p_value=p_value,
        ci95_low=diff - 1.959963984540054 * se,
        ci95_high=diff + 1.959963984540054 * se,
    )


class MetricCI(BaseModel):
    """Point estimate with 95% stratified bootstrap confidence interval."""

    value: float
    ci95_low: float
    ci95_high: float


def bootstrap_metric_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> MetricCI:
    """Compute stratified bootstrap 95% confidence interval preserving class counts."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    point = float(metric_fn(y, s))

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Stratified bootstrap requires both positive and negative samples.")

    rng = np.random.default_rng(seed)
    vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        p_samp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_samp = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_samp, n_samp])
        vals[b] = float(metric_fn(y[idx], s[idx]))

    return MetricCI(
        value=point,
        ci95_low=float(np.percentile(vals, 2.5)),
        ci95_high=float(np.percentile(vals, 97.5)),
    )


def partial_auc_at_min_tpr(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_tpr: float = 0.80,
) -> float:
    """ISIC 2024 partial AUC above min_tpr, scaled to [0, 1 - min_tpr]."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) < 2:
        raise ValueError("partial_auc_at_min_tpr requires both classes.")
    max_fpr = 1.0 - min_tpr
    # roc_auc_score(max_fpr=...) applies McClish standardization to [0.5, 1.0].
    # Convert back to raw partial area above min_tpr (in [0, 1 - min_tpr]).
    # Here we compute exact trapezoidal integration on (1 - TPR) vs FPR or TPR >= min_tpr:
    fpr, tpr, _ = roc_curve(y, s)
    # Integrate (tpr - min_tpr) clipped at 0 over fpr in [0, 1]
    # Note: ISIC 2024 pAUC integrates TPR - min_tpr over FPR where TPR >= min_tpr
    # which equals area_above_min_tpr in [0, 1 - min_tpr].
    mask = tpr >= min_tpr
    if not np.any(mask):
        return 0.0
    # Interpolate exact FPR where TPR crosses min_tpr
    first_idx = int(np.argmax(mask))
    if first_idx == 0:
        fpr_pts = np.concatenate([[0.0], fpr])
        tpr_pts = np.concatenate([[min_tpr], tpr])
    else:
        t0, t1 = tpr[first_idx - 1], tpr[first_idx]
        f0, f1 = fpr[first_idx - 1], fpr[first_idx]
        frac = (min_tpr - t0) / (t1 - t0) if t1 > t0 else 0.0
        f_cross = f0 + frac * (f1 - f0)
        fpr_pts = np.concatenate([[f_cross], fpr[first_idx:]])
        tpr_pts = np.concatenate([[min_tpr], tpr[first_idx:]])
    area = float(np.trapezoid(np.maximum(tpr_pts - min_tpr, 0.0), fpr_pts))
    return float(np.clip(area, 0.0, max_fpr))


def sensitivity_at_specificity(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_specificity: float,
) -> tuple[float, float]:
    """Return (sensitivity, threshold) achieving at least target_specificity."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    fpr, tpr, thresholds = roc_curve(y, s)
    spec = 1.0 - fpr
    valid = np.where(spec >= target_specificity)[0]
    if len(valid) == 0:
        return 0.0, float(np.max(s) + 1e-6)
    best = int(valid[np.argmax(tpr[valid])])
    return float(tpr[best]), float(thresholds[best])


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        acc = float(np.mean(y[mask]))
        conf = float(np.mean(p[mask]))
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute standard AUROC."""
    return float(roc_auc_score(y_true, scores))


class PolicyGateConfig(BaseModel):
    """Policy-as-Code release thresholds loaded from configs/gates/policy_gates.yaml."""

    vision_beats_metadata_min_auroc_gain: float = 0.08
    vision_beats_metadata_max_delong_p: float = 0.01
    vision_only_hard_biopsy_min_auroc: float = 0.80
    malignant_min_sensitivity: float = 0.95
    melanoma_min_sensitivity: float = 0.95
    green_min_npv_prevalence_13pct: float = 0.90
    green_min_specificity: float = 0.20
    ood_non_skin_min_abstention_rate: float = 1.0
    calibration_min_temperature: float = 1.0
    max_onnx_parity_abs_diff: float = 0.0001
    require_zero_license_taint_commercial: bool = True
    require_atomic_failsafe_no_silent_green: bool = True


def load_policy_gate_config(path: Path) -> PolicyGateConfig:
    """Load PolicyGateConfig from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PolicyGateConfig.model_validate(raw)


class GateVerdict(BaseModel):
    """Result of Policy-as-Code release gate evaluation."""

    decision: Literal["PASS", "BLOCK_DEPLOY"]
    failed_checks: list[str] = Field(default_factory=list)


def evaluate_policy_gates(
    snapshot: dict[str, Any],
    policy: PolicyGateConfig,
) -> GateVerdict:
    """Evaluate a candidate model snapshot against all Policy-as-Code clinical & safety floors."""
    failed: list[str] = []

    if (
        float(snapshot.get("auroc_gain_over_metadata", -1.0))
        < policy.vision_beats_metadata_min_auroc_gain
    ):
        failed.append("auroc_gain_over_metadata")
    if float(snapshot.get("delong_p_value", 1.0)) > policy.vision_beats_metadata_max_delong_p:
        failed.append("delong_p_value")
    if (
        float(snapshot.get("vision_only_hard_biopsy_auroc", 0.0))
        < policy.vision_only_hard_biopsy_min_auroc
    ):
        failed.append("vision_only_hard_biopsy_auroc")
    if float(snapshot.get("malignant_sensitivity", 0.0)) < policy.malignant_min_sensitivity:
        failed.append("malignant_sensitivity")
    if float(snapshot.get("melanoma_sensitivity", 0.0)) < policy.melanoma_min_sensitivity:
        failed.append("melanoma_sensitivity")
    if (
        float(snapshot.get("green_npv_prevalence_13pct", 0.0))
        < policy.green_min_npv_prevalence_13pct
    ):
        failed.append("green_npv_prevalence_13pct")
    if float(snapshot.get("green_specificity", 0.0)) < policy.green_min_specificity:
        failed.append("green_specificity")
    if (
        float(snapshot.get("ood_non_skin_abstention_rate", 0.0))
        < policy.ood_non_skin_min_abstention_rate
    ):
        failed.append("ood_non_skin_abstention_rate")
    if float(snapshot.get("calibration_temperature", 0.0)) < policy.calibration_min_temperature:
        failed.append("calibration_temperature")
    if float(snapshot.get("onnx_parity_max_abs_diff", 1.0)) > policy.max_onnx_parity_abs_diff:
        failed.append("onnx_parity_max_abs_diff")

    track_id = str(snapshot.get("track_id", ""))
    is_commercial = track_id.startswith("commercial")
    if policy.require_zero_license_taint_commercial and is_commercial:
        if int(snapshot.get("commercial_license_taint_count", 0)) > 0:
            failed.append("commercial_license_taint_count")

    if policy.require_atomic_failsafe_no_silent_green and not bool(
        snapshot.get("atomic_failsafe_no_silent_green", False)
    ):
        failed.append("atomic_failsafe_no_silent_green")

    return GateVerdict(
        decision="PASS" if not failed else "BLOCK_DEPLOY",
        failed_checks=failed,
    )
