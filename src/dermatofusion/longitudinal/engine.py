"""Longitudinal comparison logic between current and prior/baseline lesion visits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dermatofusion.longitudinal.models import (
    LongitudinalComparison,
    LongitudinalPolicy,
    VisitRecord,
)


def compute_cosine_visual_drift(
    emb_a: np.ndarray | Sequence[float],
    emb_b: np.ndarray | Sequence[float],
) -> float:
    """Compute cosine distance (1 - cos_sim) between two embedding vectors."""
    vec_a = np.asarray(emb_a, dtype=np.float64).ravel()
    vec_b = np.asarray(emb_b, dtype=np.float64).ravel()
    if vec_a.shape != vec_b.shape or vec_a.size == 0:
        raise ValueError(
            f"Embedding shape mismatch for visual drift: {vec_a.shape} vs {vec_b.shape}"
        )
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Zero-norm embedding cannot be used for cosine drift")
    cos_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    cos_sim = max(-1.0, min(1.0, cos_sim))
    return float(max(0.0, 1.0 - cos_sim))


def evaluate_longitudinal_change(
    current_prob: float,
    current_embedding: np.ndarray | Sequence[float] | None,
    current_diameter_mm: float | None,
    prior: VisitRecord | None = None,
    policy: LongitudinalPolicy | None = None,
    *,
    prior_visits: Sequence[VisitRecord] | None = None,
) -> LongitudinalComparison:
    """Compare current visit against both previous and baseline (T0) visits."""
    if prior_visits:
        history = list(prior_visits)
    elif prior is not None:
        history = [prior]
    else:
        return LongitudinalComparison(has_prior=False, status="BASELINE")

    previous = history[-1]
    baseline = history[0]
    cfg = policy or LongitudinalPolicy()
    flags: list[str] = []
    clinical_red_flag_triggered = False

    # 1. Risk delta vs previous and vs baseline (guards against cumulative boiling-frog drift)
    delta_vs_prev = float(current_prob) - float(previous.calibrated_malignancy_prob)
    delta_vs_base = float(current_prob) - float(baseline.calibrated_malignancy_prob)
    effective_delta_risk = max(delta_vs_prev, delta_vs_base)

    if effective_delta_risk >= cfg.delta_risk_escalation_threshold:
        flags.append(
            f"DELTA_RISK_ESCALATION ({effective_delta_risk:+.3f} >= "
            f"{cfg.delta_risk_escalation_threshold:.2f})"
        )

    # 2. Visual embedding drift vs previous and vs baseline
    drift_prev: float | None = None
    drift_base: float | None = None
    if current_embedding is not None:
        if previous.dinov2_embedding is not None:
            drift_prev = compute_cosine_visual_drift(
                current_embedding,
                previous.dinov2_embedding,
            )
        if baseline.dinov2_embedding is not None:
            drift_base = (
                drift_prev
                if baseline.visit_id == previous.visit_id and drift_prev is not None
                else compute_cosine_visual_drift(
                    current_embedding,
                    baseline.dinov2_embedding,
                )
            )
    drift_candidates = [d for d in (drift_prev, drift_base) if d is not None]
    effective_drift = max(drift_candidates) if drift_candidates else None

    if effective_drift is not None:
        if effective_drift >= cfg.visual_drift_mismatch_threshold:
            flags.append(
                f"POSSIBLE_LESION_MISMATCH (drift={effective_drift:.3f} >= "
                f"{cfg.visual_drift_mismatch_threshold:.2f})"
            )
        elif effective_drift >= cfg.visual_drift_amber_threshold:
            flags.append(
                f"VISUAL_DRIFT_ELEVATED (drift={effective_drift:.3f} >= "
                f"{cfg.visual_drift_amber_threshold:.2f})"
            )

    # 3. Biometric diameter growth (absolute mm + relative % vs prior/baseline)
    diam_delta_prev: float | None = None
    diam_delta_base: float | None = None
    diam_rel_candidates: list[float] = []
    if current_diameter_mm is not None:
        cur_d = float(current_diameter_mm)
        if previous.diameter_mm is not None:
            prev_d = float(previous.diameter_mm)
            diam_delta_prev = cur_d - prev_d
            if prev_d >= 1.0:
                diam_rel_candidates.append((cur_d - prev_d) / prev_d)
        if baseline.diameter_mm is not None:
            base_d = float(baseline.diameter_mm)
            diam_delta_base = cur_d - base_d
            if base_d >= 1.0:
                diam_rel_candidates.append((cur_d - base_d) / base_d)

    diam_candidates = [d for d in (diam_delta_prev, diam_delta_base) if d is not None]
    effective_diam_delta = max(diam_candidates) if diam_candidates else None
    effective_diam_rel = max(diam_rel_candidates) if diam_rel_candidates else None

    if effective_diam_delta is not None:
        if effective_diam_delta >= cfg.diameter_growth_red_mm:
            flags.append(
                f"DIAMETER_RAPID_GROWTH ({effective_diam_delta:+.1f}mm >= "
                f"{cfg.diameter_growth_red_mm:.1f}mm)"
            )
            clinical_red_flag_triggered = True
        elif effective_diam_delta >= cfg.diameter_growth_amber_mm or (
            effective_diam_rel is not None
            and effective_diam_rel >= cfg.diameter_growth_rel_threshold
        ):
            rel_pct = (effective_diam_rel or 0.0) * 100.0
            flags.append(
                f"DIAMETER_GROWTH ({effective_diam_delta:+.1f}mm / {rel_pct:+.0f}%)"
            )

    # 4. Prior RED zone lock across any previous visit
    any_prior_red_zone = any(
        v.triage_zone == "RED_PRIORITY_DERMATOLOGY" for v in history
    )
    if any_prior_red_zone:
        flags.append("PRIOR_RED_ZONE_LOCK")

    should_escalate_longitudinal = bool(flags)
    if any(f.startswith("POSSIBLE_LESION_MISMATCH") for f in flags):
        status = "POSSIBLE_LESION_MISMATCH"
    elif (
        effective_delta_risk >= cfg.delta_risk_escalation_threshold
        or clinical_red_flag_triggered
        or any_prior_red_zone
    ):
        status = "ESCALATE"
    elif flags:
        status = "CHANGE_DETECTED"
    else:
        status = "STABLE"

    return LongitudinalComparison(
        has_prior=True,
        prior_visit_id=previous.visit_id,
        prior_visit_index=previous.visit_index,
        prior_recorded_at=previous.recorded_at,
        prior_calibrated_prob=previous.calibrated_malignancy_prob,
        prior_triage_zone=previous.triage_zone,
        baseline_visit_id=baseline.visit_id,
        baseline_visit_index=baseline.visit_index,
        delta_risk=effective_delta_risk,
        delta_risk_vs_baseline=delta_vs_base,
        visual_drift_cosine=effective_drift,
        visual_drift_vs_baseline=drift_base,
        diameter_delta_mm=effective_diam_delta,
        diameter_delta_vs_baseline_mm=diam_delta_base,
        diameter_rel_change=effective_diam_rel,
        any_prior_red_zone=any_prior_red_zone,
        should_escalate_longitudinal=should_escalate_longitudinal,
        status=status,
        flags=flags,
        clinical_red_flag_triggered=clinical_red_flag_triggered,
    )
