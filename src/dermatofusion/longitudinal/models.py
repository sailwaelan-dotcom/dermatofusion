"""Data models and calibrated thresholds for longitudinal lesion tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

VALID_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def validate_identifier(value: str, field_name: str) -> str:
    """Validate patient/lesion identifiers to prevent path or SQL injection issues."""
    cleaned = value.strip()
    if not VALID_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            f"Invalid {field_name} {value!r}: expected 1-64 chars matching [A-Za-z0-9._-]"
        )
    return cleaned


@dataclass(frozen=True)
class LongitudinalPolicy:
    """Empirically calibrated thresholds for T0->T1+ lesion change detection.

    ``visual_drift_amber_threshold = 0.18`` and ``visual_drift_mismatch_threshold = 0.35``
    were calibrated on ISIC longitudinal cohorts (Queensland benign serial no-change
    p95=0.1719 / p99=0.2732; pooled benign same-lesion p90=0.1849; MSKCC different-lesion
    same-site median=0.2965).
    """

    delta_risk_escalation_threshold: float = 0.10
    visual_drift_amber_threshold: float = 0.18
    visual_drift_mismatch_threshold: float = 0.35
    diameter_growth_amber_mm: float = 1.5
    diameter_growth_red_mm: float = 3.0
    diameter_growth_rel_threshold: float = 0.20


@dataclass(frozen=True)
class VisitRecord:
    """Persisted longitudinal visit for a specific patient and lesion."""

    visit_id: str
    patient_id: str
    lesion_id: str
    visit_index: int
    recorded_at: str
    image_sha256: str
    image_path: str
    raw_malignancy_prob: float
    calibrated_malignancy_prob: float
    triage_zone: str
    escalation_flags: list[str] = field(default_factory=list)
    preflight_passed: bool = True
    diameter_mm: float | None = None
    anatomical_site: str | None = None
    clinical_red_flag: bool = False
    notes: str = ""
    dinov2_embedding: list[float] | None = None

    def to_dict(self, *, include_embedding: bool = False) -> dict[str, Any]:
        """Serialize visit record for JSON responses or CLI output."""
        payload: dict[str, Any] = {
            "visit_id": self.visit_id,
            "patient_id": self.patient_id,
            "lesion_id": self.lesion_id,
            "visit_index": self.visit_index,
            "recorded_at": self.recorded_at,
            "image_sha256": self.image_sha256,
            "image_path": self.image_path,
            "raw_malignancy_prob": round(self.raw_malignancy_prob, 6),
            "calibrated_malignancy_prob": round(self.calibrated_malignancy_prob, 6),
            "triage_zone": self.triage_zone,
            "escalation_flags": list(self.escalation_flags),
            "preflight_passed": self.preflight_passed,
            "diameter_mm": self.diameter_mm,
            "anatomical_site": self.anatomical_site,
            "clinical_red_flag": self.clinical_red_flag,
            "notes": self.notes,
            "has_dinov2_embedding": self.dinov2_embedding is not None,
        }
        if include_embedding:
            payload["dinov2_embedding"] = self.dinov2_embedding
        return payload


@dataclass(frozen=True)
class LongitudinalComparison:
    """Comparison between the current visit and prior/baseline visits."""

    has_prior: bool
    prior_visit_id: str | None = None
    prior_visit_index: int | None = None
    prior_recorded_at: str | None = None
    prior_calibrated_prob: float | None = None
    prior_triage_zone: str | None = None
    baseline_visit_id: str | None = None
    baseline_visit_index: int | None = None
    delta_risk: float | None = None
    delta_risk_vs_baseline: float | None = None
    visual_drift_cosine: float | None = None
    visual_drift_vs_baseline: float | None = None
    diameter_delta_mm: float | None = None
    diameter_delta_vs_baseline_mm: float | None = None
    diameter_rel_change: float | None = None
    any_prior_red_zone: bool = False
    should_escalate_longitudinal: bool = False
    status: str = "BASELINE"
    flags: list[str] = field(default_factory=list)
    clinical_red_flag_triggered: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize longitudinal comparison metrics."""
        return {
            "has_prior": self.has_prior,
            "prior_visit_id": self.prior_visit_id,
            "prior_visit_index": self.prior_visit_index,
            "prior_recorded_at": self.prior_recorded_at,
            "prior_calibrated_prob": (
                round(self.prior_calibrated_prob, 6)
                if self.prior_calibrated_prob is not None
                else None
            ),
            "prior_triage_zone": self.prior_triage_zone,
            "baseline_visit_id": self.baseline_visit_id,
            "baseline_visit_index": self.baseline_visit_index,
            "delta_risk": (
                round(self.delta_risk, 6) if self.delta_risk is not None else None
            ),
            "delta_risk_vs_baseline": (
                round(self.delta_risk_vs_baseline, 6)
                if self.delta_risk_vs_baseline is not None
                else None
            ),
            "visual_drift_cosine": (
                round(self.visual_drift_cosine, 6)
                if self.visual_drift_cosine is not None
                else None
            ),
            "visual_drift_vs_baseline": (
                round(self.visual_drift_vs_baseline, 6)
                if self.visual_drift_vs_baseline is not None
                else None
            ),
            "diameter_delta_mm": (
                round(self.diameter_delta_mm, 3)
                if self.diameter_delta_mm is not None
                else None
            ),
            "diameter_delta_vs_baseline_mm": (
                round(self.diameter_delta_vs_baseline_mm, 3)
                if self.diameter_delta_vs_baseline_mm is not None
                else None
            ),
            "diameter_rel_change": (
                round(self.diameter_rel_change, 4)
                if self.diameter_rel_change is not None
                else None
            ),
            "any_prior_red_zone": self.any_prior_red_zone,
            "should_escalate_longitudinal": self.should_escalate_longitudinal,
            "status": self.status,
            "flags": list(self.flags),
            "clinical_red_flag_triggered": self.clinical_red_flag_triggered,
        }
