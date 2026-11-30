"""Single pure atomic triage resolver with prior-shift adaptation and fail-safe invariants."""

from __future__ import annotations

import math
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from dermatofusion.data.taxonomy import DiagnosisClass

_MALIGNANT_CLASSES = frozenset(
    {
        DiagnosisClass.MELANOMA,
        DiagnosisClass.BASAL_CELL_CARCINOMA,
        DiagnosisClass.SQUAMOUS_CELL_CARCINOMA,
        DiagnosisClass.OTHER_MALIGNANT,
        DiagnosisClass.ACTINIC_KERATOSIS_OR_IEC,
    }
)


class TriageZone(StrEnum):
    """Clinical triage routing zones."""

    GREEN_LOW_RISK = "GREEN_LOW_RISK"
    AMBER_UNCERTAIN_TELEEXPERTISE = "AMBER_UNCERTAIN_TELEEXPERTISE"
    RED_PRIORITY_DERMATOLOGY = "RED_PRIORITY_DERMATOLOGY"


class EscalationFlag(StrEnum):
    """Explicit safety or uncertainty triggers that block GREEN clearance."""

    BRANCH_OFFLINE = "BRANCH_OFFLINE"
    OOD_ABSTAIN = "OOD_ABSTAIN"
    MODALITY_NON_SKIN = "MODALITY_NON_SKIN"
    PREFLIGHT_FAILED = "PREFLIGHT_FAILED"
    LONGITUDINAL_ESCALATION = "LONGITUDINAL_ESCALATION"
    CONFORMAL_AMBIGUOUS_SET = "CONFORMAL_AMBIGUOUS_SET"
    CLINICAL_RED_FLAG = "CLINICAL_RED_FLAG"
    HIGH_ENSEMBLE_DISAGREEMENT = "HIGH_ENSEMBLE_DISAGREEMENT"


class DecisionPolicy(BaseModel):
    """Calibrated thresholds and prior-shift configuration."""

    calibration_temperature: float = 1.15
    tau_green_max: float = 0.15
    tau_red_min: float = 0.50
    max_disagreement: float = 0.30
    source_prevalence: float = 0.13
    target_prevalence: float = 0.13

    @model_validator(mode="after")
    def _validate_policy(self) -> DecisionPolicy:
        if self.calibration_temperature < 1.0:
            raise ValueError(
                "calibration_temperature must be >= 1.0 to prevent OOD overconfidence."
            )
        if not (0.0 < self.tau_green_max <= self.tau_red_min < 1.0):
            raise ValueError("Thresholds must satisfy 0 < tau_green_max <= tau_red_min < 1.")
        if not (0.0 < self.source_prevalence < 1.0 and 0.0 < self.target_prevalence < 1.0):
            raise ValueError("Prevalences must be strictly in (0, 1).")
        return self


def apply_temperature_scaling(prob: float, temperature: float) -> float:
    """Apply logit temperature scaling with hard T >= 1.0 guard."""
    if temperature < 1.0:
        raise ValueError("temperature must be >= 1.0")
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    logit = math.log(p / (1.0 - p))
    scaled = logit / temperature
    return 1.0 / (1.0 + math.exp(-scaled))


def adjust_for_prior_shift(prob: float, source_prior: float, target_prior: float) -> float:
    """Bayes likelihood-ratio prior-shift correction (Saerens et al.)."""
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    if abs(source_prior - target_prior) < 1e-9:
        return p
    r1 = target_prior / source_prior
    r0 = (1.0 - target_prior) / (1.0 - source_prior)
    num = p * r1
    den = num + (1.0 - p) * r0
    return min(max(num / den, 1e-6), 1.0 - 1e-6)


class DecisionInputs(BaseModel):
    """Immutable inputs to the atomic triage resolver."""

    case_id: str
    raw_malignancy_prob: float
    branch_disagreement: float = 0.0
    branch_offline: bool = False
    ood_abstain: bool = False
    non_skin_modality: bool = False
    preflight_failed: bool = False
    longitudinal_delta_risk: float | None = None
    prior_triage_zone: TriageZone | None = None
    conformal_set: list[DiagnosisClass] = Field(default_factory=list)
    clinical_red_flag: bool = False


class TriageDecision(BaseModel):
    """Atomic, self-consistent clinical triage output."""

    case_id: str
    calibrated_risk_score: float
    prior_adjusted_risk_score: float
    triage_zone: TriageZone
    requires_dermatology_review: bool
    abstain: bool
    escalation_flags: list[EscalationFlag] = Field(default_factory=list)
    summary_fr: str

    @model_validator(mode="after")
    def _enforce_invariants(self) -> TriageDecision:
        if self.triage_zone != TriageZone.GREEN_LOW_RISK and not self.requires_dermatology_review:
            raise ValueError("Non-GREEN triage_zone must have requires_dermatology_review=True.")
        if self.escalation_flags and self.triage_zone == TriageZone.GREEN_LOW_RISK:
            raise ValueError("Escalation flags present: GREEN_LOW_RISK is strictly forbidden.")
        return self


def resolve_triage_decision(inputs: DecisionInputs, policy: DecisionPolicy) -> TriageDecision:
    """Resolve final triage zone, review flag, and French summary in one atomic pass."""
    cal_prob = apply_temperature_scaling(
        inputs.raw_malignancy_prob, policy.calibration_temperature
    )
    adj_prob = adjust_for_prior_shift(
        cal_prob, policy.source_prevalence, policy.target_prevalence
    )

    flags: list[EscalationFlag] = []
    if inputs.branch_offline:
        flags.append(EscalationFlag.BRANCH_OFFLINE)
    if inputs.ood_abstain:
        flags.append(EscalationFlag.OOD_ABSTAIN)
    if inputs.non_skin_modality:
        flags.append(EscalationFlag.MODALITY_NON_SKIN)
    if inputs.preflight_failed:
        flags.append(EscalationFlag.PREFLIGHT_FAILED)
    if inputs.clinical_red_flag:
        flags.append(EscalationFlag.CLINICAL_RED_FLAG)
    if inputs.branch_disagreement >= policy.max_disagreement:
        flags.append(EscalationFlag.HIGH_ENSEMBLE_DISAGREEMENT)
    if (
        (inputs.longitudinal_delta_risk is not None and inputs.longitudinal_delta_risk >= 0.10)
        or inputs.prior_triage_zone == TriageZone.RED_PRIORITY_DERMATOLOGY
    ):
        flags.append(EscalationFlag.LONGITUDINAL_ESCALATION)
    if len(inputs.conformal_set) > 1 and any(c in _MALIGNANT_CLASSES for c in inputs.conformal_set):
        flags.append(EscalationFlag.CONFORMAL_AMBIGUOUS_SET)

    abstain = any(
        f in flags
        for f in (
            EscalationFlag.OOD_ABSTAIN,
            EscalationFlag.MODALITY_NON_SKIN,
            EscalationFlag.PREFLIGHT_FAILED,
        )
    )

    if adj_prob >= policy.tau_red_min or EscalationFlag.CLINICAL_RED_FLAG in flags:
        zone = TriageZone.RED_PRIORITY_DERMATOLOGY
    elif flags or adj_prob >= policy.tau_green_max:
        zone = TriageZone.AMBER_UNCERTAIN_TELEEXPERTISE
    else:
        zone = TriageZone.GREEN_LOW_RISK

    requires_review = zone != TriageZone.GREEN_LOW_RISK
    flag_str = ", ".join(f.value for f in flags) if flags else "aucun"

    if zone == TriageZone.RED_PRIORITY_DERMATOLOGY:
        summary = (
            f"Orientation dermatologique prioritaire requise (risque ajusté={adj_prob:.1%}, "
            f"alertes={flag_str})."
        )
    elif zone == TriageZone.AMBER_UNCERTAIN_TELEEXPERTISE:
        summary = (
            f"Télé-expertise dermatologique requise — pas de feu vert autonome "
            f"(risque ajusté={adj_prob:.1%}, alertes={flag_str})."
        )
    else:
        summary = f"Surveillance simple envisageable (risque ajusté={adj_prob:.1%}, 0 alerte)."

    return TriageDecision(
        case_id=inputs.case_id,
        calibrated_risk_score=round(cal_prob, 6),
        prior_adjusted_risk_score=round(adj_prob, 6),
        triage_zone=zone,
        requires_dermatology_review=requires_review,
        abstain=abstain,
        escalation_flags=flags,
        summary_fr=summary,
    )
