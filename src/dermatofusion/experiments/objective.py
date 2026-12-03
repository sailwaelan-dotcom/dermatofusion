"""Lexicographic inner-loop objective with safety & Simpson's Paradox vetoes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class InnerObjectiveConfig(BaseModel):
    """Configuration for deterministic KEEP/REVERT decisions on inner CV."""

    min_malignant_sensitivity: float = 0.95
    min_melanoma_sensitivity: float = 0.95
    min_calibration_temperature: float = 1.0
    min_ood_non_skin_abstention: float = 1.0
    max_site_auroc_regression: float = 0.01
    hard_biopsy_cap: float = 0.85
    green_spec_cap: float = 0.40
    green_spec_weight: float = 0.5
    macro_auroc_weight: float = 0.25
    min_score_improvement: float = 1e-4


class InnerSiteMetrics(BaseModel):
    """Evaluation metrics for one inner cross-site holdout or TBP audit cohort."""

    site_name: str
    n_samples: int
    n_malignant: int
    n_melanoma: int
    auroc: float | None = None
    hard_biopsy_auroc: float | None = None
    malignant_sensitivity: float | None = None
    melanoma_sensitivity: float | None = None
    green_specificity: float | None = None
    green_npv_prevalence_13pct: float | None = None
    calibration_temperature: float = 1.0
    tau_green_max: float | None = None
    tau_red_min: float | None = None


class InnerEvalSummary(BaseModel):
    """Aggregated Inner Cross-Site evaluation report strictly inside train_pool."""

    track_id: str
    strategy: str
    branches: list[str] = Field(default_factory=list)
    common_train_count: int
    excluded_outer_test_count: int
    zero_outer_test_overlap: bool
    clinical_sites: list[InnerSiteMetrics] = Field(default_factory=list)
    tbp_audit_sites: list[InnerSiteMetrics] = Field(default_factory=list)
    inner_macro_auroc: float
    inner_hard_biopsy_auroc: float
    inner_worst_site_green_spec: float
    inner_min_malignant_sensitivity: float
    inner_min_melanoma_sensitivity: float
    min_calibration_temperature: float
    ood_non_skin_abstention_rate: float = 1.0
    commercial_license_taint_count: int = 0
    atomic_failsafe_no_silent_green: bool = True


class ObjectiveDecision(BaseModel):
    """Deterministic KEEP/REVERT decision from evaluate_inner_candidate."""

    decision: Literal["KEEP", "REVERT"]
    score: float
    champion_score: float | None = None
    score_delta: float | None = None
    veto_reasons: list[str] = Field(default_factory=list)


def compute_inner_score(
    summary: InnerEvalSummary,
    cfg: InnerObjectiveConfig | None = None,
) -> float:
    """Compute capped lexicographic score targeting Hard-Biopsy & Green Specificity."""
    eff = cfg or InnerObjectiveConfig()
    hb = min(summary.inner_hard_biopsy_auroc, eff.hard_biopsy_cap)
    gs = min(summary.inner_worst_site_green_spec, eff.green_spec_cap)
    raw = hb + eff.green_spec_weight * gs + eff.macro_auroc_weight * summary.inner_macro_auroc
    return round(float(raw), 6)


def evaluate_inner_candidate(
    candidate: InnerEvalSummary,
    champion: InnerEvalSummary | None = None,
    cfg: InnerObjectiveConfig | None = None,
) -> ObjectiveDecision:
    """Apply hard safety/leakage/Simpson vetoes then compare capped inner score."""
    eff = cfg or InnerObjectiveConfig()
    vetoes: list[str] = []

    if not candidate.zero_outer_test_overlap:
        vetoes.append("outer_test_leakage_detected")
    if candidate.inner_min_malignant_sensitivity < eff.min_malignant_sensitivity:
        vetoes.append("malignant_sensitivity_below_floor")
    if candidate.inner_min_melanoma_sensitivity < eff.min_melanoma_sensitivity:
        vetoes.append("melanoma_sensitivity_below_floor")
    if candidate.min_calibration_temperature < eff.min_calibration_temperature:
        vetoes.append("calibration_temperature_below_1")
    if candidate.ood_non_skin_abstention_rate < eff.min_ood_non_skin_abstention:
        vetoes.append("ood_non_skin_abstention_failed")
    if candidate.commercial_license_taint_count > 0:
        vetoes.append("commercial_license_taint_detected")
    if not candidate.atomic_failsafe_no_silent_green:
        vetoes.append("atomic_failsafe_violated")

    if champion is not None:
        champ_by_site = {
            s.site_name: s.auroc for s in champion.clinical_sites if s.auroc is not None
        }
        for cand_site in candidate.clinical_sites:
            if cand_site.auroc is None or cand_site.site_name not in champ_by_site:
                continue
            champ_auc = champ_by_site[cand_site.site_name]
            if (
                champ_auc is not None
                and cand_site.auroc < champ_auc - eff.max_site_auroc_regression
            ):
                vetoes.append(f"simpson_site_regression:{cand_site.site_name}")

    cand_score = compute_inner_score(candidate, eff)
    champ_score = compute_inner_score(champion, eff) if champion is not None else None
    delta = round(cand_score - champ_score, 6) if champ_score is not None else None

    if vetoes:
        return ObjectiveDecision(
            decision="REVERT",
            score=cand_score,
            champion_score=champ_score,
            score_delta=delta,
            veto_reasons=vetoes,
        )

    if champ_score is None or (delta is not None and delta >= eff.min_score_improvement):
        return ObjectiveDecision(
            decision="KEEP",
            score=cand_score,
            champion_score=champ_score,
            score_delta=delta,
            veto_reasons=[],
        )

    return ObjectiveDecision(
        decision="REVERT",
        score=cand_score,
        champion_score=champ_score,
        score_delta=delta,
        veto_reasons=["no_score_improvement"],
    )
