"""Append-only experiment ledger with hard external quota and circuit breakers."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dermatofusion.experiments.objective import InnerEvalSummary, ObjectiveDecision


class QuotaExceededError(RuntimeError):
    """Raised when attempting more external test promotions than allowed."""


class CircuitBreakerTrippedError(RuntimeError):
    """Raised when Tier-1 budget or consecutive stall limits are exhausted."""


class SurfaceIntegrityError(RuntimeError):
    """Raised when an experiment attempts to record with unverified immutable surface."""


class HitlApprovalRequiredError(RuntimeError):
    """Raised when an external promotion or Tier-2 GPU job lacks human approval."""


class CampaignPolicy(BaseModel):
    """Hard governance policy for an autonomous ML-agentic campaign."""

    max_tier1_iterations: int = 5
    max_consecutive_stalls: int = 3
    max_external_promotions: int = 3
    require_hitl_for_external_promotion: bool = True
    require_hitl_for_tier2_gpu: bool = True


class ExperimentHypothesis(BaseModel):
    """Falsifiable hypothesis proposed by the Diagnostician agent."""

    run_id: str
    parent_run_id: str | None = None
    track_id: str = "commercial_osi"
    tier: Literal["tier1_cpu", "tier2_gpu"] = "tier1_cpu"
    title: str
    rationale: str
    target_metric: str
    expected_effect: str
    modified_paths: list[str] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    """Independent Adversarial Critic audit result."""

    approved: bool
    recommendation: Literal["KEEP", "REVERT", "PROPOSE_PROMOTION"]
    leakage_audit_passed: bool
    license_audit_passed: bool
    simpson_audit_passed: bool
    notes: str


class ExternalPromotionRecord(BaseModel):
    """Rationed evaluation record against the 3 external holdout sites."""

    promotion_index: int
    hitl_approved_by: str
    external_report_path: str
    gate_decision: Literal["PASS", "BLOCK_DEPLOY"]
    failed_checks: list[str] = Field(default_factory=list)
    macro_ensemble_auroc: float | None = None
    hard_biopsy_auroc: float | None = None
    worst_green_specificity: float | None = None


class LedgerEntry(BaseModel):
    """Single immutable JSONL row in experiments/ledger.jsonl."""

    timestamp_utc: str
    git_sha: str
    surface_verified: bool
    hypothesis: ExperimentHypothesis
    inner_eval: InnerEvalSummary | None = None
    objective_decision: ObjectiveDecision | None = None
    critic_verdict: CriticVerdict | None = None
    external_promotion: ExternalPromotionRecord | None = None
    final_status: Literal["KEEP", "REVERT", "PROMOTED_PASS", "PROMOTED_BLOCK", "ABORTED"]


class CampaignStatus(BaseModel):
    """Live campaign summary computed from the append-only ledger."""

    total_runs: int
    tier1_runs: int
    consecutive_stalls: int
    external_promotions_used: int
    external_promotions_remaining: int
    champion_run_id: str | None = None
    champion_score: float | None = None
    circuit_breaker_tripped: bool = False
    circuit_breaker_reason: str | None = None


class ExperimentLedger:
    """Append-only JSONL ledger enforcing anti-p-hacking quotas and circuit breakers."""

    def __init__(self, path: Path = Path("experiments/ledger.jsonl")) -> None:
        self.path = path

    def load_entries(self) -> list[LedgerEntry]:
        """Load all recorded ledger entries in chronological order."""
        if not self.path.is_file():
            return []
        entries: list[LedgerEntry] = []
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                entries.append(LedgerEntry.model_validate_json(line))
        return entries

    def status(self, policy: CampaignPolicy | None = None) -> CampaignStatus:
        """Compute current champion, promotion quota, and circuit-breaker state."""
        eff = policy or CampaignPolicy()
        entries = self.load_entries()

        tier1_runs = 0
        consecutive_stalls = 0
        external_used = 0
        champion_run_id: str | None = None
        champion_score: float | None = None

        for entry in entries:
            if entry.external_promotion is not None:
                external_used += 1
            if entry.hypothesis.tier == "tier1_cpu" and entry.external_promotion is None:
                tier1_runs += 1
                if entry.final_status == "KEEP":
                    consecutive_stalls = 0
                elif entry.final_status in ("REVERT", "ABORTED"):
                    consecutive_stalls += 1
            if (
                entry.final_status in ("KEEP", "PROMOTED_PASS", "PROMOTED_BLOCK")
                and entry.objective_decision is not None
            ):
                sc = entry.objective_decision.score
                if champion_score is None or sc > champion_score:
                    champion_score = sc
                    champion_run_id = entry.hypothesis.run_id

        tripped = False
        reason: str | None = None
        if tier1_runs >= eff.max_tier1_iterations:
            tripped = True
            reason = f"max_tier1_iterations_reached ({tier1_runs}/{eff.max_tier1_iterations})"
        elif consecutive_stalls >= eff.max_consecutive_stalls:
            tripped = True
            reason = (
                "max_consecutive_stalls_reached "
                f"({consecutive_stalls}/{eff.max_consecutive_stalls})"
            )

        return CampaignStatus(
            total_runs=len(entries),
            tier1_runs=tier1_runs,
            consecutive_stalls=consecutive_stalls,
            external_promotions_used=external_used,
            external_promotions_remaining=max(0, eff.max_external_promotions - external_used),
            champion_run_id=champion_run_id,
            champion_score=champion_score,
            circuit_breaker_tripped=tripped,
            circuit_breaker_reason=reason,
        )

    def record_entry(
        self,
        entry: LedgerEntry,
        policy: CampaignPolicy | None = None,
    ) -> CampaignStatus:
        """Validate governance invariants and append one entry atomically."""
        eff = policy or CampaignPolicy()
        if not entry.surface_verified:
            raise SurfaceIntegrityError(
                "Refusing to record experiment without verified immutable surface."
            )

        cur = self.status(eff)
        if entry.external_promotion is not None:
            if cur.external_promotions_used >= eff.max_external_promotions:
                raise QuotaExceededError(
                    f"External test promotion quota exhausted "
                    f"({cur.external_promotions_used}/{eff.max_external_promotions})."
                )
            if eff.require_hitl_for_external_promotion and (
                not entry.external_promotion.hitl_approved_by.strip()
            ):
                raise HitlApprovalRequiredError(
                    "External promotion requires non-empty hitl_approved_by."
                )
            expected_idx = cur.external_promotions_used + 1
            if entry.external_promotion.promotion_index != expected_idx:
                raise ValueError(
                    f"Expected promotion_index={expected_idx}, "
                    f"got {entry.external_promotion.promotion_index}."
                )
        elif entry.hypothesis.tier == "tier1_cpu" and cur.circuit_breaker_tripped:
            raise CircuitBreakerTrippedError(
                f"Tier-1 circuit breaker tripped: {cur.circuit_breaker_reason}."
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(entry.model_dump_json() + "\n")
        return self.status(eff)
