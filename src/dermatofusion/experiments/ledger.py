"""Append-only experiment ledger with hard external quota and circuit breakers."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dermatofusion.experiments.objective import InnerEvalSummary, ObjectiveDecision
from dermatofusion.experiments.surface import (
    DEFAULT_REQUIRED_SURFACE_PATHS,
    verify_immutable_surface,
)

MAX_EXTERNAL_PROMOTIONS_HARD_CAP: int = 3
MAX_TIER1_ITERATIONS_HARD_CAP: int = 20
MAX_CONSECUTIVE_STALLS_HARD_CAP: int = 10
PROTECTED_EXTERNAL_HOLDOUT_SITES: frozenset[str] = frozenset({"mskcc", "hiba", "sydney_rpa"})
_DISALLOWED_HITL_TOKENS: frozenset[str] = frozenset(
    {"auto", "agent", "bot", "ai", "llm", "none", "null", "bypass", "skip", "n/a", "na"}
)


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

    max_tier1_iterations: int = Field(default=5, ge=1, le=MAX_TIER1_ITERATIONS_HARD_CAP)
    max_consecutive_stalls: int = Field(default=3, ge=1, le=MAX_CONSECUTIVE_STALLS_HARD_CAP)
    max_external_promotions: int = Field(default=3, ge=1, le=MAX_EXTERNAL_PROMOTIONS_HARD_CAP)
    require_hitl_for_external_promotion: Literal[True] = True
    require_hitl_for_tier2_gpu: Literal[True] = True


def validate_hitl_approver(approver: str | None) -> str:
    """Validate that a human HITL approver identifier is non-empty and non-automated."""
    cleaned = (approver or "").strip()
    if len(cleaned) < 3 or cleaned.lower() in _DISALLOWED_HITL_TOKENS:
        raise HitlApprovalRequiredError(
            "Valid human HITL approver identifier (>= 3 chars, non-automated) is required."
        )
    return cleaned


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
    global_external_promotions_used: int = 0
    global_external_promotions_remaining: int = MAX_EXTERNAL_PROMOTIONS_HARD_CAP
    champion_run_id: str | None = None
    champion_score: float | None = None
    circuit_breaker_tripped: bool = False
    circuit_breaker_reason: str | None = None


def collect_directory_ledger_entries(ledger_dir: Path) -> list[LedgerEntry]:
    """Load all JSONL ledger entries across *.jsonl files confined inside ledger_dir."""
    if not ledger_dir.is_dir():
        return []
    dir_resolved = ledger_dir.resolve()
    entries: list[LedgerEntry] = []
    for candidate in sorted(ledger_dir.glob("*.jsonl")):
        resolved = candidate.resolve()
        if not resolved.is_relative_to(dir_resolved) or not resolved.is_file():
            continue
        for raw_line in resolved.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line:
                entries.append(LedgerEntry.model_validate_json(line))
    return entries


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

    def status(
        self,
        policy: CampaignPolicy | None = None,
        *,
        enforce_global_quota: bool = True,
    ) -> CampaignStatus:
        """Compute current champion, promotion quota, and circuit-breaker state."""
        eff = policy or CampaignPolicy()
        entries = self.load_entries()

        tier1_runs = 0
        consecutive_stalls = 0
        local_external_used = 0
        champion_run_id: str | None = None
        champion_score: float | None = None

        for entry in entries:
            if entry.external_promotion is not None:
                local_external_used += 1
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

        global_external_used = local_external_used
        if enforce_global_quota:
            dir_entries = collect_directory_ledger_entries(self.path.parent)
            dir_external_used = sum(1 for e in dir_entries if e.external_promotion is not None)
            global_external_used = max(local_external_used, dir_external_used)

        remaining = max(0, eff.max_external_promotions - global_external_used)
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
            external_promotions_used=global_external_used,
            external_promotions_remaining=remaining,
            global_external_promotions_used=global_external_used,
            global_external_promotions_remaining=remaining,
            champion_run_id=champion_run_id,
            champion_score=champion_score,
            circuit_breaker_tripped=tripped,
            circuit_breaker_reason=reason,
        )

    def record_entry(
        self,
        entry: LedgerEntry,
        policy: CampaignPolicy | None = None,
        *,
        enforce_global_quota: bool = True,
    ) -> CampaignStatus:
        """Validate governance invariants and append one entry atomically."""
        eff = policy or CampaignPolicy()
        if not entry.surface_verified:
            raise SurfaceIntegrityError(
                "Refusing to record experiment without verified immutable surface."
            )

        existing = self.load_entries()
        if any(e.hypothesis.run_id == entry.hypothesis.run_id for e in existing):
            raise ValueError(f"Duplicate run_id in ledger: {entry.hypothesis.run_id}")

        cur = self.status(eff, enforce_global_quota=enforce_global_quota)
        if entry.external_promotion is not None:
            if enforce_global_quota:
                dir_entries = collect_directory_ledger_entries(self.path.parent)
                if any(
                    e.external_promotion is not None
                    and e.hypothesis.run_id == entry.hypothesis.run_id
                    for e in dir_entries
                ):
                    raise ValueError(
                        f"Duplicate external promotion run_id across ledgers: "
                        f"{entry.hypothesis.run_id}"
                    )
            if cur.external_promotions_used >= eff.max_external_promotions:
                raise QuotaExceededError(
                    f"External test promotion quota exhausted "
                    f"({cur.external_promotions_used}/{eff.max_external_promotions})."
                )
            validate_hitl_approver(entry.external_promotion.hitl_approved_by)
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
        return self.status(eff, enforce_global_quota=enforce_global_quota)


def _current_git_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return "unknown"


def authorize_holdout_evaluation(
    holdout_sites: Sequence[str],
    *,
    ledger_path: Path | None,
    hitl_approved_by: str | None,
    surface_manifest: Path,
    surface_root: Path = Path("."),
    policy: CampaignPolicy | None = None,
    protected_sites: frozenset[str] = PROTECTED_EXTERNAL_HOLDOUT_SITES,
) -> list[str]:
    """Verify immutable surface, HITL approval, and global quota before holdout eval."""
    touched = sorted(set(holdout_sites) & protected_sites)
    if not touched:
        return []

    if not surface_manifest.is_file():
        raise SurfaceIntegrityError(f"Missing immutable surface manifest: {surface_manifest}")
    default_manifest = (surface_root / "configs/experiments/immutable_surface.json").resolve()
    expected_req = (
        DEFAULT_REQUIRED_SURFACE_PATHS if surface_manifest.resolve() == default_manifest else None
    )
    surface_res = verify_immutable_surface(
        surface_manifest,
        root=surface_root,
        require_optional=False,
        expected_required_paths=expected_req,
    )
    if not surface_res.passed:
        raise SurfaceIntegrityError(
            "Immutable surface verification failed before holdout evaluation: "
            f"missing={surface_res.missing_required}, mismatches={surface_res.mismatches}"
        )

    if ledger_path is None:
        raise HitlApprovalRequiredError(
            f"Protected holdout sites {touched} require --ledger and --hitl-approved-by."
        )
    validate_hitl_approver(hitl_approved_by)

    eff = policy or CampaignPolicy()
    cur = ExperimentLedger(ledger_path).status(eff, enforce_global_quota=True)
    if cur.external_promotions_used >= eff.max_external_promotions:
        raise QuotaExceededError(
            f"Global external holdout quota exhausted "
            f"({cur.external_promotions_used}/{eff.max_external_promotions}) "
            f"across {ledger_path.parent}."
        )
    return touched


def record_holdout_evaluation(
    *,
    ledger_path: Path,
    run_id: str,
    track_id: str,
    command_name: str,
    touched_sites: Sequence[str],
    hitl_approved_by: str,
    external_report_path: str,
    gate_decision: Literal["PASS", "BLOCK_DEPLOY"],
    failed_checks: list[str],
    macro_auroc: float | None,
    hard_biopsy_auroc: float | None,
    worst_green_specificity: float | None,
    policy: CampaignPolicy | None = None,
    git_sha: str | None = None,
) -> CampaignStatus:
    """Record a protected external holdout evaluation into the append-only ledger."""
    eff = policy or CampaignPolicy()
    ledger = ExperimentLedger(ledger_path)
    cur = ledger.status(eff, enforce_global_quota=True)
    approver = validate_hitl_approver(hitl_approved_by)

    entry = LedgerEntry(
        timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        git_sha=git_sha or _current_git_sha(),
        surface_verified=True,
        hypothesis=ExperimentHypothesis(
            run_id=run_id,
            track_id=track_id,
            tier="tier1_cpu",
            title=f"{command_name} holdout evaluation ({','.join(touched_sites)})",
            rationale=f"CLI-enforced holdout audit via {command_name}",
            target_metric="macro_auroc",
            expected_effect="Audited holdout evaluation",
        ),
        external_promotion=ExternalPromotionRecord(
            promotion_index=cur.external_promotions_used + 1,
            hitl_approved_by=approver,
            external_report_path=external_report_path,
            gate_decision=gate_decision,
            failed_checks=failed_checks,
            macro_ensemble_auroc=macro_auroc,
            hard_biopsy_auroc=hard_biopsy_auroc,
            worst_green_specificity=worst_green_specificity,
        ),
        final_status="PROMOTED_PASS" if gate_decision == "PASS" else "PROMOTED_BLOCK",
    )
    return ledger.record_entry(entry, eff, enforce_global_quota=True)
