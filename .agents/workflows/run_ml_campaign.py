"""Antigravity run_workflow orchestrator for the DermaFusion Phase 3 ML-Agentic Loop."""
# ruff: noqa: F821 - Antigravity run_workflow injects phase, log, and agent at runtime.

from __future__ import annotations

from pathlib import Path

from dermatofusion.experiments import (
    CampaignOrchestrator,
    ColabBackend,
    CriticVerdict,
    DryRunBackend,
    ImplementationOutcome,
    InnerEvalSummary,
    ObjectiveDecision,
    ProposedHypothesis,
)

HYPOTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "run_id": {"type": "string"},
        "title": {"type": "string"},
        "rationale": {"type": "string"},
        "target_metric": {"type": "string"},
        "expected_effect": {"type": "string"},
        "tier": {"type": "string", "enum": ["tier1_cpu", "tier2_gpu"]},
        "strategy": {
            "type": "string",
            "enum": ["oof_logistic_stack", "oof_logit_mean", "fixed_weights"],
        },
        "branch_weights": {"type": "array", "items": {"type": "number"}},
        "tbp_calibration_weight": {"type": "number"},
        "calibrate_prior_bias": {"type": "boolean"},
        "target_sensitivity": {"type": "number"},
    },
    "required": [
        "run_id",
        "title",
        "rationale",
        "target_metric",
        "expected_effect",
        "tier",
        "strategy",
    ],
}

IMPL_SCHEMA = {
    "type": "object",
    "properties": {
        "ci_passed": {"type": "boolean"},
        "modified_paths": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["ci_passed", "modified_paths", "summary"],
}

CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "approved": {"type": "boolean"},
        "recommendation": {
            "type": "string",
            "enum": ["KEEP", "REVERT", "PROPOSE_PROMOTION"],
        },
        "leakage_audit_passed": {"type": "boolean"},
        "license_audit_passed": {"type": "boolean"},
        "simpson_audit_passed": {"type": "boolean"},
        "notes": {"type": "string"},
    },
    "required": [
        "approved",
        "recommendation",
        "leakage_audit_passed",
        "license_audit_passed",
        "simpson_audit_passed",
        "notes",
    ],
}


async def run_campaign(
    max_cycles: int = 5,
    dry_run: bool = False,
) -> dict[str, object]:
    """Execute up to max_cycles Tier-1 CPU iterations via CampaignOrchestrator."""
    phase("Pre-flight Integrity & Quota Check")
    backend = DryRunBackend() if dry_run else ColabBackend()
    orchestrator = CampaignOrchestrator(
        backend=backend,
        ledger_path=Path("experiments/ledger.jsonl"),
        surface_manifest=Path("configs/experiments/immutable_surface.json"),
        work_dir=Path("outputs/campaign_work"),
        root=Path("."),
    )

    async def _propose(context: dict[str, object]) -> ProposedHypothesis:
        phase(f"Cycle {context['cycle_index']}/{max_cycles} - Diagnostician")
        raw = await agent(
            prompt=(
                "You are the DermaFusion Diagnostician. Read experiments/ledger.jsonl "
                "and current reports, verify zero outer test leakage, and propose ONE "
                "falsifiable Tier-1 CPU hypothesis targeting Hard-Biopsy AUROC and "
                "clinical Green Specificity on commercial_osi."
            ),
            schema=HYPOTHESIS_SCHEMA,
            role="Diagnostician",
        )
        hyp = ProposedHypothesis.model_validate(raw)
        log(f"Hypothesis {hyp.run_id}: {hyp.title} ({hyp.tier}, {hyp.strategy})")
        return hyp

    async def _implement(hyp: ProposedHypothesis) -> ImplementationOutcome:
        phase(f"Implementer - {hyp.run_id}")
        raw = await agent(
            prompt=(
                f"You are the Implementer. Implement hypothesis '{hyp.title}' in an "
                "isolated worktree without touching any file in configs/experiments/"
                "immutable_surface.json. Run ruff, mypy, bandit, verify_docs_sync, "
                "verify_immutable_surface, and pytest (never heavy ML locally)."
            ),
            schema=IMPL_SCHEMA,
            role="Implementer",
            workspace="share",
        )
        return ImplementationOutcome.model_validate(raw)

    async def _critic(
        hyp: ProposedHypothesis,
        impl: ImplementationOutcome,
        summary: InnerEvalSummary,
        decision: ObjectiveDecision,
    ) -> CriticVerdict:
        phase(f"Adversarial Critic - {hyp.run_id}")
        raw = await agent(
            prompt=(
                f"You are the independent Adversarial Critic. Audit hypothesis "
                f"{hyp.model_dump()}, modified_paths={impl.modified_paths}, "
                f"inner_eval={summary.model_dump()}, objective_decision="
                f"{decision.model_dump()}, and verify anti-leakage, commercial_osi "
                "license purity, and Simpson's Paradox safety."
            ),
            schema=CRITIC_SCHEMA,
            role="Adversarial Critic",
        )
        verdict = CriticVerdict.model_validate(raw)
        log(f"Critic verdict: {verdict.recommendation} - {verdict.notes}")
        return verdict

    result = await orchestrator.run(
        propose_fn=_propose,
        implement_fn=_implement,
        critic_fn=_critic,
        max_cycles=max_cycles,
    )
    return result.model_dump()
