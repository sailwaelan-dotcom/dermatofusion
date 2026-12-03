"""Antigravity run_workflow orchestrator for the DermaFusion Phase 3 ML-Agentic Loop."""

from __future__ import annotations

import json
import subprocess

HYPOTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "run_id": {"type": "string"},
        "title": {"type": "string"},
        "rationale": {"type": "string"},
        "target_metric": {"type": "string"},
        "expected_effect": {"type": "string"},
        "tier": {"type": "string", "enum": ["tier1_cpu", "tier2_gpu"]},
        "strategy": {"type": "string"},
        "cli_args": {"type": "array", "items": {"type": "string"}},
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


def _run_local_check(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True).strip()


async def run_campaign(max_cycles: int = 5) -> dict[str, object]:
    """Execute up to max_cycles Tier-1 CPU iterations with HITL escalation gates."""
    phase("Pre-flight Integrity & Quota Check")
    surface_out = _run_local_check(["python", "scripts/verify_immutable_surface.py"])
    log(surface_out)
    status_raw = _run_local_check(["python", "-m", "dermatofusion.cli", "ledger-status"])
    status = json.loads(status_raw)
    log(f"Initial campaign status: {status}")

    if status.get("circuit_breaker_tripped"):
        return {"halted": True, "reason": status.get("circuit_breaker_reason")}

    for cycle in range(1, max_cycles + 1):
        phase(f"Cycle {cycle}/{max_cycles}")
        hyp = await agent(
            prompt=(
                "You are the DermaFusion Diagnostician. Read experiments/ledger.jsonl "
                "and current reports, verify zero outer test leakage, and propose ONE "
                "falsifiable Tier-1 CPU hypothesis targeting Hard-Biopsy AUROC and "
                "clinical Green Specificity on commercial_osi."
            ),
            schema=HYPOTHESIS_SCHEMA,
            role="Diagnostician",
        )
        log(f"Hypothesis {hyp['run_id']}: {hyp['title']} ({hyp['tier']})")

        if hyp["tier"] == "tier2_gpu":
            return {
                "halted": True,
                "hitl_required": "tier2_gpu",
                "hypothesis": hyp,
            }

        impl = await agent(
            prompt=(
                f"You are the Implementer. Implement hypothesis '{hyp['title']}' in an "
                "isolated worktree without touching any file in configs/experiments/"
                "immutable_surface.json. Run ruff, mypy, bandit, verify_docs_sync, "
                "verify_immutable_surface, and pytest (never heavy ML locally)."
            ),
            schema=IMPL_SCHEMA,
            role="Implementer",
            workspace="share",
        )
        if not impl["ci_passed"]:
            log(f"Cycle {cycle} aborted: local CI failed ({impl['summary']}).")
            continue

        critic = await agent(
            prompt=(
                f"You are the independent Adversarial Critic. Audit hypothesis {hyp}, "
                f"modified_paths={impl['modified_paths']}, and verify anti-leakage, "
                "commercial_osi license purity, and Simpson's Paradox safety."
            ),
            schema=CRITIC_SCHEMA,
            role="Adversarial Critic",
        )
        log(f"Critic verdict: {critic['recommendation']} - {critic['notes']}")
        if critic["recommendation"] == "PROPOSE_PROMOTION":
            return {
                "halted": True,
                "hitl_required": "external_promotion",
                "hypothesis": hyp,
                "critic": critic,
            }

    return {"halted": False, "cycles_completed": max_cycles}
