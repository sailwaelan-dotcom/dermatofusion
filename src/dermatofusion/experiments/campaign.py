"""Fail-closed 4-agent ML campaign orchestrator enforcing surface, HITL, and ledger gates."""

from __future__ import annotations

import inspect
import json
import re
import subprocess
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from dermatofusion.experiments.backends import ComputeBackend, ComputeJobResult, ComputeJobSpec
from dermatofusion.experiments.ledger import (
    CampaignPolicy,
    CampaignStatus,
    CriticVerdict,
    ExperimentHypothesis,
    ExperimentLedger,
    LedgerEntry,
    SurfaceIntegrityError,
)
from dermatofusion.experiments.objective import (
    InnerEvalSummary,
    InnerObjectiveConfig,
    ObjectiveDecision,
    evaluate_inner_candidate,
)
from dermatofusion.experiments.surface import (
    DEFAULT_REQUIRED_SURFACE_PATHS,
    ImmutableSurfaceManifest,
    verify_immutable_surface,
)

_RUN_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")


class ProposedHypothesis(BaseModel):
    """Validated structured hypothesis proposed by the Diagnostician agent."""

    run_id: str
    parent_run_id: str | None = None
    track_id: str = "commercial_osi"
    tier: Literal["tier1_cpu", "tier2_gpu"] = "tier1_cpu"
    title: str
    rationale: str
    target_metric: str
    expected_effect: str
    strategy: Literal["oof_logistic_stack", "oof_logit_mean", "fixed_weights"] = (
        "oof_logistic_stack"
    )
    branch_weights: list[float] | None = None
    tbp_calibration_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    calibrate_prior_bias: bool = False
    target_sensitivity: float = Field(default=0.95, ge=0.95, le=0.999)

    @field_validator("run_id")
    @classmethod
    def _validate_run_id(cls, value: str) -> str:
        if not _RUN_ID_RE.match(value):
            raise ValueError(
                f"Invalid run_id '{value}': must match ^[a-z0-9][a-z0-9_-]{{2,63}}$."
            )
        return value


class ImplementationOutcome(BaseModel):
    """Structured outcome returned by the Implementer agent."""

    ci_passed: bool
    modified_paths: list[str] = Field(default_factory=list)
    summary: str


class CampaignCycleResult(BaseModel):
    """Outcome of one orchestrated Diagnostician -> Implementer -> Cloud -> Critic cycle."""

    cycle_index: int
    run_id: str
    final_status: Literal["KEEP", "REVERT", "ABORTED", "HALTED_HITL"]
    objective_decision: ObjectiveDecision | None = None
    critic_verdict: CriticVerdict | None = None


class CampaignRunResult(BaseModel):
    """Final result of a multi-cycle CampaignOrchestrator run."""

    halted: bool
    reason: str | None = None
    hitl_required: Literal["tier2_gpu", "external_promotion"] | None = None
    cycles: list[CampaignCycleResult] = Field(default_factory=list)
    final_status: CampaignStatus


ProposeFn = Callable[
    [dict[str, object]],
    ProposedHypothesis | Awaitable[ProposedHypothesis],
]
ImplementFn = Callable[
    [ProposedHypothesis],
    ImplementationOutcome | Awaitable[ImplementationOutcome],
]
RemoteEvalFn = Callable[
    [ProposedHypothesis, ComputeJobResult],
    InnerEvalSummary | Awaitable[InnerEvalSummary],
]
CriticFn = Callable[
    [ProposedHypothesis, ImplementationOutcome, InnerEvalSummary, ObjectiveDecision],
    CriticVerdict | Awaitable[CriticVerdict],
]


async def _maybe_await[T](value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await value
    return value


def _current_git_sha(root: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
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


def build_inner_eval_job_script(
    hypothesis: ProposedHypothesis,
    *,
    registry_remote: str = "/content/registry.parquet",
    splits_remote: str = "/content/split_manifest.json",
    track_remote: str = "/content/track.yaml",
    branch_oof_remote: dict[str, str] | None = None,
    output_remote_dir: str = "/content/inner_out",
) -> str:
    """Build a shell-free Python script executing eval-inner-candidate on Colab."""
    branches = branch_oof_remote or {
        "cnn": "/content/cnn_oof.parquet",
        "dinov2": "/content/dinov2_oof.parquet",
    }
    cmd: list[str] = [
        "-m",
        "dermatofusion.cli",
        "eval-inner-candidate",
        "--registry",
        registry_remote,
        "--splits",
        splits_remote,
        "--track",
        track_remote,
        "--branch-oof",
        *[f"{name}={path}" for name, path in sorted(branches.items())],
        "--strategy",
        hypothesis.strategy,
        "--tbp-calibration-weight",
        str(hypothesis.tbp_calibration_weight),
        "--target-sensitivity",
        str(hypothesis.target_sensitivity),
        "--output-dir",
        output_remote_dir,
    ]
    if hypothesis.branch_weights:
        cmd.extend(["--branch-weights", *[str(w) for w in hypothesis.branch_weights]])
    if hypothesis.calibrate_prior_bias:
        cmd.append("--calibrate-prior-bias")

    cmd_literal = json.dumps(cmd)
    return (
        "import subprocess\n"
        "import sys\n\n"
        f"ARGS = {cmd_literal}\n"
        'subprocess.run([sys.executable, *ARGS], cwd="/tmp", check=True)\n'
    )


class CampaignOrchestrator:
    """Fail-closed 4-agent campaign orchestrator (Diagnostician/Implementer/Cloud/Critic)."""

    def __init__(
        self,
        *,
        backend: ComputeBackend,
        ledger_path: Path = Path("experiments/ledger.jsonl"),
        surface_manifest: Path = Path("configs/experiments/immutable_surface.json"),
        work_dir: Path = Path("outputs/campaign_work"),
        root: Path = Path("."),
        policy: CampaignPolicy | None = None,
        objective_config: InnerObjectiveConfig | None = None,
        registry_path: Path | None = None,
        splits_path: Path | None = None,
        track_path: Path | None = None,
        branch_oof_specs: dict[str, Path] | None = None,
    ) -> None:
        self.backend = backend
        self.ledger = ExperimentLedger(ledger_path)
        self.surface_manifest = surface_manifest
        self.work_dir = work_dir
        self.root = root
        self.policy = policy or CampaignPolicy()
        self.objective_config = objective_config or InnerObjectiveConfig()
        self.registry_path = registry_path
        self.splits_path = splits_path
        self.track_path = track_path
        self.branch_oof_specs = branch_oof_specs or {}

    def _verify_surface_or_raise(self, modified_paths: list[str] | None = None) -> None:
        if not self.surface_manifest.is_file():
            raise SurfaceIntegrityError(
                f"Missing immutable surface manifest: {self.surface_manifest}"
            )
        default_manifest = (self.root / "configs/experiments/immutable_surface.json").resolve()
        expected_req = (
            DEFAULT_REQUIRED_SURFACE_PATHS
            if self.surface_manifest.resolve() == default_manifest
            else None
        )
        res = verify_immutable_surface(
            self.surface_manifest,
            root=self.root,
            require_optional=False,
            expected_required_paths=expected_req,
        )
        if not res.passed:
            raise SurfaceIntegrityError(
                "Immutable surface check failed: "
                f"missing={res.missing_required}, mismatches={res.mismatches}"
            )
        if modified_paths:
            manifest = ImmutableSurfaceManifest.model_validate_json(
                self.surface_manifest.read_text(encoding="utf-8")
            )
            sealed = {Path(e.path).as_posix() for e in manifest.entries}
            touched = [Path(p).as_posix() for p in modified_paths if Path(p).as_posix() in sealed]
            if touched:
                raise SurfaceIntegrityError(
                    f"Implementer modified sealed immutable surface paths: {touched}"
                )

    def _default_remote_eval(
        self,
        hypothesis: ProposedHypothesis,
        job_result: ComputeJobResult,
    ) -> InnerEvalSummary:
        report_path = self.work_dir / hypothesis.run_id / "inner_eval_report.json"
        if not report_path.is_file():
            raise FileNotFoundError(
                f"Expected downloaded inner_eval_report.json at {report_path} "
                f"(downloaded={job_result.downloaded_files})"
            )
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        payload = raw["summary"] if "summary" in raw else raw
        return InnerEvalSummary.model_validate(payload)

    def _build_job_spec(self, hypothesis: ProposedHypothesis) -> ComputeJobSpec:
        run_dir = self.work_dir / hypothesis.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        script_path = run_dir / "run_inner_eval.py"

        upload_files: dict[str, Path] = {}
        branch_remote: dict[str, str] = {}
        if self.registry_path is not None:
            upload_files["/content/registry.parquet"] = self.registry_path
        if self.splits_path is not None:
            upload_files["/content/split_manifest.json"] = self.splits_path
        if self.track_path is not None:
            upload_files["/content/track.yaml"] = self.track_path
        for name, local_path in sorted(self.branch_oof_specs.items()):
            remote_p = f"/content/{name}_oof.parquet"
            upload_files[remote_p] = local_path
            branch_remote[name] = remote_p

        script_text = build_inner_eval_job_script(
            hypothesis,
            branch_oof_remote=branch_remote or None,
        )
        script_path.write_text(script_text, encoding="utf-8")

        return ComputeJobSpec(
            job_id=hypothesis.run_id[:48],
            tier=hypothesis.tier,
            script_path=script_path,
            upload_files=upload_files,
            download_files={
                "/content/inner_out/inner_eval_report.json": run_dir / "inner_eval_report.json",
                "/content/inner_out/inner_eval_report.md": run_dir / "inner_eval_report.md",
            },
        )

    def _to_experiment_hypothesis(
        self,
        hyp: ProposedHypothesis,
        modified_paths: list[str],
    ) -> ExperimentHypothesis:
        return ExperimentHypothesis(
            run_id=hyp.run_id,
            parent_run_id=hyp.parent_run_id,
            track_id=hyp.track_id,
            tier=hyp.tier,
            title=hyp.title,
            rationale=hyp.rationale,
            target_metric=hyp.target_metric,
            expected_effect=hyp.expected_effect,
            modified_paths=modified_paths,
        )

    def _record_aborted(
        self,
        hyp: ProposedHypothesis,
        modified_paths: list[str],
        note: str,
    ) -> CampaignStatus:
        entry = LedgerEntry(
            timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            git_sha=_current_git_sha(self.root),
            surface_verified=True,
            hypothesis=self._to_experiment_hypothesis(hyp, modified_paths),
            critic_verdict=CriticVerdict(
                approved=False,
                recommendation="REVERT",
                leakage_audit_passed=True,
                license_audit_passed=True,
                simpson_audit_passed=True,
                notes=note,
            ),
            final_status="ABORTED",
        )
        return self.ledger.record_entry(entry, self.policy, enforce_global_quota=True)

    async def run(
        self,
        *,
        propose_fn: ProposeFn,
        implement_fn: ImplementFn,
        critic_fn: CriticFn,
        remote_eval_fn: RemoteEvalFn | None = None,
        max_cycles: int = 5,
        initial_champion: InnerEvalSummary | None = None,
    ) -> CampaignRunResult:
        """Execute up to max_cycles governed iterations with HITL & surface guards."""
        self._verify_surface_or_raise()
        status = self.ledger.status(self.policy, enforce_global_quota=True)
        if status.circuit_breaker_tripped:
            return CampaignRunResult(
                halted=True,
                reason=status.circuit_breaker_reason,
                cycles=[],
                final_status=status,
            )

        champion_summary = initial_champion
        cycles: list[CampaignCycleResult] = []
        eval_cb = remote_eval_fn or self._default_remote_eval

        for cycle_idx in range(1, max_cycles + 1):
            context: dict[str, object] = {
                "cycle_index": cycle_idx,
                "status": status.model_dump(),
                "champion_run_id": status.champion_run_id,
            }
            hyp = await _maybe_await(propose_fn(context))

            if hyp.tier == "tier2_gpu":
                cycles.append(
                    CampaignCycleResult(
                        cycle_index=cycle_idx,
                        run_id=hyp.run_id,
                        final_status="HALTED_HITL",
                    )
                )
                return CampaignRunResult(
                    halted=True,
                    reason="tier2_gpu requires explicit human HITL approval",
                    hitl_required="tier2_gpu",
                    cycles=cycles,
                    final_status=status,
                )

            impl = await _maybe_await(implement_fn(hyp))
            self._verify_surface_or_raise(impl.modified_paths)

            if not impl.ci_passed:
                status = self._record_aborted(
                    hyp,
                    impl.modified_paths,
                    f"Aborted: local CI failed ({impl.summary})",
                )
                cycles.append(
                    CampaignCycleResult(
                        cycle_index=cycle_idx,
                        run_id=hyp.run_id,
                        final_status="ABORTED",
                    )
                )
                if status.circuit_breaker_tripped:
                    return CampaignRunResult(
                        halted=True,
                        reason=status.circuit_breaker_reason,
                        cycles=cycles,
                        final_status=status,
                    )
                continue

            spec = self._build_job_spec(hyp)
            job_res = self.backend.run_job(spec)
            if job_res.exit_code != 0:
                status = self._record_aborted(
                    hyp,
                    impl.modified_paths,
                    f"Aborted: backend job failed (exit={job_res.exit_code})",
                )
                cycles.append(
                    CampaignCycleResult(
                        cycle_index=cycle_idx,
                        run_id=hyp.run_id,
                        final_status="ABORTED",
                    )
                )
                if status.circuit_breaker_tripped:
                    return CampaignRunResult(
                        halted=True,
                        reason=status.circuit_breaker_reason,
                        cycles=cycles,
                        final_status=status,
                    )
                continue

            summary = await _maybe_await(eval_cb(hyp, job_res))
            obj_decision = evaluate_inner_candidate(
                summary,
                champion=champion_summary,
                cfg=self.objective_config,
            )
            critic = await _maybe_await(critic_fn(hyp, impl, summary, obj_decision))

            # Fail-closed fusion: Critic can veto KEEP, never override deterministic REVERT.
            keep_allowed = (
                obj_decision.decision == "KEEP"
                and critic.approved
                and critic.leakage_audit_passed
                and critic.license_audit_passed
                and critic.simpson_audit_passed
                and critic.recommendation in ("KEEP", "PROPOSE_PROMOTION")
            )
            final_status: Literal["KEEP", "REVERT"] = "KEEP" if keep_allowed else "REVERT"

            entry = LedgerEntry(
                timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                git_sha=_current_git_sha(self.root),
                surface_verified=True,
                hypothesis=self._to_experiment_hypothesis(hyp, impl.modified_paths),
                inner_eval=summary,
                objective_decision=obj_decision,
                critic_verdict=critic,
                final_status=final_status,
            )
            status = self.ledger.record_entry(entry, self.policy, enforce_global_quota=True)
            cycles.append(
                CampaignCycleResult(
                    cycle_index=cycle_idx,
                    run_id=hyp.run_id,
                    final_status=final_status,
                    objective_decision=obj_decision,
                    critic_verdict=critic,
                )
            )
            if final_status == "KEEP":
                champion_summary = summary
                if critic.recommendation == "PROPOSE_PROMOTION":
                    return CampaignRunResult(
                        halted=True,
                        reason="external_promotion proposed by Adversarial Critic (HITL required)",
                        hitl_required="external_promotion",
                        cycles=cycles,
                        final_status=status,
                    )

            if status.circuit_breaker_tripped:
                return CampaignRunResult(
                    halted=True,
                    reason=status.circuit_breaker_reason,
                    cycles=cycles,
                    final_status=status,
                )

        return CampaignRunResult(halted=False, cycles=cycles, final_status=status)
