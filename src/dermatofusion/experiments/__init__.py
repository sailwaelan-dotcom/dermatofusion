"""Phase 3 Autonomous ML-Agentic Experiment Harness."""

from dermatofusion.experiments.backends import (
    ColabBackend,
    ComputeBackend,
    ComputeJobResult,
    ComputeJobSpec,
    DryRunBackend,
)
from dermatofusion.experiments.inner_eval import evaluate_inner_candidate as run_inner_evaluation
from dermatofusion.experiments.inner_eval import save_inner_eval_report
from dermatofusion.experiments.ledger import (
    CampaignPolicy,
    CampaignStatus,
    CircuitBreakerTrippedError,
    CriticVerdict,
    ExperimentHypothesis,
    ExperimentLedger,
    ExternalPromotionRecord,
    HitlApprovalRequiredError,
    LedgerEntry,
    QuotaExceededError,
    SurfaceIntegrityError,
)
from dermatofusion.experiments.objective import (
    InnerEvalSummary,
    InnerObjectiveConfig,
    InnerSiteMetrics,
    ObjectiveDecision,
    compute_inner_score,
    evaluate_inner_candidate,
)
from dermatofusion.experiments.surface import (
    DEFAULT_OPTIONAL_DATA_PATHS,
    DEFAULT_REQUIRED_SURFACE_PATHS,
    ImmutableSurfaceManifest,
    SurfaceEntry,
    SurfaceVerificationResult,
    build_immutable_surface_manifest,
    save_immutable_surface_manifest,
    sha256_file,
    verify_immutable_surface,
)

__all__ = [
    "CampaignPolicy",
    "CampaignStatus",
    "CircuitBreakerTrippedError",
    "ColabBackend",
    "ComputeBackend",
    "ComputeJobResult",
    "ComputeJobSpec",
    "CriticVerdict",
    "DEFAULT_OPTIONAL_DATA_PATHS",
    "DEFAULT_REQUIRED_SURFACE_PATHS",
    "DryRunBackend",
    "ExperimentHypothesis",
    "ExperimentLedger",
    "ExternalPromotionRecord",
    "HitlApprovalRequiredError",
    "ImmutableSurfaceManifest",
    "InnerEvalSummary",
    "InnerObjectiveConfig",
    "InnerSiteMetrics",
    "LedgerEntry",
    "ObjectiveDecision",
    "QuotaExceededError",
    "SurfaceEntry",
    "SurfaceIntegrityError",
    "SurfaceVerificationResult",
    "build_immutable_surface_manifest",
    "compute_inner_score",
    "evaluate_inner_candidate",
    "run_inner_evaluation",
    "save_immutable_surface_manifest",
    "save_inner_eval_report",
    "sha256_file",
    "verify_immutable_surface",
]
