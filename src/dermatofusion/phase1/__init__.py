"""Phase 1 Foundation Probes, OOD detection, CBR, and calibration."""

from dermatofusion.phase1.calibration import (
    CalibrationSummary,
    MulticlassConformalCalibrator,
    TriageThresholdSummary,
    apply_temperature_scaling_array,
    compute_prevalence_adjusted_npv,
    evaluate_operating_point,
    fit_temperature_scaling,
    fit_triage_thresholds,
    probs_to_logits,
)
from dermatofusion.phase1.cbr import (
    CaseBasedRetriever,
    CBRManifest,
    CBRMetrics,
    CBRNeighbor,
)
from dermatofusion.phase1.ood import (
    EmbeddingOODDetector,
    OODArtifactMetadata,
    OODBenchmarkReport,
)
from dermatofusion.phase1.probes import (
    FoldPhase1Result,
    Phase1ProbeReport,
    ProbeType,
    run_phase1_probe_evaluation,
    save_phase1_probe_report,
)

__all__ = [
    "CBRManifest",
    "CBRMetrics",
    "CBRNeighbor",
    "CalibrationSummary",
    "CaseBasedRetriever",
    "EmbeddingOODDetector",
    "FoldPhase1Result",
    "MulticlassConformalCalibrator",
    "OODArtifactMetadata",
    "OODBenchmarkReport",
    "Phase1ProbeReport",
    "ProbeType",
    "TriageThresholdSummary",
    "apply_temperature_scaling_array",
    "compute_prevalence_adjusted_npv",
    "evaluate_operating_point",
    "fit_temperature_scaling",
    "fit_triage_thresholds",
    "probs_to_logits",
    "run_phase1_probe_evaluation",
    "save_phase1_probe_report",
]
