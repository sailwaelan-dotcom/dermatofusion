"""Unified local RUO inference engine: preflight + ONNX + OOD + CBR + Longitudinal + System 1."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from dermatofusion.decision.resolver import (
    DecisionInputs,
    DecisionPolicy,
    TriageDecision,
    TriageZone,
    resolve_triage_decision,
)
from dermatofusion.embeddings.store import sha256_file
from dermatofusion.inference.preflight import (
    PreflightConfig,
    PreflightResult,
    run_image_preflight,
)
from dermatofusion.longitudinal import (
    LesionHistoryStore,
    LongitudinalComparison,
    LongitudinalPolicy,
    VisitRecord,
    evaluate_longitudinal_change,
)
from dermatofusion.phase1.calibration import apply_temperature_scaling_array
from dermatofusion.phase1.cbr import CaseBasedRetriever, CBRNeighbor
from dermatofusion.phase1.ood import EmbeddingOODDetector
from dermatofusion.provenance import TrackConfig

RUO_DISCLAIMER = (
    "RESEARCH USE ONLY (RUO) — Not a medical device (SaMD/CE/FDA). "
    "Do not use for clinical diagnosis or patient management."
)
DEFAULT_DEPLOYMENT_STATUS = "RESEARCH_PROTOTYPE_BLOCK_DEPLOY"

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _logit(prob: float) -> float:
    p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


_ISIC_ID_RE = re.compile(r"(ISIC_\d+)", re.IGNORECASE)


def extract_isic_id(name: str | None) -> str | None:
    """Extract canonical uppercase ISIC_XXXX identifier from a filename if present."""
    if not name:
        return None
    match = _ISIC_ID_RE.search(name)
    return match.group(1).upper() if match else None


class PrecomputedDINOv2Bank:
    """Memory-mapped lookup bank of real DINOv2 embeddings and probe predictions."""

    def __init__(
        self,
        embeddings_dir: Path,
        predictions_parquet: Path | None = None,
        *,
        prob_column: str = "vision_cal_prob",
    ) -> None:
        emb_root = Path(embeddings_dir)
        npy_path = emb_root / "embeddings.npy"
        idx_path = emb_root / "index.parquet"
        if not npy_path.exists() or not idx_path.exists():
            raise FileNotFoundError(
                f"Expected embeddings.npy and index.parquet in {emb_root}"
            )
        self._embeddings = np.load(npy_path, mmap_mode="r", allow_pickle=False)
        idx_table = pq.read_table(idx_path, columns=["isic_id", "row_index"])
        isic_col = idx_table.column("isic_id").to_pylist()
        row_col = idx_table.column("row_index").to_pylist()
        self._id_to_row: dict[str, int] = {
            str(iid).upper(): int(ridx)
            for iid, ridx in zip(isic_col, row_col, strict=True)
        }
        self._id_to_prob: dict[str, float] = {}
        if predictions_parquet is not None and Path(predictions_parquet).exists():
            pred_table = pq.read_table(
                predictions_parquet,
                columns=["isic_id", prob_column],
            )
            p_ids = pred_table.column("isic_id").to_pylist()
            p_vals = pred_table.column(prob_column).to_pylist()
            self._id_to_prob = {
                str(iid).upper(): float(val)
                for iid, val in zip(p_ids, p_vals, strict=True)
                if val is not None
            }

    @property
    def has_predictions(self) -> bool:
        """Return True if second-branch DINOv2 predictions are loaded."""
        return bool(self._id_to_prob)

    def lookup(self, isic_id: str | None) -> tuple[np.ndarray | None, float | None]:
        """Return ``(embedding_f32, second_branch_prob)`` for a known ISIC ID."""
        if not isic_id:
            return None, None
        key = isic_id.upper()
        row_idx = self._id_to_row.get(key)
        emb = (
            np.array(self._embeddings[row_idx], dtype=np.float32, copy=True)
            if row_idx is not None
            else None
        )
        prob = self._id_to_prob.get(key)
        return emb, prob


def preprocess_image_for_convnext(image: Path | Image.Image, size: int = 384) -> np.ndarray:
    """Preprocess an RGB image into NCHW float32 tensor with ImageNet normalization."""
    if isinstance(image, Path):
        with Image.open(image) as opened:
            pil_img = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        pil_img = ImageOps.exif_transpose(image).convert("RGB")
    resized = pil_img.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    normed = (chw - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.expand_dims(normed, axis=0).astype(np.float32)


class OnnxConvNeXtBranch:
    """CPU ONNXRuntime wrapper for exported ConvNeXtV2 malignancy binary classifier."""

    def __init__(
        self,
        model_path: Path,
        *,
        temperature: float = 1.719557,
        bias: float = -2.163619,
        input_size: int | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime is required for local ONNX inference. "
                "Install with: pip install -e '.[edge]'"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self.temperature = float(temperature)
        self.bias = float(bias)
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        if input_size is not None:
            self.input_size = int(input_size)
        else:
            shape = getattr(input_meta, "shape", None) or []
            if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.input_size = int(shape[2])
            else:
                self.input_size = 384

    def predict(self, image: Path | Image.Image) -> tuple[float, float, float]:
        """Return ``(logit, raw_prob, calibrated_prob)`` for an input image."""
        tensor = preprocess_image_for_convnext(image, size=self.input_size)
        outputs = self.session.run(None, {self.input_name: tensor})
        logit = float(np.asarray(outputs[0]).ravel()[0])
        raw_prob = float(np.clip(_sigmoid(logit), 1e-6, 1.0 - 1e-6))
        cal_arr = apply_temperature_scaling_array(
            np.array([raw_prob], dtype=np.float64),
            self.temperature,
            bias=self.bias,
        )
        calibrated_prob = float(cal_arr[0])
        return logit, raw_prob, calibrated_prob


@dataclass(frozen=True)
class InferenceReport:
    """Complete structured output from the local RUO inference pipeline."""

    case_id: str
    generated_at: str
    image_path: str
    image_sha256: str
    ruo_disclaimer: str
    model_deployment_status: str
    onnx_model_name: str | None
    onnx_logit: float | None
    raw_malignancy_prob: float
    calibrated_malignancy_prob: float
    second_branch_prob: float | None = None
    branch_offline: bool = True
    branch_disagreement: float = 0.0
    ood_distance: float | None = None
    ood_abstain: bool = False
    preflight: PreflightResult = field(default=...)  # type: ignore[assignment]
    decision: TriageDecision = field(default=...)  # type: ignore[assignment]
    longitudinal: LongitudinalComparison = field(default=...)  # type: ignore[assignment]
    cbr_neighbors: list[CBRNeighbor] = field(default_factory=list)
    visit_record: VisitRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize full report to JSON-compatible dictionary."""
        return {
            "case_id": self.case_id,
            "generated_at": self.generated_at,
            "image_path": self.image_path,
            "image_sha256": self.image_sha256,
            "ruo_disclaimer": self.ruo_disclaimer,
            "model_deployment_status": self.model_deployment_status,
            "onnx_model_name": self.onnx_model_name,
            "onnx_logit": round(self.onnx_logit, 6) if self.onnx_logit is not None else None,
            "raw_malignancy_prob": round(self.raw_malignancy_prob, 6),
            "calibrated_malignancy_prob": round(self.calibrated_malignancy_prob, 6),
            "second_branch_prob": (
                round(self.second_branch_prob, 6)
                if self.second_branch_prob is not None
                else None
            ),
            "branch_offline": self.branch_offline,
            "branch_disagreement": round(self.branch_disagreement, 6),
            "ood_distance": (
                round(self.ood_distance, 6) if self.ood_distance is not None else None
            ),
            "ood_abstain": self.ood_abstain,
            "preflight": self.preflight.to_dict(),
            "decision": {
                "case_id": self.decision.case_id,
                "triage_zone": self.decision.triage_zone.value,
                "escalation_flags": [f.value for f in self.decision.escalation_flags],
                "calibrated_risk_score": round(
                    self.decision.calibrated_risk_score, 6
                ),
                "prior_adjusted_risk_score": round(
                    self.decision.prior_adjusted_risk_score, 6
                ),
                "requires_dermatology_review": self.decision.requires_dermatology_review,
                "abstain": self.decision.abstain,
                "summary_fr": self.decision.summary_fr,
            },
            "longitudinal": self.longitudinal.to_dict(),
            "cbr_neighbors": [
                {
                    "rank": n.rank,
                    "isic_id": n.isic_id,
                    "cosine_similarity": round(n.cosine_similarity, 4),
                    "binary_malignant": n.binary_malignant,
                    "fine_class": n.fine_class,
                    "hospital_cluster": n.hospital_cluster,
                    "diagnosis_confirm_type": n.diagnosis_confirm_type,
                }
                for n in self.cbr_neighbors
            ],
            "visit_record": (
                self.visit_record.to_dict() if self.visit_record is not None else None
            ),
        }

    def to_markdown(self) -> str:
        """Render a concise, auditable RUO Markdown report."""
        lines = [
            f"# DermaFusion RUO Report — `{self.case_id}`",
            "",
            f"> **{self.ruo_disclaimer}**",
            f"> Deployment Gate Status: `{self.model_deployment_status}`",
            "",
            "## 1. Triage & Risk Summary",
            f"- **Triage Zone (System 1)**: `{self.decision.triage_zone.value}`",
            f"- **System 1 Summary**: {self.decision.summary_fr}",
            f"- **Calibrated Malignancy Prob**: `{self.calibrated_malignancy_prob:.4f}` "
            f"(raw `{self.raw_malignancy_prob:.4f}`)",
            f"- **Second Branch Prob (DINOv2)**: "
            f"`{self.second_branch_prob:.4f}`"
            if self.second_branch_prob is not None
            else "- **Second Branch Prob (DINOv2)**: `None (offline)`",
            f"- **Branch Offline (Single-Branch Guard)**: `{self.branch_offline}`",
            f"- **Escalation Flags**: "
            f"`{[f.value for f in self.decision.escalation_flags]}`",
            "",
            "## 2. Image Quality Preflight",
            f"- **Passed**: `{self.preflight.passed}` "
            f"({self.preflight.width}x{self.preflight.height}, "
            f"lap_var={self.preflight.laplacian_var:.1f}, "
            f"luma={self.preflight.mean_luma:.1f})",
            f"- **Reasons**: `{self.preflight.reasons}`",
            "",
            "## 3. Longitudinal Comparison",
            f"- **Status**: `{self.longitudinal.status}` "
            f"(has_prior=`{self.longitudinal.has_prior}`)",
        ]
        if self.longitudinal.has_prior:
            delta_str = (
                f"{self.longitudinal.delta_risk:+.4f}"
                if self.longitudinal.delta_risk is not None
                else "N/A"
            )
            drift_str = (
                f"{self.longitudinal.visual_drift_cosine:.4f}"
                if self.longitudinal.visual_drift_cosine is not None
                else "N/A"
            )
            diam_str = (
                f"{self.longitudinal.diameter_delta_mm:+.1f} mm"
                if self.longitudinal.diameter_delta_mm is not None
                else "N/A"
            )
            lines.extend(
                [
                    f"- **Prior Visit**: `{self.longitudinal.prior_visit_id}` "
                    f"(T{self.longitudinal.prior_visit_index}, "
                    f"prob={self.longitudinal.prior_calibrated_prob:.4f}, "
                    f"zone={self.longitudinal.prior_triage_zone})",
                    f"- **Delta Risk**: `{delta_str}` | "
                    f"**Visual Drift (Cosine)**: `{drift_str}` | "
                    f"**Diameter Delta**: `{diam_str}`",
                    f"- **Longitudinal Flags**: `{self.longitudinal.flags}`",
                ]
            )
        if self.cbr_neighbors:
            lines.extend(["", "## 4. Top-K Similar Reference Cases (CBR)"])
            for n in self.cbr_neighbors:
                if n.binary_malignant is True:
                    label = "Malignant"
                elif n.binary_malignant is False:
                    label = "Benign"
                else:
                    label = "Unknown"
                lines.append(
                    f"- #{n.rank}: `{n.isic_id}` | sim={n.cosine_similarity:.3f} | "
                    f"{label} ({n.fine_class}) | {n.hospital_cluster}"
                )
        lines.extend(
            [
                "",
                "---",
                f"Generated at `{self.generated_at}` | Image SHA-256: `{self.image_sha256}`",
            ]
        )
        return "\n".join(lines)


class InferenceEngine:
    """Orchestrates preflight, ONNX scoring, OOD, CBR, longitudinal memory, and System 1."""

    def __init__(
        self,
        *,
        onnx_path: Path | None = None,
        ood_dir: Path | None = None,
        cbr_dir: Path | None = None,
        embeddings_dir: Path | None = None,
        second_branch_parquet: Path | None = None,
        history_db: Path | None = None,
        temperature: float = 1.719557,
        bias: float = -2.163619,
        deployment_status: str = DEFAULT_DEPLOYMENT_STATUS,
        decision_policy: DecisionPolicy | None = None,
        longitudinal_policy: LongitudinalPolicy | None = None,
        preflight_config: PreflightConfig | None = None,
        embedding_extractor: Callable[[Image.Image], np.ndarray] | None = None,
        track: TrackConfig | None = None,
    ) -> None:
        self.onnx_branch = (
            OnnxConvNeXtBranch(onnx_path, temperature=temperature, bias=bias)
            if onnx_path is not None
            else None
        )
        self.ood_detector = (
            EmbeddingOODDetector.load(ood_dir, track=track)
            if ood_dir is not None and ood_dir.exists()
            else None
        )
        self.cbr_retriever = (
            CaseBasedRetriever.load(cbr_dir, track=track)
            if cbr_dir is not None and cbr_dir.exists()
            else None
        )
        self.precomputed_bank = (
            PrecomputedDINOv2Bank(embeddings_dir, second_branch_parquet)
            if embeddings_dir is not None and embeddings_dir.exists()
            else None
        )
        self.history_store = (
            LesionHistoryStore(history_db) if history_db is not None else None
        )
        self.deployment_status = deployment_status
        # Prevent double temperature scaling: OnnxConvNeXtBranch already calibrates probs.
        self.decision_policy = decision_policy or DecisionPolicy(calibration_temperature=1.0)
        self.longitudinal_policy = longitudinal_policy or LongitudinalPolicy()
        self.preflight_config = preflight_config or PreflightConfig()
        self.embedding_extractor = embedding_extractor

    def analyze_image(
        self,
        image_path: Path,
        *,
        case_id: str | None = None,
        patient_id: str | None = None,
        lesion_id: str | None = None,
        diameter_mm: float | None = None,
        anatomical_site: str | None = None,
        clinical_red_flag: bool = False,
        notes: str = "",
        dinov2_embedding: np.ndarray | list[float] | None = None,
        second_branch_prob: float | None = None,
        source_filename: str | None = None,
        top_k: int = 5,
        save_visit: bool = True,
    ) -> InferenceReport:
        """Run full RUO inference pipeline on a local image file."""
        img_path = Path(image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")

        image_sha256 = sha256_file(img_path)
        resolved_case_id = case_id or f"local_{image_sha256[:12]}"
        preflight = run_image_preflight(img_path, self.preflight_config)

        onnx_logit: float | None = None
        if self.onnx_branch is not None:
            onnx_logit, raw_prob, onnx_cal_prob = self.onnx_branch.predict(img_path)
            onnx_offline = False
            onnx_name: str | None = self.onnx_branch.model_path.name
        else:
            raw_prob = 0.5
            onnx_cal_prob = 0.5
            onnx_offline = True
            onnx_name = None

        emb_vec: np.ndarray | None = None
        resolved_second_prob = second_branch_prob
        if self.precomputed_bank is not None:
            isic_key = extract_isic_id(source_filename) or extract_isic_id(img_path.name)
            bank_emb, bank_prob = self.precomputed_bank.lookup(isic_key)
            if dinov2_embedding is None and bank_emb is not None:
                emb_vec = bank_emb
            if resolved_second_prob is None and bank_prob is not None:
                resolved_second_prob = bank_prob

        if emb_vec is None:
            if dinov2_embedding is not None:
                emb_vec = np.asarray(dinov2_embedding, dtype=np.float32).ravel()
            elif self.embedding_extractor is not None:
                with Image.open(img_path) as opened:
                    emb_vec = np.asarray(
                        self.embedding_extractor(
                            ImageOps.exif_transpose(opened).convert("RGB")
                        ),
                        dtype=np.float32,
                    ).ravel()

        # Dual-branch logit-mean when both ONNX and DINOv2 branch are active;
        # otherwise keep branch_offline=True so System 1 blocks silent GREEN.
        if resolved_second_prob is not None and not onnx_offline:
            branch_offline = False
            branch_disagreement = abs(float(onnx_cal_prob) - float(resolved_second_prob))
            calibrated_prob = float(
                _sigmoid(
                    0.5 * (_logit(onnx_cal_prob) + _logit(float(resolved_second_prob)))
                )
            )
        else:
            branch_offline = True
            branch_disagreement = 0.0
            calibrated_prob = float(onnx_cal_prob)

        ood_distance: float | None = None
        ood_abstain = False
        if emb_vec is not None and self.ood_detector is not None:
            q_2d = emb_vec.reshape(1, -1)
            ood_distance = float(self.ood_detector.score(q_2d)[0])
            ood_abstain = bool(self.ood_detector.predict_abstain(q_2d)[0])

        cbr_neighbors: list[CBRNeighbor] = []
        if emb_vec is not None and self.cbr_retriever is not None:
            cbr_neighbors = self.cbr_retriever.query(
                emb_vec.reshape(1, -1),
                top_k=top_k,
            )[0]

        prior_visits: list[VisitRecord] = []
        if self.history_store is not None and patient_id and lesion_id:
            prior_visits = self.history_store.get_lesion_timeline(patient_id, lesion_id)

        longitudinal = evaluate_longitudinal_change(
            current_prob=calibrated_prob,
            current_embedding=emb_vec,
            current_diameter_mm=diameter_mm,
            prior_visits=prior_visits,
            policy=self.longitudinal_policy,
        )

        # Bridge non-probabilistic longitudinal escalations (visual drift, mismatch,
        # diameter growth) into sealed resolve_triage_decision via delta threshold.
        effective_delta_for_system1 = (
            max(
                longitudinal.delta_risk or 0.0,
                max(self.longitudinal_policy.delta_risk_escalation_threshold, 0.10),
            )
            if longitudinal.should_escalate_longitudinal
            else longitudinal.delta_risk
        )
        prior_zone_enum = (
            TriageZone.RED_PRIORITY_DERMATOLOGY
            if longitudinal.any_prior_red_zone
            else (
                TriageZone(longitudinal.prior_triage_zone)
                if longitudinal.prior_triage_zone is not None
                else None
            )
        )
        decision = resolve_triage_decision(
            DecisionInputs(
                case_id=resolved_case_id,
                raw_malignancy_prob=calibrated_prob,
                branch_disagreement=branch_disagreement,
                branch_offline=branch_offline,
                ood_abstain=ood_abstain,
                preflight_failed=not preflight.passed,
                longitudinal_delta_risk=effective_delta_for_system1,
                prior_triage_zone=prior_zone_enum,
                clinical_red_flag=bool(
                    clinical_red_flag or longitudinal.clinical_red_flag_triggered
                ),
            ),
            self.decision_policy,
        )

        visit_record: VisitRecord | None = None
        if (
            save_visit
            and self.history_store is not None
            and patient_id is not None
            and lesion_id is not None
        ):
            visit_record = self.history_store.record_visit(
                patient_id=patient_id,
                lesion_id=lesion_id,
                image_sha256=image_sha256,
                image_path=str(img_path),
                raw_malignancy_prob=raw_prob,
                calibrated_malignancy_prob=calibrated_prob,
                triage_zone=decision.triage_zone.value,
                escalation_flags=[f.value for f in decision.escalation_flags],
                preflight_passed=preflight.passed,
                diameter_mm=diameter_mm,
                anatomical_site=anatomical_site,
                clinical_red_flag=bool(
                    clinical_red_flag or longitudinal.clinical_red_flag_triggered
                ),
                notes=notes,
                dinov2_embedding=emb_vec,
            )

        return InferenceReport(
            case_id=resolved_case_id,
            generated_at=datetime.now(UTC).isoformat(),
            image_path=str(img_path),
            image_sha256=image_sha256,
            ruo_disclaimer=RUO_DISCLAIMER,
            model_deployment_status=self.deployment_status,
            onnx_model_name=onnx_name,
            onnx_logit=onnx_logit,
            raw_malignancy_prob=raw_prob,
            calibrated_malignancy_prob=calibrated_prob,
            second_branch_prob=resolved_second_prob,
            branch_offline=branch_offline,
            branch_disagreement=branch_disagreement,
            ood_distance=ood_distance,
            ood_abstain=ood_abstain,
            preflight=preflight,
            decision=decision,
            longitudinal=longitudinal,
            cbr_neighbors=cbr_neighbors,
            visit_record=visit_record,
        )
