"""FastAPI server for the DermaFusion local Research Use Only (RUO) prototype."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from PIL import Image

from dermatofusion.inference import RUO_DISCLAIMER, InferenceEngine
from dermatofusion.longitudinal import evaluate_longitudinal_change, validate_identifier

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _safe_image_suffix(filename: str | None) -> str:
    if not filename:
        return ".png"
    suffix = Path(filename).suffix.lower()
    return suffix if suffix in _ALLOWED_EXTENSIONS else ".png"


def create_app(
    *,
    onnx_path: Path | None = None,
    ood_dir: Path | None = None,
    cbr_dir: Path | None = None,
    embeddings_dir: Path | None = None,
    second_branch_parquet: Path | None = None,
    runtime_dir: Path = Path("runtime_data"),
    temperature: float = 1.719557,
    bias: float = -2.163619,
    embedding_extractor: Callable[[Image.Image], np.ndarray] | None = None,
) -> FastAPI:
    """Create the offline-first FastAPI RUO web application."""
    runtime_root = Path(runtime_dir).resolve()
    images_dir = runtime_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    db_path = runtime_root / "dermatofusion.sqlite"

    engine = InferenceEngine(
        onnx_path=onnx_path,
        ood_dir=ood_dir,
        cbr_dir=cbr_dir,
        embeddings_dir=embeddings_dir,
        second_branch_parquet=second_branch_parquet,
        history_db=db_path,
        temperature=temperature,
        bias=bias,
        embedding_extractor=embedding_extractor,
    )

    app = FastAPI(
        title="DermaFusion RUO Local Workbench",
        version="0.1.0",
        description=RUO_DISCLAIMER,
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        if not _STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=500, detail="Static index.html missing")
        return HTMLResponse(_STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ruo_disclaimer": RUO_DISCLAIMER,
            "model_deployment_status": engine.deployment_status,
            "onnx_loaded": engine.onnx_branch is not None,
            "onnx_model_name": (
                engine.onnx_branch.model_path.name
                if engine.onnx_branch is not None
                else None
            ),
            "ood_loaded": engine.ood_detector is not None,
            "cbr_loaded": engine.cbr_retriever is not None,
            "embeddings_loaded": engine.precomputed_bank is not None,
            "second_branch_loaded": (
                engine.precomputed_bank is not None
                and engine.precomputed_bank.has_predictions
            ),
            "runtime_dir": str(runtime_root),
        }

    @app.post("/api/analyze")
    async def analyze(
        image: UploadFile = File(...),
        patient_id: str = Form(...),
        lesion_id: str = Form(...),
        diameter_mm: float | None = Form(None),
        anatomical_site: str | None = Form(None),
        clinical_red_flag: bool = Form(False),
        notes: str = Form(""),
        top_k: int = Form(5),
    ) -> dict[str, Any]:
        try:
            pid = validate_identifier(patient_id, "patient_id")
            lid = validate_identifier(lesion_id, "lesion_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        payload = await image.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded image is empty")
        if len(payload) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded image exceeds 25 MB limit")

        suffix = _safe_image_suffix(image.filename)
        dest_path = images_dir / f"{pid}_{lid}_{uuid.uuid4().hex[:12]}{suffix}"
        dest_path.write_bytes(payload)

        try:
            report = engine.analyze_image(
                dest_path,
                patient_id=pid,
                lesion_id=lid,
                diameter_mm=diameter_mm,
                anatomical_site=anatomical_site,
                clinical_red_flag=clinical_red_flag,
                notes=notes,
                source_filename=image.filename,
                top_k=max(1, min(20, int(top_k))),
                save_visit=True,
            )
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Inference failed: {exc}") from exc

        return report.to_dict()

    @app.get("/api/lesions")
    def list_lesions() -> dict[str, Any]:
        assert engine.history_store is not None
        return {"lesions": engine.history_store.list_lesions()}

    @app.get("/api/lesions/{patient_id}/{lesion_id}")
    def get_lesion_timeline(patient_id: str, lesion_id: str) -> dict[str, Any]:
        assert engine.history_store is not None
        try:
            pid = validate_identifier(patient_id, "patient_id")
            lid = validate_identifier(lesion_id, "lesion_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        timeline = engine.history_store.get_lesion_timeline(pid, lid)
        if not timeline:
            raise HTTPException(status_code=404, detail="Lesion timeline not found")
        return {
            "patient_id": pid,
            "lesion_id": lid,
            "timeline": [rec.to_dict() for rec in timeline],
        }

    @app.get("/api/visits/{visit_id}/image")
    def get_visit_image(visit_id: str) -> FileResponse:
        assert engine.history_store is not None
        try:
            vid = validate_identifier(visit_id, "visit_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rec = engine.history_store.get_visit(vid)
        if rec is None:
            raise HTTPException(status_code=404, detail="Visit not found")

        img_resolved = Path(rec.image_path).resolve()
        if not img_resolved.is_relative_to(images_dir) or not img_resolved.exists():
            raise HTTPException(status_code=404, detail="Visit image unavailable")
        return FileResponse(img_resolved)

    @app.get("/api/visits/{visit_id}/export.md", response_class=PlainTextResponse)
    def export_visit_markdown(visit_id: str) -> PlainTextResponse:
        assert engine.history_store is not None
        try:
            vid = validate_identifier(visit_id, "visit_id")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        rec = engine.history_store.get_visit(vid)
        if rec is None:
            raise HTTPException(status_code=404, detail="Visit not found")

        timeline = engine.history_store.get_lesion_timeline(rec.patient_id, rec.lesion_id)
        prior_visits = [
            item for item in timeline if item.visit_index < rec.visit_index
        ]
        comp = evaluate_longitudinal_change(
            current_prob=rec.calibrated_malignancy_prob,
            current_embedding=rec.dinov2_embedding,
            current_diameter_mm=rec.diameter_mm,
            prior_visits=prior_visits,
            policy=engine.longitudinal_policy,
        )

        lines = [
            f"# DermaFusion RUO Visit Report — `{rec.patient_id}/{rec.lesion_id}` "
            f"(T{rec.visit_index})",
            "",
            f"> **{RUO_DISCLAIMER}**",
            f"> Deployment Gate Status: `{engine.deployment_status}`",
            "",
            f"- **Visit ID**: `{rec.visit_id}`",
            f"- **Recorded At**: `{rec.recorded_at}`",
            f"- **Triage Zone (System 1)**: `{rec.triage_zone}`",
            f"- **Calibrated Malignancy Prob**: `{rec.calibrated_malignancy_prob:.4f}` "
            f"(raw `{rec.raw_malignancy_prob:.4f}`)",
            f"- **Escalation Flags**: `{rec.escalation_flags}`",
            f"- **Preflight Passed**: `{rec.preflight_passed}`",
            f"- **Diameter (mm)**: `{rec.diameter_mm}` | **Site**: `{rec.anatomical_site}`",
            f"- **Longitudinal Status**: `{comp.status}` | "
            f"**Delta Risk**: `{comp.delta_risk}` | "
            f"**Visual Drift**: `{comp.visual_drift_cosine}` | "
            f"**Diameter Delta**: `{comp.diameter_delta_mm}`",
            f"- **Longitudinal Flags**: `{comp.flags}`",
            f"- **Notes**: {rec.notes or 'None'}",
            f"- **Image SHA-256**: `{rec.image_sha256}`",
        ]
        filename = f"dermatofusion_{rec.patient_id}_{rec.lesion_id}_T{rec.visit_index}.md"
        return PlainTextResponse(
            content="\n".join(lines),
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return app
