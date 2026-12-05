"""Tests for image preflight, unified inference engine, CLI, and FastAPI RUO app."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from dermatofusion.app import create_app
from dermatofusion.cli import main as cli_main
from dermatofusion.decision.resolver import EscalationFlag, TriageZone
from dermatofusion.embeddings.store import EmbeddingRecord
from dermatofusion.inference import (
    DEFAULT_DEPLOYMENT_STATUS,
    RUO_DISCLAIMER,
    InferenceEngine,
    preprocess_image_for_convnext,
    run_image_preflight,
)
from dermatofusion.longitudinal import LesionHistoryStore
from dermatofusion.phase1.cbr import CaseBasedRetriever
from dermatofusion.phase1.ood import EmbeddingOODDetector
from dermatofusion.provenance import DataLicenseTier, WeightLicense


def _make_crisp_lesion_image(path: Path, *, seed: int = 42, size: int = 256) -> Path:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    center = size / 2.0
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    base = np.full((size, size, 3), 185.0, dtype=np.float32)
    mask = dist < (size * 0.24)
    base[mask] = np.array([95.0, 58.0, 44.0], dtype=np.float32)
    texture = rng.normal(0.0, 14.0, size=(size, size, 3)).astype(np.float32)
    arr = np.clip(base + texture, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)
    return path


def test_preprocess_image_for_convnext_shape(tmp_path: Path) -> None:
    img = _make_crisp_lesion_image(tmp_path / "prep.png", size=256)
    tensor = preprocess_image_for_convnext(img)
    assert tensor.shape == (1, 3, 384, 384)
    assert tensor.dtype == np.float32


def test_run_image_preflight_pass_and_failures(tmp_path: Path) -> None:
    crisp = _make_crisp_lesion_image(tmp_path / "crisp.png")
    res_ok = run_image_preflight(crisp)
    assert res_ok.passed is True
    assert res_ok.reasons == []

    # Low resolution
    low_res = tmp_path / "small.png"
    Image.new("RGB", (64, 64), color=(120, 100, 90)).save(low_res)
    res_small = run_image_preflight(low_res)
    assert res_small.passed is False
    assert any(r.startswith("LOW_RESOLUTION") for r in res_small.reasons)
    assert any(r.startswith("BLURRY_IMAGE") for r in res_small.reasons)

    # Underexposed dark image
    dark = tmp_path / "dark.png"
    Image.new("RGB", (256, 256), color=(5, 5, 5)).save(dark)
    res_dark = run_image_preflight(dark)
    assert res_dark.passed is False
    assert any(r.startswith("UNDEREXPOSED") for r in res_dark.reasons)


def test_inference_engine_single_branch_and_longitudinal_escalation(
    tmp_path: Path,
) -> None:
    img0 = _make_crisp_lesion_image(tmp_path / "t0.png", seed=1)
    img1 = _make_crisp_lesion_image(tmp_path / "t1.png", seed=2)
    db_path = tmp_path / "ruo.sqlite"

    engine = InferenceEngine(onnx_path=None, history_db=db_path)

    # Without ONNX: branch_offline=True must forbid GREEN_LOW_RISK
    rep0 = engine.analyze_image(img0, patient_id="PAT_1", lesion_id="LES_1", diameter_mm=4.0)
    assert rep0.branch_offline is True
    assert rep0.decision.triage_zone != TriageZone.GREEN_LOW_RISK
    assert EscalationFlag.BRANCH_OFFLINE in rep0.decision.escalation_flags
    assert RUO_DISCLAIMER in rep0.to_markdown()
    assert DEFAULT_DEPLOYMENT_STATUS in rep0.to_markdown()

    class _FakeBranch:
        model_path = Path("fake_convnextv2.onnx")

        def __init__(self, probs: list[float]) -> None:
            self._probs = probs
            self._idx = 0

        def predict(self, _image: Path | Image.Image) -> tuple[float, float, float]:
            p = self._probs[self._idx]
            self._idx += 1
            return 0.0, p, p

    # Verify T=1.0 prevents double-temperature scaling and visual drift blocks GREEN
    # even when delta_risk == 0.0 and second_branch_prob makes branch_offline == False.
    engine.onnx_branch = _FakeBranch([0.05, 0.05])  # type: ignore[assignment]
    engine.history_store = LesionHistoryStore(tmp_path / "ruo2.sqlite")

    emb0 = [1.0, 0.0, 0.0, 0.0]
    emb_drift = [0.78, float(np.sqrt(1.0 - 0.78**2)), 0.0, 0.0]  # drift = 0.22 >= 0.18

    r_t0 = engine.analyze_image(
        img0,
        patient_id="PAT_2",
        lesion_id="LES_A",
        diameter_mm=5.0,
        dinov2_embedding=emb0,
        second_branch_prob=0.05,
    )
    assert r_t0.decision.calibrated_risk_score == pytest.approx(0.05, abs=1e-6)
    assert r_t0.decision.triage_zone == TriageZone.GREEN_LOW_RISK

    r_t1 = engine.analyze_image(
        img1,
        patient_id="PAT_2",
        lesion_id="LES_A",
        diameter_mm=5.0,
        dinov2_embedding=emb_drift,
        second_branch_prob=0.05,
    )
    assert r_t1.longitudinal.delta_risk == pytest.approx(0.0)
    assert r_t1.longitudinal.should_escalate_longitudinal is True
    assert EscalationFlag.LONGITUDINAL_ESCALATION in r_t1.decision.escalation_flags
    assert r_t1.decision.triage_zone != TriageZone.GREEN_LOW_RISK


def test_inference_engine_real_ood_and_cbr(tmp_path: Path) -> None:
    img = _make_crisp_lesion_image(tmp_path / "ood_cbr.png")
    rng = np.random.default_rng(7)
    train_emb = rng.normal(0.0, 0.05, size=(40, 8)).astype(np.float32)
    train_emb[:, 0] += 1.0

    ood = EmbeddingOODDetector.fit(
        train_emb,
        license_tiers=[DataLicenseTier.OSI_PERMISSIVE] * len(train_emb),
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
        id_quantile=0.95,
    )
    ood_dir = tmp_path / "ood"
    ood.save(ood_dir)

    cbr_records = [
        EmbeddingRecord(
            row_index=i,
            isic_id=f"ISIC_{i:04d}",
            shard_name="shard_00000.tar",
            pre_norm_l2=1.0,
            fine_class="NV" if i < 4 else "MEL",
            binary_malignant=i >= 4,
            hospital_cluster="hiba",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            diagnosis_confirm_type="histopathology",
        )
        for i in range(5)
    ]
    cbr = CaseBasedRetriever.fit(
        train_emb[:5],
        cbr_records,
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
    )
    cbr_dir = tmp_path / "cbr"
    cbr.save(cbr_dir)

    engine = InferenceEngine(ood_dir=ood_dir, cbr_dir=cbr_dir)
    far_emb = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 25.0], dtype=np.float32)
    rep = engine.analyze_image(img, dinov2_embedding=far_emb, top_k=3, save_visit=False)
    assert rep.ood_abstain is True
    assert EscalationFlag.OOD_ABSTAIN in rep.decision.escalation_flags
    assert len(rep.cbr_neighbors) == 3
    rep_dict = rep.to_dict()
    assert "cosine_similarity" in rep_dict["cbr_neighbors"][0]
    assert "ISIC_" in rep.to_markdown()


def test_cli_predict_and_history(tmp_path: Path, capsys) -> None:
    img = _make_crisp_lesion_image(tmp_path / "cli_lesion.png")
    db_path = tmp_path / "cli.sqlite"
    out_md = tmp_path / "report.md"

    rc = cli_main(
        [
            "predict",
            "--image",
            str(img),
            "--history-db",
            str(db_path),
            "--patient-id",
            "PAT_CLI",
            "--lesion-id",
            "LES_CLI",
            "--diameter-mm",
            "6.0",
            "--format",
            "markdown",
            "--output",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_md.exists()
    assert DEFAULT_DEPLOYMENT_STATUS in out_md.read_text(encoding="utf-8")

    capsys.readouterr()
    rc_hist = cli_main(
        [
            "history",
            "--history-db",
            str(db_path),
            "--patient-id",
            "PAT_CLI",
            "--lesion-id",
            "LES_CLI",
            "--format",
            "json",
        ]
    )
    assert rc_hist == 0
    hist_out = json.loads(capsys.readouterr().out)
    assert len(hist_out) == 1
    assert hist_out[0]["patient_id"] == "PAT_CLI"


def test_fastapi_ruo_app_endpoints(tmp_path: Path) -> None:
    img0 = _make_crisp_lesion_image(tmp_path / "api_t0.png", seed=10)
    img1 = _make_crisp_lesion_image(tmp_path / "api_t1.png", seed=11)
    runtime_dir = tmp_path / "runtime_data"

    app = create_app(
        runtime_dir=runtime_dir,
        embedding_extractor=lambda _im: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "RESEARCH USE ONLY (RUO)" in home.text
    assert DEFAULT_DEPLOYMENT_STATUS in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["model_deployment_status"] == DEFAULT_DEPLOYMENT_STATUS

    # Invalid identifier rejected
    with open(img0, "rb") as fh:
        bad = client.post(
            "/api/analyze",
            files={"image": ("t0.png", fh, "image/png")},
            data={"patient_id": "../bad", "lesion_id": "LES_1"},
        )
    assert bad.status_code == 400

    # T0 upload
    with open(img0, "rb") as fh:
        res0 = client.post(
            "/api/analyze",
            files={"image": ("t0.png", fh, "image/png")},
            data={
                "patient_id": "PAT_WEB",
                "lesion_id": "LES_WEB",
                "diameter_mm": "4.0",
                "anatomical_site": "arm",
            },
        )
    assert res0.status_code == 200
    d0 = res0.json()
    assert d0["longitudinal"]["status"] == "BASELINE"
    visit_id_0 = d0["visit_record"]["visit_id"]

    # T1 upload with rapid diameter growth
    with open(img1, "rb") as fh:
        res1 = client.post(
            "/api/analyze",
            files={"image": ("t1.png", fh, "image/png")},
            data={
                "patient_id": "PAT_WEB",
                "lesion_id": "LES_WEB",
                "diameter_mm": "8.0",
            },
        )
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["longitudinal"]["status"] == "ESCALATE"
    assert d1["longitudinal"]["diameter_delta_mm"] == 4.0
    assert "CLINICAL_RED_FLAG" in d1["decision"]["escalation_flags"]

    lesions = client.get("/api/lesions")
    assert lesions.status_code == 200
    assert len(lesions.json()["lesions"]) == 1

    tl = client.get("/api/lesions/PAT_WEB/LES_WEB")
    assert tl.status_code == 200
    assert len(tl.json()["timeline"]) == 2

    img_resp = client.get(f"/api/visits/{visit_id_0}/image")
    assert img_resp.status_code == 200

    md_resp = client.get(f"/api/visits/{visit_id_0}/export.md")
    assert md_resp.status_code == 200
    assert "RESEARCH USE ONLY (RUO)" in md_resp.text


def test_precomputed_dinov2_bank_dual_branch_and_unknown_fallback(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(99)
    train_emb = rng.normal(0.0, 0.05, size=(40, 8)).astype(np.float32)
    train_emb[:, 0] += 1.0

    emb_dir = tmp_path / "dinov2"
    emb_dir.mkdir()
    np.save(emb_dir / "embeddings.npy", train_emb[:5])
    pq.write_table(
        pa.table(
            {
                "isic_id": [f"ISIC_{i:07d}" for i in range(5)],
                "row_index": list(range(5)),
            }
        ),
        emb_dir / "index.parquet",
    )
    pred_path = tmp_path / "preds.parquet"
    pq.write_table(
        pa.table(
            {
                "isic_id": [f"ISIC_{i:07d}" for i in range(5)],
                "vision_cal_prob": [0.04, 0.05, 0.25, 0.70, 0.85],
            }
        ),
        pred_path,
    )

    ood = EmbeddingOODDetector.fit(
        train_emb,
        license_tiers=[DataLicenseTier.OSI_PERMISSIVE] * len(train_emb),
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
        id_quantile=0.95,
    )
    ood_dir = tmp_path / "ood"
    ood.save(ood_dir)

    cbr_records = [
        EmbeddingRecord(
            row_index=i,
            isic_id=f"ISIC_{i:07d}",
            shard_name="shard_00000.tar",
            pre_norm_l2=1.0,
            fine_class="NV" if i < 4 else "MEL",
            binary_malignant=i >= 4,
            hospital_cluster="hiba",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            diagnosis_confirm_type="histopathology",
        )
        for i in range(5)
    ]
    cbr = CaseBasedRetriever.fit(
        train_emb[:5],
        cbr_records,
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
    )
    cbr_dir = tmp_path / "cbr"
    cbr.save(cbr_dir)

    class _LowRiskBranch:
        model_path = Path("fake_convnextv2.onnx")

        def predict(self, _image: Path | Image.Image) -> tuple[float, float, float]:
            return -3.0, 0.05, 0.05

    app = create_app(
        ood_dir=ood_dir,
        cbr_dir=cbr_dir,
        embeddings_dir=emb_dir,
        second_branch_parquet=pred_path,
        runtime_dir=tmp_path / "rt",
    )
    # Inject fake ONNX branch on the app's engine? Test directly via InferenceEngine
    # and also check /api/health reports second_branch_loaded=True.
    client = TestClient(app)
    health = client.get("/api/health").json()
    assert health["embeddings_loaded"] is True
    assert health["second_branch_loaded"] is True

    engine = InferenceEngine(
        ood_dir=ood_dir,
        cbr_dir=cbr_dir,
        embeddings_dir=emb_dir,
        second_branch_parquet=pred_path,
    )
    engine.onnx_branch = _LowRiskBranch()  # type: ignore[assignment]

    known_img = _make_crisp_lesion_image(tmp_path / "ISIC_0000001.png", seed=12)
    rep_green = engine.analyze_image(known_img, save_visit=False)
    assert rep_green.branch_offline is False
    assert rep_green.second_branch_prob == pytest.approx(0.05)
    assert rep_green.decision.triage_zone == TriageZone.GREEN_LOW_RISK
    assert rep_green.decision.escalation_flags == []
    assert len(rep_green.cbr_neighbors) == 5

    unknown_img = _make_crisp_lesion_image(tmp_path / "random_photo.png", seed=13)
    rep_unknown = engine.analyze_image(unknown_img, save_visit=False)
    assert rep_unknown.branch_offline is True
    assert rep_unknown.decision.triage_zone != TriageZone.GREEN_LOW_RISK


def test_app_security_hardening_headers_upload_and_xss(tmp_path: Path) -> None:
    runtime_dir = tmp_path / "sec_runtime"
    app = create_app(runtime_dir=runtime_dir)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert home.headers["X-Content-Type-Options"] == "nosniff"
    assert home.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in home.headers["Content-Security-Policy"]
    assert "function escapeHtml(" in home.text

    health = client.get("/api/health").json()
    assert "runtime_dir" not in health

    # Corrupt non-image upload rejected in memory before saving to disk
    bad_upload = client.post(
        "/api/analyze",
        files={"image": ("fake.png", b"not-an-image-payload", "image/png")},
        data={"patient_id": "PAT_SEC", "lesion_id": "LES_SEC"},
    )
    assert bad_upload.status_code == 400
    assert bad_upload.json()["detail"] == "Invalid or unsupported image file"
    assert list((runtime_dir / "images").iterdir()) == []
