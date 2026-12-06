"""Tests for Phase 1 Foundation Probes, DeLong, OOD, CBR, Calibration & CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dermatofusion.cli import main as cli_main
from dermatofusion.data.dedup import build_leakage_free_splits, deduplicate_records
from dermatofusion.data.isic_client import ISICRecord, records_to_parquet
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.data.webdataset_shards import build_webdataset_shards
from dermatofusion.embeddings.extractor import extract_embeddings_from_shards
from dermatofusion.embeddings.registry import get_backbone_entry
from dermatofusion.embeddings.store import EmbeddingRecord
from dermatofusion.eval.metrics import load_policy_gate_config
from dermatofusion.phase1.calibration import (
    MulticlassConformalCalibrator,
    apply_temperature_scaling_array,
    compute_prevalence_adjusted_npv,
    fit_temperature_scaling,
    fit_triage_thresholds,
)
from dermatofusion.phase1.cbr import CaseBasedRetriever
from dermatofusion.phase1.ood import EmbeddingOODDetector
from dermatofusion.phase1.probes import (
    run_phase1_probe_evaluation,
    save_phase1_probe_report,
)
from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceViolationError,
    WeightLicense,
    load_track_config,
)


def test_calibration_t_guard_thresholds_npv_and_conformal() -> None:
    rng = np.random.default_rng(11)
    y = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    y_mel = np.array([False] * 150 + [True] * 50, dtype=bool)
    probs = np.concatenate(
        [
            np.clip(rng.normal(0.18, 0.12, 100), 0.01, 0.95),
            np.clip(rng.normal(0.82, 0.12, 100), 0.05, 0.99),
        ]
    )

    cal = fit_temperature_scaling(probs, y)
    assert cal.temperature >= 1.0
    cal_probs = apply_temperature_scaling_array(probs, cal.temperature)
    assert cal_probs.shape == probs.shape

    with pytest.raises(ValueError, match=">= 1.0"):
        apply_temperature_scaling_array(probs, 0.8)

    thr = fit_triage_thresholds(
        cal_probs,
        y.astype(bool),
        y_mel,
        malignant_min_sensitivity=0.95,
        melanoma_min_sensitivity=0.95,
    )
    assert 0.0 < thr.tau_green_max <= thr.tau_red_min < 1.0
    assert thr.oof_malignant_sensitivity >= 0.95
    assert thr.oof_melanoma_sensitivity is not None and thr.oof_melanoma_sensitivity >= 0.95

    npv = compute_prevalence_adjusted_npv(0.95, 0.50, prevalence=0.13)
    expected = (0.50 * 0.87) / (0.50 * 0.87 + 0.05 * 0.13)
    assert npv == pytest.approx(expected)

    # Conformal prediction sets
    classes = [DiagnosisClass.NEVUS, DiagnosisClass.MELANOMA, DiagnosisClass.BENIGN_KERATOSIS]
    oof_cls_probs = np.tile([0.7, 0.2, 0.1], (60, 1))
    y_cls = [DiagnosisClass.NEVUS] * 45 + [DiagnosisClass.MELANOMA] * 15
    oof_cls_probs[45:] = [0.15, 0.75, 0.10]
    conf = MulticlassConformalCalibrator.fit(oof_cls_probs, y_cls, classes, alpha=0.05)
    sets = conf.predict_sets(oof_cls_probs)
    cov, mean_sz, _ = conf.evaluate_sets(sets, y_cls)
    assert cov >= 0.93
    assert mean_sz >= 1.0


def test_ood_detector_and_provenance(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))

    # ID embeddings clustered in first 8 dims
    train_id = np.zeros((120, 16), dtype=np.float32)
    train_id[:, :8] = rng.normal(loc=1.0, scale=0.25, size=(120, 8))
    test_id = np.zeros((40, 16), dtype=np.float32)
    test_id[:, :8] = rng.normal(loc=1.0, scale=0.25, size=(40, 8))

    # Non-skin OOD embeddings in orthogonal dims 8..16
    ext_ood = np.zeros((30, 16), dtype=np.float32)
    ext_ood[:, 8:] = rng.normal(loc=3.0, scale=0.2, size=(30, 8))

    det = EmbeddingOODDetector.fit(
        train_id,
        license_tiers=[DataLicenseTier.OSI_PERMISSIVE] * len(train_id),
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
        track=comm_plus,
        k_neighbors=5,
        id_quantile=0.98,
    )
    rep = det.evaluate(test_id, ood_embeddings=ext_ood)
    assert rep.ood_abstention_rate == 1.0
    assert rep.auroc_id_vs_ood is not None and rep.auroc_id_vs_ood > 0.99

    ood_dir = tmp_path / "ood_art"
    det.save(ood_dir)
    reloaded = EmbeddingOODDetector.load(ood_dir, track=comm_plus)
    assert np.allclose(reloaded.score(ext_ood), det.score(ext_ood), atol=1e-2)

    # Commercial track rejects NC_RESEARCH OOD data and CC-BY-NC-ND weights
    with pytest.raises(ProvenanceViolationError, match="ood tier"):
        EmbeddingOODDetector.fit(
            train_id,
            license_tiers=[DataLicenseTier.NC_RESEARCH] * len(train_id),
            weight_licenses=[WeightLicense.APACHE_2_0],
            track=comm_plus,
        )
    with pytest.raises(ProvenanceViolationError, match="weight license"):
        EmbeddingOODDetector.fit(
            train_id,
            license_tiers=[DataLicenseTier.OSI_PERMISSIVE] * len(train_id),
            weight_licenses=[WeightLicense.CC_BY_NC_ND_4_0],
            track=comm_plus,
        )


def test_cbr_retriever_and_provenance(tmp_path: Path) -> None:
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    rng = np.random.default_rng(31)

    train_emb = np.zeros((40, 12), dtype=np.float32)
    train_recs: list[EmbeddingRecord] = []
    for i in range(40):
        is_mal = i >= 20
        train_emb[i, 0 if not is_mal else 1] = 2.0
        train_emb[i] += rng.normal(0.0, 0.05, size=12)
        train_recs.append(
            EmbeddingRecord(
                row_index=i,
                isic_id=f"ISIC_TR_{i:02d}",
                shard_name="shard-000000.tar",
                pre_norm_l2=2.0,
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                hospital_cluster="mskcc",
                fine_class=(
                    DiagnosisClass.MELANOMA.value if is_mal else DiagnosisClass.NEVUS.value
                ),
                binary_malignant=is_mal,
                is_melanoma=is_mal,
            )
        )

    cbr = CaseBasedRetriever.fit(
        train_emb,
        train_recs,
        weight_licenses=[WeightLicense.APACHE_2_0],
        backbone_keys=["dinov2_large_reg4"],
        track=comm_plus,
    )

    test_emb = np.zeros((10, 12), dtype=np.float32)
    test_recs: list[EmbeddingRecord] = []
    for i in range(10):
        is_mal = i >= 5
        test_emb[i, 0 if not is_mal else 1] = 2.0
        test_recs.append(
            EmbeddingRecord(
                row_index=i,
                isic_id=f"ISIC_TE_{i:02d}",
                shard_name="shard-000001.tar",
                pre_norm_l2=2.0,
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                hospital_cluster="hiba",
                fine_class=(
                    DiagnosisClass.MELANOMA.value if is_mal else DiagnosisClass.NEVUS.value
                ),
                binary_malignant=is_mal,
                is_melanoma=is_mal,
            )
        )

    metrics = cbr.evaluate(test_emb, test_recs, top_k=3, knn_k=5)
    assert metrics.top1_binary_accuracy == 1.0
    assert metrics.knn_malignancy_auroc == 1.0

    cbr_dir = tmp_path / "cbr_art"
    cbr.save(cbr_dir)
    reloaded = CaseBasedRetriever.load(cbr_dir, track=comm_plus)
    nbrs = reloaded.query(test_emb[:2], top_k=2)
    assert len(nbrs) == 2 and nbrs[0][0].binary_malignant is False

    # NC data in CBR rejected on commercial track
    nc_recs = [train_recs[0].model_copy(update={"license_tier": DataLicenseTier.NC_RESEARCH})]
    with pytest.raises(ProvenanceViolationError, match="cbr tier"):
        CaseBasedRetriever.fit(
            train_emb[:1],
            nc_recs,
            weight_licenses=[WeightLicense.APACHE_2_0],
            track=comm_plus,
        )


def test_phase1_probes_end_to_end_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    records: list[ISICRecord] = []
    # Build 120 records across mskcc (train/test), hiba (train/test), plus 10 NC barcelona records
    for i in range(130):
        if i < 60:
            site = "mskcc"
            tier = DataLicenseTier.OSI_PERMISSIVE
        elif i < 120:
            site = "hiba"
            tier = DataLicenseTier.OSI_PERMISSIVE
        else:
            site = "barcelona"
            tier = DataLicenseTier.NC_RESEARCH

        is_mal = (i % 2) == 0
        # Metadata intentionally weak/noisy so Vision Probe beats Metadata Floor by >> +0.08
        records.append(
            ISICRecord(
                isic_id=f"ISIC_P1_{i:03d}",
                hospital_cluster=site,
                license_tier=tier,
                diagnosis_confirm_type="histopathology",
                fine_class=(
                    DiagnosisClass.MELANOMA
                    if is_mal
                    else DiagnosisClass.BENIGN_KERATOSIS
                ),
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                is_hard_benign_mimic=(not is_mal),
                age_approx=float(rng.normal(52.0, 10.0)),
                sex="male" if (i % 3 == 0) else "female",
                anatom_site="trunk",
            )
        )

    reg_path = tmp_path / "reg.parquet"
    records_to_parquet(records, reg_path)

    # Encode deterministic pixel signal in synthetic shards
    def _loader(rec: ISICRecord) -> Image.Image:
        # Malignant -> strong red channel; Benign -> strong blue channel
        if rec.binary_malignant:
            return Image.new("RGB", (32, 32), (220, 40, 40))
        return Image.new("RGB", (32, 32), (40, 40, 220))

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(records, _loader, shards_dir, max_samples_per_shard=50)

    class _SignalEncoder:
        def __init__(self, key: str, dim: int) -> None:
            self.spec = get_backbone_entry(key)
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size
            self.dim = dim

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            rows: list[np.ndarray] = []
            for img in images:
                px = np.asarray(img, dtype=np.float32)[0, 0]
                v = rng.normal(0.0, 0.15, size=self.dim).astype(np.float32)
                v[0] = (px[0] - px[2]) / 100.0
                v[1] = px[0] / 255.0
                rows.append(v)
            return np.vstack(rows)

    d2_dir = tmp_path / "emb_d2"
    ms_dir = tmp_path / "emb_ms"
    dl_dir = tmp_path / "emb_dl"
    extract_embeddings_from_shards(shards_dir, _SignalEncoder("dinov2_large_reg4", 12), d2_dir)
    extract_embeddings_from_shards(shards_dir, _SignalEncoder("medsiglip_448", 12), ms_dir)
    extract_embeddings_from_shards(shards_dir, _SignalEncoder("dermlip", 8), dl_dir)

    # External OOD store (orthogonal vectors)
    ood_recs = [
        ISICRecord(
            isic_id=f"NONSKIN_{i:02d}",
            hospital_cluster="anonymous",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
        )
        for i in range(12)
    ]
    ood_shards = tmp_path / "ood_shards"
    build_webdataset_shards(
        ood_recs,
        lambda r: Image.new("RGB", (32, 32), (10, 240, 10)),
        ood_shards,
        max_samples_per_shard=12,
    )

    class _OODEncoder:
        def __init__(self, key: str, dim: int) -> None:
            self.spec = get_backbone_entry(key)
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size
            self.dim = dim

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            arr = np.zeros((len(images), self.dim), dtype=np.float32)
            arr[:, -3:] = 4.0
            return arr

    ood_d2_dir = tmp_path / "ood_d2"
    ood_ms_dir = tmp_path / "ood_ms"
    extract_embeddings_from_shards(ood_shards, _OODEncoder("dinov2_large_reg4", 12), ood_d2_dir)
    extract_embeddings_from_shards(ood_shards, _OODEncoder("medsiglip_448", 12), ood_ms_dir)

    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    policy = load_policy_gate_config(Path("configs/gates/policy_gates.yaml"))
    unique_recs, dedup_audit = deduplicate_records(records)
    split_manifest = build_leakage_free_splits(unique_recs, dedup_audit, comm_plus)
    splits_path = tmp_path / "split_manifest.json"
    splits_path.write_text(split_manifest.model_dump_json(indent=2), encoding="utf-8")

    # Run fused multi-backbone probes across logistic, mlp, and lgbm
    for ptype in ("logistic", "mlp", "lgbm"):
        report = run_phase1_probe_evaluation(
            unique_recs,
            split_manifest,
            [d2_dir, ms_dir],
            comm_plus,
            probe_type=ptype,
            dedup_audit=dedup_audit,
            ood_embedding_dirs=[ood_d2_dir, ood_ms_dir],
            policy=policy,
            n_bootstrap=40,
            artifacts_dir=tmp_path / f"art_{ptype}",
        )
        assert report.macro_vision_auroc is not None and report.macro_vision_auroc > 0.95
        assert report.macro_auroc_gain_over_metadata is not None
        assert report.macro_auroc_gain_over_metadata >= 0.08
        assert report.pooled_delong_vs_metadata is not None
        assert report.pooled_delong_vs_metadata.p_value < 0.01
        assert report.min_calibration_temperature is not None
        assert report.min_calibration_temperature >= 1.0
        assert report.gate_verdict is not None
        assert report.gate_verdict.decision == "PASS"

    save_phase1_probe_report(report, tmp_path / "rep_out")
    assert (tmp_path / "rep_out" / "phase1_probe_report.json").is_file()
    assert (tmp_path / "rep_out" / "phase1_probe_report.md").is_file()

    # Commercial track rejects NC-ND dermlip store
    with pytest.raises(ProvenanceViolationError, match="weight license"):
        run_phase1_probe_evaluation(
            unique_recs,
            split_manifest,
            [dl_dir],
            comm_plus,
            n_bootstrap=20,
        )

    # CLI run-phase1-probes end-to-end
    cli_out = tmp_path / "cli_phase1"
    assert (
        cli_main(
            [
                "run-phase1-probes",
                "--registry",
                str(reg_path),
                "--splits",
                str(splits_path),
                "--track",
                "configs/tracks/commercial_plus.yaml",
                "--embeddings",
                str(d2_dir),
                str(ms_dir),
                "--ood-embeddings",
                str(ood_d2_dir),
                str(ood_ms_dir),
                "--probe",
                "logistic",
                "--n-bootstrap",
                "30",
                "--ledger",
                str(tmp_path / "ledger.jsonl"),
                "--hitl-approved-by",
                "pytest_human_reviewer",
                "--output-dir",
                str(cli_out),
            ]
        )
        == 0
    )
    cli_rep = json.loads((cli_out / "phase1_probe_report.json").read_text(encoding="utf-8"))
    assert cli_rep["gate_verdict"]["decision"] == "PASS"


def test_phase1_subcohort_stratification_exposes_simpsons_paradox(tmp_path: Path) -> None:
    """Stratified sub-cohort reporting separates MEL-SELF mobile vs RPA clinical holdouts."""
    rng = np.random.default_rng(123)
    records: list[ISICRecord] = []
    # Train on mskcc (40 records), holdout on sydney_rpa mixing MEL-SELF (coll 485) & RPA (coll 215)
    for i in range(40):
        is_mal = (i % 2) == 0
        records.append(
            ISICRecord(
                isic_id=f"ISIC_TR_{i:03d}",
                hospital_cluster="mskcc",
                attribution="Memorial Sloan Kettering Cancer Center",
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type="histopathology",
                fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.NEVUS,
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                is_hard_benign_mimic=(not is_mal),
                age_approx=65.0 if is_mal else 35.0,
                sex="male" if is_mal else "female",
                anatom_site="trunk",
            )
        )
    for i in range(16):
        is_mal = i < 4
        records.append(
            ISICRecord(
                isic_id=f"ISIC_MS_{i:03d}",
                hospital_cluster="sydney_rpa",
                attribution="MEL-SELF Trial",
                source_collection_ids=[485],
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type="single image expert consensus",
                fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.NEVUS,
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                age_approx=60.0 if is_mal else 58.0,
                sex="male",
                anatom_site="trunk",
            )
        )
    for i in range(16):
        is_mal = i < 10
        records.append(
            ISICRecord(
                isic_id=f"ISIC_RPA_{i:03d}",
                hospital_cluster="sydney_rpa",
                attribution="Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital",
                source_collection_ids=[215],
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type="histopathology",
                fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.NEVUS,
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                is_hard_benign_mimic=(not is_mal),
                age_approx=55.0 if is_mal else 48.0,
                sex="female",
                anatom_site="trunk",
            )
        )

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        records,
        lambda r: Image.new(
            "RGB",
            (32, 32),
            (220, 40, 40) if r.binary_malignant else (40, 40, 220),
        ),
        shards_dir,
        max_samples_per_shard=100,
    )

    class _ColorEncoder:
        def __init__(self) -> None:
            self.spec = get_backbone_entry("dinov2_large_reg4")
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            arr = np.zeros((len(images), 12), dtype=np.float32)
            for idx, img in enumerate(images):
                px = np.asarray(img, dtype=np.float32)
                arr[idx, 0] = float(px[:, :, 0].mean() - px[:, :, 2].mean()) / 255.0
                arr[idx, 1:] = rng.normal(0.0, 0.05, size=11)
            return arr

    emb_dir = tmp_path / "emb_d2"
    extract_embeddings_from_shards(shards_dir, _ColorEncoder(), emb_dir)
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    unique_recs, dedup_audit = deduplicate_records(records, phash_max_hamming=-1)
    split_manifest = build_leakage_free_splits(unique_recs, dedup_audit, comm_plus)

    report = run_phase1_probe_evaluation(
        unique_recs,
        split_manifest,
        emb_dir,
        comm_plus,
        probe_type="logistic",
        dedup_audit=dedup_audit,
        n_bootstrap=20,
        min_subcohort_samples=6,
    )
    sydney_fold = next(f for f in report.folds if f.holdout_site == "sydney_rpa")
    sub_names = {sc.subcohort_name for sc in sydney_fold.subcohorts}
    assert sub_names == {"mel_self_mobile", "sydney_rpa_clinical"}

    out_dir = tmp_path / "rep_subcohort"
    save_phase1_probe_report(report, out_dir)
    md_text = (out_dir / "phase1_probe_report.md").read_text(encoding="utf-8")
    assert "Stratified Sub-Cohorts" in md_text
    assert "mel_self_mobile" in md_text
    assert "sydney_rpa_clinical" in md_text


def test_phase1_logistic_l2_exclude_train_sites_and_oof_export(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    records: list[ISICRecord] = []
    for i in range(42):
        if i < 14:
            site = "mskcc"
        elif i < 28:
            site = "hiba"
        else:
            site = "vienna_queensland_milk"
        is_mal = (i % 2) == 0 if site != "vienna_queensland_milk" else False
        records.append(
            ISICRecord(
                isic_id=f"ISIC_L2_{i:03d}",
                hospital_cluster=site,
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type="histopathology",
                fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.NEVUS,
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                is_hard_benign_mimic=(not is_mal and i % 4 == 1),
                age_approx=55.0 if is_mal else 35.0,
                sex="male" if is_mal else "female",
                anatom_site="trunk",
            )
        )

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        records,
        lambda r: Image.new(
            "RGB", (32, 32), (230, 30, 30) if r.binary_malignant else (30, 30, 230)
        ),
        shards_dir,
        max_samples_per_shard=42,
    )

    class _L2Enc:
        def __init__(self) -> None:
            self.spec = get_backbone_entry("eva02_large")
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            arr = rng.normal(0.0, 0.2, size=(len(images), 12)).astype(np.float32)
            for idx, img in enumerate(images):
                px = np.asarray(img, dtype=np.float32)
                arr[idx, 0] = 3.0 if px[:, :, 0].mean() > px[:, :, 2].mean() else -3.0
            return arr

    emb_dir = tmp_path / "emb_eva"
    extract_embeddings_from_shards(shards_dir, _L2Enc(), emb_dir)
    track = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    unique_recs, dedup_audit = deduplicate_records(records, phash_max_hamming=-1)
    split_manifest = build_leakage_free_splits(unique_recs, dedup_audit, track)

    art_dir = tmp_path / "art_l2"
    rep = run_phase1_probe_evaluation(
        unique_recs,
        split_manifest,
        emb_dir,
        track,
        probe_type="logistic_l2",
        dedup_audit=dedup_audit,
        exclude_train_sites=["vienna_queensland_milk"],
        hard_mimic_weight=2.0,
        n_bootstrap=20,
        artifacts_dir=art_dir,
    )
    assert rep.probe_type == "logistic_l2"
    assert rep.macro_vision_auroc is not None and rep.macro_vision_auroc > 0.90
    msk_fold = next(f for f in rep.folds if f.holdout_site == "mskcc")
    assert msk_fold.n_train == 14
    oof_file = art_dir / "fold_mskcc_oof_predictions.parquet"
    assert oof_file.is_file()
    import pyarrow.parquet as pq

    oof_tbl = pq.read_table(oof_file)
    assert set(oof_tbl.column_names) >= {
        "isic_id",
        "y_malignant",
        "is_melanoma",
        "hospital_cluster",
        "vision_cal_prob",
    }
    assert "vienna_queensland_milk" not in set(oof_tbl["hospital_cluster"].to_pylist())


def test_fit_temperature_scaling_with_prior_bias_and_guard() -> None:
    rng = np.random.default_rng(123)
    # Imbalanced labels (8% positive) with prior-shifted balanced-like probabilities (~0.35 mean)
    y = np.array([0] * 460 + [1] * 40, dtype=np.int64)
    p_neg = np.clip(rng.beta(1.5, 3.0, size=460), 0.02, 0.90)
    p_pos = np.clip(rng.beta(4.0, 1.5, size=40), 0.10, 0.99)
    probs = np.concatenate([p_neg, p_pos])

    cal = fit_temperature_scaling(probs, y, fit_bias=True)
    assert cal.temperature >= 1.0
    assert cal.bias < -0.5
    assert cal.ece_after < cal.ece_before

    cal_probs = apply_temperature_scaling_array(probs, cal.temperature, bias=cal.bias)
    assert abs(float(np.mean(cal_probs)) - float(np.mean(y))) < 0.02

    with pytest.raises(ValueError, match=">= 1.0"):
        apply_temperature_scaling_array(probs, 0.9, bias=-1.0)


def test_phase1_hospital_loho_inner_cv_and_prior_bias_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    records: list[ISICRecord] = []
    # 4 sites: mskcc & hiba (outer holdouts), imperial_derm12345 & anonymous (train_pool)
    sites = ["mskcc", "hiba", "imperial_derm12345", "anonymous"]
    for s_idx, site in enumerate(sites):
        for i in range(20):
            # Imbalanced ~15% malignant so prior bias != 0 when class_weight="balanced"
            is_mal = i < 3
            records.append(
                ISICRecord(
                    isic_id=f"ISIC_HL_{s_idx}_{i:02d}",
                    hospital_cluster=site,
                    license_tier=DataLicenseTier.OSI_PERMISSIVE,
                    diagnosis_confirm_type="histopathology",
                    fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.NEVUS,
                    binary_malignant=is_mal,
                    is_melanoma=is_mal,
                    is_hard_benign_mimic=(not is_mal and i % 3 == 0),
                    age_approx=60.0 if is_mal else 40.0,
                    sex="male",
                    anatom_site="trunk",
                )
            )

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        records,
        lambda r: Image.new(
            "RGB", (32, 32), (240, 20, 20) if r.binary_malignant else (20, 20, 240)
        ),
        shards_dir,
        max_samples_per_shard=100,
    )

    class _LohoEnc:
        def __init__(self) -> None:
            self.spec = get_backbone_entry("dinov2_large_reg4")
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            arr = rng.normal(0.0, 0.15, size=(len(images), 10)).astype(np.float32)
            for idx, img in enumerate(images):
                px = np.asarray(img, dtype=np.float32)
                arr[idx, 0] = 3.0 if px[:, :, 0].mean() > px[:, :, 2].mean() else -3.0
            return arr

    emb_dir = tmp_path / "emb_d2"
    extract_embeddings_from_shards(shards_dir, _LohoEnc(), emb_dir)
    track = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    unique_recs, dedup_audit = deduplicate_records(records, phash_max_hamming=-1)
    split_manifest = build_leakage_free_splits(unique_recs, dedup_audit, track)

    reg_path = tmp_path / "reg.parquet"
    sp_path = tmp_path / "splits.json"
    out_dir = tmp_path / "p1_loho_out"
    records_to_parquet(unique_recs, reg_path)
    sp_path.write_text(split_manifest.model_dump_json(indent=2), encoding="utf-8")

    rc = cli_main(
        [
            "run-phase1-probes",
            "--registry",
            str(reg_path),
            "--splits",
            str(sp_path),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--embeddings",
            str(emb_dir),
            "--probe",
            "logistic_l2",
            "--inner-cv-mode",
            "hospital_loho",
            "--calibrate-prior-bias",
            "--n-bootstrap",
            "20",
            "--ledger",
            str(tmp_path / "ledger_loho.jsonl"),
            "--hitl-approved-by",
            "pytest_human_reviewer",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "phase1_probe_report.json").read_text(encoding="utf-8"))
    assert rep["inner_cv_mode"] == "hospital_loho"
    assert rep["calibrate_prior_bias"] is True
    valid_folds = [f for f in rep["folds"] if f["calibration"] is not None]
    assert valid_folds
    assert all(f["calibration"]["temperature"] >= 1.0 for f in valid_folds)
    assert any(abs(f["calibration"]["bias"]) > 1e-3 for f in valid_folds)

    out_min = tmp_path / "p1_min_site_out"
    rc_min = cli_main(
        [
            "run-phase1-probes",
            "--registry",
            str(reg_path),
            "--splits",
            str(sp_path),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--embeddings",
            str(emb_dir),
            "--probe",
            "logistic_l2",
            "--inner-cv-mode",
            "hospital_loho",
            "--calibrate-prior-bias",
            "--threshold-mode",
            "min_site",
            "--min-site-positives",
            "3",
            "--min-site-target-sensitivity",
            "0.95",
            "--conformal-max-samples",
            "25",
            "--n-bootstrap",
            "20",
            "--ledger",
            str(tmp_path / "ledger_loho.jsonl"),
            "--hitl-approved-by",
            "pytest_human_reviewer",
            "--output-dir",
            str(out_min),
        ]
    )
    assert rc_min == 0
    rep_min = json.loads((out_min / "phase1_probe_report.json").read_text(encoding="utf-8"))
    assert rep_min["threshold_mode"] == "min_site"
    valid_min = [f for f in rep_min["folds"] if f["thresholds"] is not None]
    assert valid_min
    assert all(f["conformal_coverage"] is not None for f in valid_min)
    by_fold_pooled = {f["holdout_site"]: f["thresholds"]["tau_green_max"] for f in valid_folds}
    for f in valid_min:
        assert f["thresholds"]["tau_green_max"] <= by_fold_pooled[f["holdout_site"]] + 1e-6


def test_phase1_stress_test_sites_excluded_from_train_and_gates(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    records: list[ISICRecord] = []
    emb_list: list[np.ndarray] = []

    def _add(isic_id: str, site: str, mal: bool, confirm: str) -> None:
        records.append(
            ISICRecord(
                isic_id=isic_id,
                hospital_cluster=site,
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type=confirm,
                fine_class=DiagnosisClass.MELANOMA if mal else DiagnosisClass.NEVUS,
                binary_malignant=mal,
                is_melanoma=mal,
                is_hard_benign_mimic=(not mal and confirm == "histopathology"),
                age_approx=55.0 if mal else 40.0,
                sex="male",
                anatom_site="posterior torso",
                clin_size_long_diam_mm=6.0 if mal else 3.0,
                patient_id=f"PAT_{isic_id}",
            )
        )
        vec = rng.normal(0.0, 0.2, size=8).astype(np.float32)
        vec[0] = 2.0 if mal else -2.0
        vec /= np.linalg.norm(vec)
        emb_list.append(vec)

    for i in range(12):
        _add(f"ISIC_MSK_{i}", "mskcc", i % 2 == 0, "histopathology")
    for i in range(12):
        _add(f"ISIC_ATH_{i}", "athens", i % 2 == 0, "histopathology")
    for i in range(12):
        _add(f"ISIC_MS_{i}", "mel_self_mobile", i < 4, "single image expert consensus")

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        records,
        lambda r: Image.new(
            "RGB", (32, 32), (240, 20, 20) if r.binary_malignant else (20, 20, 240)
        ),
        shards_dir,
        max_samples_per_shard=100,
    )
    emb_by_id = {r.isic_id: v for r, v in zip(records, emb_list, strict=True)}

    class _StressEncoder:
        def __init__(self) -> None:
            self.spec = get_backbone_entry("dinov2_large_reg4")
            self.model_id = self.spec.default_model_id
            self.img_size = self.spec.default_img_size

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            arr = np.zeros((len(images), 8), dtype=np.float32)
            for idx, img in enumerate(images):
                px = np.asarray(img, dtype=np.float32)
                arr[idx, 0] = 1.0 if px[0, 0, 0] > 128 else -1.0
                arr[idx, 1:] = rng.normal(0.0, 0.05, size=7)
            return arr

    _ = emb_by_id
    emb_dir = tmp_path / "emb_stress"
    extract_embeddings_from_shards(shards_dir, _StressEncoder(), emb_dir)
    comm_osi = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    unique_recs, dedup_audit = deduplicate_records(records, phash_max_hamming=-1)
    manifest = build_leakage_free_splits(unique_recs, dedup_audit, comm_osi)

    reg_path = tmp_path / "reg.parquet"
    sp_path = tmp_path / "split_manifest.json"
    records_to_parquet(unique_recs, reg_path)
    sp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    out_base = tmp_path / "out_base"
    out_stress = tmp_path / "out_stress"
    assert (
        cli_main(
            [
                "run-phase1-probes",
                "--registry",
                str(reg_path),
                "--splits",
                str(sp_path),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--embeddings",
                str(emb_dir),
                "--probe",
                "logistic_l2",
                "--exclude-train-sites",
                "mel_self_mobile",
                "--n-bootstrap",
                "20",
                "--ledger",
                str(tmp_path / "ledger_stress.jsonl"),
                "--hitl-approved-by",
                "pytest_human_reviewer",
                "--output-dir",
                str(out_base),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "run-phase1-probes",
                "--registry",
                str(reg_path),
                "--splits",
                str(sp_path),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--embeddings",
                str(emb_dir),
                "--probe",
                "logistic_l2",
                "--stress-test-sites",
                "mel_self_mobile",
                "--n-bootstrap",
                "20",
                "--ledger",
                str(tmp_path / "ledger_stress.jsonl"),
                "--hitl-approved-by",
                "pytest_human_reviewer",
                "--output-dir",
                str(out_stress),
            ]
        )
        == 0
    )

    rep_base = json.loads((out_base / "phase1_probe_report.json").read_text(encoding="utf-8"))
    rep_stress = json.loads((out_stress / "phase1_probe_report.json").read_text(encoding="utf-8"))
    assert rep_stress["macro_vision_auroc"] == rep_base["macro_vision_auroc"]
    assert rep_stress["gate_verdict"] == rep_base["gate_verdict"]
    assert len(rep_stress["stress_test_benchmarks"]) == 1
    st = rep_stress["stress_test_benchmarks"][0]
    assert st["site_name"] == "mel_self_mobile"
    assert st["n_samples"] == 12
    assert st["n_histopath_malignant"] == 0
    assert st["note"] == "zero_histopath_malignant_consensus_only"
    st_parquet = out_stress / "artifacts" / "fold_mskcc_stress_mel_self_mobile_predictions.parquet"
    assert st_parquet.is_file()
    md_text = (out_stress / "phase1_probe_report.md").read_text(encoding="utf-8")
    assert "Separate Stress-Test Benchmarks" in md_text
    assert "mel_self_mobile" in md_text
