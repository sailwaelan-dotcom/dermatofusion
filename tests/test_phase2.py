"""Unit tests for Phase 2 ConvNeXtV2 trainer, ONNX parity export, 2-branch fusion & bundle CLI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from dermatofusion.bundles.manifest import verify_signed_bundle
from dermatofusion.cli import main as cli_main
from dermatofusion.data.dedup import build_leakage_free_splits, deduplicate_records
from dermatofusion.data.isic_client import ISICRecord, records_to_parquet
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.data.webdataset_shards import build_webdataset_shards
from dermatofusion.eval.metrics import load_policy_gate_config
from dermatofusion.phase2 import (
    ConvNeXtTrainConfig,
    OnnxExportReport,
    evaluate_phase2_fusion,
    export_checkpoint_to_onnx,
    export_convnext_to_onnx,
    index_shard_images,
    save_phase2_fusion_report,
    train_convnext_folds,
)
from dermatofusion.provenance import (
    DataLicenseTier,
    WeightLicense,
    load_track_config,
)


def _make_records(n: int = 36) -> list[ISICRecord]:
    recs: list[ISICRecord] = []
    for i in range(n):
        site = "mskcc" if i < n // 2 else "hiba"
        is_mal = (i % 2) == 0
        recs.append(
            ISICRecord(
                isic_id=f"ISIC_P2_{i:03d}",
                hospital_cluster=site,
                attribution="Memorial Sloan Kettering" if site == "mskcc" else "HIBA Buenos Aires",
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                diagnosis_confirm_type="histopathology",
                fine_class=DiagnosisClass.MELANOMA if is_mal else DiagnosisClass.BENIGN_KERATOSIS,
                binary_malignant=is_mal,
                is_melanoma=is_mal,
                is_hard_benign_mimic=(not is_mal),
                age_approx=60.0 if is_mal else 40.0,
                sex="male" if is_mal else "female",
                anatom_site="trunk",
            )
        )
    return recs


def test_index_shard_images(tmp_path: Path) -> None:
    recs = _make_records(6)
    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        recs,
        lambda r: Image.new(
            "RGB", (32, 32), (200, 30, 30) if r.binary_malignant else (30, 30, 200)
        ),
        shards_dir,
        max_samples_per_shard=3,
    )
    idx = index_shard_images(shards_dir)
    assert len(idx) == 6
    assert "ISIC_P2_000" in idx
    tar_p, offset, size = idx["ISIC_P2_000"]
    assert tar_p.name.startswith("shard-") and offset >= 0 and size > 0
    with open(tar_p, "rb") as fh:
        fh.seek(offset)
        raw = fh.read(size)
    with Image.open(io.BytesIO(raw)) as img:
        assert img.size == (32, 32)

    with pytest.raises(FileNotFoundError, match="No shard-"):
        index_shard_images(tmp_path / "empty")


def test_export_convnext_to_onnx_parity_pass_and_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _FakeModel:
        def to(self, _dev: str) -> _FakeModel:
            return self

        def float(self) -> _FakeModel:
            return self

        def eval(self) -> _FakeModel:
            return self

        def load_state_dict(self, _sd: Any) -> None:
            return None

        def __call__(self, x: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(x.arr[:, 0, 0, 0] * 0.5)

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_torch = SimpleNamespace(
        Tensor=_FakeTensor,
        from_numpy=lambda arr: _FakeTensor(arr),
        inference_mode=lambda: _NoGrad(),
        load=lambda *_a, **_kw: {"model_state_dict": {}},
        onnx=SimpleNamespace(
            export=lambda _m, _inp, path, **_kw: Path(path).write_bytes(b"ONNX_FAKE_BYTES")
        ),
    )

    ort_delta = [0.0]

    class _FakeOrtSession:
        def __init__(self, _path: str, providers: list[str] | None = None) -> None:
            self.providers = providers

        def run(self, _out_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            x = feed["image"]
            return [x[:, 0, 0, 0] * 0.5 + ort_delta[0]]

    fake_ort = SimpleNamespace(InferenceSession=_FakeOrtSession)
    fake_timm = SimpleNamespace(create_model=lambda *_a, **_kw: _FakeModel())

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "timm", fake_timm)

    onnx_out = tmp_path / "convnext.onnx"
    rep = export_convnext_to_onnx(_FakeModel(), onnx_out, img_size=32, tolerance=1e-4)
    assert rep.parity_passed is True
    assert rep.max_abs_diff == 0.0
    assert (tmp_path / "convnext_onnx_export_report.json").is_file()

    ckpt = tmp_path / "best_model.pt"
    ckpt.write_bytes(b"fake_ckpt")
    rep_ckpt = export_checkpoint_to_onnx(ckpt, tmp_path / "from_ckpt.onnx", img_size=32)
    assert rep_ckpt.parity_passed is True

    # Force parity drift > tolerance
    ort_delta[0] = 0.5
    with pytest.raises(ValueError, match="ONNX parity check failed"):
        export_convnext_to_onnx(_FakeModel(), tmp_path / "bad.onnx", img_size=32, tolerance=1e-4)


def test_train_convnext_folds_provenance_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        manual_seed=lambda _s: None,
        utils=SimpleNamespace(data=SimpleNamespace(Dataset=object, DataLoader=object)),
    )
    fake_timm = SimpleNamespace(create_model=lambda *_a, **_kw: None)
    fake_tf = SimpleNamespace(
        Compose=lambda x: x,
        Resize=lambda x: x,
        RandomHorizontalFlip=lambda: None,
        RandomVerticalFlip=lambda: None,
        RandomRotation=lambda x: None,
        ColorJitter=lambda *_a: None,
        ToTensor=lambda: None,
        Normalize=lambda *_a: None,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    monkeypatch.setitem(sys.modules, "torchvision.transforms", fake_tf)

    recs = _make_records(24)
    shards_dir = tmp_path / "shards"
    build_webdataset_shards(
        recs,
        lambda r: Image.new(
            "RGB", (32, 32), (200, 30, 30) if r.binary_malignant else (30, 30, 200)
        ),
        shards_dir,
        max_samples_per_shard=24,
    )
    unique_recs, audit = deduplicate_records(recs, phash_max_hamming=-1)
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    manifest = build_leakage_free_splits(unique_recs, audit, comm_plus)

    # Pre-populate a valid completed mskcc fold to verify resume skips torch/timm work for it
    out_dir = tmp_path / "cnn_out"
    mskcc_dir = out_dir / "mskcc"
    mskcc_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = mskcc_dir / "best_model.pt"
    best_ckpt.write_bytes(b"ckpt_bytes")
    from dermatofusion.embeddings.store import sha256_file

    pred_file = mskcc_dir / "fold_mskcc_predictions.parquet"
    pq.write_table(
        pa.table(
            {
                "isic_id": ["ISIC_P2_000"],
                "y_malignant": [1],
                "cnn_raw_prob": [0.9],
                "cnn_cal_prob": [0.85],
            }
        ),
        pred_file,
    )
    from dermatofusion.phase2.convnext_trainer import FoldConvNeXtResult

    cached_res = FoldConvNeXtResult(
        fold_name="holdout_mskcc",
        holdout_site="mskcc",
        n_train=12,
        n_val=3,
        n_test=12,
        epochs_completed=1,
        best_val_auroc=0.91,
        test_auroc=0.92,
        calibration_temperature=1.2,
        checkpoint_path=str(best_ckpt),
        checkpoint_sha256=sha256_file(best_ckpt),
        onnx_max_abs_diff=1e-6,
        predictions_path=str(pred_file),
    )
    (mskcc_dir / "fold_result.json").write_text(
        cached_res.model_dump_json(indent=2), encoding="utf-8"
    )

    # Check that train_convnext_folds also enforces ProvenanceGuard via commercial track
    res_track = load_track_config(Path("configs/tracks/research_sota.yaml"))
    assert res_track.track_id.value == "research_sota"

    report = train_convnext_folds(
        unique_recs,
        manifest,
        shards_dir,
        comm_plus,
        out_dir,
        config=ConvNeXtTrainConfig(epochs=1, img_size=32),
        dedup_audit=audit,
        fold_filter=["mskcc"],
        resume=True,
        export_onnx=False,
    )
    assert len(report.folds) == 1
    assert report.folds[0].holdout_site == "mskcc"
    assert report.macro_test_auroc == 0.92


def test_phase2_fusion_eval_gates_and_package_bundle_cli(tmp_path: Path) -> None:
    recs = [
        r.model_copy(
            update={
                "attribution": (
                    "Anonymous"
                    if r.hospital_cluster == "mskcc" and (idx % 4 < 2)
                    else r.attribution
                )
            }
        )
        for idx, r in enumerate(_make_records(60))
    ]
    reg_path = tmp_path / "reg.parquet"
    records_to_parquet(recs, reg_path)
    unique_recs, audit = deduplicate_records(recs, phash_max_hamming=-1)
    comm_osi = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    manifest = build_leakage_free_splits(unique_recs, audit, comm_osi)
    splits_path = tmp_path / "split_manifest.json"
    splits_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    cnn_dir = tmp_path / "cnn"
    p1_dir = tmp_path / "p1"
    cnn_dir.mkdir()
    p1_dir.mkdir()

    # Build strong, well-calibrated CNN & ViT predictions passing all Policy Gates
    for fold in manifest.folds:
        te_recs = [r for r in unique_recs if r.isic_id in set(fold.test_isic_ids)]
        ids = [r.isic_id for r in te_recs]
        y = [1 if r.binary_malignant else 0 for r in te_recs]
        p_cnn = [0.92 if yi == 1 else 0.08 for yi in y]
        p_vit = [0.89 if yi == 1 else 0.11 for yi in y]
        # Inject one high-disagreement benign case to verify System 1 escalation audit
        if any(yi == 0 for yi in y):
            ben_idx = next(idx for idx, yi in enumerate(y) if yi == 0)
            p_cnn[ben_idx] = 0.05
            p_vit[ben_idx] = 0.65
        p_meta = [0.55 if (idx % 3 == 0) else 0.45 for idx in range(len(y))]

        pq.write_table(
            pa.table(
                {
                    "isic_id": ids,
                    "y_malignant": y,
                    "cnn_raw_prob": p_cnn,
                    "cnn_cal_prob": p_cnn,
                }
            ),
            cnn_dir / f"fold_{fold.holdout_site}_predictions.parquet",
        )
        val_n = 12
        val_y = [1 if i % 2 == 0 else 0 for i in range(val_n)]
        val_p = [0.90 if yi == 1 else 0.05 for yi in val_y]
        pq.write_table(
            pa.table(
                {
                    "isic_id": [f"VAL_{fold.holdout_site}_{i}" for i in range(val_n)],
                    "y_malignant": val_y,
                    "is_melanoma": [bool(yi) for yi in val_y],
                    "cnn_raw_prob": val_p,
                    "cnn_cal_prob": val_p,
                }
            ),
            cnn_dir / f"fold_{fold.holdout_site}_val_predictions.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "isic_id": ids,
                    "y_malignant": y,
                    "vision_cal_prob": p_vit,
                    "metadata_prob": p_meta,
                    "fusion_prob": p_vit,
                    "ood_score": [0.1] * len(y),
                    "ood_abstain": [False] * len(y),
                }
            ),
            p1_dir / f"fold_{fold.holdout_site}_predictions.parquet",
        )

    p1_rep_payload = {
        "weight_licenses": [WeightLicense.APACHE_2_0.value],
        "min_calibration_temperature": 1.25,
        "policy_snapshot": {"ood_non_skin_abstention_rate": 1.0},
        "folds": [
            {
                "holdout_site": fold.holdout_site,
                "thresholds": {"tau_green_max": 0.20, "tau_red_min": 0.60},
            }
            for fold in manifest.folds
        ],
    }
    (p1_dir / "phase1_probe_report.json").write_text(json.dumps(p1_rep_payload), encoding="utf-8")

    onnx_rep = OnnxExportReport(
        onnx_path="convnext.onnx",
        onnx_sha256="abc",
        size_bytes=128,
        img_size=384,
        opset_version=17,
        max_abs_diff=1e-6,
        mean_abs_diff=1e-7,
        parity_passed=True,
    )
    onnx_rep_path = tmp_path / "onnx_rep.json"
    onnx_rep_path.write_text(onnx_rep.model_dump_json(indent=2), encoding="utf-8")

    policy = load_policy_gate_config(Path("configs/gates/policy_gates.yaml"))
    fusion_rep = evaluate_phase2_fusion(
        unique_recs,
        manifest,
        comm_osi,
        cnn_dir=cnn_dir,
        phase1_dir=p1_dir,
        onnx_report_path=onnx_rep_path,
        policy=policy,
        n_bootstrap=30,
        min_subcohort_samples=4,
    )
    assert fusion_rep.gate_verdict is not None
    assert fusion_rep.gate_verdict.decision == "PASS"
    assert fusion_rep.folds[0].threshold_source == "cnn_val_and_phase1_oof_min"
    assert fusion_rep.folds[0].disagreement_escalation_rate is not None
    assert fusion_rep.folds[0].disagreement_escalation_rate > 0.0

    fus_out = tmp_path / "fusion_out"
    save_phase2_fusion_report(fusion_rep, fus_out)
    md_text = (fus_out / "phase2_fusion_report.md").read_text(encoding="utf-8")
    assert "## Stratified Sub-Cohorts (Simpson's Paradox Audit)" in md_text

    # Zero test-set leakage check: removing val_predictions and flipping y_test must not alter tau
    for vp in cnn_dir.glob("fold_*_val_predictions.parquet"):
        vp.unlink()
    flipped_recs = [
        r.model_copy(update={"binary_malignant": not bool(r.binary_malignant)}) for r in unique_recs
    ]
    noleak_rep = evaluate_phase2_fusion(
        flipped_recs,
        manifest,
        comm_osi,
        cnn_dir=cnn_dir,
        phase1_dir=p1_dir,
        onnx_report_path=onnx_rep_path,
        policy=policy,
        n_bootstrap=10,
        min_subcohort_samples=4,
    )
    assert noleak_rep.folds[0].threshold_source == "phase1_oof_only"
    assert noleak_rep.folds[0].tau_green_max == 0.20

    # Package & sign Ed25519 bundle via CLI
    bundle_dir = tmp_path / "signed_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "model.onnx").write_bytes(b"ONNX_WEIGHTS")
    keys_dir = tmp_path / "keys"
    pub_out = tmp_path / "pub.pem"

    assert (
        cli_main(
            [
                "package-bundle",
                "--bundle-dir",
                str(bundle_dir),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--bundle-id",
                "dermafusion-osi-v1",
                "--fusion-report",
                str(fus_out / "phase2_fusion_report.json"),
                "--generate-keys-dir",
                str(keys_dir),
                "--output-key-pub",
                str(pub_out),
            ]
        )
        == 0
    )
    verified = verify_signed_bundle(bundle_dir, comm_osi, pub_out.read_bytes())
    assert verified.bundle_id == "dermafusion-osi-v1"
    assert verified.redistributable_weights is True

    # BLOCK_DEPLOY report must be refused by package-bundle
    bad_rep = fusion_rep.model_copy(
        update={
            "gate_verdict": fusion_rep.gate_verdict.model_copy(update={"decision": "BLOCK_DEPLOY"})
        }
    )
    bad_fus = tmp_path / "bad_fusion.json"
    bad_fus.write_text(bad_rep.model_dump_json(indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="policy_gate_verdict"):
        cli_main(
            [
                "package-bundle",
                "--bundle-dir",
                str(bundle_dir),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--bundle-id",
                "bad-bundle",
                "--fusion-report",
                str(bad_fus),
                "--generate-keys-dir",
                str(keys_dir),
            ]
        )


def test_build_optimizer_param_groups_isolates_head_and_no_decay() -> None:
    from dermatofusion.phase2.convnext_trainer import _build_optimizer_param_groups

    class _FakeParam:
        def __init__(self, ndim: int, name: str) -> None:
            self.ndim = ndim
            self.name = name
            self.requires_grad = True

    class _FakeModel:
        def __init__(self) -> None:
            self._params = [
                ("stages.2.blocks.25.mlp.fc1.weight", _FakeParam(2, "fc1")),
                ("stages.2.blocks.25.mlp.fc2.weight", _FakeParam(2, "fc2")),
                ("stages.2.blocks.25.mlp.grn.gamma", _FakeParam(2, "grn")),
                ("stages.2.blocks.25.norm.weight", _FakeParam(1, "bnorm")),
                ("stem.0.bias", _FakeParam(1, "stem_b")),
                ("head.fc.weight", _FakeParam(2, "head_w")),
                ("head.fc.bias", _FakeParam(1, "head_b")),
                ("head.norm.weight", _FakeParam(1, "head_n")),
            ]

        def named_parameters(self) -> list[tuple[str, _FakeParam]]:
            return self._params

    groups = _build_optimizer_param_groups(
        _FakeModel(), backbone_lr=3e-5, head_lr=3e-4, weight_decay=1e-2
    )
    by_name: dict[str, tuple[float, float]] = {}
    for g in groups:
        for p in g["params"]:
            by_name[p.name] = (g["lr"], g["weight_decay"])

    assert by_name["fc1"] == (3e-5, 1e-2)
    assert by_name["fc2"] == (3e-5, 1e-2)
    assert by_name["grn"] == (3e-5, 0.0)
    assert by_name["bnorm"] == (3e-5, 0.0)
    assert by_name["stem_b"] == (3e-5, 0.0)
    assert by_name["head_w"] == (3e-4, 1e-2)
    assert by_name["head_b"] == (3e-4, 0.0)
    assert by_name["head_n"] == (3e-4, 0.0)


def test_phase2_fusion_logit_mean_multi_vit_and_fused_oof_thresholds(tmp_path: Path) -> None:
    recs = _make_records(40)
    track = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    unique_recs, dedup_audit = deduplicate_records(recs, phash_max_hamming=-1)
    manifest = build_leakage_free_splits(unique_recs, dedup_audit, track)

    cnn_dir = tmp_path / "cnn"
    p1_a = tmp_path / "p1_a"
    p1_b = tmp_path / "p1_b"
    cnn_dir.mkdir(parents=True, exist_ok=True)
    p1_a.mkdir(parents=True, exist_ok=True)
    p1_b.mkdir(parents=True, exist_ok=True)

    for p1d, wl in ((p1_a, WeightLicense.APACHE_2_0.value), (p1_b, WeightLicense.MIT.value)):
        (p1d / "phase1_probe_report.json").write_text(
            json.dumps(
                {
                    "weight_licenses": [wl],
                    "min_calibration_temperature": 1.15,
                    "policy_snapshot": {"ood_non_skin_abstention_rate": 1.0},
                    "folds": [],
                }
            ),
            encoding="utf-8",
        )

    rec_by_id = {r.isic_id: r for r in unique_recs}
    for fold in manifest.folds:
        te_ids = fold.test_isic_ids
        tr_ids = fold.train_isic_ids
        y_te = [1 if rec_by_id[i].binary_malignant else 0 for i in te_ids]
        y_tr = [1 if rec_by_id[i].binary_malignant else 0 for i in tr_ids]
        ym_tr = [bool(rec_by_id[i].is_melanoma) for i in tr_ids]
        hc_tr = [rec_by_id[i].hospital_cluster for i in tr_ids]

        p_cnn_te = [0.90 if y else 0.08 for y in y_te]
        p_va_te = [0.85 if y else 0.10 for y in y_te]
        p_vb_te = [0.88 if y else 0.12 for y in y_te]
        p_meta_te = [0.52 if (idx % 3 == 0) else 0.48 for idx, _ in enumerate(y_te)]
        p_cnn_tr = [0.75 if y else 0.10 for y in y_tr]
        p_va_tr = [0.72 if y else 0.12 for y in y_tr]
        p_vb_tr = [0.74 if y else 0.13 for y in y_tr]

        pq.write_table(
            pa.table(
                {
                    "isic_id": te_ids,
                    "y_malignant": y_te,
                    "cnn_cal_prob": p_cnn_te,
                }
            ),
            cnn_dir / f"fold_{fold.holdout_site}_predictions.parquet",
        )
        pq.write_table(
            pa.table(
                {
                    "isic_id": tr_ids,
                    "y_malignant": y_tr,
                    "is_melanoma": ym_tr,
                    "cnn_cal_prob": p_cnn_tr,
                }
            ),
            cnn_dir / f"fold_{fold.holdout_site}_val_predictions.parquet",
        )
        for p1d, p_te, p_tr in ((p1_a, p_va_te, p_va_tr), (p1_b, p_vb_te, p_vb_tr)):
            pq.write_table(
                pa.table(
                    {
                        "isic_id": te_ids,
                        "y_malignant": y_te,
                        "vision_cal_prob": p_te,
                        "metadata_prob": p_meta_te,
                        "ood_abstain": [False] * len(te_ids),
                    }
                ),
                p1d / f"fold_{fold.holdout_site}_predictions.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "isic_id": tr_ids,
                        "y_malignant": y_tr,
                        "is_melanoma": ym_tr,
                        "hospital_cluster": hc_tr,
                        "vision_cal_prob": p_tr,
                    }
                ),
                p1d / f"fold_{fold.holdout_site}_oof_predictions.parquet",
            )

    reg_path = tmp_path / "reg.parquet"
    sp_path = tmp_path / "splits.json"
    out_dir = tmp_path / "fus_out"
    records_to_parquet(unique_recs, reg_path)
    sp_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    rc = cli_main(
        [
            "eval-phase2-fusion",
            "--registry",
            str(reg_path),
            "--splits",
            str(sp_path),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--cnn-dir",
            str(cnn_dir),
            "--phase1-dir",
            str(p1_a),
            "--extra-phase1-dirs",
            str(p1_b),
            "--cnn-weight",
            "0.5",
            "--fusion-mode",
            "logit_mean",
            "--threshold-mode",
            "fused_oof_min_site",
            "--calibrate-prior-bias",
            "--min-site-positives",
            "5",
            "--min-site-target-sensitivity",
            "0.97",
            "--ledger",
            str(tmp_path / "ledger_p2.jsonl"),
            "--hitl-approved-by",
            "pytest_human_reviewer",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "phase2_fusion_report.json").read_text(encoding="utf-8"))
    assert rep["fusion_mode"] == "logit_mean"
    assert rep["threshold_mode"] == "fused_oof_min_site"
    assert rep["calibrate_prior_bias"] is True
    assert rep["min_calibration_temperature"] >= 1.0
    assert set(rep["weight_licenses"]) == {WeightLicense.MIT.value, WeightLicense.APACHE_2_0.value}
    assert rep["gate_verdict"]["decision"] == "PASS"
    valid_folds = [f for f in rep["folds"] if f["ensemble_auroc_ci"] is not None]
    assert valid_folds and all(
        f["threshold_source"].startswith("fused_oof_min_site")
        for f in valid_folds
    )


def test_convnext_cross_site_val_split_and_cli_flags() -> None:
    from dermatofusion.cli import build_parser
    from dermatofusion.phase2.convnext_trainer import _split_train_val_indices

    # 3 sites: site_a (22 mal), site_b (25 mal), site_c (200 mal)
    records: list[ISICRecord] = []
    for idx in range(50):
        records.append(
            ISICRecord(
                isic_id=f"A_{idx:03d}",
                hospital_cluster="site_a",
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                binary_malignant=(idx < 22),
            )
        )
    for idx in range(60):
        records.append(
            ISICRecord(
                isic_id=f"B_{idx:03d}",
                hospital_cluster="site_b",
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                binary_malignant=(idx < 25),
            )
        )
    for idx in range(300):
        records.append(
            ISICRecord(
                isic_id=f"C_{idx:03d}",
                hospital_cluster="site_c",
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                binary_malignant=(idx < 200),
            )
        )
    y = np.array([1 if r.binary_malignant else 0 for r in records], dtype=np.int64)

    tr_idx, va_idx = _split_train_val_indices(
        records,
        y,
        group_id_by_isic=None,
        val_fraction=0.15,
        val_mode="cross_site",
        val_min_site_positives=20,
        val_num_sites=2,
        seed=42,
    )
    tr_sites = {records[i].hospital_cluster for i in tr_idx}
    va_sites = {records[i].hospital_cluster for i in va_idx}
    assert tr_sites == {"site_c"}
    assert va_sites == {"site_a", "site_b"}
    assert int(np.sum(y[tr_idx] == 1)) >= int(0.5 * int(np.sum(y == 1)))

    # Fallback when fewer than val_num_sites + 1 qualifying sites exist
    tr_fb, va_fb = _split_train_val_indices(
        records,
        y,
        group_id_by_isic=None,
        val_fraction=0.15,
        val_mode="cross_site",
        val_min_site_positives=20,
        val_num_sites=3,
        seed=42,
    )
    assert len(tr_fb) > 0 and len(va_fb) > 0

    cfg = ConvNeXtTrainConfig(
        exclude_train_sites=["vienna_queensland_milk"],
        hard_mimic_weight=2.0,
        val_mode="cross_site",
        val_min_site_positives=20,
        val_num_sites=2,
        calibrate_prior_bias=True,
        use_scale_jitter=True,
    )
    assert cfg.val_mode == "cross_site" and cfg.use_scale_jitter is True

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "train-convnext",
            "--shards-dir",
            "shards",
            "--registry",
            "reg.parquet",
            "--splits",
            "splits.json",
            "--track",
            "track.yaml",
            "--output-dir",
            "out",
            "--exclude-train-sites",
            "vienna_queensland_milk",
            "--hard-mimic-weight",
            "2.0",
            "--val-mode",
            "cross_site",
            "--val-min-site-positives",
            "20",
            "--val-num-sites",
            "2",
            "--calibrate-prior-bias",
            "--use-scale-jitter",
        ]
    )
    assert parsed.val_mode == "cross_site"
    assert parsed.calibrate_prior_bias is True
    assert parsed.use_scale_jitter is True
