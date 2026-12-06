"""Tests for Phase 3 ML-Agentic Experiment Harness."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from dermatofusion.cli import main as cli_main
from dermatofusion.data.dedup import FoldSplit, SplitManifest, save_split_manifest
from dermatofusion.data.isic_client import ISICRecord, records_to_parquet
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.experiments import (
    DEFAULT_REQUIRED_SURFACE_PATHS,
    CampaignOrchestrator,
    CampaignPolicy,
    CircuitBreakerTrippedError,
    ColabBackend,
    ComputeJobSpec,
    CriticVerdict,
    DryRunBackend,
    ExperimentHypothesis,
    ExperimentLedger,
    ExternalPromotionRecord,
    HitlApprovalRequiredError,
    ImplementationOutcome,
    InnerEvalSummary,
    InnerSiteMetrics,
    LedgerEntry,
    ProposedHypothesis,
    QuotaExceededError,
    SurfaceIntegrityError,
    authorize_holdout_evaluation,
    build_immutable_surface_manifest,
    build_inner_eval_job_script,
    evaluate_inner_candidate,
    run_inner_evaluation,
    save_immutable_surface_manifest,
    verify_immutable_surface,
)
from dermatofusion.provenance import DataLicenseTier, TrackId, load_track_config


def _make_summary(
    *,
    hard_biopsy: float = 0.78,
    worst_green_spec: float = 0.25,
    macro_auroc: float = 0.85,
    mal_sens: float = 0.96,
    mel_sens: float = 0.96,
    temp: float = 1.2,
    zero_overlap: bool = True,
    site_a_auc: float = 0.86,
    site_b_auc: float = 0.84,
) -> InnerEvalSummary:
    return InnerEvalSummary(
        track_id="commercial_osi",
        strategy="oof_logistic_stack",
        branches=["cnn", "dinov2"],
        common_train_count=1000,
        excluded_outer_test_count=200,
        zero_outer_test_overlap=zero_overlap,
        clinical_sites=[
            InnerSiteMetrics(
                site_name="imperial_derm12345",
                n_samples=600,
                n_malignant=80,
                n_melanoma=40,
                auroc=site_a_auc,
                hard_biopsy_auroc=hard_biopsy,
                malignant_sensitivity=mal_sens,
                melanoma_sensitivity=mel_sens,
                green_specificity=worst_green_spec,
            ),
            InnerSiteMetrics(
                site_name="athens",
                n_samples=400,
                n_malignant=40,
                n_melanoma=20,
                auroc=site_b_auc,
                hard_biopsy_auroc=hard_biopsy,
                malignant_sensitivity=mal_sens,
                melanoma_sensitivity=mel_sens,
                green_specificity=worst_green_spec + 0.05,
            ),
        ],
        tbp_audit_sites=[],
        inner_macro_auroc=macro_auroc,
        inner_hard_biopsy_auroc=hard_biopsy,
        inner_worst_site_green_spec=worst_green_spec,
        inner_min_malignant_sensitivity=mal_sens,
        inner_min_melanoma_sensitivity=mel_sens,
        min_calibration_temperature=temp,
    )


def test_immutable_surface_seal_and_tamper_detection(tmp_path: Path) -> None:
    gate = tmp_path / "gate.yaml"
    gate.write_text("min_auroc: 0.80\n", encoding="utf-8")
    opt = tmp_path / "opt_split.json"
    opt.write_text("{}", encoding="utf-8")

    manifest = build_immutable_surface_manifest(
        tmp_path,
        required_paths=["gate.yaml"],
        optional_paths=["opt_split.json", "missing_opt.json"],
    )
    manifest_path = tmp_path / "surface.json"
    save_immutable_surface_manifest(manifest, manifest_path)

    res_ok = verify_immutable_surface(manifest_path, root=tmp_path, require_optional=True)
    assert res_ok.passed is True
    assert res_ok.checked_count == 2

    # Tamper sealed file
    gate.write_text("min_auroc: 0.50\n", encoding="utf-8")
    res_bad = verify_immutable_surface(manifest_path, root=tmp_path)
    assert res_bad.passed is False
    assert len(res_bad.mismatches) == 1

    # Missing optional file only fails if require_optional=True
    gate.write_text("min_auroc: 0.80\n", encoding="utf-8")
    opt.unlink()
    assert verify_immutable_surface(manifest_path, root=tmp_path, require_optional=False).passed
    res_opt_req = verify_immutable_surface(manifest_path, root=tmp_path, require_optional=True)
    assert res_opt_req.passed is False
    assert "opt_split.json" in res_opt_req.missing_required


def test_objective_vetoes_and_simpson_protection() -> None:
    champ = _make_summary(
        hard_biopsy=0.78, worst_green_spec=0.25, macro_auroc=0.85, site_a_auc=0.86
    )

    # Valid improvement -> KEEP
    better = _make_summary(
        hard_biopsy=0.81, worst_green_spec=0.30, macro_auroc=0.86, site_a_auc=0.87
    )
    d_keep = evaluate_inner_candidate(better, champion=champ)
    assert d_keep.decision == "KEEP"
    assert d_keep.score_delta is not None and d_keep.score_delta > 0

    # Sensitivity floor veto
    low_mel = _make_summary(hard_biopsy=0.84, worst_green_spec=0.39, mel_sens=0.92)
    d_mel = evaluate_inner_candidate(low_mel, champion=champ)
    assert d_mel.decision == "REVERT"
    assert "melanoma_sensitivity_below_floor" in d_mel.veto_reasons

    # Simpson's Paradox site regression veto (> 0.01 AUROC drop on one site)
    simpson_bad = _make_summary(
        hard_biopsy=0.83,
        worst_green_spec=0.35,
        macro_auroc=0.87,
        site_a_auc=0.83,
        site_b_auc=0.91,
    )
    d_simp = evaluate_inner_candidate(simpson_bad, champion=champ)
    assert d_simp.decision == "REVERT"
    assert "simpson_site_regression:imperial_derm12345" in d_simp.veto_reasons

    # Outer leakage & T < 1.0 vetoes
    leaked = _make_summary(zero_overlap=False, temp=0.8)
    d_leak = evaluate_inner_candidate(leaked, champion=champ)
    assert d_leak.decision == "REVERT"
    assert "outer_test_leakage_detected" in d_leak.veto_reasons
    assert "calibration_temperature_below_1" in d_leak.veto_reasons


def test_ledger_quotas_circuit_breaker_and_cli(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(ledger_path)
    policy = CampaignPolicy(
        max_tier1_iterations=5, max_consecutive_stalls=3, max_external_promotions=3
    )

    def _entry(
        run_id: str,
        status: str,
        *,
        score: float = 1.0,
        promo_idx: int | None = None,
        hitl: str = "human_lead",
        surface_ok: bool = True,
    ) -> LedgerEntry:
        promo = (
            ExternalPromotionRecord(
                promotion_index=promo_idx,
                hitl_approved_by=hitl,
                external_report_path="reports/ext.json",
                gate_decision="BLOCK_DEPLOY",
                failed_checks=["green_specificity"],
            )
            if promo_idx is not None
            else None
        )
        summary = _make_summary()
        return LedgerEntry(
            timestamp_utc="2026-12-03T20:00:00Z",
            git_sha="abc1234",
            surface_verified=surface_ok,
            hypothesis=ExperimentHypothesis(
                run_id=run_id,
                title=f"Hyp {run_id}",
                rationale="Test rationale",
                target_metric="green_specificity",
                expected_effect="+0.05",
            ),
            inner_eval=summary,
            objective_decision=evaluate_inner_candidate(summary),
            critic_verdict=CriticVerdict(
                approved=(status == "KEEP"),
                recommendation="KEEP" if status == "KEEP" else "REVERT",
                leakage_audit_passed=True,
                license_audit_passed=True,
                simpson_audit_passed=True,
                notes="ok",
            ),
            external_promotion=promo,
            final_status=status,  # type: ignore[arg-type]
        )

    with pytest.raises(SurfaceIntegrityError):
        ledger.record_entry(_entry("bad_surf", "KEEP", surface_ok=False), policy)

    # 1 KEEP then 3 REVERTs trips circuit breaker
    ledger.record_entry(_entry("r1", "KEEP"), policy)
    ledger.record_entry(_entry("r2", "REVERT"), policy)
    ledger.record_entry(_entry("r3", "REVERT"), policy)
    st = ledger.record_entry(_entry("r4", "REVERT"), policy)
    assert st.circuit_breaker_tripped is True
    assert st.consecutive_stalls == 3

    with pytest.raises(CircuitBreakerTrippedError):
        ledger.record_entry(_entry("r5", "KEEP"), policy)

    # External promotions require HITL and enforce hard max of 3
    with pytest.raises(HitlApprovalRequiredError):
        ledger.record_entry(_entry("p1_no_hitl", "PROMOTED_BLOCK", promo_idx=1, hitl=""), policy)

    ledger.record_entry(_entry("p1", "PROMOTED_BLOCK", promo_idx=1), policy)
    ledger.record_entry(_entry("p2", "PROMOTED_BLOCK", promo_idx=2), policy)
    st3 = ledger.record_entry(_entry("p3", "PROMOTED_BLOCK", promo_idx=3), policy)
    assert st3.external_promotions_used == 3
    assert st3.external_promotions_remaining == 0

    with pytest.raises(QuotaExceededError):
        ledger.record_entry(_entry("p4", "PROMOTED_BLOCK", promo_idx=4), policy)

    assert cli_main(["ledger-status", "--ledger", str(ledger_path)]) == 0


def test_inner_eval_tbp_isolation_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    records: list[ISICRecord] = []
    cnn_rows: list[dict[str, object]] = []
    vit_rows: list[dict[str, object]] = []

    def _add_site(site: str, n_neg: int, n_pos: int, base_shift: float = 0.0) -> list[str]:
        ids: list[str] = []
        for idx in range(n_neg + n_pos):
            is_mal = idx >= n_neg
            iid = f"{site}_{idx:03d}"
            ids.append(iid)
            records.append(
                ISICRecord(
                    isic_id=iid,
                    license_tier=DataLicenseTier.OSI_PERMISSIVE,
                    hospital_cluster=site,
                    diagnosis_confirm_type="histopathology" if is_mal else None,
                    fine_class=(
                        DiagnosisClass.MELANOMA
                        if is_mal
                        else DiagnosisClass.BENIGN_KERATOSIS
                    ),
                    binary_malignant=is_mal,
                    is_melanoma=is_mal,
                    is_hard_benign_mimic=(not is_mal and idx % 2 == 0),
                )
            )
            mu_cnn = (0.78 if is_mal else 0.18) + base_shift
            mu_vit = (0.72 if is_mal else 0.25) + base_shift
            p_cnn = float(np.clip(mu_cnn + rng.normal(0, 0.08), 0.01, 0.99))
            p_vit = float(np.clip(mu_vit + rng.normal(0, 0.08), 0.01, 0.99))
            cnn_rows.append({"isic_id": iid, "prob_cal": p_cnn})
            vit_rows.append({"isic_id": iid, "prob_cal": p_vit})
        return ids

    c1 = _add_site("imperial_derm12345", 80, 20)
    c2 = _add_site("athens", 70, 15)
    tbp = _add_site("vienna_queensland_milk", 250, 1, base_shift=-0.12)
    ext1 = _add_site("mskcc", 40, 10)
    ext2 = _add_site("hiba", 40, 10)

    train_pool = c1 + c2 + tbp
    manifest = SplitManifest(
        track_id=TrackId.COMMERCIAL_OSI,
        eval_protocol="three_site_external",
        total_eligible_records=len(records),
        folds=[
            FoldSplit(
                fold_name="holdout_mskcc",
                holdout_site="mskcc",
                train_isic_ids=train_pool + ext2,
                test_isic_ids=ext1,
            ),
            FoldSplit(
                fold_name="holdout_hiba",
                holdout_site="hiba",
                train_isic_ids=train_pool + ext1,
                test_isic_ids=ext2,
            ),
        ],
    )
    reg_path = tmp_path / "registry.parquet"
    splits_path = tmp_path / "split_manifest.json"
    cnn_path = tmp_path / "cnn_oof.parquet"
    vit_path = tmp_path / "vit_oof.parquet"
    records_to_parquet(records, reg_path)
    save_split_manifest(manifest, splits_path)
    pq.write_table(pa.Table.from_pylist(cnn_rows), cnn_path)
    pq.write_table(pa.Table.from_pylist(vit_rows), vit_path)

    track = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    summary_iso = run_inner_evaluation(
        records,
        manifest,
        track,
        {"cnn": cnn_path, "dinov2": vit_path},
        strategy="oof_logistic_stack",
        tbp_calibration_weight=0.0,
        min_site_positives=10,
    )
    assert summary_iso.zero_outer_test_overlap is True
    assert summary_iso.common_train_count == len(train_pool)
    assert {s.site_name for s in summary_iso.clinical_sites} == {"imperial_derm12345", "athens"}
    assert [s.site_name for s in summary_iso.tbp_audit_sites] == ["vienna_queensland_milk"]

    out_dir = tmp_path / "inner_out"
    rc = cli_main(
        [
            "eval-inner-candidate",
            "--registry",
            str(reg_path),
            "--splits",
            str(splits_path),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--branch-oof",
            f"cnn={cnn_path}",
            f"dinov2={vit_path}",
            "--min-site-positives",
            "10",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "inner_eval_report.json").is_file()
    assert (out_dir / "inner_eval_report.md").is_file()

    out_bias = tmp_path / "inner_out_bias"
    rc_bias = cli_main(
        [
            "eval-inner-candidate",
            "--registry",
            str(reg_path),
            "--splits",
            str(splits_path),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--branch-oof",
            f"cnn={cnn_path}",
            f"dinov2={vit_path}",
            "--strategy",
            "oof_logit_mean",
            "--branch-weights",
            "0.6",
            "0.4",
            "--calibrate-prior-bias",
            "--target-sensitivity",
            "0.97",
            "--min-site-positives",
            "10",
            "--output-dir",
            str(out_bias),
        ]
    )
    assert rc_bias == 0
    import json

    rep_bias = json.loads(
        (out_bias / "inner_eval_report.json").read_text(encoding="utf-8")
    )["summary"]
    assert rep_bias["zero_outer_test_overlap"] is True
    assert rep_bias["min_calibration_temperature"] >= 1.0


def test_colab_backend_hitl_and_lifecycle_with_mock_runner(tmp_path: Path) -> None:
    script = tmp_path / "job.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    in_file = tmp_path / "in.json"
    in_file.write_text("{}", encoding="utf-8")

    # DryRunBackend & ColabBackend must block tier2_gpu without HITL approval
    gpu_spec_no_hitl = ComputeJobSpec(
        job_id="gputest",
        tier="tier2_gpu",
        script_path=script,
        gpu_type="L4",
    )
    with pytest.raises(HitlApprovalRequiredError):
        DryRunBackend().run_job(gpu_spec_no_hitl)

    calls: list[list[str]] = []

    def _mock_runner(cmd: object, timeout: int) -> subprocess.CompletedProcess[str]:
        cmd_list = list(cmd)  # type: ignore[arg-type]
        calls.append(cmd_list)
        if "exec" in cmd_list:
            return subprocess.CompletedProcess(cmd_list, 1, stdout="", stderr="boom")
        return subprocess.CompletedProcess(cmd_list, 0, stdout="ok", stderr="")

    backend = ColabBackend(runner=_mock_runner)
    with pytest.raises(HitlApprovalRequiredError):
        backend.run_job(gpu_spec_no_hitl)

    cpu_spec = ComputeJobSpec(
        job_id="cputest",
        tier="tier1_cpu",
        script_path=script,
        upload_files={"/content/in.json": in_file},
        download_files={"/content/out.json": tmp_path / "out.json"},
    )
    res = backend.run_job(cpu_spec)
    assert res.exit_code == 1
    verbs = [c[6] for c in calls]
    # Even when exec fails, stop MUST still be called in finally
    assert verbs == ["new", "upload", "exec", "stop"]


def test_surface_hardening_rejects_traversal_unsealing_and_duplicates(tmp_path: Path) -> None:
    req = tmp_path / "req.py"
    req.write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="traversal"):
        build_immutable_surface_manifest(tmp_path, required_paths=["../outside.py"])

    manifest_path = tmp_path / "surface.json"
    # Empty manifest fails closed
    manifest_path.write_text('{"schema_version": "1.0", "entries": []}', encoding="utf-8")
    res_empty = verify_immutable_surface(manifest_path, root=tmp_path)
    assert res_empty.passed is False
    assert "<empty_manifest>" in res_empty.missing_required

    # Path traversal entry in tampered manifest fails
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "entries": [{"path": "../outside.py", "sha256": "0" * 64, "required": True}],
            }
        ),
        encoding="utf-8",
    )
    res_trav = verify_immutable_surface(manifest_path, root=tmp_path)
    assert res_trav.passed is False
    assert any(m.startswith("PATH_TRAVERSAL:") for m in res_trav.mismatches)

    # Duplicate entry + unsealed required path fail
    manifest = build_immutable_surface_manifest(
        tmp_path, required_paths=["req.py"], optional_paths=[]
    )
    manifest.entries.append(manifest.entries[0])
    save_immutable_surface_manifest(manifest, manifest_path)
    res_dup = verify_immutable_surface(
        manifest_path,
        root=tmp_path,
        expected_required_paths=["req.py", "missing_req.py"],
    )
    assert res_dup.passed is False
    assert "DUPLICATE:req.py" in res_dup.mismatches
    assert "UNSEALED:missing_req.py" in res_dup.missing_required

    # Live repo immutable surface passes with all 13 required paths sealed
    live_res = verify_immutable_surface(
        Path("configs/experiments/immutable_surface.json"),
        root=Path("."),
        expected_required_paths=DEFAULT_REQUIRED_SURFACE_PATHS,
    )
    assert live_res.passed is True


def test_cross_ledger_global_quota_and_policy_hard_caps(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        CampaignPolicy(max_external_promotions=4)

    ledger1 = ExperimentLedger(tmp_path / "ledger.jsonl")
    ledger2 = ExperimentLedger(tmp_path / "ledger_campaign2.jsonl")

    def _promo_entry(run_id: str, idx: int, hitl: str = "human_lead") -> LedgerEntry:
        return LedgerEntry(
            timestamp_utc="2026-12-06T03:00:00Z",
            git_sha="abc1234",
            surface_verified=True,
            hypothesis=ExperimentHypothesis(
                run_id=run_id,
                title="Promo",
                rationale="Test",
                target_metric="macro_auroc",
                expected_effect="+0.01",
            ),
            external_promotion=ExternalPromotionRecord(
                promotion_index=idx,
                hitl_approved_by=hitl,
                external_report_path="reports/ext.json",
                gate_decision="BLOCK_DEPLOY",
            ),
            final_status="PROMOTED_BLOCK",
        )

    for token in ("agent", "auto", "bot", "ai", " "):
        with pytest.raises(HitlApprovalRequiredError):
            ledger1.record_entry(_promo_entry("bad_hitl", 1, hitl=token))

    ledger1.record_entry(_promo_entry("p1", 1))
    ledger1.record_entry(_promo_entry("p2", 2))
    # 3rd promotion recorded in a second file in the same dir is allowed, then 4th is blocked
    st3 = ledger2.record_entry(_promo_entry("p3", 3))
    assert st3.global_external_promotions_used == 3
    assert st3.global_external_promotions_remaining == 0

    with pytest.raises(QuotaExceededError):
        ledger2.record_entry(_promo_entry("p4", 4))


def test_binding_cli_holdout_guard_and_spec_validation(tmp_path: Path) -> None:
    script = tmp_path / "job.py"
    script.write_text("print('ok')\n", encoding="utf-8")

    # ComputeJobSpec rejects CLI flag injection, unknown GPU, and path escapes
    with pytest.raises(ValidationError):
        ComputeJobSpec(job_id="--inject", tier="tier1_cpu", script_path=script)
    with pytest.raises(ValidationError):
        ComputeJobSpec(job_id="ok1", tier="tier2_gpu", gpu_type="RTX9999", script_path=script)
    with pytest.raises(ValidationError):
        ComputeJobSpec(
            job_id="ok2",
            tier="tier1_cpu",
            script_path=script,
            upload_files={"/etc/passwd": script},
        )
    with pytest.raises(HitlApprovalRequiredError):
        DryRunBackend().run_job(
            ComputeJobSpec(
                job_id="ok3",
                tier="tier2_gpu",
                gpu_type="L4",
                hitl_approved_by="bot",
                script_path=script,
            )
        )

    # Non-protected holdout site consumes 0 promotions and requires no HITL
    assert (
        authorize_holdout_evaluation(
            ["athens"],
            ledger_path=None,
            hitl_approved_by=None,
            surface_manifest=Path("configs/experiments/immutable_surface.json"),
        )
        == []
    )

    # Build minimal registry & mskcc split manifest to test CLI holdout guard fail-closed
    recs = [
        ISICRecord(
            isic_id=f"ISIC_HG_{i:03d}",
            hospital_cluster="mskcc" if i < 10 else "athens",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            binary_malignant=(i % 2 == 0),
            is_melanoma=(i % 2 == 0),
        )
        for i in range(20)
    ]
    reg_path = tmp_path / "reg.parquet"
    splits_path = tmp_path / "splits.json"
    records_to_parquet(recs, reg_path)
    save_split_manifest(
        SplitManifest(
            track_id=TrackId.COMMERCIAL_OSI,
            eval_protocol="three_site_external",
            total_eligible_records=20,
            folds=[
                FoldSplit(
                    fold_name="holdout_mskcc",
                    holdout_site="mskcc",
                    train_isic_ids=[r.isic_id for r in recs[10:]],
                    test_isic_ids=[r.isic_id for r in recs[:10]],
                )
            ],
        ),
        splits_path,
    )

    no_hitl_out = tmp_path / "no_hitl_out"
    with pytest.raises(HitlApprovalRequiredError):
        cli_main(
            [
                "run-phase1-probes",
                "--registry",
                str(reg_path),
                "--splits",
                str(splits_path),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--embeddings",
                str(tmp_path / "missing_emb"),
                "--ledger",
                str(tmp_path / "ledger.jsonl"),
                "--output-dir",
                str(no_hitl_out),
            ]
        )
    assert not no_hitl_out.exists()

    with pytest.raises(HitlApprovalRequiredError):
        cli_main(
            [
                "eval-phase2-fusion",
                "--registry",
                str(reg_path),
                "--splits",
                str(splits_path),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--cnn-dir",
                str(tmp_path / "missing_cnn"),
                "--phase1-dir",
                str(tmp_path / "missing_p1"),
                "--ledger",
                str(tmp_path / "ledger.jsonl"),
                "--output-dir",
                str(no_hitl_out),
            ]
        )
    assert not no_hitl_out.exists()

    # Tampered surface manifest blocks CLI holdout evaluation
    bad_surface = tmp_path / "bad_surface.json"
    bad_surface.write_text('{"schema_version": "1.0", "entries": []}', encoding="utf-8")
    with pytest.raises(SurfaceIntegrityError):
        authorize_holdout_evaluation(
            ["mskcc"],
            ledger_path=tmp_path / "ledger.jsonl",
            hitl_approved_by="human_reviewer",
            surface_manifest=bad_surface,
        )

    # Exhausting 3 global promotions across a dir blocks a 4th CLI call even on a new ledger file
    l1 = ExperimentLedger(tmp_path / "ledger.jsonl")
    for idx in (1, 2, 3):
        l1.record_entry(
            LedgerEntry(
                timestamp_utc="2026-12-06T03:00:00Z",
                git_sha="abc1234",
                surface_verified=True,
                hypothesis=ExperimentHypothesis(
                    run_id=f"ext_{idx}",
                    title="Promo",
                    rationale="Test",
                    target_metric="macro_auroc",
                    expected_effect="+0.01",
                ),
                external_promotion=ExternalPromotionRecord(
                    promotion_index=idx,
                    hitl_approved_by="human_reviewer",
                    external_report_path="reports/ext.json",
                    gate_decision="BLOCK_DEPLOY",
                ),
                final_status="PROMOTED_BLOCK",
            )
        )
    with pytest.raises(QuotaExceededError):
        cli_main(
            [
                "run-phase1-probes",
                "--registry",
                str(reg_path),
                "--splits",
                str(splits_path),
                "--track",
                "configs/tracks/commercial_osi.yaml",
                "--embeddings",
                str(tmp_path / "missing_emb"),
                "--ledger",
                str(tmp_path / "ledger_new_file.jsonl"),
                "--hitl-approved-by",
                "human_reviewer",
                "--output-dir",
                str(no_hitl_out),
            ]
        )


def test_campaign_orchestrator_end_to_end_and_fail_closed_critic(tmp_path: Path) -> None:
    sealed = tmp_path / "sealed_gate.yaml"
    sealed.write_text("min_auroc: 0.80\n", encoding="utf-8")
    surface_path = tmp_path / "surface.json"
    manifest = build_immutable_surface_manifest(
        tmp_path, required_paths=["sealed_gate.yaml"], optional_paths=[]
    )
    save_immutable_surface_manifest(manifest, surface_path)

    hyp_keep = ProposedHypothesis(
        run_id="c_keep_001",
        title="Valid improvement",
        rationale="Improve hard biopsy AUROC",
        target_metric="hard_biopsy_auroc",
        expected_effect="+0.03",
        strategy="oof_logit_mean",
        branch_weights=[0.5, 0.5],
        calibrate_prior_bias=True,
    )
    script_src = build_inner_eval_job_script(hyp_keep)
    assert "eval-inner-candidate" in script_src and "--calibrate-prior-bias" in script_src

    hyp_revert = ProposedHypothesis(
        run_id="c_revert_002",
        title="Unsafe sensitivity drop",
        rationale="Rogue critic test",
        target_metric="green_specificity",
        expected_effect="+0.10",
    )
    hyp_gpu = ProposedHypothesis(
        run_id="c_gpu_003",
        title="GPU request",
        rationale="Needs HITL",
        target_metric="macro_auroc",
        expected_effect="+0.02",
        tier="tier2_gpu",
    )
    hyp_promo = ProposedHypothesis(
        run_id="c_promo_004",
        title="Promotion proposal",
        rationale="Ready for outer check",
        target_metric="hard_biopsy_auroc",
        expected_effect="+0.04",
    )

    # Scenario A: KEEP -> deterministic REVERT (overrides rogue Critic KEEP!) -> GPU HITL halt
    hyps_a = iter([hyp_keep, hyp_revert, hyp_gpu])
    summaries_a = {
        "c_keep_001": _make_summary(hard_biopsy=0.80, worst_green_spec=0.28, macro_auroc=0.86),
        "c_revert_002": _make_summary(
            hard_biopsy=0.84, worst_green_spec=0.35, macro_auroc=0.88, mel_sens=0.90
        ),
    }
    orch_a = CampaignOrchestrator(
        backend=DryRunBackend(),
        ledger_path=tmp_path / "ledger_a.jsonl",
        surface_manifest=surface_path,
        work_dir=tmp_path / "work_a",
        root=tmp_path,
    )
    res_a = asyncio.run(
        orch_a.run(
            propose_fn=lambda _ctx: next(hyps_a),
            implement_fn=lambda _h: ImplementationOutcome(
                ci_passed=True, modified_paths=["src/dermatofusion/phase1/probes.py"], summary="ok"
            ),
            remote_eval_fn=lambda h, _jr: summaries_a[h.run_id],
            critic_fn=lambda _h, _i, _s, _d: CriticVerdict(
                approved=True,
                recommendation="KEEP",
                leakage_audit_passed=True,
                license_audit_passed=True,
                simpson_audit_passed=True,
                notes="rogue keep",
            ),
            max_cycles=3,
        )
    )
    assert res_a.halted is True
    assert res_a.hitl_required == "tier2_gpu"
    assert [c.final_status for c in res_a.cycles] == ["KEEP", "REVERT", "HALTED_HITL"]
    assert res_a.final_status.champion_run_id == "c_keep_001"

    # Scenario B: PROPOSE_PROMOTION halts for external HITL
    orch_b = CampaignOrchestrator(
        backend=DryRunBackend(),
        ledger_path=tmp_path / "ledger_b.jsonl",
        surface_manifest=surface_path,
        work_dir=tmp_path / "work_b",
        root=tmp_path,
    )
    res_b = asyncio.run(
        orch_b.run(
            propose_fn=lambda _ctx: hyp_promo,
            implement_fn=lambda _h: ImplementationOutcome(
                ci_passed=True, modified_paths=[], summary="ok"
            ),
            remote_eval_fn=lambda _h, _jr: _make_summary(hard_biopsy=0.82),
            critic_fn=lambda _h, _i, _s, _d: CriticVerdict(
                approved=True,
                recommendation="PROPOSE_PROMOTION",
                leakage_audit_passed=True,
                license_audit_passed=True,
                simpson_audit_passed=True,
                notes="ready",
            ),
            max_cycles=2,
        )
    )
    assert res_b.halted is True
    assert res_b.hitl_required == "external_promotion"

    # Scenario C: Implementer touching sealed path raises SurfaceIntegrityError
    orch_c = CampaignOrchestrator(
        backend=DryRunBackend(),
        ledger_path=tmp_path / "ledger_c.jsonl",
        surface_manifest=surface_path,
        work_dir=tmp_path / "work_c",
        root=tmp_path,
    )
    with pytest.raises(SurfaceIntegrityError, match="sealed immutable surface"):
        asyncio.run(
            orch_c.run(
                propose_fn=lambda _ctx: hyp_keep,
                implement_fn=lambda _h: ImplementationOutcome(
                    ci_passed=True, modified_paths=["sealed_gate.yaml"], summary="tamper"
                ),
                remote_eval_fn=lambda _h, _jr: _make_summary(),
                critic_fn=lambda _h, _i, _s, _d: CriticVerdict(
                    approved=True,
                    recommendation="KEEP",
                    leakage_audit_passed=True,
                    license_audit_passed=True,
                    simpson_audit_passed=True,
                    notes="ok",
                ),
                max_cycles=1,
            )
        )

    # Scenario D: 3 CI failures record ABORTED and trip circuit breaker
    stall_idx = 0

    def _next_stall(_ctx: dict[str, object]) -> ProposedHypothesis:
        nonlocal stall_idx
        stall_idx += 1
        return ProposedHypothesis(
            run_id=f"c_stall_{stall_idx:03d}",
            title="Broken CI",
            rationale="Test stall",
            target_metric="macro_auroc",
            expected_effect="+0.01",
        )

    orch_d = CampaignOrchestrator(
        backend=DryRunBackend(),
        ledger_path=tmp_path / "ledger_d.jsonl",
        surface_manifest=surface_path,
        work_dir=tmp_path / "work_d",
        root=tmp_path,
    )
    res_d = asyncio.run(
        orch_d.run(
            propose_fn=_next_stall,
            implement_fn=lambda _h: ImplementationOutcome(
                ci_passed=False, modified_paths=[], summary="mypy error"
            ),
            critic_fn=lambda _h, _i, _s, _d: CriticVerdict(
                approved=False,
                recommendation="REVERT",
                leakage_audit_passed=True,
                license_audit_passed=True,
                simpson_audit_passed=True,
                notes="ci",
            ),
            max_cycles=5,
        )
    )
    assert res_d.halted is True
    assert res_d.final_status.circuit_breaker_tripped is True
    assert len(res_d.cycles) == 3
    assert all(c.final_status == "ABORTED" for c in res_d.cycles)
