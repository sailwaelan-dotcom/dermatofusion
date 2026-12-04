"""Tests for Phase 3 ML-Agentic Experiment Harness."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dermatofusion.cli import main as cli_main
from dermatofusion.data.dedup import FoldSplit, SplitManifest, save_split_manifest
from dermatofusion.data.isic_client import ISICRecord, records_to_parquet
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.experiments import (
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
    InnerEvalSummary,
    InnerSiteMetrics,
    LedgerEntry,
    QuotaExceededError,
    SurfaceIntegrityError,
    build_immutable_surface_manifest,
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
