"""Unit tests for DeLong test, bootstrap CI, pAUC, policy gates, and MetadataOnlyBaseline."""

import json
from pathlib import Path

import numpy as np
import pytest

from dermatofusion.data.dedup import FoldSplit, SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.eval.metadata_baseline import (
    MetadataOnlyBaseline,
    run_metadata_floor_evaluation,
    save_metadata_floor_report,
)
from dermatofusion.eval.metrics import (
    bootstrap_metric_ci,
    delong_roc_test,
    evaluate_policy_gates,
    expected_calibration_error,
    load_policy_gate_config,
    partial_auc_at_min_tpr,
    safe_auroc,
    sensitivity_at_specificity,
)


def test_delong_and_metrics() -> None:
    rng = np.random.default_rng(123)
    y = np.array([0] * 120 + [1] * 80)
    strong = np.concatenate([rng.normal(0.2, 0.15, 120), rng.normal(0.8, 0.15, 80)])
    weak = np.concatenate([rng.normal(0.45, 0.25, 120), rng.normal(0.55, 0.25, 80)])

    same = delong_roc_test(y, strong, strong)
    assert same.p_value == pytest.approx(1.0)
    assert same.auc_a == pytest.approx(safe_auroc(y, strong))

    comp = delong_roc_test(y, strong, weak)
    assert comp.diff > 0.20
    assert comp.p_value < 1e-4

    ci = bootstrap_metric_ci(y, strong, safe_auroc, n_bootstrap=200, seed=42)
    assert ci.ci95_low <= ci.value <= ci.ci95_high

    pauc = partial_auc_at_min_tpr(y, strong, min_tpr=0.80)
    assert 0.10 <= pauc <= 0.20

    sens, thr = sensitivity_at_specificity(y, strong, target_specificity=0.80)
    assert sens > 0.85
    assert isinstance(thr, float)

    ece = expected_calibration_error(y, np.clip(strong, 0.0, 1.0), n_bins=10)
    assert 0.0 <= ece <= 1.0


def test_metadata_baseline_rejects_leakage_and_runs_floor(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Forbidden leakage"):
        MetadataOnlyBaseline(feature_names=("age_approx", "hospital_cluster"))

    rng = np.random.default_rng(7)
    recs: list[ISICRecord] = []
    train_ids: list[str] = []
    test_ids: list[str] = []
    for i in range(100):
        is_mal = i >= 60
        age = float(rng.normal(68 if is_mal else 40, 8))
        site = "mskcc" if i % 3 == 0 else "hiba"
        rid = f"ISIC_M_{i:03d}"
        recs.append(
            ISICRecord(
                isic_id=rid,
                hospital_cluster=site,
                age_approx=age,
                sex="male" if is_mal else "female",
                anatom_site="trunk",
                binary_malignant=is_mal,
            )
        )
        if site == "mskcc":
            test_ids.append(rid)
        else:
            train_ids.append(rid)

    manifest = SplitManifest(
        track_id="commercial_plus",
        eval_protocol="three_site_external",
        total_eligible_records=len(recs),
        folds=[
            FoldSplit(
                fold_name="holdout_mskcc",
                holdout_site="mskcc",
                train_isic_ids=train_ids,
                test_isic_ids=test_ids,
            )
        ],
    )
    report = run_metadata_floor_evaluation(recs, manifest, n_bootstrap=100, seed=42)
    assert report.folds[0].auroc_ci is not None
    assert report.folds[0].auroc_ci.value > 0.80
    save_metadata_floor_report(report, tmp_path)
    assert (tmp_path / "metadata_floor_report.json").exists()
    assert (tmp_path / "metadata_floor_report.md").exists()


def test_reference_policy_gate_snapshots() -> None:
    policy = load_policy_gate_config(Path("configs/gates/policy_gates.yaml"))
    snaps = json.loads(
        Path("configs/gates/reference_snapshots.json").read_text(encoding="utf-8")
    )["snapshots"]
    for item in snaps:
        verdict = evaluate_policy_gates(item["metrics"], policy)
        assert verdict.decision == item["expected_decision"], item["name"]
