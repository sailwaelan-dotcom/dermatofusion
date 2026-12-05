"""Tests for the empirically calibrated longitudinal lesion tracking engine and store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dermatofusion.longitudinal import (
    LesionHistoryStore,
    LongitudinalPolicy,
    VisitRecord,
    compute_cosine_visual_drift,
    evaluate_longitudinal_change,
    validate_identifier,
)


def test_validate_identifier() -> None:
    assert validate_identifier("PAT_001-a.b", "patient_id") == "PAT_001-a.b"
    for bad in ["", "   ", "../etc/passwd", "pat 01", "a" * 65, "id;DROP"]:
        with pytest.raises(ValueError):
            validate_identifier(bad, "patient_id")


def test_compute_cosine_visual_drift() -> None:
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert compute_cosine_visual_drift(v1, v1) == pytest.approx(0.0, abs=1e-7)
    assert compute_cosine_visual_drift(v1, v2) == pytest.approx(1.0, abs=1e-7)

    with pytest.raises(ValueError):
        compute_cosine_visual_drift(v1, np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        compute_cosine_visual_drift(np.zeros(3), v1)


def _sample_prior(
    *,
    visit_id: str = "prior001",
    visit_index: int = 0,
    prob: float = 0.20,
    diameter_mm: float | None = 5.0,
    triage_zone: str = "AMBER_UNCERTAIN_TELEEXPERTISE",
    embedding: list[float] | None = None,
) -> VisitRecord:
    return VisitRecord(
        visit_id=visit_id,
        patient_id="PAT_01",
        lesion_id="LES_A",
        visit_index=visit_index,
        recorded_at="2026-01-01T00:00:00+00:00",
        image_sha256="abc123",
        image_path="/tmp/t0.png",
        raw_malignancy_prob=prob,
        calibrated_malignancy_prob=prob,
        triage_zone=triage_zone,
        escalation_flags=["BRANCH_OFFLINE"],
        preflight_passed=True,
        diameter_mm=diameter_mm,
        dinov2_embedding=embedding,
    )


def test_evaluate_longitudinal_change_branches() -> None:
    baseline = evaluate_longitudinal_change(0.15, None, 5.0, None)
    assert baseline.has_prior is False
    assert baseline.status == "BASELINE"

    emb_base = [1.0, 0.0, 0.0, 0.0]
    prior = _sample_prior(prob=0.20, diameter_mm=5.0, embedding=emb_base)

    # Stable follow-up
    stable = evaluate_longitudinal_change(0.22, emb_base, 5.2, prior)
    assert stable.status == "STABLE"
    assert stable.delta_risk == pytest.approx(0.02)
    assert stable.visual_drift_cosine == pytest.approx(0.0)
    assert stable.clinical_red_flag_triggered is False
    assert stable.should_escalate_longitudinal is False

    # Elevated visual drift (>= 0.18, < 0.35)
    emb_amber = [0.78, float(np.sqrt(1.0 - 0.78**2)), 0.0, 0.0]
    amber = evaluate_longitudinal_change(0.21, emb_amber, 5.0, prior)
    assert amber.status == "CHANGE_DETECTED"
    assert amber.should_escalate_longitudinal is True
    assert any(f.startswith("VISUAL_DRIFT_ELEVATED") for f in amber.flags)

    # Possible lesion mismatch (>= 0.35)
    emb_mismatch = [0.50, float(np.sqrt(1.0 - 0.50**2)), 0.0, 0.0]
    mismatch = evaluate_longitudinal_change(0.21, emb_mismatch, 5.0, prior)
    assert mismatch.status == "POSSIBLE_LESION_MISMATCH"
    assert mismatch.should_escalate_longitudinal is True
    assert any(f.startswith("POSSIBLE_LESION_MISMATCH") for f in mismatch.flags)

    # Risk escalation + rapid diameter growth
    escalate = evaluate_longitudinal_change(
        0.35,
        emb_base,
        8.5,
        prior,
        policy=LongitudinalPolicy(),
    )
    assert escalate.status == "ESCALATE"
    assert escalate.clinical_red_flag_triggered is True
    assert any(f.startswith("DELTA_RISK_ESCALATION") for f in escalate.flags)
    assert any(f.startswith("DIAMETER_RAPID_GROWTH") for f in escalate.flags)


def test_cumulative_boiling_frog_rel_growth_and_red_lock() -> None:
    t0 = _sample_prior(visit_id="v0", visit_index=0, prob=0.10, diameter_mm=3.0)
    t1 = _sample_prior(visit_id="v1", visit_index=1, prob=0.16, diameter_mm=3.8)
    # T1 vs T0: +0.8mm (< 1.5mm) but +26.7% relative (>= 20%)
    c1 = evaluate_longitudinal_change(0.16, None, 3.8, prior_visits=[t0])
    assert c1.diameter_rel_change == pytest.approx(0.8 / 3.0, rel=1e-3)
    assert any(f.startswith("DIAMETER_GROWTH") for f in c1.flags)
    assert c1.should_escalate_longitudinal is True

    # T2 vs T1 is +0.05 prob, +0.8mm, but vs T0 baseline it is +0.11 and +1.6mm
    c2 = evaluate_longitudinal_change(0.21, None, 4.6, prior_visits=[t0, t1])
    assert c2.delta_risk == pytest.approx(0.11)
    assert c2.delta_risk_vs_baseline == pytest.approx(0.11)
    assert c2.diameter_delta_vs_baseline_mm == pytest.approx(1.6)
    assert c2.status == "ESCALATE"

    # Prior RED zone lock across history
    t0_red = _sample_prior(
        visit_id="v0r",
        visit_index=0,
        prob=0.60,
        triage_zone="RED_PRIORITY_DERMATOLOGY",
    )
    t1_amb = _sample_prior(
        visit_id="v1a",
        visit_index=1,
        prob=0.12,
        triage_zone="AMBER_UNCERTAIN_TELEEXPERTISE",
    )
    c_lock = evaluate_longitudinal_change(0.10, None, 5.0, prior_visits=[t0_red, t1_amb])
    assert c_lock.any_prior_red_zone is True
    assert "PRIOR_RED_ZONE_LOCK" in c_lock.flags
    assert c_lock.status == "ESCALATE"


def test_lesion_history_store_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "history.sqlite"
    store = LesionHistoryStore(db_path)

    assert store.list_lesions() == []
    assert store.get_latest_visit("PAT_01", "LES_A") is None

    emb0 = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    v0 = store.record_visit(
        patient_id="PAT_01",
        lesion_id="LES_A",
        image_sha256="sha0",
        image_path=str(tmp_path / "t0.png"),
        raw_malignancy_prob=0.12,
        calibrated_malignancy_prob=0.14,
        triage_zone="AMBER_UNCERTAIN_TELEEXPERTISE",
        escalation_flags=["BRANCH_OFFLINE"],
        preflight_passed=True,
        diameter_mm=4.5,
        anatomical_site="back",
        dinov2_embedding=emb0,
    )
    assert v0.visit_index == 0
    assert v0.dinov2_embedding == pytest.approx([0.6, 0.8, 0.0], abs=1e-6)

    v1 = store.record_visit(
        patient_id="PAT_01",
        lesion_id="LES_A",
        image_sha256="sha1",
        image_path=str(tmp_path / "t1.png"),
        raw_malignancy_prob=0.31,
        calibrated_malignancy_prob=0.33,
        triage_zone="RED_PRIORITY_DERMATOLOGY",
        escalation_flags=["BRANCH_OFFLINE", "LONGITUDINAL_ESCALATION"],
        preflight_passed=True,
        diameter_mm=6.2,
    )
    assert v1.visit_index == 1

    latest = store.get_latest_visit("PAT_01", "LES_A")
    assert latest is not None
    assert latest.visit_id == v1.visit_id

    timeline = store.get_lesion_timeline("PAT_01", "LES_A")
    assert [v.visit_index for v in timeline] == [0, 1]

    lesions = store.list_lesions()
    assert len(lesions) == 1
    assert lesions[0]["visit_count"] == 2
    assert lesions[0]["latest_visit_index"] == 1
