"""Unit tests for atomic triage resolver invariants and Ed25519 SignedModelBundle."""

from pathlib import Path

import pytest

from dermatofusion.bundles.manifest import (
    BundleFileEntry,
    SignedBundleManifest,
    create_signed_bundle,
    generate_ed25519_keypair,
    verify_signed_bundle,
)
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.decision.resolver import (
    DecisionInputs,
    DecisionPolicy,
    EscalationFlag,
    TriageDecision,
    TriageZone,
    adjust_for_prior_shift,
    resolve_triage_decision,
)
from dermatofusion.provenance import (
    BackboneSpec,
    DataLicenseTier,
    ProvenanceViolationError,
    TrackId,
    WeightLicense,
    load_track_config,
)


def test_atomic_failsafe_invariants_never_allow_silent_green() -> None:
    policy = DecisionPolicy(calibration_temperature=1.2, tau_green_max=0.15, tau_red_min=0.50)

    # Low risk, clean case -> GREEN
    clean = resolve_triage_decision(
        DecisionInputs(case_id="C0", raw_malignancy_prob=0.04), policy
    )
    assert clean.triage_zone == TriageZone.GREEN_LOW_RISK
    assert clean.requires_dermatology_review is False

    # Any safety flag with ultra-low risk MUST block GREEN and force review=True
    for kwargs in (
        {"branch_offline": True},
        {"ood_abstain": True},
        {"non_skin_modality": True},
        {"preflight_failed": True},
        {"longitudinal_delta_risk": 0.12},
        {"prior_triage_zone": TriageZone.RED_PRIORITY_DERMATOLOGY},
        {"conformal_set": [DiagnosisClass.NEVUS, DiagnosisClass.MELANOMA]},
        {"branch_disagreement": 0.35},
    ):
        dec = resolve_triage_decision(
            DecisionInputs(case_id="C1", raw_malignancy_prob=0.03, **kwargs),  # type: ignore[arg-type]
            policy,
        )
        assert dec.triage_zone == TriageZone.AMBER_UNCERTAIN_TELEEXPERTISE
        assert dec.requires_dermatology_review is True
        assert "Surveillance simple" not in dec.summary_fr

    # T < 1.0 rejected
    with pytest.raises(ValueError, match=">= 1.0"):
        DecisionPolicy(calibration_temperature=0.65)

    # Direct model construction invariant check
    with pytest.raises(ValueError, match="requires_dermatology_review"):
        TriageDecision(
            case_id="BAD",
            calibrated_risk_score=0.2,
            prior_adjusted_risk_score=0.2,
            triage_zone=TriageZone.AMBER_UNCERTAIN_TELEEXPERTISE,
            requires_dermatology_review=False,
            abstain=False,
            escalation_flags=[EscalationFlag.BRANCH_OFFLINE],
            summary_fr="bad",
        )


def test_prior_shift_monotonicity() -> None:
    p_low = adjust_for_prior_shift(0.20, source_prior=0.38, target_prior=0.03)
    p_high = adjust_for_prior_shift(0.40, source_prior=0.38, target_prior=0.03)
    assert p_low < 0.20
    assert p_low < p_high


def test_signed_bundle_sign_verify_tamper_and_provenance(tmp_path: Path) -> None:
    priv, pub = generate_ed25519_keypair()
    track_comm = load_track_config(Path("configs/tracks/commercial_plus.yaml"))

    bundle_dir = tmp_path / "bundle_v1"
    bundle_dir.mkdir()
    (bundle_dir / "model.onnx").write_bytes(b"dummy-onnx-weights")
    (bundle_dir / "calibrator.json").write_text('{"T": 1.15}', encoding="utf-8")

    manifest = SignedBundleManifest(
        bundle_id="df-comm-001",
        track_id=TrackId.COMMERCIAL_PLUS,
        backbones=[
            BackboneSpec(
                name="convnextv2_base",
                weight_license=WeightLicense.MIT,
                role="local_cnn",
            )
        ],
        data_license_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        cbr_license_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        ood_license_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        calibration_license_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        policy_gate_verdict="PASS",
        calibration_temperature=1.15,
    )
    create_signed_bundle(bundle_dir, manifest, track_comm, priv)
    verified = verify_signed_bundle(bundle_dir, track_comm, pub)
    assert verified.bundle_id == "df-comm-001"
    assert len(verified.files) == 2

    # Tamper artifact -> SHA-256 mismatch
    (bundle_dir / "model.onnx").write_bytes(b"tampered-weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_signed_bundle(bundle_dir, track_comm, pub)

    # NC taint in commercial bundle -> ProvenanceViolationError before signing
    tainted = manifest.model_copy(update={"cbr_license_tiers": [DataLicenseTier.NC_RESEARCH]})
    with pytest.raises(ProvenanceViolationError):
        create_signed_bundle(tmp_path / "bad_bundle", tainted, track_comm, priv)


def test_signed_bundle_rejects_path_traversal(tmp_path: Path) -> None:
    import base64

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv, pub = generate_ed25519_keypair()
    track_comm = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    bundle_dir = tmp_path / "trav_bundle"
    bundle_dir.mkdir()
    (tmp_path / "outside.txt").write_bytes(b"secret")

    trav_manifest = SignedBundleManifest(
        bundle_id="df-trav-001",
        track_id=TrackId.COMMERCIAL_PLUS,
        data_license_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        policy_gate_verdict="PASS",
        calibration_temperature=1.15,
        files=[
            BundleFileEntry(
                relative_path="../outside.txt",
                sha256="0" * 64,
                size_bytes=6,
            )
        ],
    )
    payload = trav_manifest.model_dump_json().encode("utf-8")
    (bundle_dir / "bundle_manifest.json").write_bytes(payload)
    priv_key = serialization.load_pem_private_key(priv, password=None)
    assert isinstance(priv_key, Ed25519PrivateKey)
    (bundle_dir / "bundle_manifest.sig").write_bytes(
        base64.b64encode(priv_key.sign(payload))
    )
    with pytest.raises(ValueError, match="Path traversal detected"):
        verify_signed_bundle(bundle_dir, track_comm, pub)
