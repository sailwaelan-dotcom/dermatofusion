"""Unit tests for Dual-Track license classification and ProvenanceGuard."""

from pathlib import Path

import pytest

from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceGuard,
    ProvenanceViolationError,
    WeightLicense,
    classify_isic_license,
    load_track_config,
)


def test_classify_isic_license() -> None:
    assert classify_isic_license("CC-0") == DataLicenseTier.OSI_PERMISSIVE
    assert classify_isic_license("CC-BY") == DataLicenseTier.OSI_PERMISSIVE
    assert classify_isic_license("CC-BY-4.0") == DataLicenseTier.OSI_PERMISSIVE
    assert classify_isic_license("CC-BY-NC") == DataLicenseTier.NC_RESEARCH
    assert classify_isic_license("CC-BY-NC-ND-4.0") == DataLicenseTier.NC_RESEARCH
    assert classify_isic_license(None) == DataLicenseTier.UNKNOWN_FORBIDDEN
    assert classify_isic_license("All Rights Reserved") == DataLicenseTier.UNKNOWN_FORBIDDEN


def test_commercial_tracks_reject_nc_and_nd_taint() -> None:
    comm_osi = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))

    # NC data taint rejected
    with pytest.raises(ProvenanceViolationError, match="data tier"):
        ProvenanceGuard.validate(
            comm_osi,
            data_tiers=[DataLicenseTier.OSI_PERMISSIVE, DataLicenseTier.NC_RESEARCH],
            weight_licenses=[WeightLicense.MIT],
        )

    # CBR / OOD / calibration NC taint rejected
    for kw in ("cbr_tiers", "ood_tiers", "calibration_tiers"):
        with pytest.raises(ProvenanceViolationError):
            ProvenanceGuard.validate(
                comm_plus,
                data_tiers=[DataLicenseTier.OSI_PERMISSIVE],
                weight_licenses=[WeightLicense.MIT],
                **{kw: [DataLicenseTier.NC_RESEARCH]},
            )

    # CC-BY-NC-ND weight rejected in commercial
    with pytest.raises(ProvenanceViolationError, match="weight license"):
        ProvenanceGuard.validate(
            comm_plus,
            data_tiers=[DataLicenseTier.OSI_PERMISSIVE],
            weight_licenses=[WeightLicense.CC_BY_NC_ND_4_0],
        )

    # HAI-DEF & Meta DINOv3 allowed in commercial_plus, blocked in commercial_osi
    rep_plus = ProvenanceGuard.validate(
        comm_plus,
        data_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        weight_licenses=[
            WeightLicense.MIT,
            WeightLicense.HAI_DEF_COMMERCIAL,
            WeightLicense.META_DINOV3_COMMERCIAL,
        ],
    )
    assert rep_plus.passed is True
    assert rep_plus.redistributable_weights is True

    rep_osi = ProvenanceGuard.validate(
        comm_osi,
        data_tiers=[DataLicenseTier.OSI_PERMISSIVE],
        weight_licenses=[WeightLicense.HAI_DEF_COMMERCIAL],
        strict=False,
    )
    assert rep_osi.passed is False
    assert len(rep_osi.violations) == 1


def test_research_track_allows_nc_and_marks_nd_non_redistributable() -> None:
    res = load_track_config(Path("configs/tracks/research_sota.yaml"))
    rep = ProvenanceGuard.validate(
        res,
        data_tiers=[DataLicenseTier.OSI_PERMISSIVE, DataLicenseTier.NC_RESEARCH],
        cbr_tiers=[DataLicenseTier.NC_RESEARCH],
        weight_licenses=[WeightLicense.MIT, WeightLicense.CC_BY_NC_ND_4_0],
    )
    assert rep.passed is True
    assert rep.redistributable_weights is False
