"""Dual-Track license classification and Provenance Guard."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class DataLicenseTier(StrEnum):
    """Permissibility tier of a dataset sample."""

    OSI_PERMISSIVE = "OSI_PERMISSIVE"
    NC_RESEARCH = "NC_RESEARCH"
    UNKNOWN_FORBIDDEN = "UNKNOWN_FORBIDDEN"


class WeightLicense(StrEnum):
    """License category of pretrained backbone weights."""

    MIT = "MIT"
    APACHE_2_0 = "APACHE_2_0"
    HAI_DEF_COMMERCIAL = "HAI_DEF_COMMERCIAL"
    META_DINOV3_COMMERCIAL = "META_DINOV3_COMMERCIAL"
    CC_BY_NC_ND_4_0 = "CC_BY_NC_ND_4_0"
    UNKNOWN_FORBIDDEN = "UNKNOWN_FORBIDDEN"


class TrackId(StrEnum):
    """Supported Dual-Track build profiles."""

    COMMERCIAL_OSI = "commercial_osi"
    COMMERCIAL_PLUS = "commercial_plus"
    RESEARCH_SOTA = "research_sota"


class BackboneSpec(BaseModel):
    """Configuration of one vision backbone."""

    name: str
    weight_license: WeightLicense
    role: str


class TrackConfig(BaseModel):
    """Track configuration loaded from YAML."""

    track_id: TrackId
    allowed_data_tiers: list[DataLicenseTier]
    allowed_weight_licenses: list[WeightLicense]
    eval_protocol: str
    external_sites: list[str] = Field(default_factory=list)
    loho_sites: list[str] = Field(default_factory=list)
    backbones: list[BackboneSpec] = Field(default_factory=list)


def load_track_config(path: Path) -> TrackConfig:
    """Load and validate a TrackConfig YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return TrackConfig.model_validate(raw)


_OSI_LICENSES = frozenset({"CC-0", "CC0", "CC-BY", "CC-BY-4.0"})
_NC_LICENSES = frozenset(
    {"CC-BY-NC", "CC-BY-NC-4.0", "CC-BY-NC-SA", "CC-BY-NC-ND", "CC-BY-NC-ND-4.0"}
)


def classify_isic_license(license_str: str | None) -> DataLicenseTier:
    """Classify an ISIC Archive license string into a DataLicenseTier."""
    if not license_str:
        return DataLicenseTier.UNKNOWN_FORBIDDEN
    normalized = license_str.strip().upper().replace(" ", "-")
    if normalized in _OSI_LICENSES:
        return DataLicenseTier.OSI_PERMISSIVE
    if normalized in _NC_LICENSES:
        return DataLicenseTier.NC_RESEARCH
    return DataLicenseTier.UNKNOWN_FORBIDDEN


class ProvenanceViolationError(ValueError):
    """Raised when a bundle or split violates its track provenance rules."""


class ProvenanceReport(BaseModel):
    """Outcome of a ProvenanceGuard check."""

    passed: bool
    violations: list[str] = Field(default_factory=list)
    redistributable_weights: bool


class ProvenanceGuard:
    """Enforces airtight isolation between Commercial and Research tracks."""

    @staticmethod
    def validate(
        track: TrackConfig,
        *,
        data_tiers: Iterable[DataLicenseTier] = (),
        cbr_tiers: Iterable[DataLicenseTier] = (),
        ood_tiers: Iterable[DataLicenseTier] = (),
        calibration_tiers: Iterable[DataLicenseTier] = (),
        weight_licenses: Iterable[WeightLicense] = (),
        strict: bool = True,
    ) -> ProvenanceReport:
        allowed_data = set(track.allowed_data_tiers)
        allowed_weights = set(track.allowed_weight_licenses)
        violations: list[str] = []

        for label, tiers in (
            ("data", data_tiers),
            ("cbr", cbr_tiers),
            ("ood", ood_tiers),
            ("calibration", calibration_tiers),
        ):
            for tier in tiers:
                if tier not in allowed_data:
                    violations.append(
                        f"{label} tier '{tier.value}' is forbidden in track "
                        f"'{track.track_id.value}'"
                    )

        weight_list = list(weight_licenses)
        for wlic in weight_list:
            if wlic not in allowed_weights:
                violations.append(
                    f"weight license '{wlic.value}' is forbidden in track '{track.track_id.value}'"
                )

        redistributable = WeightLicense.CC_BY_NC_ND_4_0 not in weight_list
        passed = len(violations) == 0
        if strict and not passed:
            raise ProvenanceViolationError("; ".join(sorted(set(violations))))

        return ProvenanceReport(
            passed=passed,
            violations=sorted(set(violations)),
            redistributable_weights=redistributable,
        )
