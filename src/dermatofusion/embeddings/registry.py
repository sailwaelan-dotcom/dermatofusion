"""Backbone catalog and track provenance helpers for Phase 1 embeddings."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from dermatofusion.provenance import TrackConfig, WeightLicense

BackboneBackend = Literal[
    "timm",
    "transformers_vit",
    "transformers_siglip",
    "open_clip",
    "panderm",
]


class BackboneCatalogEntry(BaseModel):
    """Canonical specification of a supported Phase 1 vision/VLM backbone."""

    key: str
    backend: BackboneBackend
    default_model_id: str
    weight_license: WeightLicense
    role: str
    default_img_size: int
    expected_dim: int
    gated: bool = False
    supports_text: bool = False
    notes: str = ""


BACKBONE_CATALOG: dict[str, BackboneCatalogEntry] = {
    "dinov2_large_reg4": BackboneCatalogEntry(
        key="dinov2_large_reg4",
        backend="timm",
        default_model_id="vit_large_patch14_reg4_dinov2.lvd142m",
        weight_license=WeightLicense.APACHE_2_0,
        role="ssl_vit_ood_cbr",
        default_img_size=518,
        expected_dim=1024,
        gated=False,
        notes="Apache-2.0 ungated DINOv2-Large with 4 registers; Level-4 dedup + OOD + CBR.",
    ),
    "eva02_large": BackboneCatalogEntry(
        key="eva02_large",
        backend="timm",
        default_model_id="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        weight_license=WeightLicense.MIT,
        role="auxiliary_vit",
        default_img_size=448,
        expected_dim=1024,
        gated=False,
        notes="MIT ungated EVA-02-Large (448px); commercial_osi auxiliary ViT.",
    ),
    "dinov3_large": BackboneCatalogEntry(
        key="dinov3_large",
        backend="transformers_vit",
        default_model_id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        weight_license=WeightLicense.META_DINOV3_COMMERCIAL,
        role="ssl_vit_ood_cbr",
        default_img_size=224,
        expected_dim=1024,
        gated=True,
        notes="Meta DINOv3-Large (gated HF repo; accept license & set HF_TOKEN).",
    ),
    "medsiglip_448": BackboneCatalogEntry(
        key="medsiglip_448",
        backend="transformers_siglip",
        default_model_id="google/medsiglip-448",
        weight_license=WeightLicense.HAI_DEF_COMMERCIAL,
        role="medical_concept_aligner",
        default_img_size=448,
        expected_dim=1152,
        gated=True,
        supports_text=True,
        notes="Google MedSigLIP-448 (HAI-DEF gated HF repo; image+text alignment).",
    ),
    "panderm_large": BackboneCatalogEntry(
        key="panderm_large",
        backend="panderm",
        default_model_id="PanDerm_Large_LP",
        weight_license=WeightLicense.CC_BY_NC_ND_4_0,
        role="derm_foundation_vit",
        default_img_size=224,
        expected_dim=1024,
        gated=True,
        notes="PanDerm-Large (NC-ND 4.0); requires SiyuanYan1/PanDerm repo + .pth checkpoint.",
    ),
    "dermlip": BackboneCatalogEntry(
        key="dermlip",
        backend="open_clip",
        default_model_id="hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256",
        weight_license=WeightLicense.CC_BY_NC_ND_4_0,
        role="derm_concept_vlm",
        default_img_size=224,
        expected_dim=512,
        gated=True,
        supports_text=True,
        notes="DermLIP PanDerm-base + PubMedBERT-256 via open_clip (NC-ND 4.0, gated HF).",
    ),
    "dermlip_vit_b16": BackboneCatalogEntry(
        key="dermlip_vit_b16",
        backend="open_clip",
        default_model_id="hf-hub:redlessone/DermLIP_ViT-B-16",
        weight_license=WeightLicense.CC_BY_NC_ND_4_0,
        role="derm_concept_vlm",
        default_img_size=224,
        expected_dim=512,
        gated=True,
        supports_text=True,
        notes="DermLIP ViT-B/16 via open_clip (NC-ND 4.0, gated HF).",
    ),
}


def get_backbone_entry(key: str) -> BackboneCatalogEntry:
    """Return BackboneCatalogEntry for a known backbone key."""
    if key not in BACKBONE_CATALOG:
        valid = ", ".join(sorted(BACKBONE_CATALOG))
        raise KeyError(f"Unknown backbone '{key}'. Supported backbones: {valid}")
    return BACKBONE_CATALOG[key]


def list_backbones_for_track(track: TrackConfig) -> list[BackboneCatalogEntry]:
    """Return all catalog backbones permitted by a TrackConfig's weight licenses."""
    allowed = set(track.allowed_weight_licenses)
    return [entry for entry in BACKBONE_CATALOG.values() if entry.weight_license in allowed]
