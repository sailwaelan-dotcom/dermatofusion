"""Hospital attribution canonicalization for leakage-free LOHO and external splits."""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel

NAMED_LOHO_FIVE_CLUSTERS = (
    "barcelona",
    "vienna_queensland_milk",
    "mskcc",
    "hiba",
    "sydney_rpa",
)

COMMERCIAL_THREE_SITES = (
    "mskcc",
    "hiba",
    "sydney_rpa",
)


class HospitalInfo(BaseModel):
    """Canonicalized hospital cluster and evaluation eligibility."""

    cluster: str
    is_named_loho_site: bool
    is_commercial_external_site: bool
    train_only_warning: str | None = None


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only).strip().lower()


def canonicalize_hospital(
    attribution: str | None,
    source_collection_id: int | None = None,
) -> HospitalInfo:
    """Map noisy ISIC attribution strings and collection IDs to canonical hospital clusters."""
    norm = _normalize_text(attribution)

    if "barcelona" in norm or source_collection_id == 249:
        cluster = "barcelona"
        warning = None
    elif (
        any(
            kw in norm
            for kw in ("milk study", "vidir", "vienna", "wien", "queensland", "diamantina", "rosendahl")
        )
        or source_collection_id in {212, 424, 425}
    ):
        cluster = "vienna_queensland_milk"
        warning = None
    elif (
        any(kw in norm for kw in ("memorial sloan", "mskcc", "msk-"))
        or source_collection_id in {163, 286, 287, 288, 289, 290, 413}
    ):
        cluster = "mskcc"
        warning = None
    elif any(kw in norm for kw in ("italiano de buenos aires", "hiba")) or source_collection_id == 175:
        cluster = "hiba"
        warning = None
    elif any(
        kw in norm
        for kw in ("sydney melanoma", "royal prince alfred", "melanoma institute australia", "sydney")
    ):
        cluster = "sydney_rpa"
        warning = None
    elif "imperial college" in norm or source_collection_id == 399:
        cluster = "imperial_derm12345"
        warning = "clinical_benign_only_no_biopsied_benign"
    elif "international dermoscopy society" in norm or source_collection_id == 410:
        cluster = "ids_bald_acral"
        warning = None
    elif any(kw in norm for kw in ("catolica de chile", "navarrete")) or source_collection_id == 534:
        cluster = "chile_sk"
        warning = None
    elif any(kw in norm for kw in ("syggros", "athens")):
        cluster = "athens"
        warning = None
    elif norm in {"", "anonymous", "unknown"}:
        cluster = "anonymous"
        warning = "anonymous_provenance_requires_visual_dedup"
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
        cluster = f"other_{slug}" if slug else "anonymous"
        warning = None

    return HospitalInfo(
        cluster=cluster,
        is_named_loho_site=cluster in NAMED_LOHO_FIVE_CLUSTERS,
        is_commercial_external_site=cluster in COMMERCIAL_THREE_SITES,
        train_only_warning=warning,
    )
