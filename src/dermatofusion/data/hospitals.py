"""Hospital attribution canonicalization for leakage-free LOHO and external splits."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from dermatofusion.data.isic_client import ISICRecord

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

_BARCELONA_COLLECTION_IDS = frozenset({249})
_VIENNA_QUEENSLAND_COLLECTION_IDS = frozenset({212, 424, 425})
_MSKCC_COLLECTION_IDS = frozenset({163, 216, 218, 286, 287, 288, 289, 290, 413})
_HIBA_COLLECTION_IDS = frozenset({175, 176, 251})
_SYDNEY_COLLECTION_IDS = frozenset({215})
_MEL_SELF_COLLECTION_IDS = frozenset({485})
_IMPERIAL_COLLECTION_IDS = frozenset({399})
_IDS_BALD_COLLECTION_IDS = frozenset({410})
_CHILE_SK_COLLECTION_IDS = frozenset({534})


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
    source_collection_ids: Iterable[int] | None = None,
) -> HospitalInfo:
    """Map noisy ISIC attribution strings and collection IDs to canonical hospital clusters."""
    norm = _normalize_text(attribution)
    coll_ids: set[int] = set(source_collection_ids or ())
    if source_collection_id is not None:
        coll_ids.add(source_collection_id)

    warning: str | None = None
    if "barcelona" in norm:
        cluster = "barcelona"
    elif any(
        kw in norm
        for kw in (
            "milk study",
            "vidir",
            "vienna",
            "wien",
            "queensland",
            "diamantina",
            "rosendahl",
        )
    ):
        cluster = "vienna_queensland_milk"
    elif any(kw in norm for kw in ("memorial sloan", "mskcc", "msk-")):
        cluster = "mskcc"
    elif any(kw in norm for kw in ("italiano de buenos aires", "hiba")):
        cluster = "hiba"
    elif (
        "mel-self" in norm
        or "melself" in norm
        or bool(coll_ids & _MEL_SELF_COLLECTION_IDS)
    ):
        cluster = "mel_self_mobile"
        warning = "patient_mobile_teledermoscopy_no_malignant_biopsy"
    elif any(
        kw in norm
        for kw in (
            "sydney melanoma",
            "royal prince alfred",
            "melanoma institute australia",
            "sydney",
        )
    ):
        cluster = "sydney_rpa"
    elif "imperial college" in norm:
        cluster = "imperial_derm12345"
        warning = "clinical_benign_only_no_biopsied_benign"
    elif "international dermoscopy society" in norm:
        cluster = "ids_bald_acral"
    elif any(kw in norm for kw in ("catolica de chile", "navarrete")):
        cluster = "chile_sk"
    elif any(kw in norm for kw in ("syggros", "athens")):
        cluster = "athens"
    elif coll_ids & _BARCELONA_COLLECTION_IDS:
        cluster = "barcelona"
    elif coll_ids & _VIENNA_QUEENSLAND_COLLECTION_IDS:
        cluster = "vienna_queensland_milk"
    elif coll_ids & _MSKCC_COLLECTION_IDS:
        cluster = "mskcc"
    elif coll_ids & _HIBA_COLLECTION_IDS:
        cluster = "hiba"
    elif coll_ids & _SYDNEY_COLLECTION_IDS:
        cluster = "sydney_rpa"
    elif coll_ids & _IMPERIAL_COLLECTION_IDS:
        cluster = "imperial_derm12345"
        warning = "clinical_benign_only_no_biopsied_benign"
    elif coll_ids & _IDS_BALD_COLLECTION_IDS:
        cluster = "ids_bald_acral"
    elif coll_ids & _CHILE_SK_COLLECTION_IDS:
        cluster = "chile_sk"
    elif norm in {"", "anonymous", "unknown"}:
        cluster = "anonymous"
        warning = "anonymous_provenance_requires_visual_dedup"
    else:
        slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
        cluster = f"other_{slug}" if slug else "anonymous"
        if cluster == "anonymous":
            warning = "anonymous_provenance_requires_visual_dedup"

    return HospitalInfo(
        cluster=cluster,
        is_named_loho_site=cluster in NAMED_LOHO_FIVE_CLUSTERS,
        is_commercial_external_site=cluster in COMMERCIAL_THREE_SITES,
        train_only_warning=warning,
    )


def recanonicalize_records(
    records: Sequence[ISICRecord],
) -> tuple[list[ISICRecord], dict[str, int]]:
    """Recompute hospital_cluster on existing ISICRecords without re-ingesting ISIC API."""
    updated: list[ISICRecord] = []
    transitions: dict[str, int] = {}
    for rec in records:
        new_cluster = canonicalize_hospital(
            rec.attribution,
            source_collection_ids=rec.source_collection_ids,
        ).cluster
        if new_cluster != rec.hospital_cluster:
            key = f"{rec.hospital_cluster}->{new_cluster}"
            transitions[key] = transitions.get(key, 0) + 1
            updated.append(rec.model_copy(update={"hospital_cluster": new_cluster}))
        else:
            updated.append(rec)
    return updated, dict(sorted(transitions.items()))
