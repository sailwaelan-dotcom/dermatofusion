"""ISIC Archive v2 HTTP client, record normalization, and Parquet I/O."""

from __future__ import annotations

import os
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from dermatofusion.data.hospitals import canonicalize_hospital
from dermatofusion.data.taxonomy import DiagnosisClass, map_isic_taxonomy
from dermatofusion.provenance import DataLicenseTier, classify_isic_license

KEY_ISIC_COLLECTIONS: dict[int, str] = {
    # Single-site / hospital-defining & special cohorts
    163: "MSKCC Consecutive biopsies across year 2020_cohort",
    175: "HIBA Skin Lesions",
    176: "Hospital Italiano de Buenos Aires Skin Lesions",
    212: "HAM10000",
    215: "Sydney Newly-acquired and longer-existing melanoma and nevi",
    216: "Consecutive biopsies for melanoma across year 2020",
    218: "PROVe-AI",
    249: "BCN20000",
    251: "Hospital Italiano de Buenos Aires - Skin Lesions Images (2019-2022)",
    286: "MSK-5",
    287: "MSK-4",
    288: "MSK-3",
    289: "MSK-1",
    290: "MSK-2",
    328: "Repeated Dermoscopic Images of Melanocytic Lesions (Basel)",
    399: "DERM12345",
    410: "BRAAFF-Annotated Acral Lesions Dataset (BALD)",
    413: "MSKCC Skin Tone Labeling Dataset",
    424: "MILK10k Benchmark",
    425: "MILK10k",
    485: "MEL-SELF - Dermoscopic",
    534: "Clonal Seborrheic Keratoses (Pontificia Universidad Catolica de Chile)",
    # Multi-site benchmarks, challenges & major cohorts (for overlap auditing & slicing only)
    65: "Challenge 2019: Training",
    66: "Challenge 2018: Task 3: Training",
    67: "Challenge 2018: Task 3: Test",
    68: "Challenge 2020: Test",
    70: "Challenge 2020: Training",
    72: "Challenge 2019: Test",
    291: "UDA-2",
    292: "UDA-1",
    293: "SONIC",
    294: "Melanoma and Nevus Dermoscopy Images with Confirmed Histopathological Diagnosis",
    571: "Sequential Dermoscopy",
}
DEFAULT_KEY_COLLECTION_IDS: tuple[int, ...] = tuple(sorted(KEY_ISIC_COLLECTIONS))


class ISICRecord(BaseModel):
    """Normalized ISIC dermoscopy record with provenance, hospital cluster, and taxonomy."""

    isic_id: str
    copyright_license: str | None = None
    license_tier: DataLicenseTier = DataLicenseTier.UNKNOWN_FORBIDDEN
    attribution: str | None = None
    hospital_cluster: str = "anonymous"
    image_url: str | None = None
    image_type: str | None = None
    dermoscopic_type: str | None = None
    image_manipulation: str | None = None
    pixels_x: int | None = None
    pixels_y: int | None = None
    diagnosis_1: str | None = None
    diagnosis_2: str | None = None
    diagnosis_3: str | None = None
    diagnosis_4: str | None = None
    diagnosis_5: str | None = None
    melanocytic: bool | None = None
    diagnosis_confirm_type: str | None = None
    concomitant_biopsy: bool | None = None
    age_approx: float | None = None
    sex: str | None = None
    anatom_site: str | None = None
    anatom_site_special: str | None = None
    clin_size_long_diam_mm: float | None = None
    fitzpatrick_skin_type: str | None = None
    patient_id: str | None = None
    lesion_id: str | None = None
    source_collection_ids: list[int] = Field(default_factory=list)
    fine_class: DiagnosisClass = DiagnosisClass.INDETERMINATE
    binary_malignant: bool | None = None
    is_melanoma: bool = False
    is_hard_benign_mimic: bool = False
    phash64: int | None = None


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def parse_isic_api_item(
    item: dict[str, Any],
    source_collection_id: int | None = None,
) -> ISICRecord | None:
    """Parse one ISIC Archive API v2 JSON image object into an ISICRecord."""
    isic_id = item.get("isic_id")
    if not isic_id:
        return None

    files = item.get("files") or {}
    full_file = files.get("full") or {}
    image_url = full_file.get("url")

    metadata = item.get("metadata") or {}
    acquisition = metadata.get("acquisition") or {}
    clinical = metadata.get("clinical") or {}

    anatom_site = (
        clinical.get("anatom_site_general")
        or clinical.get("anatom_site_1")
        or clinical.get("anatom_site_2")
        or clinical.get("anatom_site_3")
    )
    copyright_license = item.get("copyright_license")
    attribution = item.get("attribution")
    license_tier = classify_isic_license(copyright_license)
    hospital_info = canonicalize_hospital(attribution, source_collection_id=source_collection_id)

    d1 = clinical.get("diagnosis_1")
    d2 = clinical.get("diagnosis_2")
    d3 = clinical.get("diagnosis_3")
    d4 = clinical.get("diagnosis_4")
    confirm_type = clinical.get("diagnosis_confirm_type")
    taxonomy = map_isic_taxonomy(d1, d2, d3, d4, confirm_type=confirm_type)

    collections = [source_collection_id] if source_collection_id is not None else []

    return ISICRecord(
        isic_id=str(isic_id),
        copyright_license=copyright_license,
        license_tier=license_tier,
        attribution=attribution,
        hospital_cluster=hospital_info.cluster,
        image_url=image_url,
        image_type=acquisition.get("image_type"),
        dermoscopic_type=acquisition.get("dermoscopic_type"),
        image_manipulation=acquisition.get("image_manipulation"),
        pixels_x=_to_int(acquisition.get("pixels_x")),
        pixels_y=_to_int(acquisition.get("pixels_y")),
        diagnosis_1=d1,
        diagnosis_2=d2,
        diagnosis_3=d3,
        diagnosis_4=d4,
        diagnosis_5=clinical.get("diagnosis_5"),
        melanocytic=clinical.get("melanocytic"),
        diagnosis_confirm_type=confirm_type,
        concomitant_biopsy=clinical.get("concomitant_biopsy"),
        age_approx=_to_float(clinical.get("age_approx")),
        sex=clinical.get("sex"),
        anatom_site=anatom_site,
        anatom_site_special=clinical.get("anatom_site_special"),
        clin_size_long_diam_mm=_to_float(clinical.get("clin_size_long_diam_mm")),
        fitzpatrick_skin_type=(
            str(clinical["fitzpatrick_skin_type"])
            if clinical.get("fitzpatrick_skin_type") is not None
            else None
        ),
        patient_id=clinical.get("patient_id"),
        lesion_id=clinical.get("lesion_id"),
        source_collection_ids=collections,
        fine_class=taxonomy.fine_class,
        binary_malignant=taxonomy.binary_malignant,
        is_melanoma=taxonomy.is_melanoma,
        is_hard_benign_mimic=taxonomy.is_hard_benign_mimic,
    )


class ISICArchiveClient:
    """HTTP client for ISIC Archive v2 using cursor pagination."""

    def __init__(
        self,
        base_url: str = "https://api.isic-archive.com/api/v2",
        timeout: float = 30.0,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._client = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    def __enter__(self) -> ISICArchiveClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self._client.get(url, params=params)
                if response.status_code in (429, 500, 502, 503, 504):
                    retry_after = response.headers.get("Retry-After")
                    delay = min(30.0, 1.5 * (2**attempt))
                    if retry_after:
                        try:
                            delay = min(30.0, max(0.05, float(retry_after)))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                return dict(response.json())
            except httpx.HTTPError as exc:
                last_exc = exc
                time.sleep(min(30.0, 1.0 * (2**attempt)))
        raise RuntimeError(f"ISIC API request failed after {self.max_retries} attempts: {last_exc}")

    def list_public_collections(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return all public collections from ISIC Archive v2."""
        collections: list[dict[str, Any]] = []
        next_url: str | None = f"{self.base_url}/collections/"
        params: dict[str, Any] | None = {"limit": limit}
        while next_url:
            payload = self._get_json(next_url, params=params)
            params = None
            collections.extend(payload.get("results", []))
            next_url = payload.get("next")
        return collections

    def iter_collection_isic_ids(
        self,
        collection_id: int,
        *,
        query: str | None = "image_type:dermoscopic",
        limit: int = 100,
        max_items: int | None = None,
    ) -> Iterator[str]:
        """Yield isic_ids belonging to one ISIC collection via cursor pagination."""
        yielded = 0
        next_url: str | None = f"{self.base_url}/images/search/"
        first_params: dict[str, Any] = {"limit": limit, "collections": str(collection_id)}
        if query:
            first_params["query"] = query
        params: dict[str, Any] | None = first_params

        while next_url:
            payload = self._get_json(next_url, params=params)
            params = None
            for item in payload.get("results", []):
                isic_id = item.get("isic_id")
                if not isic_id:
                    continue
                yield str(isic_id)
                yielded += 1
                if max_items is not None and yielded >= max_items:
                    return
            next_url = payload.get("next")

    def fetch_collection_index(
        self,
        collection_ids: Sequence[int],
        *,
        query: str | None = "image_type:dermoscopic",
        limit: int = 100,
        max_workers: int = 6,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> dict[str, list[int]]:
        """Build an isic_id -> sorted[collection_id] index across target collections."""
        unique_colls = sorted({int(c) for c in collection_ids})
        if not unique_colls:
            return {}

        index: dict[str, set[int]] = defaultdict(set)
        total = len(unique_colls)

        def _fetch_one(cid: int) -> tuple[int, list[str]]:
            return cid, list(self.iter_collection_isic_ids(cid, query=query, limit=limit))

        if max_workers <= 1 or total == 1:
            for done_idx, cid in enumerate(unique_colls, start=1):
                _, isic_ids = _fetch_one(cid)
                for iid in isic_ids:
                    index[iid].add(cid)
                if progress_callback is not None:
                    progress_callback(cid, len(isic_ids), done_idx)
        else:
            workers = min(max_workers, total)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {executor.submit(_fetch_one, cid): cid for cid in unique_colls}
                for done_idx, fut in enumerate(as_completed(futures), start=1):
                    cid, isic_ids = fut.result()
                    for iid in isic_ids:
                        index[iid].add(cid)
                    if progress_callback is not None:
                        progress_callback(cid, len(isic_ids), done_idx)

        return {iid: sorted(cids) for iid, cids in sorted(index.items())}

    def iter_images(
        self,
        query: str = "image_type:dermoscopic",
        collections: list[int] | None = None,
        limit: int = 100,
        max_items: int | None = None,
    ) -> Iterator[ISICRecord]:
        """Iterate ISIC records via cursor pagination (`next` URL)."""
        collection_targets: list[int | None] = list(collections) if collections else [None]

        for coll_id in collection_targets:
            yielded_coll = 0
            next_url: str | None = f"{self.base_url}/images/search/"
            first_params: dict[str, Any] = {"limit": limit}
            if query:
                first_params["query"] = query
            if coll_id is not None:
                first_params["collections"] = str(coll_id)
            params: dict[str, Any] | None = first_params

            while next_url:
                payload = self._get_json(next_url, params=params)
                params = None
                for item in payload.get("results", []):
                    rec = parse_isic_api_item(item, source_collection_id=coll_id)
                    if rec is not None:
                        yield rec
                        yielded_coll += 1
                        if max_items is not None and yielded_coll >= max_items:
                            break
                if max_items is not None and yielded_coll >= max_items:
                    break
                next_url = payload.get("next")


_PARQUET_SCHEMA = pa.schema(
    [
        ("isic_id", pa.string()),
        ("copyright_license", pa.string()),
        ("license_tier", pa.string()),
        ("attribution", pa.string()),
        ("hospital_cluster", pa.string()),
        ("image_url", pa.string()),
        ("image_type", pa.string()),
        ("dermoscopic_type", pa.string()),
        ("image_manipulation", pa.string()),
        ("pixels_x", pa.int64()),
        ("pixels_y", pa.int64()),
        ("diagnosis_1", pa.string()),
        ("diagnosis_2", pa.string()),
        ("diagnosis_3", pa.string()),
        ("diagnosis_4", pa.string()),
        ("diagnosis_5", pa.string()),
        ("melanocytic", pa.bool_()),
        ("diagnosis_confirm_type", pa.string()),
        ("concomitant_biopsy", pa.bool_()),
        ("age_approx", pa.float64()),
        ("sex", pa.string()),
        ("anatom_site", pa.string()),
        ("anatom_site_special", pa.string()),
        ("clin_size_long_diam_mm", pa.float64()),
        ("fitzpatrick_skin_type", pa.string()),
        ("patient_id", pa.string()),
        ("lesion_id", pa.string()),
        ("source_collection_ids", pa.list_(pa.int64())),
        ("fine_class", pa.string()),
        ("binary_malignant", pa.bool_()),
        ("is_melanoma", pa.bool_()),
        ("is_hard_benign_mimic", pa.bool_()),
        ("phash64", pa.int64()),
    ]
)


class CollectionEnrichmentStats(BaseModel):
    """Audit summary of collection ID indexing and anonymous-to-hospital promotion."""

    total_records: int
    records_with_collections: int
    anonymous_promoted_total: int
    anonymous_promoted_by_hospital: dict[str, int] = Field(default_factory=dict)
    per_collection_matched_counts: dict[str, int] = Field(default_factory=dict)


def enrich_records_with_collections(
    records: list[ISICRecord],
    collection_index: Mapping[str, Sequence[int]],
) -> tuple[list[ISICRecord], CollectionEnrichmentStats]:
    """Merge collection memberships into records and re-canonicalize anonymous sites."""
    updated: list[ISICRecord] = []
    promoted_by_hosp: Counter[str] = Counter()
    per_coll_counts: Counter[str] = Counter()
    with_collections = 0

    for rec in records:
        extra = collection_index.get(rec.isic_id, ())
        merged_colls = sorted(set(rec.source_collection_ids) | {int(c) for c in extra})
        if merged_colls:
            with_collections += 1
            for cid in merged_colls:
                per_coll_counts[str(cid)] += 1

        hospital_info = canonicalize_hospital(
            rec.attribution,
            source_collection_ids=merged_colls,
        )
        if rec.hospital_cluster == "anonymous" and hospital_info.cluster != "anonymous":
            promoted_by_hosp[hospital_info.cluster] += 1

        if (
            merged_colls != rec.source_collection_ids
            or hospital_info.cluster != rec.hospital_cluster
        ):
            updated.append(
                rec.model_copy(
                    update={
                        "source_collection_ids": merged_colls,
                        "hospital_cluster": hospital_info.cluster,
                    }
                )
            )
        else:
            updated.append(rec)

    stats = CollectionEnrichmentStats(
        total_records=len(updated),
        records_with_collections=with_collections,
        anonymous_promoted_total=sum(promoted_by_hosp.values()),
        anonymous_promoted_by_hospital=dict(sorted(promoted_by_hosp.items())),
        per_collection_matched_counts=dict(sorted(per_coll_counts.items())),
    )
    return updated, stats


def records_to_parquet(records: list[ISICRecord], path: Path) -> None:
    """Serialize ISICRecords atomically to a Parquet file with a fixed schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.model_dump(mode="json") for r in records]
    table = pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA)
    tmp_path = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def parquet_to_records(path: Path) -> list[ISICRecord]:
    """Load ISICRecords from a Parquet file."""
    table = pq.read_table(path)
    return [ISICRecord.model_validate(row) for row in table.to_pylist()]
