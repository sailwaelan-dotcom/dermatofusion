"""ISIC Archive v2 HTTP client, record normalization, and Parquet I/O."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from dermatofusion.data.hospitals import canonicalize_hospital
from dermatofusion.data.taxonomy import DiagnosisClass, map_isic_taxonomy
from dermatofusion.provenance import DataLicenseTier, classify_isic_license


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
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout)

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
                    time.sleep(1.5 * (attempt + 1))
                    continue
                response.raise_for_status()
                return dict(response.json())
            except httpx.HTTPError as exc:
                last_exc = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"ISIC API request failed after {self.max_retries} attempts: {last_exc}")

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


def records_to_parquet(records: list[ISICRecord], path: Path) -> None:
    """Serialize ISICRecords to a Parquet file with a fixed schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.model_dump(mode="json") for r in records]
    table = pa.Table.from_pylist(rows, schema=_PARQUET_SCHEMA)
    pq.write_table(table, path, compression="zstd")


def parquet_to_records(path: Path) -> list[ISICRecord]:
    """Load ISICRecords from a Parquet file."""
    table = pq.read_table(path)
    return [ISICRecord.model_validate(row) for row in table.to_pylist()]
