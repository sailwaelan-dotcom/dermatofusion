"""Provenance-enforced embedding store, integrity verification, and fold slicing."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from dermatofusion.data.dedup import FoldSplit
from dermatofusion.provenance import DataLicenseTier, ProvenanceGuard, TrackConfig, WeightLicense


class EmbeddingRecord(BaseModel):
    """Per-sample metadata and pre-normalization L2 norm aligned to embeddings.npy rows."""

    row_index: int
    isic_id: str
    shard_name: str
    pre_norm_l2: float
    license_tier: DataLicenseTier
    hospital_cluster: str
    fine_class: str
    binary_malignant: bool | None = None
    is_melanoma: bool = False
    is_hard_benign_mimic: bool = False
    diagnosis_confirm_type: str | None = None
    fitzpatrick_skin_type: str | None = None
    anatom_site: str | None = None
    age_approx: float | None = None


class EmbeddingManifest(BaseModel):
    """Manifest sealing an extracted Phase 1 embedding store with SHA-256 & provenance."""

    backbone_key: str
    backend: str
    model_id: str
    weight_license: WeightLicense
    role: str
    track_id: str | None = None
    img_size: int
    embedding_dim: int
    dtype: Literal["float16", "float32"]
    l2_normalized: bool = True
    num_samples: int
    embeddings_file: str = "embeddings.npy"
    index_file: str = "index.parquet"
    embeddings_sha256: str
    index_sha256: str
    source_shards_index_sha256: str | None = None
    completed_shards: list[str] = Field(default_factory=list)
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass(slots=True)
class EmbeddingStoreData:
    """Loaded embedding matrix paired with aligned metadata records."""

    manifest: EmbeddingManifest
    embeddings: np.ndarray
    records: list[EmbeddingRecord]

    @property
    def isic_ids(self) -> list[str]:
        return [r.isic_id for r in self.records]

    @property
    def pre_norm_l2(self) -> np.ndarray:
        return np.array([r.pre_norm_l2 for r in self.records], dtype=np.float32)

    @property
    def license_tiers(self) -> list[DataLicenseTier]:
        return [r.license_tier for r in self.records]


@dataclass(slots=True)
class FoldEmbeddingSplit:
    """Leakage-free train/test embedding matrices and records for one evaluation fold."""

    fold_name: str
    holdout_site: str
    track_id: str
    backbone_keys: list[str]
    train_isic_ids: list[str]
    test_isic_ids: list[str]
    X_train: np.ndarray
    X_test: np.ndarray
    train_records: list[EmbeddingRecord]
    test_records: list[EmbeddingRecord]


_EMBEDDING_INDEX_SCHEMA = pa.schema(
    [
        ("row_index", pa.int64()),
        ("isic_id", pa.string()),
        ("shard_name", pa.string()),
        ("pre_norm_l2", pa.float32()),
        ("license_tier", pa.string()),
        ("hospital_cluster", pa.string()),
        ("fine_class", pa.string()),
        ("binary_malignant", pa.bool_()),
        ("is_melanoma", pa.bool_()),
        ("is_hard_benign_mimic", pa.bool_()),
        ("diagnosis_confirm_type", pa.string()),
        ("fitzpatrick_skin_type", pa.string()),
        ("anatom_site", pa.string()),
        ("age_approx", pa.float64()),
    ]
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_embedding_index_parquet(records: list[EmbeddingRecord], path: Path) -> None:
    """Atomically write EmbeddingRecords to Parquet with a fixed schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.model_dump(mode="json") for r in records]
    table = pa.Table.from_pylist(rows, schema=_EMBEDDING_INDEX_SCHEMA)
    tmp_path = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def read_embedding_index_parquet(path: Path) -> list[EmbeddingRecord]:
    """Load EmbeddingRecords from an embedding index Parquet file."""
    table = pq.read_table(path)
    return [EmbeddingRecord.model_validate(row) for row in table.to_pylist()]


def verify_embedding_store(store_dir: Path) -> bool:
    """Verify manifest, SHA-256 checksums, and row alignment of an embedding store."""
    manifest_path = store_dir / "embedding_manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = EmbeddingManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    emb_path = store_dir / manifest.embeddings_file
    idx_path = store_dir / manifest.index_file
    if not emb_path.is_file() or not idx_path.is_file():
        return False
    if sha256_file(emb_path) != manifest.embeddings_sha256:
        return False
    if sha256_file(idx_path) != manifest.index_sha256:
        return False

    arr = np.load(emb_path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 2 or arr.shape != (manifest.num_samples, manifest.embedding_dim):
        return False
    records = read_embedding_index_parquet(idx_path)
    if len(records) != manifest.num_samples:
        return False
    return True


def load_embedding_store(
    store_dir: Path,
    *,
    track: TrackConfig | None = None,
    enforce_data_tiers: bool = True,
    allowed_isic_ids: set[str] | None = None,
    unnormalize: bool = False,
    mmap: bool = False,
) -> EmbeddingStoreData:
    """Load an embedding store, enforcing Dual-Track weight & data provenance."""
    manifest_path = store_dir / "embedding_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing embedding_manifest.json in {store_dir}")
    manifest = EmbeddingManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    if track is not None:
        ProvenanceGuard.validate(
            track,
            weight_licenses=[manifest.weight_license],
            strict=True,
        )

    records = read_embedding_index_parquet(store_dir / manifest.index_file)
    emb_path = store_dir / manifest.embeddings_file
    use_mmap = mmap and track is None and allowed_isic_ids is None and not unnormalize
    emb = np.load(emb_path, mmap_mode="r" if use_mmap else None, allow_pickle=False)

    keep_indices: list[int] | None = None
    if (track is not None and enforce_data_tiers) or allowed_isic_ids is not None:
        allowed_tiers = set(track.allowed_data_tiers) if track is not None else None
        keep_indices = []
        filtered_records: list[EmbeddingRecord] = []
        for idx, rec in enumerate(records):
            if allowed_tiers is not None and enforce_data_tiers:
                if rec.license_tier not in allowed_tiers:
                    continue
            if allowed_isic_ids is not None and rec.isic_id not in allowed_isic_ids:
                continue
            keep_indices.append(idx)
            filtered_records.append(rec)
        records = filtered_records
        emb = emb[keep_indices]

    if unnormalize:
        norms = np.array([r.pre_norm_l2 for r in records], dtype=np.float32)[:, None]
        emb = np.asarray(emb, dtype=np.float32) * norms

    return EmbeddingStoreData(manifest=manifest, embeddings=emb, records=records)


def load_aligned_embeddings(
    path_or_dir: Path,
    isic_ids: Sequence[str],
    *,
    track: TrackConfig | None = None,
    enforce_data_tiers: bool = True,
    unnormalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Load embeddings aligned 1-to-1 with `isic_ids`, returning `(matrix, present_mask)`."""
    n = len(isic_ids)
    if path_or_dir.is_dir() or (path_or_dir / "embedding_manifest.json").is_file():
        store = load_embedding_store(
            path_or_dir,
            track=track,
            enforce_data_tiers=enforce_data_tiers,
            unnormalize=unnormalize,
            mmap=False,
        )
        dim = store.manifest.embedding_dim
        out = np.zeros((n, dim), dtype=np.float32)
        present = np.zeros(n, dtype=bool)
        row_by_id = {rec.isic_id: idx for idx, rec in enumerate(store.records)}
        emb_f32 = np.asarray(store.embeddings, dtype=np.float32)
        for out_idx, iid in enumerate(isic_ids):
            src_idx = row_by_id.get(iid)
            if src_idx is not None:
                out[out_idx] = emb_f32[src_idx]
                present[out_idx] = True
        return out, present

    if path_or_dir.suffix == ".npz":
        with np.load(path_or_dir, allow_pickle=False) as zf:
            if "embeddings" not in zf or "isic_ids" not in zf:
                raise ValueError(
                    f"NPZ embedding file {path_or_dir} must contain 'embeddings' and 'isic_ids'."
                )
            src_emb = np.asarray(zf["embeddings"], dtype=np.float32)
            src_ids = [str(x) for x in zf["isic_ids"].tolist()]
        if src_emb.ndim != 2 or len(src_ids) != len(src_emb):
            raise ValueError(f"Invalid shapes in {path_or_dir}.")
        out = np.zeros((n, src_emb.shape[1]), dtype=np.float32)
        present = np.zeros(n, dtype=bool)
        row_by_id = {iid: idx for idx, iid in enumerate(src_ids)}
        for out_idx, iid in enumerate(isic_ids):
            src_idx = row_by_id.get(iid)
            if src_idx is not None:
                out[out_idx] = src_emb[src_idx]
                present[out_idx] = True
        return out, present

    arr = np.asarray(np.load(path_or_dir, allow_pickle=False), dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding array in {path_or_dir}, got shape {arr.shape}.")
    if len(arr) != n:
        raise ValueError(
            f"Raw .npy embedding length ({len(arr)}) != requested isic_ids length ({n})."
        )
    return arr, np.ones(n, dtype=bool)


def load_multi_backbone_embeddings(
    store_dirs: Sequence[Path],
    isic_ids: Sequence[str],
    *,
    track: TrackConfig | None = None,
    enforce_data_tiers: bool = True,
    unnormalize: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally concatenate multiple backbone stores aligned to `isic_ids`."""
    if not store_dirs:
        raise ValueError("store_dirs must be non-empty.")

    blocks: list[np.ndarray] = []
    joint_mask = np.ones(len(isic_ids), dtype=bool)
    for sdir in store_dirs:
        mat, mask = load_aligned_embeddings(
            sdir,
            isic_ids,
            track=track,
            enforce_data_tiers=enforce_data_tiers,
            unnormalize=unnormalize,
        )
        blocks.append(mat)
        joint_mask &= mask

    return np.hstack(blocks), joint_mask


def slice_fold_embeddings(
    store_dirs: Path | Sequence[Path],
    fold: FoldSplit,
    *,
    track: TrackConfig,
    unnormalize: bool = False,
) -> FoldEmbeddingSplit:
    """Extract leakage-free, provenance-enforced train/test embeddings for one fold."""
    dirs = [store_dirs] if isinstance(store_dirs, Path) else list(store_dirs)
    if not dirs:
        raise ValueError("store_dirs must be non-empty.")

    primary_store = load_embedding_store(
        dirs[0],
        track=track,
        enforce_data_tiers=True,
        unnormalize=False,
    )
    rec_by_id = {r.isic_id: r for r in primary_store.records}
    backbone_keys = [
        EmbeddingManifest.model_validate_json(
            (d / "embedding_manifest.json").read_text(encoding="utf-8")
        ).backbone_key
        for d in dirs
    ]

    X_train_raw, mask_train = load_multi_backbone_embeddings(
        dirs, fold.train_isic_ids, track=track, enforce_data_tiers=True, unnormalize=unnormalize
    )
    X_test_raw, mask_test = load_multi_backbone_embeddings(
        dirs, fold.test_isic_ids, track=track, enforce_data_tiers=True, unnormalize=unnormalize
    )

    train_ids = [iid for iid, ok in zip(fold.train_isic_ids, mask_train, strict=True) if ok]
    test_ids = [iid for iid, ok in zip(fold.test_isic_ids, mask_test, strict=True) if ok]

    overlap = set(train_ids) & set(test_ids)
    if overlap:
        raise RuntimeError(f"Leakage detected in slice_fold_embeddings for {fold.fold_name}.")

    return FoldEmbeddingSplit(
        fold_name=fold.fold_name,
        holdout_site=fold.holdout_site,
        track_id=track.track_id.value,
        backbone_keys=backbone_keys,
        train_isic_ids=train_ids,
        test_isic_ids=test_ids,
        X_train=X_train_raw[mask_train],
        X_test=X_test_raw[mask_test],
        train_records=[rec_by_id[iid] for iid in train_ids],
        test_records=[rec_by_id[iid] for iid in test_ids],
    )
