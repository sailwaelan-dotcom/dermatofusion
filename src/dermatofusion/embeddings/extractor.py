"""Resumable shard-by-shard Phase 1 embedding extraction from WebDataset .tar shards."""

from __future__ import annotations

import io
import json
import os
import tarfile
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel

from dermatofusion.data.taxonomy import map_isic_taxonomy
from dermatofusion.data.webdataset_shards import (
    ShardBuildManifest,
    _atomic_copy_file,
    _atomic_write_text,
)
from dermatofusion.embeddings.encoders import ImageEmbeddingEncoder
from dermatofusion.embeddings.store import (
    EmbeddingManifest,
    EmbeddingRecord,
    read_embedding_index_parquet,
    sha256_file,
    write_embedding_index_parquet,
)
from dermatofusion.provenance import DataLicenseTier, ProvenanceGuard, TrackConfig


class ShardCacheMeta(BaseModel):
    """Per-shard extraction checkpoint metadata for resumable GPU runs."""

    shard_name: str
    backbone_key: str
    model_id: str
    img_size: int
    dtype: Literal["float16", "float32"]
    track_id: str | None = None
    num_samples: int
    embedding_dim: int
    emb_sha256: str
    meta_sha256: str


def iter_webdataset_shard_samples(
    tar_path: Path,
) -> Iterator[tuple[str, Image.Image, dict[str, Any]]]:
    """Stream `(isic_id, RGB PIL.Image, metadata_dict)` pairs from a WebDataset .tar shard."""
    images_by_stem: dict[str, bytes] = {}
    metas_by_stem: dict[str, dict[str, Any]] = {}

    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            name = member.name
            if name.endswith(".jpg"):
                stem = name[:-4]
                images_by_stem[stem] = fh.read()
            elif name.endswith(".json"):
                stem = name[:-5]
                metas_by_stem[stem] = json.loads(fh.read().decode("utf-8"))
            else:
                continue

            if stem in images_by_stem and stem in metas_by_stem:
                jpg_bytes = images_by_stem.pop(stem)
                meta = metas_by_stem.pop(stem)
                isic_id = str(meta.get("isic_id") or Path(stem).name)
                with Image.open(io.BytesIO(jpg_bytes)) as img:
                    rgb = img.convert("RGB")
                yield isic_id, rgb, meta


def _discover_shard_paths(
    shards_dir: Path,
    max_shards: int | None,
) -> tuple[list[Path], str | None]:
    index_path = shards_dir / "shards_index.json"
    source_sha: str | None = None
    if index_path.is_file():
        source_sha = sha256_file(index_path)
        manifest = ShardBuildManifest.model_validate_json(index_path.read_text(encoding="utf-8"))
        paths = [shards_dir / entry.shard_name for entry in manifest.shards]
    else:
        paths = sorted(shards_dir.glob("shard-*.tar"))

    if max_shards is not None:
        paths = paths[:max_shards]
    if not paths:
        raise FileNotFoundError(f"No WebDataset .tar shards found in {shards_dir}")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard referenced by index: {p}")
    return paths, source_sha


def _cache_files(cache_dir: Path, shard_stem: str) -> tuple[Path, Path, Path]:
    return (
        cache_dir / f"{shard_stem}.emb.npy",
        cache_dir / f"{shard_stem}.meta.parquet",
        cache_dir / f"{shard_stem}.done.json",
    )


def _is_valid_shard_cache(
    cache_dir: Path,
    shard_path: Path,
    *,
    backbone_key: str,
    model_id: str,
    img_size: int,
    dtype: Literal["float16", "float32"],
    track_id: str | None,
    verify_existing: bool,
) -> ShardCacheMeta | None:
    emb_p, meta_p, done_p = _cache_files(cache_dir, shard_path.stem)
    if not (emb_p.is_file() and meta_p.is_file() and done_p.is_file()):
        return None
    try:
        meta = ShardCacheMeta.model_validate_json(done_p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if (
        meta.shard_name != shard_path.name
        or meta.backbone_key != backbone_key
        or meta.model_id != model_id
        or meta.img_size != img_size
        or meta.dtype != dtype
        or meta.track_id != track_id
    ):
        return None
    if verify_existing:
        if sha256_file(emb_p) != meta.emb_sha256:
            return None
        if sha256_file(meta_p) != meta.meta_sha256:
            return None
    return meta


def _save_npy_atomic(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("wb") as fh:
        np.save(fh, arr)
    os.replace(tmp_path, path)


def _encode_shard(
    shard_path: Path,
    encoder: ImageEmbeddingEncoder,
    *,
    batch_size: int,
    np_dtype: type[np.float16] | type[np.float32],
    allowed_data_tiers: set[DataLicenseTier] | None,
) -> tuple[np.ndarray, list[EmbeddingRecord]]:
    emb_chunks: list[np.ndarray] = []
    records: list[EmbeddingRecord] = []

    batch_imgs: list[Image.Image] = []
    batch_metas: list[tuple[str, dict[str, Any]]] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        raw = encoder.encode_pil_batch(batch_imgs)
        for img in batch_imgs:
            img.close()
        norms = np.linalg.norm(raw, axis=1)
        safe_norms = np.maximum(norms, 1e-12)
        normed = (raw / safe_norms[:, None]).astype(np_dtype)
        emb_chunks.append(normed)

        base_idx = len(records)
        for offset, ((isic_id, meta), norm_val) in enumerate(
            zip(batch_metas, norms.tolist(), strict=True)
        ):
            has_raw_diag = any(
                meta.get(k) is not None
                for k in ("diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4")
            )
            if has_raw_diag:
                tax = map_isic_taxonomy(
                    meta.get("diagnosis_1"),
                    meta.get("diagnosis_2"),
                    meta.get("diagnosis_3"),
                    meta.get("diagnosis_4"),
                    confirm_type=meta.get("diagnosis_confirm_type"),
                )
                fine_class = tax.fine_class.value
                binary_malignant = tax.binary_malignant
                is_melanoma = tax.is_melanoma
                is_hard_benign_mimic = tax.is_hard_benign_mimic
            else:
                fine_class = str(meta.get("fine_class") or "indeterminate")
                binary_malignant = meta.get("binary_malignant")
                is_melanoma = bool(meta.get("is_melanoma", False))
                is_hard_benign_mimic = bool(meta.get("is_hard_benign_mimic", False))

            records.append(
                EmbeddingRecord(
                    row_index=base_idx + offset,
                    isic_id=isic_id,
                    shard_name=shard_path.name,
                    pre_norm_l2=float(norm_val),
                    license_tier=DataLicenseTier(
                        str(meta.get("license_tier") or DataLicenseTier.UNKNOWN_FORBIDDEN.value)
                    ),
                    hospital_cluster=str(meta.get("hospital_cluster") or "anonymous"),
                    fine_class=fine_class,
                    binary_malignant=binary_malignant,
                    is_melanoma=is_melanoma,
                    is_hard_benign_mimic=is_hard_benign_mimic,
                    diagnosis_confirm_type=meta.get("diagnosis_confirm_type"),
                    fitzpatrick_skin_type=meta.get("fitzpatrick_skin_type"),
                    anatom_site=meta.get("anatom_site"),
                    age_approx=meta.get("age_approx"),
                )
            )
        batch_imgs.clear()
        batch_metas.clear()

    for isic_id, img, meta in iter_webdataset_shard_samples(shard_path):
        if allowed_data_tiers is not None:
            tier = DataLicenseTier(
                str(meta.get("license_tier") or DataLicenseTier.UNKNOWN_FORBIDDEN.value)
            )
            if tier not in allowed_data_tiers:
                img.close()
                continue
        batch_imgs.append(img)
        batch_metas.append((isic_id, meta))
        if len(batch_imgs) >= batch_size:
            _flush()
    _flush()

    if not emb_chunks:
        empty = np.empty((0, encoder.spec.expected_dim), dtype=np_dtype)
        return empty, []
    return np.vstack(emb_chunks), records


def extract_embeddings_from_shards(
    shards_dir: Path,
    encoder: ImageEmbeddingEncoder,
    output_dir: Path,
    *,
    batch_size: int = 64,
    dtype: Literal["float16", "float32"] = "float16",
    track: TrackConfig | None = None,
    resume: bool = True,
    sync_dir: Path | None = None,
    verify_existing: bool = True,
    max_shards: int | None = None,
    on_shard_complete: Callable[[str, int, int, int, float], None] | None = None,
) -> EmbeddingManifest:
    """Extract L2-normalized embeddings shard-by-shard with resumable cache & Drive sync."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    if track is not None:
        ProvenanceGuard.validate(
            track,
            weight_licenses=[encoder.spec.weight_license],
            strict=True,
        )

    allowed_tiers = set(track.allowed_data_tiers) if track is not None else None
    track_id = track.track_id.value if track is not None else None
    np_dtype: type[np.float16] | type[np.float32] = (
        np.float16 if dtype == "float16" else np.float32
    )

    shard_paths, source_shards_sha = _discover_shard_paths(shards_dir, max_shards)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_cache = output_dir / "shard_cache"
    local_cache.mkdir(parents=True, exist_ok=True)
    for stale in local_cache.glob("*.tmp"):
        stale.unlink(missing_ok=True)

    remote_cache = (sync_dir / "shard_cache") if sync_dir is not None else None
    if remote_cache is not None:
        remote_cache.mkdir(parents=True, exist_ok=True)

    shard_sources: list[tuple[Path, ShardCacheMeta]] = []
    total_shards = len(shard_paths)

    for shard_idx, shard_path in enumerate(shard_paths, start=1):
        t0 = time.perf_counter()
        stem = shard_path.stem

        local_meta = (
            _is_valid_shard_cache(
                local_cache,
                shard_path,
                backbone_key=encoder.spec.key,
                model_id=encoder.model_id,
                img_size=encoder.img_size,
                dtype=dtype,
                track_id=track_id,
                verify_existing=verify_existing,
            )
            if resume
            else None
        )
        remote_meta = (
            _is_valid_shard_cache(
                remote_cache,
                shard_path,
                backbone_key=encoder.spec.key,
                model_id=encoder.model_id,
                img_size=encoder.img_size,
                dtype=dtype,
                track_id=track_id,
                verify_existing=verify_existing,
            )
            if (resume and remote_cache is not None)
            else None
        )

        if local_meta is not None:
            if remote_cache is not None and remote_meta is None:
                for src_p, dst_p in zip(
                    _cache_files(local_cache, stem),
                    _cache_files(remote_cache, stem),
                    strict=True,
                ):
                    _atomic_copy_file(src_p, dst_p)
            shard_sources.append((local_cache, local_meta))
            if on_shard_complete is not None:
                on_shard_complete(
                    shard_path.name,
                    local_meta.num_samples,
                    shard_idx,
                    total_shards,
                    time.perf_counter() - t0,
                )
            continue

        if remote_meta is not None and remote_cache is not None:
            shard_sources.append((remote_cache, remote_meta))
            if on_shard_complete is not None:
                on_shard_complete(
                    shard_path.name,
                    remote_meta.num_samples,
                    shard_idx,
                    total_shards,
                    time.perf_counter() - t0,
                )
            continue

        emb_arr, shard_recs = _encode_shard(
            shard_path,
            encoder,
            batch_size=batch_size,
            np_dtype=np_dtype,
            allowed_data_tiers=allowed_tiers,
        )
        emb_p, meta_p, done_p = _cache_files(local_cache, stem)
        _save_npy_atomic(emb_arr, emb_p)
        write_embedding_index_parquet(shard_recs, meta_p)
        cache_meta = ShardCacheMeta(
            shard_name=shard_path.name,
            backbone_key=encoder.spec.key,
            model_id=encoder.model_id,
            img_size=encoder.img_size,
            dtype=dtype,
            track_id=track_id,
            num_samples=len(shard_recs),
            embedding_dim=int(emb_arr.shape[1]),
            emb_sha256=sha256_file(emb_p),
            meta_sha256=sha256_file(meta_p),
        )
        _atomic_write_text(done_p, cache_meta.model_dump_json(indent=2))

        if remote_cache is not None:
            for src_p, dst_p in zip(
                (emb_p, meta_p, done_p),
                _cache_files(remote_cache, stem),
                strict=True,
            ):
                _atomic_copy_file(src_p, dst_p)

        shard_sources.append((local_cache, cache_meta))
        if on_shard_complete is not None:
            on_shard_complete(
                shard_path.name,
                cache_meta.num_samples,
                shard_idx,
                total_shards,
                time.perf_counter() - t0,
            )

    # O(1)-RAM consolidation into embeddings.npy + index.parquet
    total_samples = sum(meta.num_samples for _, meta in shard_sources)
    embedding_dim = next(
        (meta.embedding_dim for _, meta in shard_sources if meta.num_samples > 0),
        encoder.spec.expected_dim,
    )

    emb_out = output_dir / "embeddings.npy"
    tmp_emb_out = output_dir / "embeddings.npy.tmp"
    tmp_emb_out.unlink(missing_ok=True)
    mm = np.lib.format.open_memmap(
        tmp_emb_out,
        mode="w+",
        dtype=np_dtype,
        shape=(total_samples, embedding_dim),
    )

    all_records: list[EmbeddingRecord] = []
    offset = 0
    try:
        for cache_dir, meta in shard_sources:
            stem = Path(meta.shard_name).stem
            emb_p, meta_p, _ = _cache_files(cache_dir, stem)
            shard_recs = read_embedding_index_parquet(meta_p)
            if meta.num_samples > 0:
                shard_emb = np.load(emb_p, allow_pickle=False)
                mm[offset : offset + meta.num_samples] = shard_emb
                for rec in shard_recs:
                    all_records.append(rec.model_copy(update={"row_index": offset + rec.row_index}))
                offset += meta.num_samples
        mm.flush()
    finally:
        del mm

    os.replace(tmp_emb_out, emb_out)

    idx_out = output_dir / "index.parquet"
    write_embedding_index_parquet(all_records, idx_out)

    manifest = EmbeddingManifest(
        backbone_key=encoder.spec.key,
        backend=encoder.spec.backend,
        model_id=encoder.model_id,
        weight_license=encoder.spec.weight_license,
        role=encoder.spec.role,
        track_id=track_id,
        img_size=encoder.img_size,
        embedding_dim=embedding_dim,
        dtype=dtype,
        l2_normalized=True,
        num_samples=total_samples,
        embeddings_sha256=sha256_file(emb_out),
        index_sha256=sha256_file(idx_out),
        source_shards_index_sha256=source_shards_sha,
        completed_shards=[meta.shard_name for _, meta in shard_sources],
    )
    manifest_out = output_dir / "embedding_manifest.json"
    _atomic_write_text(manifest_out, manifest.model_dump_json(indent=2))

    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy_file(emb_out, sync_dir / "embeddings.npy")
        _atomic_copy_file(idx_out, sync_dir / "index.parquet")
        _atomic_copy_file(manifest_out, sync_dir / "embedding_manifest.json")

    return manifest
