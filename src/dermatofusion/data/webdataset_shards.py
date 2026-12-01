"""Parallel, resumable WebDataset .tar shard builder (512px JPEG Q90) with Drive sync."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from dermatofusion.data.dedup import compute_phash64
from dermatofusion.data.isic_client import ISICRecord, parquet_to_records, records_to_parquet


class ShardEntry(BaseModel):
    """Metadata and checksum for one WebDataset .tar shard."""

    shard_name: str
    num_samples: int
    sha256: str
    size_bytes: int
    shard_index: int | None = None
    chunk_isic_ids_sha256: str | None = None
    failed_count: int = 0


class FailedShardSample(BaseModel):
    """Record of an individual sample that failed during shard building."""

    isic_id: str
    shard_name: str
    error: str


class ShardBuildManifest(BaseModel):
    """Index of all WebDataset shards written for Colab/NVMe streaming."""

    target_size: int
    quality: int
    total_samples: int
    max_samples_per_shard: int | None = None
    failed_count: int = 0
    shards: list[ShardEntry] = Field(default_factory=list)


def resize_and_encode_jpeg(
    image: Image.Image,
    target_size: int = 512,
    quality: int = 90,
) -> bytes:
    """Resize preserving aspect ratio (max side <= target_size) and encode RGB JPEG."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    max_side = max(w, h)
    if max_side > target_size:
        scale = target_size / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_copy_file(src: Path, dst: Path, *, max_retries: int = 3) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f"{dst.name}.tmp")
    expected_size = src.stat().st_size
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            shutil.copyfile(src, tmp_dst)
            if tmp_dst.stat().st_size != expected_size:
                raise OSError(
                    f"Size mismatch copying {src.name} -> {dst}: "
                    f"{tmp_dst.stat().st_size} != {expected_size}"
                )
            os.replace(tmp_dst, dst)
            return
        except OSError as exc:
            last_exc = exc
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)
            if attempt < max_retries - 1:
                time.sleep(0.5 * (2**attempt))
    raise OSError(f"Failed atomic copy {src} -> {dst}: {last_exc}")


def _chunk_ids_sha256(chunk: Sequence[ISICRecord]) -> str:
    payload = "\n".join(r.isic_id for r in chunk).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_records_from_tar(tar_path: Path) -> list[ISICRecord]:
    recovered: list[ISICRecord] = []
    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            fh = tar.extractfile(member)
            if fh is None:
                continue
            data = json.loads(fh.read().decode("utf-8"))
            recovered.append(ISICRecord.model_validate(data))
    return recovered


def _is_valid_existing_shard(path: Path, entry: ShardEntry, *, verify_sha256: bool) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != entry.size_bytes:
        return False
    if verify_sha256 and _sha256_file(path) != entry.sha256:
        return False
    return True


def _load_existing_manifest(index_path: Path) -> ShardBuildManifest | None:
    if not index_path.is_file():
        return None
    return ShardBuildManifest.model_validate_json(index_path.read_text(encoding="utf-8"))


def _validate_resume_manifest(
    existing: ShardBuildManifest,
    *,
    target_size: int,
    quality: int,
    max_samples_per_shard: int,
) -> None:
    if existing.target_size != target_size or existing.quality != quality:
        raise ValueError(
            f"Incompatible resume shard config: "
            f"existing=({existing.target_size}px, Q{existing.quality}) "
            f"!= requested=({target_size}px, Q{quality})."
        )
    if (
        existing.max_samples_per_shard is not None
        and existing.max_samples_per_shard != max_samples_per_shard
    ):
        raise ValueError(
            f"Incompatible max_samples_per_shard for resume: "
            f"existing={existing.max_samples_per_shard} != requested={max_samples_per_shard}."
        )


def _persist_shard_metadata(
    output_dir: Path,
    manifest: ShardBuildManifest,
    updated_records: list[ISICRecord],
    failures: list[FailedShardSample],
    sync_dir: Path | None,
) -> None:
    index_path = output_dir / "shards_index.json"
    parquet_path = output_dir / "shards_manifest.parquet"
    failed_path = output_dir / "shards_failed.json"

    _atomic_write_text(index_path, manifest.model_dump_json(indent=2))
    records_to_parquet(updated_records, parquet_path)
    if failures:
        _atomic_write_text(
            failed_path,
            json.dumps([f.model_dump(mode="json") for f in failures], indent=2),
        )

    if sync_dir is not None:
        _atomic_copy_file(index_path, sync_dir / "shards_index.json")
        _atomic_copy_file(parquet_path, sync_dir / "shards_manifest.parquet")
        if failures and failed_path.is_file():
            _atomic_copy_file(failed_path, sync_dir / "shards_failed.json")


def build_webdataset_shards(
    records: list[ISICRecord],
    image_loader: Callable[[ISICRecord], Image.Image | None],
    output_dir: Path,
    *,
    target_size: int = 512,
    quality: int = 90,
    max_samples_per_shard: int = 1500,
    num_workers: int = 1,
    resume: bool = False,
    sync_dir: Path | None = None,
    verify_existing: bool = True,
    on_shard_complete: Callable[[ShardEntry, int, int, float], None] | None = None,
) -> ShardBuildManifest:
    """Write sequential WebDataset .tar shards (<isic_id>.jpg + .json) and manifest Parquet."""
    if max_samples_per_shard <= 0:
        raise ValueError("max_samples_per_shard must be > 0")
    if num_workers <= 0:
        raise ValueError("num_workers must be > 0")

    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_tmp in output_dir.glob("*.tmp"):
        stale_tmp.unlink(missing_ok=True)
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[list[ISICRecord]] = [
        records[i : i + max_samples_per_shard]
        for i in range(0, len(records), max_samples_per_shard)
    ]

    existing_entries: dict[str, ShardEntry] = {}
    cached_records_by_id: dict[str, ISICRecord] = {}
    prior_failures_by_shard: dict[str, list[FailedShardSample]] = {}

    if resume:
        search_dirs = [output_dir] + ([sync_dir] if sync_dir is not None else [])
        for sdir in search_dirs:
            manifest_cand = _load_existing_manifest(sdir / "shards_index.json")
            if manifest_cand is not None:
                _validate_resume_manifest(
                    manifest_cand,
                    target_size=target_size,
                    quality=quality,
                    max_samples_per_shard=max_samples_per_shard,
                )
                for entry in manifest_cand.shards:
                    existing_entries.setdefault(entry.shard_name, entry)

            pq_cand = sdir / "shards_manifest.parquet"
            if pq_cand.is_file():
                for rec in parquet_to_records(pq_cand):
                    cached_records_by_id.setdefault(rec.isic_id, rec)

            failed_cand = sdir / "shards_failed.json"
            if failed_cand.is_file() and not prior_failures_by_shard:
                raw_failed = json.loads(failed_cand.read_text(encoding="utf-8"))
                for item in raw_failed:
                    fs = FailedShardSample.model_validate(item)
                    prior_failures_by_shard.setdefault(fs.shard_name, []).append(fs)

    completed_shards: list[ShardEntry] = []
    all_updated_records: list[ISICRecord] = []
    all_failures: list[FailedShardSample] = []

    def _process_one(
        rec: ISICRecord,
    ) -> tuple[str, ISICRecord, bytes | None, str | None]:
        try:
            img = image_loader(rec)
        except Exception as exc:
            return ("error", rec, None, str(exc))
        if img is None:
            return ("skip", rec, None, None)
        try:
            jpeg_bytes = resize_and_encode_jpeg(img, target_size=target_size, quality=quality)
            phash64 = compute_phash64(img)
        except Exception as exc:
            return ("error", rec, None, str(exc))
        finally:
            img.close()
        return ("ok", rec.model_copy(update={"phash64": phash64}), jpeg_bytes, None)

    def _write_sample(
        tar_fh: tarfile.TarFile,
        rec_updated: ISICRecord,
        jpeg_bytes: bytes,
    ) -> None:
        meta_bytes = json.dumps(rec_updated.model_dump(mode="json"), sort_keys=True).encode(
            "utf-8"
        )
        for suffix, payload in ((".jpg", jpeg_bytes), (".json", meta_bytes)):
            info = tarfile.TarInfo(name=f"{rec_updated.isic_id}{suffix}")
            info.size = len(payload)
            tar_fh.addfile(info, io.BytesIO(payload))

    total_chunks = len(chunks)
    for shard_idx, chunk in enumerate(chunks):
        t0 = time.perf_counter()
        shard_name = f"shard-{shard_idx:06d}.tar"
        chunk_hash = _chunk_ids_sha256(chunk)
        local_path = output_dir / shard_name
        remote_path = (sync_dir / shard_name) if sync_dir is not None else None

        existing = existing_entries.get(shard_name) if resume else None
        if (
            existing is not None
            and existing.chunk_isic_ids_sha256 in (None, chunk_hash)
        ):
            local_ok = _is_valid_existing_shard(
                local_path, existing, verify_sha256=verify_existing
            )
            remote_ok = (
                _is_valid_existing_shard(
                    remote_path, existing, verify_sha256=verify_existing
                )
                if remote_path is not None
                else False
            )
            valid_path = local_path if local_ok else (remote_path if remote_ok else None)
            if valid_path is not None:
                if local_ok and remote_path is not None and not remote_ok:
                    _atomic_copy_file(local_path, remote_path)

                shard_records = [
                    cached_records_by_id[r.isic_id]
                    for r in chunk
                    if r.isic_id in cached_records_by_id
                ]
                if len(shard_records) != existing.num_samples:
                    shard_records = _read_records_from_tar(valid_path)

                completed_shards.append(existing)
                all_updated_records.extend(shard_records)
                all_failures.extend(prior_failures_by_shard.get(shard_name, []))
                if on_shard_complete is not None:
                    on_shard_complete(
                        existing, shard_idx + 1, total_chunks, time.perf_counter() - t0
                    )
                continue

        tmp_tar_path = output_dir / f"{shard_name}.tmp"
        shard_records = []
        shard_failures: list[FailedShardSample] = []

        try:
            with tarfile.open(tmp_tar_path, "w") as tar_fh:
                if num_workers == 1:
                    for rec in chunk:
                        status, rec_out, jpeg_bytes, err = _process_one(rec)
                        if status == "ok" and jpeg_bytes is not None:
                            _write_sample(tar_fh, rec_out, jpeg_bytes)
                            shard_records.append(rec_out)
                        elif status == "error" and err is not None:
                            shard_failures.append(
                                FailedShardSample(
                                    isic_id=rec.isic_id, shard_name=shard_name, error=err
                                )
                            )
                else:
                    max_in_flight = num_workers * 4
                    ready: dict[int, tuple[str, ISICRecord, bytes | None, str | None]] = {}
                    in_flight: dict[
                        Future[tuple[str, ISICRecord, bytes | None, str | None]], int
                    ] = {}
                    next_submit = 0
                    next_write = 0
                    chunk_len = len(chunk)

                    with ThreadPoolExecutor(max_workers=num_workers) as executor:
                        while next_write < chunk_len:
                            while next_submit < chunk_len and len(in_flight) < max_in_flight:
                                fut = executor.submit(_process_one, chunk[next_submit])
                                in_flight[fut] = next_submit
                                next_submit += 1

                            done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                            for fut in done:
                                idx = in_flight.pop(fut)
                                ready[idx] = fut.result()

                            while next_write in ready:
                                status, rec_out, jpeg_bytes, err = ready.pop(next_write)
                                if status == "ok" and jpeg_bytes is not None:
                                    _write_sample(tar_fh, rec_out, jpeg_bytes)
                                    shard_records.append(rec_out)
                                elif status == "error" and err is not None:
                                    shard_failures.append(
                                        FailedShardSample(
                                            isic_id=rec_out.isic_id,
                                            shard_name=shard_name,
                                            error=err,
                                        )
                                    )
                                next_write += 1
        except Exception:
            tmp_tar_path.unlink(missing_ok=True)
            raise

        all_failures.extend(shard_failures)
        if not shard_records:
            tmp_tar_path.unlink(missing_ok=True)
            continue

        os.replace(tmp_tar_path, local_path)
        entry = ShardEntry(
            shard_name=shard_name,
            num_samples=len(shard_records),
            sha256=_sha256_file(local_path),
            size_bytes=local_path.stat().st_size,
            shard_index=shard_idx,
            chunk_isic_ids_sha256=chunk_hash,
            failed_count=len(shard_failures),
        )
        completed_shards.append(entry)
        all_updated_records.extend(shard_records)

        if sync_dir is not None and remote_path is not None:
            _atomic_copy_file(local_path, remote_path)

        partial_manifest = ShardBuildManifest(
            target_size=target_size,
            quality=quality,
            total_samples=len(all_updated_records),
            max_samples_per_shard=max_samples_per_shard,
            failed_count=len(all_failures),
            shards=completed_shards,
        )
        _persist_shard_metadata(
            output_dir,
            partial_manifest,
            all_updated_records,
            all_failures,
            sync_dir,
        )
        if on_shard_complete is not None:
            on_shard_complete(entry, shard_idx + 1, total_chunks, time.perf_counter() - t0)

    final_manifest = ShardBuildManifest(
        target_size=target_size,
        quality=quality,
        total_samples=len(all_updated_records),
        max_samples_per_shard=max_samples_per_shard,
        failed_count=len(all_failures),
        shards=completed_shards,
    )
    _persist_shard_metadata(
        output_dir,
        final_manifest,
        all_updated_records,
        all_failures,
        sync_dir,
    )
    return final_manifest


def verify_shard_integrity(output_dir: Path) -> bool:
    """Verify every WebDataset .tar shard matches its recorded SHA-256."""
    index_path = output_dir / "shards_index.json"
    if not index_path.exists():
        return False
    manifest = ShardBuildManifest.model_validate_json(index_path.read_text(encoding="utf-8"))
    for entry in manifest.shards:
        shard_path = output_dir / entry.shard_name
        if not shard_path.exists():
            return False
        if _sha256_file(shard_path) != entry.sha256:
            return False
    return True
