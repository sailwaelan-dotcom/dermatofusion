"""Sequential WebDataset .tar shard builder (512px JPEG Q90) with SHA-256 verification."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from dermatofusion.data.dedup import compute_phash64
from dermatofusion.data.isic_client import ISICRecord, records_to_parquet


class ShardEntry(BaseModel):
    """Metadata and checksum for one WebDataset .tar shard."""

    shard_name: str
    num_samples: int
    sha256: str
    size_bytes: int


class ShardBuildManifest(BaseModel):
    """Index of all WebDataset shards written for Colab/NVMe streaming."""

    target_size: int
    quality: int
    total_samples: int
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


def build_webdataset_shards(
    records: list[ISICRecord],
    image_loader: Callable[[ISICRecord], Image.Image | None],
    output_dir: Path,
    *,
    target_size: int = 512,
    quality: int = 90,
    max_samples_per_shard: int = 1500,
) -> ShardBuildManifest:
    """Write sequential WebDataset .tar shards (<isic_id>.jpg + .json) and manifest Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shards: list[ShardEntry] = []
    updated_records: list[ISICRecord] = []

    shard_idx = 0
    in_shard = 0
    tar_path = output_dir / f"shard-{shard_idx:06d}.tar"
    tar_fh: tarfile.TarFile | None = None

    def _close_shard() -> None:
        nonlocal tar_fh, shard_idx, in_shard, tar_path
        if tar_fh is not None:
            tar_fh.close()
            tar_fh = None
            shards.append(
                ShardEntry(
                    shard_name=tar_path.name,
                    num_samples=in_shard,
                    sha256=_sha256_file(tar_path),
                    size_bytes=tar_path.stat().st_size,
                )
            )
            shard_idx += 1
            in_shard = 0
            tar_path = output_dir / f"shard-{shard_idx:06d}.tar"

    try:
        for rec in records:
            img = image_loader(rec)
            if img is None:
                continue
            if tar_fh is None:
                tar_fh = tarfile.open(tar_path, "w")

            jpeg_bytes = resize_and_encode_jpeg(img, target_size=target_size, quality=quality)
            phash64 = compute_phash64(img)
            rec_updated = rec.model_copy(update={"phash64": phash64})
            updated_records.append(rec_updated)

            meta_bytes = json.dumps(rec_updated.model_dump(mode="json"), sort_keys=True).encode(
                "utf-8"
            )

            for suffix, payload in ((".jpg", jpeg_bytes), (".json", meta_bytes)):
                info = tarfile.TarInfo(name=f"{rec.isic_id}{suffix}")
                info.size = len(payload)
                tar_fh.addfile(info, io.BytesIO(payload))

            in_shard += 1
            if in_shard >= max_samples_per_shard:
                _close_shard()
        _close_shard()
    finally:
        if tar_fh is not None:
            tar_fh.close()

    manifest = ShardBuildManifest(
        target_size=target_size,
        quality=quality,
        total_samples=len(updated_records),
        shards=shards,
    )
    (output_dir / "shards_index.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    records_to_parquet(updated_records, output_dir / "shards_manifest.parquet")
    return manifest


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
