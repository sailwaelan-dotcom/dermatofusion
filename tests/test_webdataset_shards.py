"""Unit tests for WebDataset 512px shard builder and SHA-256 verification."""

from pathlib import Path

from PIL import Image

from dermatofusion.data.isic_client import ISICRecord, parquet_to_records
from dermatofusion.data.webdataset_shards import build_webdataset_shards, verify_shard_integrity


def test_webdataset_shards_build_and_tamper_detection(tmp_path: Path) -> None:
    records = [
        ISICRecord(isic_id=f"ISIC_{i:03d}", hospital_cluster="hiba")
        for i in range(3)
    ]

    def _loader(rec: ISICRecord) -> Image.Image:
        return Image.new("RGB", (800, 600), color=(150, 120, 110))

    shard_dir = tmp_path / "shards"
    manifest = build_webdataset_shards(
        records,
        _loader,
        shard_dir,
        target_size=512,
        quality=90,
        max_samples_per_shard=2,
    )
    assert manifest.total_samples == 3
    assert len(manifest.shards) == 2
    assert verify_shard_integrity(shard_dir) is True

    loaded = parquet_to_records(shard_dir / "shards_manifest.parquet")
    assert all(r.phash64 is not None for r in loaded)

    # Tamper first shard byte -> verification must fail
    first_tar = shard_dir / manifest.shards[0].shard_name
    raw = bytearray(first_tar.read_bytes())
    raw[0] ^= 0xFF
    first_tar.write_bytes(bytes(raw))
    assert verify_shard_integrity(shard_dir) is False
