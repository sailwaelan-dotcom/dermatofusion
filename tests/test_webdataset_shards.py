"""Unit tests for WebDataset 512px shard builder, parallelism, resume, and Drive sync."""

from pathlib import Path

import pytest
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


def test_parallel_shards_deterministic_sha256_and_error_tolerance(tmp_path: Path) -> None:
    records = [
        ISICRecord(isic_id=f"ISIC_P_{i:03d}", hospital_cluster="mskcc")
        for i in range(7)
    ]

    def _loader(rec: ISICRecord) -> Image.Image | None:
        if rec.isic_id == "ISIC_P_003":
            raise RuntimeError("transient 503")
        idx = int(rec.isic_id.split("_")[-1])
        return Image.new("RGB", (64, 64), color=(10 + idx * 10, 80, 90))

    seq_dir = tmp_path / "seq"
    par_dir = tmp_path / "par"
    m_seq = build_webdataset_shards(
        records, _loader, seq_dir, max_samples_per_shard=3, num_workers=1
    )
    m_par = build_webdataset_shards(
        records, _loader, par_dir, max_samples_per_shard=3, num_workers=4
    )
    assert m_seq.total_samples == 6
    assert m_seq.failed_count == 1
    assert [s.sha256 for s in m_seq.shards] == [s.sha256 for s in m_par.shards]
    assert (par_dir / "shards_failed.json").is_file()


def test_resumable_shards_and_drive_sync_recovery(tmp_path: Path) -> None:
    records = [
        ISICRecord(isic_id=f"ISIC_R_{i:03d}", hospital_cluster="hiba")
        for i in range(5)
    ]
    calls = {"n": 0, "fail_on": "ISIC_R_003"}

    def _loader(rec: ISICRecord) -> Image.Image:
        calls["n"] += 1
        if rec.isic_id == calls["fail_on"]:
            raise KeyboardInterrupt("simulated colab disconnect")
        return Image.new("RGB", (64, 64), color=(120, 100, 90))

    nvme_dir = tmp_path / "nvme_shards"
    drive_dir = tmp_path / "drive_shards"

    with pytest.raises(KeyboardInterrupt):
        build_webdataset_shards(
            records,
            _loader,
            nvme_dir,
            max_samples_per_shard=2,
            num_workers=1,
            resume=True,
            sync_dir=drive_dir,
        )

    # Shard 0 (2 samples) was completed and synced to Drive; shard 1 was aborted
    assert (drive_dir / "shard-000000.tar").is_file()
    assert not (drive_dir / "shard-000001.tar").is_file()
    assert verify_shard_integrity(drive_dir) is True

    # Simulate fresh Colab VM: wipe nvme_dir and resume from drive_dir only
    calls["n"] = 0
    calls["fail_on"] = ""
    fresh_nvme = tmp_path / "fresh_nvme_shards"
    (fresh_nvme).mkdir()
    (fresh_nvme / "shard-000001.tar.tmp").write_bytes(b"stale")

    manifest = build_webdataset_shards(
        records,
        _loader,
        fresh_nvme,
        max_samples_per_shard=2,
        num_workers=2,
        resume=True,
        sync_dir=drive_dir,
    )
    # Only the remaining 3 samples (shards 1 and 2) were downloaded!
    assert calls["n"] == 3
    assert manifest.total_samples == 5
    assert len(manifest.shards) == 3
    assert not (fresh_nvme / "shard-000001.tar.tmp").exists()
    assert verify_shard_integrity(drive_dir) is True

    # Incompatible target_size on resume raises ValueError
    with pytest.raises(ValueError, match="Incompatible resume shard config"):
        build_webdataset_shards(
            records,
            _loader,
            fresh_nvme,
            target_size=256,
            max_samples_per_shard=2,
            resume=True,
        )
