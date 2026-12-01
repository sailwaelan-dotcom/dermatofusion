"""Unit tests for 4-level deduplication and leakage-free LOHO / external splits."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dermatofusion.data.dedup import (
    build_leakage_free_splits,
    compute_phash64,
    deduplicate_records,
    hamming_distance64,
)
from dermatofusion.data.isic_client import ISICRecord, parquet_to_records, records_to_parquet
from dermatofusion.provenance import DataLicenseTier, load_track_config


def _make_rec(
    isic_id: str,
    cluster: str = "anonymous",
    tier: DataLicenseTier = DataLicenseTier.OSI_PERMISSIVE,
    **kwargs: object,
) -> ISICRecord:
    return ISICRecord(
        isic_id=isic_id,
        hospital_cluster=cluster,
        license_tier=tier,
        binary_malignant=False,
        **kwargs,  # type: ignore[arg-type]
    )


def test_phash64_near_duplicate_and_parquet_roundtrip(tmp_path: Path) -> None:
    img1 = Image.new("RGB", (128, 128), (180, 140, 120))
    draw = ImageDraw.Draw(img1)
    draw.ellipse((32, 32, 96, 96), fill=(70, 40, 30))

    img2 = img1.copy()
    ImageDraw.Draw(img2).point((5, 5), fill=(185, 142, 121))

    img3 = Image.new("RGB", (128, 128), (20, 200, 220))
    ImageDraw.Draw(img3).rectangle((10, 10, 110, 40), fill=(250, 20, 10))

    h1 = compute_phash64(img1)
    h2 = compute_phash64(img2)
    h3 = compute_phash64(img3)
    assert hamming_distance64(h1, h2) <= 2
    assert hamming_distance64(h1, h3) > 10

    pq_path = tmp_path / "regs.parquet"
    recs = [_make_rec("ISIC_1", phash64=h1, source_collection_ids=[163])]
    records_to_parquet(recs, pq_path)
    loaded = parquet_to_records(pq_path)
    assert loaded[0].phash64 == h1
    assert loaded[0].source_collection_ids == [163]


def test_four_level_dedup_and_leakage_free_splits() -> None:
    img_a = Image.new("RGB", (128, 128), (180, 130, 110))
    ImageDraw.Draw(img_a).ellipse((30, 30, 95, 95), fill=(60, 30, 25))
    ph_a = compute_phash64(img_a)

    records = [
        # Level 1 exact isic_id overlap across collections 294 & 163
        _make_rec("ISIC_001", "anonymous", source_collection_ids=[294]),
        _make_rec("ISIC_001", "mskcc", source_collection_ids=[163], age_approx=62.0),
        # Level 3 pHash duplicate: Anonymous linked to HIBA -> promoted to HIBA
        _make_rec("ISIC_002", "anonymous", phash64=ph_a),
        _make_rec("ISIC_003", "hiba", phash64=ph_a),
        # Cross-site conflict: same lesion_id in MSKCC & Sydney -> quarantined!
        _make_rec("ISIC_004", "mskcc", lesion_id="LES_GLOBAL_999"),
        _make_rec("ISIC_005", "sydney_rpa", lesion_id="LES_GLOBAL_999"),
        # Level 4 embedding duplicate inside Barcelona (NC_RESEARCH)
        _make_rec("ISIC_006", "barcelona", tier=DataLicenseTier.NC_RESEARCH),
        _make_rec("ISIC_007", "barcelona", tier=DataLicenseTier.NC_RESEARCH),
        # Pure anonymous train sample
        _make_rec("ISIC_008", "anonymous"),
    ]
    unique, _ = deduplicate_records(records)
    # Build embeddings for the 8 unique records (ISIC_006 and ISIC_007 identical)
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(len(unique), 32)).astype(np.float32)
    idx6 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_006")
    idx7 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_007")
    emb[idx7] = emb[idx6]

    unique, audit = deduplicate_records(records, embeddings=emb, embedding_min_cosine=0.95)
    assert audit.level1_exact_merges == 1
    assert audit.collection_overlaps == {"163<->294": 1}
    assert audit.level2_patient_lesion_links >= 1
    assert audit.level3_phash_links >= 1
    assert audit.level4_embedding_links >= 1
    assert audit.group_id_by_isic["ISIC_002"] == audit.group_id_by_isic["ISIC_003"]

    res_track = load_track_config(Path("configs/tracks/research_sota.yaml"))
    manifest = build_leakage_free_splits(unique, audit, res_track)
    assert len(manifest.folds) == 5
    assert len(manifest.quarantined_cross_site_groups) == 1
    assert manifest.anonymous_promoted_to_site.get("hiba") == 1

    for fold in manifest.folds:
        assert not (set(fold.train_isic_ids) & set(fold.test_isic_ids))
        assert "ISIC_004" not in fold.train_isic_ids and "ISIC_004" not in fold.test_isic_ids
        if fold.holdout_site == "hiba":
            assert "ISIC_002" in fold.test_isic_ids and "ISIC_003" in fold.test_isic_ids
        else:
            assert "ISIC_002" in fold.train_isic_ids and "ISIC_003" in fold.train_isic_ids


def test_dedup_with_shuffled_embedding_ids_and_collection_promotion() -> None:
    records = [
        _make_rec("ISIC_A", "anonymous", source_collection_ids=[65]),
        _make_rec("ISIC_A", "anonymous", source_collection_ids=[290]),  # MSK-2 -> mskcc
        _make_rec("ISIC_B", "mskcc"),
        _make_rec("ISIC_C", "anonymous"),
    ]
    # Shuffled embedding IDs with missing ISIC_C
    emb = np.array(
        [
            [1.0, 0.0, 0.0],  # ISIC_B
            [1.0, 0.0, 0.0],  # ISIC_A
        ],
        dtype=np.float32,
    )
    unique, audit = deduplicate_records(
        records,
        embeddings=emb,
        embedding_isic_ids=["ISIC_B", "ISIC_A"],
        embedding_min_cosine=0.95,
    )
    by_id = {r.isic_id: r for r in unique}
    assert by_id["ISIC_A"].hospital_cluster == "mskcc"
    assert by_id["ISIC_A"].source_collection_ids == [65, 290]
    assert audit.level4_embedding_links == 1
    assert audit.group_id_by_isic["ISIC_A"] == audit.group_id_by_isic["ISIC_B"]
    assert audit.group_id_by_isic["ISIC_C"] != audit.group_id_by_isic["ISIC_A"]
