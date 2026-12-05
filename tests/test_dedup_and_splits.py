"""Unit tests for 4-level deduplication and leakage-free LOHO / external splits."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dermatofusion.cli import main as cli_main
from dermatofusion.data.dedup import (
    build_leakage_free_splits,
    compute_phash64,
    deduplicate_records,
    hamming_distance64,
    load_split_manifest,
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
    # Build embeddings for the 8 unique records:
    # - ISIC_002 & ISIC_003 share pHash and have cosine ~0.92 (confirmed Level 3, < 0.95 Level 4)
    # - ISIC_006 & ISIC_007 are identical (Level 4)
    rng = np.random.default_rng(7)
    emb = rng.normal(size=(len(unique), 32)).astype(np.float32)
    idx2 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_002")
    idx3 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_003")
    e2 = emb[idx2] / np.linalg.norm(emb[idx2])
    orth = emb[idx3] - np.dot(emb[idx3], e2) * e2
    orth /= np.linalg.norm(orth)
    emb[idx2] = e2
    emb[idx3] = 0.92 * e2 + np.sqrt(1.0 - 0.92**2) * orth

    idx6 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_006")
    idx7 = next(i for i, r in enumerate(unique) if r.isic_id == "ISIC_007")
    emb[idx7] = emb[idx6]

    unique, audit = deduplicate_records(
        records, embeddings=emb, phash_confirm_cosine=0.90, embedding_min_cosine=0.95
    )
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


def test_dedup_anti_percolation_guards() -> None:
    # 1. Identical pHash with orthogonal embeddings (< 0.90) must NOT merge
    records_cos = [
        _make_rec("ISIC_O1", "mskcc", phash64=123456789),
        _make_rec("ISIC_O2", "hiba", phash64=123456789),
    ]
    orth_emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    _, audit_orth = deduplicate_records(
        records_cos,
        embeddings=orth_emb,
        phash_max_hamming=2,
        phash_confirm_cosine=0.90,
    )
    assert audit_orth.level3_phash_links == 0
    assert audit_orth.group_id_by_isic["ISIC_O1"] != audit_orth.group_id_by_isic["ISIC_O2"]

    # Matching embeddings (>= 0.90) DO confirm the pHash edge
    same_emb = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    _, audit_same = deduplicate_records(
        records_cos,
        embeddings=same_emb,
        phash_max_hamming=2,
        phash_confirm_cosine=0.90,
    )
    assert audit_same.level3_phash_links == 1

    # 2. Degenerate unconfirmed pHash colliding across > 3 known patients is ignored
    deg_recs = [
        _make_rec(f"ISIC_D{i}", "vienna_queensland_milk", patient_id=f"P_{i}", phash64=999999)
        for i in range(4)
    ]
    _, audit_deg = deduplicate_records(deg_recs, max_phash_bucket_patients=3)
    assert audit_deg.level3_phash_links == 0

    # 3. max_visual_merge_size caps percolation
    cap_recs = [
        _make_rec(f"ISIC_C{i}", "mskcc", patient_id="P1" if i < 2 else "P2", phash64=777777)
        for i in range(4)
    ]
    _, audit_cap = deduplicate_records(cap_recs, max_visual_merge_size=3)
    assert audit_cap.skipped_percolation_links >= 1
    assert audit_cap.max_group_size == 2


def test_cross_site_quarantine_blocks_named_train_pool_in_eval_holdout() -> None:
    """Any group mixing an eval site with another named hospital (even non-eval) is quarantined."""
    records = [
        # Eval site linked to named train-pool site (vienna) -> MUST be quarantined
        _make_rec("ISIC_MV1", "mskcc", lesion_id="LES_CROSS_1"),
        _make_rec("ISIC_MV2", "vienna_queensland_milk", lesion_id="LES_CROSS_1"),
        # Eval site linked to imperial_derm12345 -> MUST be quarantined
        _make_rec("ISIC_MI1", "mskcc", lesion_id="LES_CROSS_2"),
        _make_rec("ISIC_MI2", "imperial_derm12345", lesion_id="LES_CROSS_2"),
        # Eval site linked ONLY to anonymous -> promoted safely to holdout_mskcc
        _make_rec("ISIC_MA1", "mskcc", lesion_id="LES_ANON_OK"),
        _make_rec("ISIC_MA2", "anonymous", lesion_id="LES_ANON_OK"),
        # Clean hiba, sydney_rpa, and train_pool records
        _make_rec("ISIC_H1", "hiba"),
        _make_rec("ISIC_S1", "sydney_rpa"),
        _make_rec("ISIC_V1", "vienna_queensland_milk"),
    ]
    unique, audit = deduplicate_records(records, phash_max_hamming=-1)
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    manifest = build_leakage_free_splits(unique, audit, comm_plus)

    assert len(manifest.quarantined_cross_site_groups) == 2
    assert manifest.anonymous_promoted_to_site == {"mskcc": 1}

    by_id = {r.isic_id: r for r in unique}
    for fold in manifest.folds:
        all_ids = set(fold.train_isic_ids) | set(fold.test_isic_ids)
        for bad in ("ISIC_MV1", "ISIC_MV2", "ISIC_MI1", "ISIC_MI2"):
            assert bad not in all_ids
        if fold.holdout_site == "mskcc":
            assert set(fold.test_isic_ids) == {"ISIC_MA1", "ISIC_MA2"}
            for iid in fold.test_isic_ids:
                assert by_id[iid].hospital_cluster in {"mskcc", "anonymous"}


def test_dedup_calibrated_defaults_reject_anisotropic_false_positives() -> None:
    """Default 0.96 / 0.985 thresholds reject anisotropic 0.95 collisions and merge 0.99."""
    records = [
        _make_rec("ISIC_ANISO_1", "vienna_queensland_milk", phash64=0x3333CCCC3333CC33),
        _make_rec("ISIC_ANISO_2", "mskcc", phash64=0x3333CCCC3333CC33),
        _make_rec("ISIC_TRUE_1", "vienna_queensland_milk", phash64=0x79CA0E8BF30B823D),
        _make_rec("ISIC_TRUE_2", "ids_bald_acral", phash64=0x79CA0E8BF30B823D),
    ]
    rng = np.random.default_rng(17)
    emb = rng.normal(size=(4, 32)).astype(np.float32)
    e0 = emb[0] / np.linalg.norm(emb[0])
    orth = emb[1] - np.dot(emb[1], e0) * e0
    orth /= np.linalg.norm(orth)
    emb[0] = e0
    emb[1] = 0.95 * e0 + np.sqrt(1.0 - 0.95**2) * orth

    e2 = emb[2] / np.linalg.norm(emb[2])
    orth2 = emb[3] - np.dot(emb[3], e2) * e2
    orth2 /= np.linalg.norm(orth2)
    emb[2] = e2
    emb[3] = 0.99 * e2 + np.sqrt(1.0 - 0.99**2) * orth2

    _, audit = deduplicate_records(records, embeddings=emb)
    assert audit.group_id_by_isic["ISIC_ANISO_1"] != audit.group_id_by_isic["ISIC_ANISO_2"]
    assert audit.group_id_by_isic["ISIC_TRUE_1"] == audit.group_id_by_isic["ISIC_TRUE_2"]
    assert audit.level3_phash_links == 1
    assert audit.level4_embedding_links == 0


def test_cli_audit_splits_recanonicalize_and_reuse_dedup(tmp_path: Path) -> None:
    recs = [
        ISICRecord(
            isic_id="ISIC_MS_1",
            attribution="MEL-SELF Trial, https://www.sydney.edu.au/melself",
            hospital_cluster="sydney_rpa",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            source_collection_ids=[485],
        ),
        ISICRecord(
            isic_id="ISIC_RPA_1",
            attribution="Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital",
            hospital_cluster="sydney_rpa",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            source_collection_ids=[215],
        ),
        ISICRecord(
            isic_id="ISIC_MSK_1",
            attribution="Memorial Sloan Kettering Cancer Center",
            hospital_cluster="mskcc",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            source_collection_ids=[163],
        ),
    ]
    _, dedup_audit = deduplicate_records(recs, phash_max_hamming=-1)
    reg_in = tmp_path / "reg_in.parquet"
    reg_out = tmp_path / "reg_out.parquet"
    audit_in = tmp_path / "dedup_audit.json"
    sp_out = tmp_path / "splits_v2"
    records_to_parquet(recs, reg_in)
    audit_in.write_text(dedup_audit.model_dump_json(indent=2), encoding="utf-8")

    rc = cli_main(
        [
            "audit-splits",
            "--registry",
            str(reg_in),
            "--track",
            "configs/tracks/commercial_osi.yaml",
            "--recanonicalize-hospitals",
            "--reuse-dedup-audit",
            str(audit_in),
            "--registry-out",
            str(reg_out),
            "--output-dir",
            str(sp_out),
        ]
    )
    assert rc == 0
    assert reg_out.is_file()
    manifest = load_split_manifest(sp_out / "split_manifest.json")
    sydney_fold = next(f for f in manifest.folds if f.holdout_site == "sydney_rpa")
    assert sydney_fold.test_isic_ids == ["ISIC_RPA_1"]
    assert "ISIC_MS_1" in sydney_fold.train_isic_ids
