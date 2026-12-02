"""4-level dedup (isic_id, patient/lesion, pHash64, embedding cosine) and leakage-free splits."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from scipy.fft import dctn

from dermatofusion.data.hospitals import (
    COMMERCIAL_THREE_SITES,
    NAMED_LOHO_FIVE_CLUSTERS,
    canonicalize_hospital,
)
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.provenance import TrackConfig


class UnionFind:
    """Disjoint-set data structure with path compression, union by rank, and component size."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def component_size(self, x: int) -> int:
        return self.size[self.find(x)]

    def union(self, a: int, b: int) -> bool:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def compute_phash64(image: Image.Image) -> int:
    """Compute a 64-bit perceptual hash using a 32x32 2D DCT (top-left 8x8)."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.BICUBIC)
    arr = np.asarray(gray, dtype=np.float32)
    dct = dctn(arr, type=2, norm="ortho")
    low_freq = dct[:8, :8].flatten()
    ac_coeffs = low_freq[1:]  # exclude DC (0, 0)
    median = float(np.median(ac_coeffs))
    bits = (low_freq > median).astype(np.uint64)
    val = 0
    for idx, bit in enumerate(bits):
        if int(bit):
            val |= 1 << idx
    # Signed int64 conversion for Parquet compatibility
    if val >= (1 << 63):
        val -= 1 << 64
    return val


def hamming_distance64(a: int, b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    ua = a & 0xFFFFFFFFFFFFFFFF
    ub = b & 0xFFFFFFFFFFFFFFFF
    return (ua ^ ub).bit_count()


def merge_exact_isic_ids(records: list[ISICRecord]) -> tuple[list[ISICRecord], dict[str, int]]:
    """Merge duplicate isic_id records, tracking pairwise collection overlaps."""
    grouped: dict[str, list[ISICRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.isic_id].append(rec)

    overlap_counts: Counter[str] = Counter()
    merged: list[ISICRecord] = []

    for isic_id in sorted(grouped):
        items = grouped[isic_id]
        colls = sorted({cid for r in items for cid in r.source_collection_ids})
        if len(colls) >= 2:
            for c1, c2 in combinations(colls, 2):
                overlap_counts[f"{c1}<->{c2}"] += 1

        # Prefer named hospital cluster over anonymous
        named = [r for r in items if r.hospital_cluster != "anonymous"]
        primary = named[0] if named else items[0]
        data = primary.model_dump()
        data["source_collection_ids"] = colls
        if data.get("hospital_cluster") == "anonymous" and colls:
            data["hospital_cluster"] = canonicalize_hospital(
                data.get("attribution"),
                source_collection_ids=colls,
            ).cluster
        for other in items:
            if other is primary:
                continue
            for field in (
                "age_approx",
                "sex",
                "anatom_site",
                "patient_id",
                "lesion_id",
                "diagnosis_confirm_type",
                "fitzpatrick_skin_type",
                "clin_size_long_diam_mm",
                "phash64",
            ):
                if data.get(field) is None and getattr(other, field) is not None:
                    data[field] = getattr(other, field)
        merged.append(ISICRecord.model_validate(data))

    return merged, dict(sorted(overlap_counts.items()))


class DedupAuditResult(BaseModel):
    """Summary and group assignment from 4-level deduplication."""

    input_count: int
    unique_isic_count: int
    num_groups: int
    max_group_size: int = 0
    level1_exact_merges: int
    level2_patient_lesion_links: int
    level3_phash_links: int
    level4_embedding_links: int
    skipped_percolation_links: int = 0
    collection_overlaps: dict[str, int] = Field(default_factory=dict)
    group_id_by_isic: dict[str, str] = Field(default_factory=dict)


def _prepare_aligned_embeddings(
    unique_records: list[ISICRecord],
    embeddings: np.ndarray,
    *,
    embedding_isic_ids: Sequence[str] | None,
    embedding_present_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(unique_records)
    if embedding_isic_ids is not None:
        if len(embedding_isic_ids) != len(embeddings):
            raise ValueError(
                f"embedding_isic_ids length ({len(embedding_isic_ids)}) "
                f"!= embeddings length ({len(embeddings)})"
            )
        id_to_row = {iid: idx for idx, iid in enumerate(embedding_isic_ids)}
        matched_rec_indices: list[int] = []
        matched_emb_rows: list[int] = []
        for rec_idx, rec in enumerate(unique_records):
            emb_row = id_to_row.get(rec.isic_id)
            if emb_row is not None:
                matched_rec_indices.append(rec_idx)
                matched_emb_rows.append(emb_row)
        valid_record_indices = np.asarray(matched_rec_indices, dtype=np.int64)
        valid_emb_matrix = embeddings[matched_emb_rows] if matched_emb_rows else embeddings[:0]
    elif embedding_present_mask is not None:
        if len(embeddings) != n or len(embedding_present_mask) != n:
            raise ValueError(
                f"embeddings/mask length ({len(embeddings)}/{len(embedding_present_mask)}) "
                f"!= unique records ({n})"
            )
        valid_record_indices = np.where(embedding_present_mask)[0]
        valid_emb_matrix = embeddings[valid_record_indices]
    else:
        if len(embeddings) != n:
            raise ValueError(f"embeddings length ({len(embeddings)}) != unique records ({n})")
        valid_record_indices = np.arange(n, dtype=np.int64)
        valid_emb_matrix = embeddings

    emb = np.asarray(valid_emb_matrix, dtype=np.float32)
    if len(emb) == 0:
        return valid_record_indices, emb
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-12)
    return valid_record_indices, emb_norm


def _level4_embedding_clusters(
    uf: UnionFind,
    valid_record_indices: np.ndarray,
    emb_norm: np.ndarray,
    *,
    embedding_min_cosine: float,
    max_visual_merge_size: int,
    use_gpu_if_available: bool,
) -> tuple[int, int]:
    m = len(valid_record_indices)
    if m <= 1:
        return 0, 0

    l4_links = 0
    skipped_percolation = 0
    block = 512

    def _try_union(i_sub: int, j_sub: int) -> None:
        nonlocal l4_links, skipped_percolation
        ri = int(valid_record_indices[i_sub])
        rj = int(valid_record_indices[j_sub])
        if uf.find(ri) == uf.find(rj):
            return
        if uf.component_size(ri) + uf.component_size(rj) > max_visual_merge_size:
            skipped_percolation += 1
            return
        if uf.union(ri, rj):
            l4_links += 1

    torch_mod = None
    if use_gpu_if_available and m >= 2048:
        try:
            cand = importlib.import_module("torch")
            if cand.cuda.is_available():
                torch_mod = cand
        except ImportError:
            torch_mod = None

    if torch_mod is not None:
        emb_t = torch_mod.from_numpy(emb_norm).to("cuda")
        with torch_mod.inference_mode():
            for start in range(0, m, block):
                end = min(start + block, m)
                sims = emb_t[start:end] @ emb_t[start:].T
                mask = sims >= embedding_min_cosine
                rows, cols = torch_mod.where(mask)
                for r_off, c_off in zip(rows.cpu().tolist(), cols.cpu().tolist(), strict=True):
                    i_sub = start + r_off
                    j_sub = start + c_off
                    if j_sub > i_sub:
                        _try_union(i_sub, j_sub)
        return l4_links, skipped_percolation

    for start in range(0, m, block):
        end = min(start + block, m)
        sims = emb_norm[start:end] @ emb_norm[start:].T
        rows, cols = np.where(sims >= embedding_min_cosine)
        for r_off, c_off in zip(rows, cols, strict=True):
            i_sub = start + int(r_off)
            j_sub = start + int(c_off)
            if j_sub > i_sub:
                _try_union(i_sub, j_sub)
    return l4_links, skipped_percolation


def deduplicate_records(
    records: list[ISICRecord],
    *,
    embeddings: np.ndarray | None = None,
    embedding_isic_ids: Sequence[str] | None = None,
    embedding_present_mask: np.ndarray | None = None,
    phash_max_hamming: int = 2,
    phash_confirm_cosine: float = 0.96,
    embedding_min_cosine: float = 0.985,
    max_visual_merge_size: int = 1000,
    max_phash_bucket_patients: int = 3,
    use_gpu_if_available: bool = True,
) -> tuple[list[ISICRecord], DedupAuditResult]:
    """Run 4-level deduplication on ISICRecords and return unique records + audit."""
    unique_records, overlaps = merge_exact_isic_ids(records)
    n = len(unique_records)
    uf = UnionFind(n)

    # Level 2: patient_id (scoped by hospital) and lesion_id (global when >= 6 chars)
    l2_links = 0
    patient_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
    lesion_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(unique_records):
        if rec.patient_id and rec.patient_id.strip():
            patient_buckets[(rec.hospital_cluster, rec.patient_id.strip())].append(idx)
        if rec.lesion_id and len(rec.lesion_id.strip()) >= 6:
            lesion_buckets[rec.lesion_id.strip()].append(idx)

    for bucket in list(patient_buckets.values()) + list(lesion_buckets.values()):
        head = bucket[0]
        for other in bucket[1:]:
            if uf.union(head, other):
                l2_links += 1

    valid_record_indices: np.ndarray | None = None
    emb_norm: np.ndarray | None = None
    emb_norm_by_rec_idx: dict[int, np.ndarray] = {}
    if embeddings is not None and n > 1:
        valid_record_indices, emb_norm = _prepare_aligned_embeddings(
            unique_records,
            embeddings,
            embedding_isic_ids=embedding_isic_ids,
            embedding_present_mask=embedding_present_mask,
        )
        for pos, rec_idx in enumerate(valid_record_indices.tolist()):
            emb_norm_by_rec_idx[rec_idx] = emb_norm[pos]

    # Level 3: pHash64 via 4x16-bit band indexing with anti-percolation & cosine guards
    l3_links = 0
    skipped_percolation = 0
    if phash_max_hamming >= 0:
        degenerate_hashes: set[int] = set()
        if not emb_norm_by_rec_idx and max_phash_bucket_patients > 0:
            patients_by_phash: dict[int, set[tuple[str, str]]] = defaultdict(set)
            for rec in unique_records:
                if rec.phash64 is not None and rec.patient_id and rec.patient_id.strip():
                    patients_by_phash[rec.phash64].add(
                        (rec.hospital_cluster, rec.patient_id.strip())
                    )
            degenerate_hashes = {
                ph
                for ph, pids in patients_by_phash.items()
                if len(pids) > max_phash_bucket_patients
            }

        band_buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(4)]
        for idx, rec in enumerate(unique_records):
            if rec.phash64 is None or rec.phash64 in degenerate_hashes:
                continue
            uh = rec.phash64 & 0xFFFFFFFFFFFFFFFF
            for b in range(4):
                band = (uh >> (b * 16)) & 0xFFFF
                band_buckets[b][band].append(idx)

        checked_pairs: set[tuple[int, int]] = set()
        for b_map in band_buckets:
            for idxs in b_map.values():
                if len(idxs) < 2:
                    continue
                for i_pos in range(len(idxs)):
                    a = idxs[i_pos]
                    ha = unique_records[a].phash64
                    if ha is None:
                        continue
                    for j_pos in range(i_pos + 1, len(idxs)):
                        b = idxs[j_pos]
                        if uf.find(a) == uf.find(b):
                            continue
                        pair = (a, b) if a < b else (b, a)
                        if pair in checked_pairs:
                            continue
                        checked_pairs.add(pair)
                        hb = unique_records[b].phash64
                        if hb is None or hamming_distance64(ha, hb) > phash_max_hamming:
                            continue
                        if a in emb_norm_by_rec_idx and b in emb_norm_by_rec_idx:
                            cos_ab = float(np.dot(emb_norm_by_rec_idx[a], emb_norm_by_rec_idx[b]))
                            if cos_ab < phash_confirm_cosine:
                                continue
                        if uf.component_size(a) + uf.component_size(b) > max_visual_merge_size:
                            skipped_percolation += 1
                            continue
                        if uf.union(a, b):
                            l3_links += 1

    # Level 4: Batched cosine similarity on aligned L2-normalized embeddings
    l4_links = 0
    if valid_record_indices is not None and emb_norm is not None:
        l4_links, l4_skipped = _level4_embedding_clusters(
            uf,
            valid_record_indices,
            emb_norm,
            embedding_min_cosine=embedding_min_cosine,
            max_visual_merge_size=max_visual_merge_size,
            use_gpu_if_available=use_gpu_if_available,
        )
        skipped_percolation += l4_skipped

    root_to_gid: dict[int, str] = {}
    group_id_by_isic: dict[str, str] = {}
    group_counts: Counter[str] = Counter()
    for idx, rec in enumerate(unique_records):
        root = uf.find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = f"grp_{len(root_to_gid):07d}"
        gid = root_to_gid[root]
        group_id_by_isic[rec.isic_id] = gid
        group_counts[gid] += 1

    audit = DedupAuditResult(
        input_count=len(records),
        unique_isic_count=n,
        num_groups=len(root_to_gid),
        max_group_size=max(group_counts.values()) if group_counts else 0,
        level1_exact_merges=len(records) - n,
        level2_patient_lesion_links=l2_links,
        level3_phash_links=l3_links,
        level4_embedding_links=l4_links,
        skipped_percolation_links=skipped_percolation,
        collection_overlaps=overlaps,
        group_id_by_isic=group_id_by_isic,
    )
    return unique_records, audit


class FoldSplit(BaseModel):
    """One leakage-free evaluation fold."""

    fold_name: str
    holdout_site: str
    train_isic_ids: list[str]
    test_isic_ids: list[str]


class SplitManifest(BaseModel):
    """Locked split manifest with quarantine audit and SHA-256."""

    track_id: str
    eval_protocol: str
    total_eligible_records: int
    quarantined_cross_site_groups: list[str] = Field(default_factory=list)
    anonymous_promoted_to_site: dict[str, int] = Field(default_factory=dict)
    folds: list[FoldSplit]
    manifest_sha256: str = ""


def build_leakage_free_splits(
    records: list[ISICRecord],
    dedup_result: DedupAuditResult,
    track: TrackConfig,
) -> SplitManifest:
    """Build leakage-free LOHO or 3-site external splits from deduplicated records."""
    allowed_tiers = set(track.allowed_data_tiers)
    eligible = [r for r in records if r.license_tier in allowed_tiers]

    eval_sites = (
        list(track.loho_sites)
        if track.eval_protocol == "five_fold_loho"
        else list(track.external_sites)
    )
    if not eval_sites:
        eval_sites = (
            list(NAMED_LOHO_FIVE_CLUSTERS)
            if track.eval_protocol == "five_fold_loho"
            else list(COMMERCIAL_THREE_SITES)
        )
    eval_site_set = set(eval_sites)

    groups: dict[str, list[ISICRecord]] = defaultdict(list)
    for rec in eligible:
        gid = dedup_result.group_id_by_isic.get(rec.isic_id, f"isic:{rec.isic_id}")
        groups[gid].append(rec)

    quarantined: list[str] = []
    promoted_anon: Counter[str] = Counter()
    resolved_site_by_gid: dict[str, str] = {}

    for gid, grp in sorted(groups.items()):
        named_all_sites = {
            r.hospital_cluster for r in grp if r.hospital_cluster != "anonymous"
        }
        named_eval_sites = named_all_sites & eval_site_set
        if len(named_eval_sites) > 1 or (
            len(named_eval_sites) == 1 and len(named_all_sites) > 1
        ):
            quarantined.append(gid)
            continue
        if len(named_eval_sites) == 1 and len(named_all_sites) == 1:
            target_site = next(iter(named_eval_sites))
            resolved_site_by_gid[gid] = target_site
            anon_count = sum(1 for r in grp if r.hospital_cluster == "anonymous")
            if anon_count > 0:
                promoted_anon[target_site] += anon_count
        else:
            # Train-only pool (anonymous, DERM12345, chile_sk, etc.)
            resolved_site_by_gid[gid] = "train_pool"

    folds: list[FoldSplit] = []
    for holdout_site in eval_sites:
        train_ids: list[str] = []
        test_ids: list[str] = []
        for gid, grp in sorted(groups.items()):
            site = resolved_site_by_gid.get(gid)
            if site is None:
                continue  # quarantined cross-site group
            ids = [r.isic_id for r in grp]
            if site == holdout_site:
                for rec in grp:
                    if rec.hospital_cluster not in {holdout_site, "anonymous"}:
                        raise RuntimeError(
                            f"Cross-site contamination detected in holdout "
                            f"'{holdout_site}': {rec.hospital_cluster}"
                        )
                test_ids.extend(ids)
            else:
                train_ids.extend(ids)

        if set(train_ids) & set(test_ids):
            raise RuntimeError(f"Leakage detected in fold '{holdout_site}'")
        folds.append(
            FoldSplit(
                fold_name=f"holdout_{holdout_site}",
                holdout_site=holdout_site,
                train_isic_ids=sorted(train_ids),
                test_isic_ids=sorted(test_ids),
            )
        )

    manifest = SplitManifest(
        track_id=track.track_id.value,
        eval_protocol=track.eval_protocol,
        total_eligible_records=len(eligible),
        quarantined_cross_site_groups=sorted(quarantined),
        anonymous_promoted_to_site=dict(sorted(promoted_anon.items())),
        folds=folds,
    )
    payload_bytes = json.dumps(
        manifest.model_dump(exclude={"manifest_sha256"}), sort_keys=True
    ).encode("utf-8")
    manifest.manifest_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    return manifest


def save_split_manifest(manifest: SplitManifest, path: Path) -> None:
    """Save SplitManifest to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def load_split_manifest(path: Path) -> SplitManifest:
    """Load SplitManifest from JSON."""
    return SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
