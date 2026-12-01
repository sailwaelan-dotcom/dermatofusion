"""Dual-Track provenance-safe Case-Based Retrieval (CBR) cosine index."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score

from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.embeddings.store import (
    EmbeddingRecord,
    read_embedding_index_parquet,
    write_embedding_index_parquet,
)
from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceGuard,
    TrackConfig,
    WeightLicense,
)


class CBRNeighbor(BaseModel):
    """One retrieved nearest-neighbor clinical case from the CBR bank."""

    rank: int
    isic_id: str
    cosine_similarity: float
    fine_class: str
    binary_malignant: bool | None = None
    is_melanoma: bool = False
    hospital_cluster: str
    diagnosis_confirm_type: str | None = None
    shard_name: str
    license_tier: DataLicenseTier


class CBRMetrics(BaseModel):
    """Evaluation metrics for CBR nearest-neighbor retrieval and k-NN malignancy."""

    index_size: int
    n_queries: int
    top_k: int
    top1_binary_accuracy: float | None = None
    topk_binary_majority_accuracy: float | None = None
    top1_fine_accuracy: float | None = None
    topk_fine_hit_rate: float | None = None
    knn_malignancy_auroc: float | None = None
    mean_top1_cosine: float
    cbr_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    weight_licenses: list[WeightLicense] = Field(default_factory=list)


class CBRManifest(BaseModel):
    """Manifest sealing a saved CBR index with Dual-Track provenance metadata."""

    track_id: str | None = None
    backbone_keys: list[str] = Field(default_factory=list)
    weight_licenses: list[WeightLicense] = Field(default_factory=list)
    cbr_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    index_size: int
    embedding_dim: int


def _l2_normalize_f32(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class CaseBasedRetriever:
    """Exact blocked-cosine Case-Based Retrieval bank with ProvenanceGuard isolation."""

    def __init__(
        self,
        *,
        bank_f16: np.ndarray,
        records: list[EmbeddingRecord],
        manifest: CBRManifest,
    ) -> None:
        self._bank_f16 = bank_f16
        self.records = records
        self.manifest = manifest

    @classmethod
    def fit(
        cls,
        train_embeddings: np.ndarray,
        train_records: Sequence[EmbeddingRecord],
        *,
        weight_licenses: Sequence[WeightLicense],
        backbone_keys: Sequence[str] = (),
        track: TrackConfig | None = None,
    ) -> CaseBasedRetriever:
        if len(train_embeddings) == 0:
            raise ValueError("CaseBasedRetriever requires at least 1 training sample.")
        if len(train_embeddings) != len(train_records):
            raise ValueError("train_embeddings length must match train_records length.")

        unique_tiers = sorted({r.license_tier for r in train_records}, key=lambda t: t.value)
        unique_weights = sorted(set(weight_licenses), key=lambda w: w.value)
        if track is not None:
            ProvenanceGuard.validate(
                track,
                cbr_tiers=unique_tiers,
                weight_licenses=unique_weights,
                strict=True,
            )

        normed = _l2_normalize_f32(train_embeddings).astype(np.float16)
        manifest = CBRManifest(
            track_id=track.track_id.value if track is not None else None,
            backbone_keys=list(backbone_keys),
            weight_licenses=unique_weights,
            cbr_license_tiers=unique_tiers,
            index_size=len(train_records),
            embedding_dim=int(normed.shape[1]),
        )
        return cls(bank_f16=normed, records=list(train_records), manifest=manifest)

    def _top_k_indices_and_sims(
        self,
        query_embeddings: np.ndarray,
        *,
        top_k: int,
        block_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_q = len(query_embeddings)
        k_eff = min(max(1, top_k), len(self.records))
        if n_q == 0:
            return np.empty((0, k_eff), dtype=np.int64), np.empty((0, k_eff), dtype=np.float32)

        q_norm = _l2_normalize_f32(query_embeddings)
        bank_f32 = self._bank_f16.astype(np.float32)

        all_idx = np.empty((n_q, k_eff), dtype=np.int64)
        all_sims = np.empty((n_q, k_eff), dtype=np.float32)

        for start in range(0, n_q, block_size):
            end = min(start + block_size, n_q)
            sims = q_norm[start:end] @ bank_f32.T
            if k_eff == len(self.records):
                order = np.argsort(-sims, axis=1)
            else:
                part = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
                part_sims = np.take_along_axis(sims, part, axis=1)
                sub_order = np.argsort(-part_sims, axis=1)
                order = np.take_along_axis(part, sub_order, axis=1)
            all_idx[start:end] = order
            all_sims[start:end] = np.take_along_axis(sims, order, axis=1)

        return all_idx, all_sims

    def query(
        self,
        query_embeddings: np.ndarray,
        *,
        top_k: int = 5,
        block_size: int = 256,
    ) -> list[list[CBRNeighbor]]:
        """Retrieve the top-k most similar cases for each query embedding."""
        idx_mat, sim_mat = self._top_k_indices_and_sims(
            query_embeddings, top_k=top_k, block_size=block_size
        )
        results: list[list[CBRNeighbor]] = []
        for row_idx, row_sim in zip(idx_mat.tolist(), sim_mat.tolist(), strict=True):
            neighbors: list[CBRNeighbor] = []
            for rank, (bank_i, cos_val) in enumerate(zip(row_idx, row_sim, strict=True), start=1):
                rec = self.records[bank_i]
                neighbors.append(
                    CBRNeighbor(
                        rank=rank,
                        isic_id=rec.isic_id,
                        cosine_similarity=round(float(cos_val), 6),
                        fine_class=rec.fine_class,
                        binary_malignant=rec.binary_malignant,
                        is_melanoma=rec.is_melanoma,
                        hospital_cluster=rec.hospital_cluster,
                        diagnosis_confirm_type=rec.diagnosis_confirm_type,
                        shard_name=rec.shard_name,
                        license_tier=rec.license_tier,
                    )
                )
            results.append(neighbors)
        return results

    def predict_knn_malignancy_proba(
        self,
        query_embeddings: np.ndarray,
        *,
        top_k: int = 20,
        temperature: float = 0.07,
    ) -> np.ndarray:
        """Compute cosine-softmax k-NN malignancy probability across labeled neighbors."""
        idx_mat, sim_mat = self._top_k_indices_and_sims(query_embeddings, top_k=top_k)
        probs = np.empty(len(query_embeddings), dtype=np.float64)
        labeled_rates = [
            1.0 if r.binary_malignant else 0.0
            for r in self.records
            if r.binary_malignant is not None
        ]
        base_rate = float(np.mean(labeled_rates)) if labeled_rates else 0.5

        for q_i, (row_idx, row_sim) in enumerate(
            zip(idx_mat.tolist(), sim_mat.tolist(), strict=True)
        ):
            labeled_sims: list[float] = []
            labeled_y: list[float] = []
            for bank_i, cos_val in zip(row_idx, row_sim, strict=True):
                bm = self.records[bank_i].binary_malignant
                if bm is not None:
                    labeled_sims.append(float(cos_val))
                    labeled_y.append(1.0 if bm else 0.0)
            if not labeled_sims:
                probs[q_i] = base_rate
                continue
            logits = np.asarray(labeled_sims, dtype=np.float64) / max(1e-4, temperature)
            logits -= np.max(logits)
            weights = np.exp(logits)
            weights /= np.sum(weights)
            probs[q_i] = float(np.sum(weights * np.asarray(labeled_y, dtype=np.float64)))
        return probs

    def evaluate(
        self,
        test_embeddings: np.ndarray,
        test_records: Sequence[EmbeddingRecord],
        *,
        top_k: int = 5,
        knn_k: int = 20,
    ) -> CBRMetrics:
        """Evaluate retrieval label consistency and k-NN malignancy AUROC on holdout queries."""
        if len(test_embeddings) != len(test_records):
            raise ValueError("test_embeddings length must match test_records length.")

        neighbors_list = self.query(test_embeddings, top_k=top_k)
        mean_cos = (
            float(np.mean([nbrs[0].cosine_similarity for nbrs in neighbors_list if nbrs]))
            if neighbors_list
            else 0.0
        )

        bin_top1_hits = 0
        bin_maj_hits = 0
        bin_total = 0
        fine_top1_hits = 0
        fine_topk_hits = 0
        fine_total = 0

        for rec, nbrs in zip(test_records, neighbors_list, strict=True):
            if not nbrs:
                continue
            if rec.binary_malignant is not None:
                labeled_nbrs = [n for n in nbrs if n.binary_malignant is not None]
                if labeled_nbrs:
                    bin_total += 1
                    if labeled_nbrs[0].binary_malignant == rec.binary_malignant:
                        bin_top1_hits += 1
                    mal_votes = sum(1 for n in labeled_nbrs if n.binary_malignant)
                    maj_pred = mal_votes >= (len(labeled_nbrs) - mal_votes)
                    if maj_pred == rec.binary_malignant:
                        bin_maj_hits += 1

            if rec.fine_class and rec.fine_class != "indeterminate":
                fine_total += 1
                if nbrs[0].fine_class == rec.fine_class:
                    fine_top1_hits += 1
                if any(n.fine_class == rec.fine_class for n in nbrs):
                    fine_topk_hits += 1

        knn_probs = self.predict_knn_malignancy_proba(test_embeddings, top_k=knn_k)
        bin_y = [
            (1 if r.binary_malignant else 0, float(p))
            for r, p in zip(test_records, knn_probs.tolist(), strict=True)
            if r.binary_malignant is not None
        ]
        knn_auroc: float | None = None
        if bin_y:
            ys = np.array([pair[0] for pair in bin_y], dtype=np.int64)
            ps = np.array([pair[1] for pair in bin_y], dtype=np.float64)
            if len(np.unique(ys)) >= 2:
                knn_auroc = round(float(roc_auc_score(ys, ps)), 6)

        return CBRMetrics(
            index_size=len(self.records),
            n_queries=len(test_records),
            top_k=min(top_k, len(self.records)),
            top1_binary_accuracy=(round(bin_top1_hits / bin_total, 6) if bin_total else None),
            topk_binary_majority_accuracy=(
                round(bin_maj_hits / bin_total, 6) if bin_total else None
            ),
            top1_fine_accuracy=(round(fine_top1_hits / fine_total, 6) if fine_total else None),
            topk_fine_hit_rate=(round(fine_topk_hits / fine_total, 6) if fine_total else None),
            knn_malignancy_auroc=knn_auroc,
            mean_top1_cosine=round(mean_cos, 6),
            cbr_license_tiers=self.manifest.cbr_license_tiers,
            weight_licenses=self.manifest.weight_licenses,
        )

    def save(self, output_dir: Path) -> None:
        """Persist CBR index and manifest atomically."""
        output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = output_dir / "cbr_bank.npz"
        tmp_npz = output_dir / "cbr_bank.npz.tmp"
        with tmp_npz.open("wb") as fh:
            np.savez(fh, bank_f16=self._bank_f16)
        os.replace(tmp_npz, npz_path)
        write_embedding_index_parquet(self.records, output_dir / "index.parquet")
        _atomic_write_text(
            output_dir / "cbr_manifest.json",
            self.manifest.model_dump_json(indent=2),
        )

    @classmethod
    def load(
        cls,
        output_dir: Path,
        *,
        track: TrackConfig | None = None,
    ) -> CaseBasedRetriever:
        """Load CBR index, enforcing Dual-Track provenance when track is given."""
        manifest = CBRManifest.model_validate_json(
            (output_dir / "cbr_manifest.json").read_text(encoding="utf-8")
        )
        if track is not None:
            ProvenanceGuard.validate(
                track,
                cbr_tiers=manifest.cbr_license_tiers,
                weight_licenses=manifest.weight_licenses,
                strict=True,
            )
        with np.load(output_dir / "cbr_bank.npz", allow_pickle=False) as zf:
            bank_f16 = np.asarray(zf["bank_f16"], dtype=np.float16)
        records = read_embedding_index_parquet(output_dir / "index.parquet")
        return cls(bank_f16=bank_f16, records=records, manifest=manifest)

    @staticmethod
    def majority_fine_class(neighbors: Sequence[CBRNeighbor]) -> str | None:
        """Return most frequent fine_class among retrieved neighbors."""
        if not neighbors:
            return None
        return Counter(n.fine_class for n in neighbors).most_common(1)[0][0]
