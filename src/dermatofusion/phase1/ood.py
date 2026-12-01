"""Dual-Track provenance-safe OOD detector (regularized Mahalanobis + cosine k-NN)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score, roc_curve

from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceGuard,
    TrackConfig,
    WeightLicense,
)


class OODArtifactMetadata(BaseModel):
    """Serializable metadata and calibration statistics for EmbeddingOODDetector."""

    track_id: str | None = None
    backbone_keys: list[str] = Field(default_factory=list)
    weight_licenses: list[WeightLicense] = Field(default_factory=list)
    ood_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    embedding_dim: int
    k_neighbors: int
    shrinkage: float
    id_quantile: float
    threshold: float
    mahal_median: float
    mahal_scale: float
    knn_median: float
    knn_scale: float
    train_size: int
    bank_size: int


class OODBenchmarkReport(BaseModel):
    """OOD detection evaluation report on ID holdout and optional external non-skin OOD."""

    id_count: int
    ood_count: int
    threshold: float
    auroc_id_vs_ood: float | None = None
    fpr_at_95_tpr: float | None = None
    ood_abstention_rate: float | None = None
    id_false_abstention_rate: float
    id_score_p95: float
    ood_score_median: float | None = None
    ood_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    weight_licenses: list[WeightLicense] = Field(default_factory=list)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class EmbeddingOODDetector:
    """OOD detector combining regularized Mahalanobis distance and cosine k-NN distance."""

    def __init__(
        self,
        *,
        mean: np.ndarray,
        precision: np.ndarray,
        bank: np.ndarray,
        meta: OODArtifactMetadata,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.precision = np.asarray(precision, dtype=np.float32)
        self.bank = np.asarray(bank, dtype=np.float32)
        self.meta = meta

    @classmethod
    def fit(
        cls,
        train_embeddings: np.ndarray,
        *,
        license_tiers: Sequence[DataLicenseTier],
        weight_licenses: Sequence[WeightLicense],
        backbone_keys: Sequence[str] = (),
        track: TrackConfig | None = None,
        k_neighbors: int = 10,
        shrinkage: float = 0.10,
        id_quantile: float = 0.99,
        max_bank_size: int = 8192,
        seed: int = 42,
        calibration_embeddings: np.ndarray | None = None,
    ) -> EmbeddingOODDetector:
        if len(train_embeddings) < 2:
            raise ValueError("EmbeddingOODDetector requires at least 2 training samples.")
        if len(license_tiers) != len(train_embeddings):
            raise ValueError("license_tiers length must match train_embeddings.")

        unique_tiers = sorted(set(license_tiers), key=lambda t: t.value)
        unique_weights = sorted(set(weight_licenses), key=lambda w: w.value)
        if track is not None:
            ProvenanceGuard.validate(
                track,
                ood_tiers=unique_tiers,
                weight_licenses=unique_weights,
                strict=True,
            )

        x_train = _l2_normalize(train_embeddings)
        n, d = x_train.shape
        mean = np.mean(x_train, axis=0).astype(np.float32)
        centered = x_train - mean[None, :]
        cov = (centered.T @ centered) / float(max(1, n - 1))
        trace_mean = float(np.trace(cov)) / float(max(1, d))
        reg_cov = (1.0 - shrinkage) * cov + (shrinkage * trace_mean + 1e-4) * np.eye(
            d, dtype=np.float64
        )
        try:
            precision = np.linalg.inv(reg_cov).astype(np.float32)
        except np.linalg.LinAlgError:
            precision = np.linalg.pinv(reg_cov).astype(np.float32)

        if n <= max_bank_size:
            bank = x_train
        else:
            rng = np.random.default_rng(seed)
            sel = np.sort(rng.choice(n, size=max_bank_size, replace=False))
            bank = x_train[sel]

        max_k = len(bank) - 1 if calibration_embeddings is None else len(bank)
        eff_k = max(1, min(max(1, k_neighbors), max_k))

        cal_x = (
            _l2_normalize(calibration_embeddings)
            if calibration_embeddings is not None
            else x_train
        )
        mahal_raw = cls._compute_mahal(cal_x, mean, precision)
        knn_raw = cls._compute_knn(
            cal_x,
            bank,
            k_neighbors=eff_k,
            exclude_self=(calibration_embeddings is None),
        )

        m_med = float(np.median(mahal_raw))
        m_iqr = float(np.percentile(mahal_raw, 75) - np.percentile(mahal_raw, 25))
        m_scale = max(m_iqr / 1.349, 1e-6)

        k_med = float(np.median(knn_raw))
        k_iqr = float(np.percentile(knn_raw, 75) - np.percentile(knn_raw, 25))
        k_scale = max(k_iqr / 1.349, 1e-6)

        cal_scores = 0.5 * ((mahal_raw - m_med) / m_scale) + 0.5 * ((knn_raw - k_med) / k_scale)
        threshold = float(np.quantile(cal_scores, id_quantile))

        meta = OODArtifactMetadata(
            track_id=track.track_id.value if track is not None else None,
            backbone_keys=list(backbone_keys),
            weight_licenses=unique_weights,
            ood_license_tiers=unique_tiers,
            embedding_dim=d,
            k_neighbors=eff_k,
            shrinkage=shrinkage,
            id_quantile=id_quantile,
            threshold=threshold,
            mahal_median=m_med,
            mahal_scale=m_scale,
            knn_median=k_med,
            knn_scale=k_scale,
            train_size=n,
            bank_size=len(bank),
        )
        return cls(mean=mean, precision=precision, bank=bank, meta=meta)

    @staticmethod
    def _compute_mahal(x: np.ndarray, mean: np.ndarray, precision: np.ndarray) -> np.ndarray:
        diff = x - mean[None, :]
        quad = np.sum((diff @ precision) * diff, axis=1)
        return np.sqrt(np.maximum(quad, 0.0)).astype(np.float32)

    @staticmethod
    def _compute_knn(
        x: np.ndarray,
        bank: np.ndarray,
        *,
        k_neighbors: int,
        exclude_self: bool,
        block_size: int = 512,
    ) -> np.ndarray:
        n = len(x)
        out = np.empty(n, dtype=np.float32)
        k_eff = min(k_neighbors + (1 if exclude_self else 0), len(bank))
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            sims = x[start:end] @ bank.T
            if k_eff == len(bank):
                top_sims = np.sort(sims, axis=1)[:, ::-1]
            else:
                part_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
                top_sims = np.take_along_axis(sims, part_idx, axis=1)
                top_sims = np.sort(top_sims, axis=1)[:, ::-1]
            if exclude_self and top_sims.shape[1] > 1:
                top_sims = top_sims[:, 1 : 1 + k_neighbors]
            else:
                top_sims = top_sims[:, :k_neighbors]
            out[start:end] = 1.0 - np.mean(top_sims, axis=1)
        return out

    def score(self, embeddings: np.ndarray) -> np.ndarray:
        """Return higher-is-more-OOD combined z-score."""
        if len(embeddings) == 0:
            return np.empty(0, dtype=np.float32)
        x = _l2_normalize(embeddings)
        mahal = self._compute_mahal(x, self.mean, self.precision)
        knn = self._compute_knn(x, self.bank, k_neighbors=self.meta.k_neighbors, exclude_self=False)
        z_m = (mahal - self.meta.mahal_median) / self.meta.mahal_scale
        z_k = (knn - self.meta.knn_median) / self.meta.knn_scale
        return np.asarray(0.5 * z_m + 0.5 * z_k, dtype=np.float32)

    def predict_abstain(self, embeddings: np.ndarray) -> np.ndarray:
        """Return boolean mask where True indicates OOD abstention."""
        return np.asarray(self.score(embeddings) >= self.meta.threshold, dtype=bool)

    def evaluate(
        self,
        id_embeddings: np.ndarray,
        ood_embeddings: np.ndarray | None = None,
    ) -> OODBenchmarkReport:
        """Evaluate ID false-abstention rate and optional external OOD separation."""
        id_scores = self.score(id_embeddings)
        id_abstain = id_scores >= self.meta.threshold
        id_false_abs = float(np.mean(id_abstain)) if len(id_scores) > 0 else 0.0
        id_p95 = float(np.percentile(id_scores, 95)) if len(id_scores) > 0 else 0.0

        auroc: float | None = None
        fpr95: float | None = None
        ood_abs_rate: float | None = None
        ood_med: float | None = None
        ood_cnt = 0

        if ood_embeddings is not None and len(ood_embeddings) > 0:
            ood_scores = self.score(ood_embeddings)
            ood_cnt = len(ood_scores)
            ood_abs_rate = round(float(np.mean(ood_scores >= self.meta.threshold)), 6)
            ood_med = round(float(np.median(ood_scores)), 6)
            if len(id_scores) > 0:
                y = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
                s = np.concatenate([id_scores, ood_scores])
                auroc = round(float(roc_auc_score(y, s)), 6)
                fpr, tpr, _ = roc_curve(y, s)
                valid = np.where(tpr >= 0.95)[0]
                fpr95 = round(float(fpr[valid[0]]), 6) if len(valid) > 0 else 1.0

        return OODBenchmarkReport(
            id_count=len(id_scores),
            ood_count=ood_cnt,
            threshold=round(self.meta.threshold, 6),
            auroc_id_vs_ood=auroc,
            fpr_at_95_tpr=fpr95,
            ood_abstention_rate=ood_abs_rate,
            id_false_abstention_rate=round(id_false_abs, 6),
            id_score_p95=round(id_p95, 6),
            ood_score_median=ood_med,
            ood_license_tiers=self.meta.ood_license_tiers,
            weight_licenses=self.meta.weight_licenses,
        )

    def save(self, output_dir: Path) -> None:
        """Persist OOD detector artifacts atomically."""
        output_dir.mkdir(parents=True, exist_ok=True)
        npz_path = output_dir / "ood_detector.npz"
        tmp_npz = output_dir / "ood_detector.npz.tmp"
        with tmp_npz.open("wb") as fh:
            np.savez(
                fh,
                mean=self.mean,
                precision=self.precision,
                bank=self.bank.astype(np.float16),
            )
        os.replace(tmp_npz, npz_path)
        _atomic_write_text(output_dir / "ood_manifest.json", self.meta.model_dump_json(indent=2))

    @classmethod
    def load(
        cls,
        output_dir: Path,
        *,
        track: TrackConfig | None = None,
    ) -> EmbeddingOODDetector:
        """Load OOD detector artifacts, enforcing Dual-Track provenance when track is given."""
        meta = OODArtifactMetadata.model_validate_json(
            (output_dir / "ood_manifest.json").read_text(encoding="utf-8")
        )
        if track is not None:
            ProvenanceGuard.validate(
                track,
                ood_tiers=meta.ood_license_tiers,
                weight_licenses=meta.weight_licenses,
                strict=True,
            )
        with np.load(output_dir / "ood_detector.npz", allow_pickle=False) as zf:
            mean = np.asarray(zf["mean"], dtype=np.float32)
            precision = np.asarray(zf["precision"], dtype=np.float32)
            bank = np.asarray(zf["bank"], dtype=np.float32)
        return cls(mean=mean, precision=precision, bank=bank, meta=meta)
