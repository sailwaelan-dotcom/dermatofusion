"""Mandatory Day-1 Metadata-Only baseline floor (age, sex, site, diameter)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from dermatofusion.data.dedup import SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.eval.metrics import (
    MetricCI,
    bootstrap_metric_ci,
    partial_auc_at_min_tpr,
    safe_auroc,
)

ALLOWED_METADATA_FEATURES = (
    "age_approx",
    "sex",
    "anatom_site",
    "anatom_site_special",
    "clin_size_long_diam_mm",
)

FORBIDDEN_LEAKAGE_FEATURES = frozenset(
    {
        "hospital_cluster",
        "attribution",
        "source_collection_ids",
        "patient_id",
        "lesion_id",
        "diagnosis_confirm_type",
        "concomitant_biopsy",
        "license_tier",
    }
)


class MetadataOnlyBaseline:
    """Strictly leakage-free tabular baseline using only clinical patient/lesion metadata."""

    def __init__(
        self,
        feature_names: tuple[str, ...] = ALLOWED_METADATA_FEATURES,
        seed: int = 42,
    ) -> None:
        forbidden = set(feature_names) & FORBIDDEN_LEAKAGE_FEATURES
        if forbidden:
            raise ValueError(f"Forbidden leakage features requested: {sorted(forbidden)}")
        unknown = set(feature_names) - set(ALLOWED_METADATA_FEATURES)
        if unknown:
            raise ValueError(f"Unsupported metadata features: {sorted(unknown)}")
        self.feature_names = feature_names
        self.seed = seed
        self._cat_maps: dict[str, dict[str, int]] = {}
        self._model: Any = None
        self._fallback_const: float | None = None

    def _encode_rows(self, records: list[ISICRecord], fit: bool) -> np.ndarray:
        cols: list[np.ndarray] = []
        for fname in self.feature_names:
            if fname in {"age_approx", "clin_size_long_diam_mm"}:
                arr = np.array(
                    [
                        float(getattr(r, fname))
                        if getattr(r, fname) is not None
                        else np.nan
                        for r in records
                    ],
                    dtype=np.float32,
                )
                cols.append(arr)
            else:
                raw_vals = [str(getattr(r, fname) or "").strip().lower() for r in records]
                if fit:
                    uniq = sorted({v for v in raw_vals if v})
                    self._cat_maps[fname] = {v: idx for idx, v in enumerate(uniq)}
                mapping = self._cat_maps.get(fname, {})
                arr = np.array([float(mapping.get(v, -1)) for v in raw_vals], dtype=np.float32)
                cols.append(arr)
        return np.column_stack(cols)

    def fit(self, records: list[ISICRecord], y_true: np.ndarray) -> MetadataOnlyBaseline:
        X = self._encode_rows(records, fit=True)
        y = np.asarray(y_true, dtype=np.int64)
        if len(np.unique(y)) < 2:
            self._fallback_const = float(np.mean(y)) if len(y) > 0 else 0.5
            self._model = None
            return self

        self._fallback_const = None
        if len(y) < 30:
            X_imp = np.nan_to_num(X, nan=-1.0)
            clf = LogisticRegression(random_state=self.seed, max_iter=500)
            clf.fit(X_imp, y)
            self._model = clf
            return self

        model = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.seed,
            verbosity=-1,
        )
        model.fit(X, y)
        self._model = model
        return self

    def predict_proba(self, records: list[ISICRecord]) -> np.ndarray:
        if self._fallback_const is not None or self._model is None:
            return np.full(len(records), self._fallback_const or 0.5, dtype=np.float64)
        X = self._encode_rows(records, fit=False)
        if isinstance(self._model, LogisticRegression):
            X = np.nan_to_num(X, nan=-1.0)
        return np.asarray(self._model.predict_proba(X)[:, 1], dtype=np.float64)


class AgeRuleSummary(BaseModel):
    """Performance of trivial age >= threshold rule for transparent floor auditing."""

    threshold_years: int
    sensitivity: float
    specificity: float
    npv: float


class FoldMetadataFloor(BaseModel):
    """Metadata-Only evaluation results for one external/LOHO fold."""

    fold_name: str
    holdout_site: str
    n_train: int
    n_test_binary: int
    n_test_malignant: int
    auroc_ci: MetricCI | None = None
    auprc: float | None = None
    pauc_at_80: float | None = None
    age_rules: list[AgeRuleSummary] = Field(default_factory=list)
    note: str | None = None


class MetadataFloorReport(BaseModel):
    """Full Phase 0 Metadata-Only floor report across all folds."""

    track_id: str
    eval_protocol: str
    features_used: list[str]
    folds: list[FoldMetadataFloor]


def _eval_age_rule(records: list[ISICRecord], y: np.ndarray, threshold: int) -> AgeRuleSummary:
    pred_pos = np.array(
        [r.age_approx is None or r.age_approx >= threshold for r in records], dtype=bool
    )
    pos = y == 1
    neg = y == 0
    tp = int(np.sum(pred_pos & pos))
    fn = int(np.sum((~pred_pos) & pos))
    tn = int(np.sum((~pred_pos) & neg))
    sens = tp / int(np.sum(pos)) if np.sum(pos) > 0 else 0.0
    spec = tn / int(np.sum(neg)) if np.sum(neg) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    return AgeRuleSummary(
        threshold_years=threshold,
        sensitivity=round(sens, 4),
        specificity=round(spec, 4),
        npv=round(npv, 4),
    )


def run_metadata_floor_evaluation(
    records: list[ISICRecord],
    split_manifest: SplitManifest,
    *,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> MetadataFloorReport:
    """Evaluate MetadataOnlyBaseline strictly out-of-fold across every split fold."""
    by_id = {r.isic_id: r for r in records}
    fold_reports: list[FoldMetadataFloor] = []

    for fold in split_manifest.folds:
        train_recs = [
            by_id[i]
            for i in fold.train_isic_ids
            if i in by_id and by_id[i].binary_malignant is not None
        ]
        test_recs = [
            by_id[i]
            for i in fold.test_isic_ids
            if i in by_id and by_id[i].binary_malignant is not None
        ]
        y_train = np.array([1 if r.binary_malignant else 0 for r in train_recs], dtype=np.int64)
        y_test = np.array([1 if r.binary_malignant else 0 for r in test_recs], dtype=np.int64)

        n_mal = int(np.sum(y_test == 1))
        n_ben = int(np.sum(y_test == 0))
        if len(train_recs) == 0 or n_mal == 0 or n_ben == 0:
            fold_reports.append(
                FoldMetadataFloor(
                    fold_name=fold.fold_name,
                    holdout_site=fold.holdout_site,
                    n_train=len(train_recs),
                    n_test_binary=len(test_recs),
                    n_test_malignant=n_mal,
                    note="skipped_insufficient_class_support",
                )
            )
            continue

        model = MetadataOnlyBaseline(seed=seed).fit(train_recs, y_train)
        scores = model.predict_proba(test_recs)
        auroc_ci = bootstrap_metric_ci(
            y_test, scores, safe_auroc, n_bootstrap=n_bootstrap, seed=seed
        )
        auprc = float(average_precision_score(y_test, scores))
        pauc = partial_auc_at_min_tpr(y_test, scores, min_tpr=0.80)
        age_rules = [_eval_age_rule(test_recs, y_test, thr) for thr in (50, 55)]

        fold_reports.append(
            FoldMetadataFloor(
                fold_name=fold.fold_name,
                holdout_site=fold.holdout_site,
                n_train=len(train_recs),
                n_test_binary=len(test_recs),
                n_test_malignant=n_mal,
                auroc_ci=auroc_ci,
                auprc=round(auprc, 4),
                pauc_at_80=round(pauc, 4),
                age_rules=age_rules,
            )
        )

    return MetadataFloorReport(
        track_id=split_manifest.track_id,
        eval_protocol=split_manifest.eval_protocol,
        features_used=list(ALLOWED_METADATA_FEATURES),
        folds=fold_reports,
    )


def save_metadata_floor_report(report: MetadataFloorReport, output_dir: Path) -> None:
    """Write JSON and Markdown summaries of the Metadata-Only floor."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata_floor_report.json").write_text(
        report.model_dump_json(indent=2), encoding="utf-8"
    )
    lines = [
        f"# Metadata-Only Floor Report ({report.track_id} / {report.eval_protocol})",
        "",
        f"Features: `{', '.join(report.features_used)}`",
        "",
        "| Holdout Site | n_train | n_test (mal) | AUROC (95% CI) "
        "| AUPRC | pAUC@0.80 | age>=50 (Sens/Spec) |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for f in report.folds:
        if f.auroc_ci is None:
            lines.append(
                f"| {f.holdout_site} | {f.n_train} | "
                f"{f.n_test_binary} ({f.n_test_malignant}) | N/A | N/A | N/A | {f.note} |"
            )
            continue
        ci = f.auroc_ci
        age50 = next((a for a in f.age_rules if a.threshold_years == 50), None)
        age_str = f"{age50.sensitivity:.1%} / {age50.specificity:.1%}" if age50 else "N/A"
        lines.append(
            f"| {f.holdout_site} | {f.n_train} | {f.n_test_binary} ({f.n_test_malignant}) | "
            f"{ci.value:.4f} [{ci.ci95_low:.4f}, {ci.ci95_high:.4f}] | "
            f"{f.auprc:.4f} | {f.pauc_at_80:.4f} | {age_str} |"
        )
    (output_dir / "metadata_floor_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
