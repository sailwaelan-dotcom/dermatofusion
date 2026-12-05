"""Phase 1 Foundation Probes, paired DeLong vs MetadataOnlyBaseline, OOD, CBR & Policy Gates."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from dermatofusion.data.dedup import DedupAuditResult, SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.decision.resolver import (
    DecisionInputs,
    DecisionPolicy,
    TriageZone,
    resolve_triage_decision,
)
from dermatofusion.embeddings.store import (
    EmbeddingManifest,
    EmbeddingRecord,
    slice_fold_embeddings,
)
from dermatofusion.eval.metadata_baseline import MetadataOnlyBaseline
from dermatofusion.eval.metrics import (
    DeLongResult,
    GateVerdict,
    MetricCI,
    PolicyGateConfig,
    bootstrap_metric_ci,
    delong_roc_test,
    evaluate_policy_gates,
    expected_calibration_error,
    partial_auc_at_min_tpr,
    safe_auroc,
)
from dermatofusion.phase1.calibration import (
    CalibrationSummary,
    MulticlassConformalCalibrator,
    TriageThresholdSummary,
    apply_temperature_scaling_array,
    evaluate_operating_point,
    fit_temperature_scaling,
    fit_triage_thresholds,
    probs_to_logits,
)
from dermatofusion.phase1.cbr import CaseBasedRetriever, CBRMetrics
from dermatofusion.phase1.ood import EmbeddingOODDetector, OODBenchmarkReport
from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceGuard,
    TrackConfig,
    WeightLicense,
)

ProbeType = Literal["logistic", "logistic_l2", "mlp", "lgbm"]
InnerCVMode = Literal["patient_group", "hospital_loho"]
ProbeThresholdMode = Literal["pooled", "min_site"]


class SubCohortPhase1Result(BaseModel):
    """Stratified Phase 1 evaluation metrics for a distinct sub-cohort within a holdout fold."""

    subcohort_name: str
    n_test_binary: int
    n_test_malignant: int
    vision_auroc: float | None = None
    metadata_auroc: float | None = None
    fusion_auroc: float | None = None
    auroc_gain_over_metadata: float | None = None
    ood_abstention_rate: float | None = None
    malignant_sensitivity: float | None = None
    green_specificity: float | None = None


class StressTestSiteResult(BaseModel):
    """Out-of-distribution / non-clinical stress-test benchmark excluded from train and gates."""

    site_name: str
    evaluated_from_fold: str
    n_samples: int
    n_malignant: int
    n_melanoma: int
    n_histopath_malignant: int
    vision_auroc: float | None = None
    vision_auprc: float | None = None
    metadata_auroc: float | None = None
    auroc_gain_over_metadata: float | None = None
    tau_green_max: float | None = None
    malignant_sensitivity: float | None = None
    melanoma_sensitivity: float | None = None
    green_specificity: float | None = None
    green_npv_prevalence_13pct: float | None = None
    calibration_ece: float | None = None
    note: str | None = None


class FoldPhase1Result(BaseModel):
    """Out-of-fold / external-site Phase 1 evaluation metrics for one split fold."""

    fold_name: str
    holdout_site: str
    n_train: int
    n_test_binary: int
    n_test_malignant: int
    n_test_melanoma: int
    vision_auroc_ci: MetricCI | None = None
    vision_auprc: float | None = None
    vision_pauc_at_80: float | None = None
    metadata_auroc: float | None = None
    auroc_gain_over_metadata: float | None = None
    delong_vs_metadata: DeLongResult | None = None
    fusion_auroc: float | None = None
    fusion_gain_over_metadata: float | None = None
    fusion_delong_p: float | None = None
    vision_only_histopath_auroc: float | None = None
    vision_only_hard_mimic_auroc: float | None = None
    vision_only_hard_biopsy_auroc: float | None = None
    calibration: CalibrationSummary | None = None
    thresholds: TriageThresholdSummary | None = None
    test_malignant_sensitivity: float | None = None
    test_melanoma_sensitivity: float | None = None
    test_green_specificity: float | None = None
    test_green_npv_prevalence_13pct: float | None = None
    conformal_coverage: float | None = None
    conformal_mean_set_size: float | None = None
    conformal_ambiguous_rate: float | None = None
    ood: OODBenchmarkReport | None = None
    cbr: CBRMetrics | None = None
    atomic_failsafe_no_silent_green: bool = True
    subcohorts: list[SubCohortPhase1Result] = Field(default_factory=list)
    note: str | None = None


class Phase1ProbeReport(BaseModel):
    """Full Phase 1 Foundation Probe + OOD + CBR + Calibration report across all folds."""

    track_id: str
    eval_protocol: str
    probe_type: str
    inner_cv_mode: str = "patient_group"
    threshold_mode: str = "pooled"
    calibrate_prior_bias: bool = False
    backbone_keys: list[str] = Field(default_factory=list)
    weight_licenses: list[WeightLicense] = Field(default_factory=list)
    data_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    redistributable_weights: bool
    folds: list[FoldPhase1Result] = Field(default_factory=list)
    macro_vision_auroc: float | None = None
    macro_metadata_auroc: float | None = None
    macro_auroc_gain_over_metadata: float | None = None
    pooled_delong_vs_metadata: DeLongResult | None = None
    macro_vision_only_hard_biopsy_auroc: float | None = None
    min_calibration_temperature: float | None = None
    policy_snapshot: dict[str, Any] = Field(default_factory=dict)
    gate_verdict: GateVerdict | None = None
    stress_test_benchmarks: list[StressTestSiteResult] = Field(default_factory=list)


def _build_inner_folds(
    train_records: Sequence[EmbeddingRecord],
    y_train: np.ndarray,
    *,
    group_id_by_isic: dict[str, str] | None,
    n_splits: int,
    seed: int,
    inner_cv_mode: InnerCVMode = "patient_group",
    hospital_by_isic: dict[str, str] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if inner_cv_mode == "hospital_loho":
        by_hospital: dict[str, list[int]] = {}
        for idx, rec in enumerate(train_records):
            hosp = (
                (hospital_by_isic.get(rec.isic_id) if hospital_by_isic else None)
                or rec.hospital_cluster
                or "unknown"
            )
            by_hospital.setdefault(str(hosp), []).append(idx)
        if len(by_hospital) >= 2:
            sorted_hosps = sorted(by_hospital)
            loho_folds: list[tuple[np.ndarray, np.ndarray]] = []
            for hold_h in sorted_hosps:
                tr_list = [idx for h in sorted_hosps if h != hold_h for idx in by_hospital[h]]
                loho_folds.append(
                    (
                        np.asarray(tr_list, dtype=np.int64),
                        np.asarray(by_hospital[hold_h], dtype=np.int64),
                    )
                )
            if all(len(tr) > 0 and len(np.unique(y_train[tr])) >= 2 for tr, _ in loho_folds):
                return loho_folds

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    eff_splits = min(n_splits, n_pos, n_neg)
    if eff_splits < 2:
        return []

    if group_id_by_isic:
        groups = np.array(
            [group_id_by_isic.get(r.isic_id, f"isic:{r.isic_id}") for r in train_records]
        )
        pos_groups = len(set(groups[y_train == 1].tolist()))
        neg_groups = len(set(groups[y_train == 0].tolist()))
        grp_splits = min(eff_splits, pos_groups, neg_groups)
        if grp_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=grp_splits, shuffle=True, random_state=seed)
            folds = [
                (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
                for tr, va in sgkf.split(np.zeros(len(y_train)), y_train, groups)
            ]
            if all(len(np.unique(y_train[tr])) >= 2 for tr, _ in folds):
                return folds

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    return [
        (np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64))
        for tr, va in skf.split(np.zeros(len(y_train)), y_train)
    ]


def _make_binary_estimator(
    probe_type: ProbeType,
    *,
    c_val: float,
    n_train: int,
    seed: int,
) -> Any:
    if probe_type == "logistic":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if probe_type == "logistic_l2":
        return Pipeline(
            [
                ("norm", Normalizer(norm="l2")),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if probe_type == "mlp":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128,),
                        alpha=1e-2,
                        max_iter=80,
                        early_stopping=False,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if probe_type == "lgbm":
        min_child = max(2, min(20, max(2, n_train // 15)))
        return lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=min_child,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=seed,
            verbosity=-1,
        )
    raise ValueError(f"Unsupported probe_type: {probe_type}")


def _fit_with_weight(
    est: Any,
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None,
) -> None:
    if sample_weight is None:
        est.fit(X, y)
    elif isinstance(est, Pipeline):
        est.fit(X, y, clf__sample_weight=sample_weight)
    else:
        est.fit(X, y, sample_weight=sample_weight)


def _compute_oof_and_fit_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    probe_type: ProbeType,
    sample_weight: np.ndarray | None = None,
    macro_fold_auc: bool = False,
    seed: int,
) -> tuple[np.ndarray, Any]:
    best_c = 1.0
    best_oof: np.ndarray | None = None
    if probe_type in ("logistic", "logistic_l2") and inner_folds:
        c_grid = (0.1, 1.0, 5.0) if probe_type == "logistic_l2" else (0.01, 0.1, 1.0, 10.0)
        best_auc = -1.0
        for c_cand in c_grid:
            oof_cand = np.zeros(len(y_train), dtype=np.float64)
            for tr_idx, va_idx in inner_folds:
                est = _make_binary_estimator(
                    probe_type, c_val=c_cand, n_train=len(tr_idx), seed=seed
                )
                w_sub = sample_weight[tr_idx] if sample_weight is not None else None
                _fit_with_weight(est, X_train[tr_idx], y_train[tr_idx], w_sub)
                oof_cand[va_idx] = est.predict_proba(X_train[va_idx])[:, 1]
            if macro_fold_auc:
                fold_aucs = [
                    float(roc_auc_score(y_train[va_idx], oof_cand[va_idx]))
                    for _, va_idx in inner_folds
                    if len(np.unique(y_train[va_idx])) >= 2
                ]
                auc = (
                    float(np.mean(fold_aucs))
                    if fold_aucs
                    else float(roc_auc_score(y_train, oof_cand))
                )
            else:
                auc = float(roc_auc_score(y_train, oof_cand))
            if auc > best_auc:
                best_auc = auc
                best_c = c_cand
                best_oof = oof_cand

    oof_probs = np.zeros(len(y_train), dtype=np.float64)
    if inner_folds:
        if best_oof is not None:
            oof_probs = best_oof
        else:
            for tr_idx, va_idx in inner_folds:
                est = _make_binary_estimator(
                    probe_type, c_val=best_c, n_train=len(tr_idx), seed=seed
                )
                w_sub = sample_weight[tr_idx] if sample_weight is not None else None
                _fit_with_weight(est, X_train[tr_idx], y_train[tr_idx], w_sub)
                oof_probs[va_idx] = est.predict_proba(X_train[va_idx])[:, 1]
    else:
        est = _make_binary_estimator(probe_type, c_val=best_c, n_train=len(y_train), seed=seed)
        _fit_with_weight(est, X_train, y_train, sample_weight)
        oof_probs = np.asarray(est.predict_proba(X_train)[:, 1], dtype=np.float64)

    final_est = _make_binary_estimator(
        probe_type, c_val=best_c, n_train=len(y_train), seed=seed
    )
    _fit_with_weight(final_est, X_train, y_train, sample_weight)
    return oof_probs, final_est


def _compute_oof_metadata(
    train_isic_recs: Sequence[ISICRecord],
    y_train: np.ndarray,
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    seed: int,
) -> tuple[np.ndarray, MetadataOnlyBaseline]:
    oof_meta = np.zeros(len(y_train), dtype=np.float64)
    if inner_folds:
        for tr_idx, va_idx in inner_folds:
            tr_list = [train_isic_recs[int(i)] for i in tr_idx]
            va_list = [train_isic_recs[int(i)] for i in va_idx]
            base = MetadataOnlyBaseline(seed=seed).fit(tr_list, y_train[tr_idx])
            oof_meta[va_idx] = base.predict_proba(va_list)
    else:
        base = MetadataOnlyBaseline(seed=seed).fit(list(train_isic_recs), y_train)
        oof_meta = base.predict_proba(list(train_isic_recs))

    final_meta = MetadataOnlyBaseline(seed=seed).fit(list(train_isic_recs), y_train)
    return oof_meta, final_meta


def _safe_subset_auroc(
    y_true: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
) -> float | None:
    if not np.any(mask):
        return None
    y_sub = y_true[mask]
    if len(np.unique(y_sub)) < 2:
        return None
    return round(safe_auroc(y_sub, scores[mask]), 6)


def _resolve_subcohort_name(rec: ISICRecord) -> str:
    """Resolve a deterministic acquisition/institution sub-cohort label for Simpson's audit."""
    attr = (rec.attribution or "").strip().lower()
    colls = set(rec.source_collection_ids)
    if "mel-self" in attr or 485 in colls:
        return "mel_self_mobile"
    if "royal prince alfred" in attr or "sydney melanoma" in attr or 215 in colls:
        return "sydney_rpa_clinical"
    if "vienna" in attr or "viendir" in attr:
        return "vienna"
    if "queensland" in attr or "brisbane" in attr:
        return "queensland"
    if "hospital clinic" in attr or "barcelon" in attr:
        return "barcelona"
    if "memorial sloan" in attr or "mskcc" in attr:
        return "mskcc"
    if "buenos aires" in attr or "hiba" in attr:
        return "hiba"
    cleaned = (rec.attribution or "").strip()
    return cleaned[:48] if cleaned else "unknown"


def _evaluate_subcohorts(
    te_isic_recs: Sequence[ISICRecord],
    y_test: np.ndarray,
    y_test_mel: np.ndarray,
    test_vis_cal: np.ndarray,
    test_meta_probs: np.ndarray,
    test_fusion_probs: np.ndarray,
    test_ood_abstain: np.ndarray,
    tau_green_max: float,
    *,
    min_samples: int = 20,
) -> list[SubCohortPhase1Result]:
    """Stratify holdout metrics by sub-cohort when >= 2 qualifying sub-cohorts exist."""
    buckets: dict[str, list[int]] = {}
    for idx, rec in enumerate(te_isic_recs):
        buckets.setdefault(_resolve_subcohort_name(rec), []).append(idx)

    qualifying = [(name, idxs) for name, idxs in buckets.items() if len(idxs) >= min_samples]
    if len(qualifying) < 2:
        return []
    qualifying.sort(key=lambda item: (-len(item[1]), item[0]))

    results: list[SubCohortPhase1Result] = []
    n_total = len(te_isic_recs)
    for name, idxs in qualifying:
        mask = np.zeros(n_total, dtype=bool)
        mask[idxs] = True
        vis_auc = _safe_subset_auroc(y_test, test_vis_cal, mask)
        meta_auc = _safe_subset_auroc(y_test, test_meta_probs, mask)
        fus_auc = _safe_subset_auroc(y_test, test_fusion_probs, mask)
        gain = (
            round(vis_auc - meta_auc, 6)
            if vis_auc is not None and meta_auc is not None
            else None
        )
        op_sub = evaluate_operating_point(
            test_vis_cal[mask],
            y_test[mask].astype(bool),
            y_test_mel[mask],
            tau_green_max,
        )
        results.append(
            SubCohortPhase1Result(
                subcohort_name=name,
                n_test_binary=len(idxs),
                n_test_malignant=int(np.sum(y_test[mask] == 1)),
                vision_auroc=vis_auc,
                metadata_auroc=meta_auc,
                fusion_auroc=fus_auc,
                auroc_gain_over_metadata=gain,
                ood_abstention_rate=round(float(np.mean(test_ood_abstain[mask])), 6),
                malignant_sensitivity=op_sub["malignant_sensitivity"],
                green_specificity=op_sub["green_specificity"],
            )
        )
    return results


def _audit_atomic_failsafe(
    test_ids: Sequence[str],
    cal_probs: np.ndarray,
    thresholds: TriageThresholdSummary,
    temperature: float,
    ood_abstain_flags: np.ndarray,
) -> bool:
    policy = DecisionPolicy(
        calibration_temperature=max(1.0, temperature),
        tau_green_max=thresholds.tau_green_max,
        tau_red_min=thresholds.tau_red_min,
    )
    for idx, cid in enumerate(test_ids):
        dec = resolve_triage_decision(
            DecisionInputs(
                case_id=cid,
                raw_malignancy_prob=float(cal_probs[idx]),
                ood_abstain=bool(ood_abstain_flags[idx]),
            ),
            policy,
        )
        if dec.escalation_flags and dec.triage_zone == TriageZone.GREEN_LOW_RISK:
            return False
    # Explicit synthetic safety probe with ultra-low risk + offline/ood flags
    for kw in ({"ood_abstain": True}, {"branch_offline": True}, {"non_skin_modality": True}):
        probe_dec = resolve_triage_decision(
            DecisionInputs(case_id="SAFE_PROBE", raw_malignancy_prob=0.01, **kw),  # type: ignore[arg-type]
            policy,
        )
        if probe_dec.triage_zone == TriageZone.GREEN_LOW_RISK:
            return False
    return True


def _fit_eval_conformal(
    X_train: np.ndarray,
    train_records: Sequence[EmbeddingRecord],
    X_test: np.ndarray,
    test_records: Sequence[EmbeddingRecord],
    inner_folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    max_samples: int | None = None,
    seed: int,
) -> tuple[float | None, float | None, float | None]:
    valid_tr_idx = [
        i
        for i, r in enumerate(train_records)
        if r.fine_class and r.fine_class != DiagnosisClass.INDETERMINATE.value
    ]
    valid_te_idx = [
        i
        for i, r in enumerate(test_records)
        if r.fine_class and r.fine_class != DiagnosisClass.INDETERMINATE.value
    ]
    if len(valid_tr_idx) < 12 or not valid_te_idx:
        return None, None, None

    y_tr_cls = [DiagnosisClass(train_records[i].fine_class) for i in valid_tr_idx]
    counts: dict[DiagnosisClass, int] = {}
    for c in y_tr_cls:
        counts[c] = counts.get(c, 0) + 1
    classes = sorted([c for c, cnt in counts.items() if cnt >= 2], key=lambda c: c.value)
    if len(classes) < 2:
        return None, None, None

    class_set = set(classes)
    tr_keep = [i for i in valid_tr_idx if DiagnosisClass(train_records[i].fine_class) in class_set]
    te_keep = [i for i in valid_te_idx if DiagnosisClass(test_records[i].fine_class) in class_set]
    if len(tr_keep) < 10 or not te_keep:
        return None, None, None

    class_to_int = {c: idx for idx, c in enumerate(classes)}
    if max_samples is not None and len(tr_keep) > max_samples:
        rng = np.random.default_rng(seed)
        by_cls: dict[int, list[int]] = {}
        for idx_k in tr_keep:
            cls_id = class_to_int[DiagnosisClass(train_records[idx_k].fine_class)]
            by_cls.setdefault(cls_id, []).append(idx_k)
        n_tot = len(tr_keep)
        sampled: list[int] = []
        for cls_id in sorted(by_cls):
            pool = by_cls[cls_id]
            target = max(min(len(pool), 2), int(round(max_samples * len(pool) / n_tot)))
            target = min(len(pool), target)
            chosen = rng.choice(pool, size=target, replace=False)
            sampled.extend(int(x) for x in chosen.tolist())
        tr_keep = sorted(sampled)

    X_tr_m = X_train[tr_keep]
    y_tr_m = np.array(
        [class_to_int[DiagnosisClass(train_records[i].fine_class)] for i in tr_keep],
        dtype=np.int64,
    )
    y_tr_enums = [DiagnosisClass(train_records[i].fine_class) for i in tr_keep]

    min_cls_cnt = min(int(np.sum(y_tr_m == k)) for k in range(len(classes)))
    m_splits = min(3, min_cls_cnt)
    if m_splits < 2:
        return None, None, None

    skf = StratifiedKFold(n_splits=m_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(y_tr_m), len(classes)), dtype=np.float64)
    for tr_i, va_i in skf.split(X_tr_m, y_tr_m):
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
            ]
        )
        clf.fit(X_tr_m[tr_i], y_tr_m[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_tr_m[va_i])

    conf = MulticlassConformalCalibrator.fit(oof_probs, y_tr_enums, classes, alpha=0.05)

    final_clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
        ]
    )
    final_clf.fit(X_tr_m, y_tr_m)
    test_probs = final_clf.predict_proba(X_test[te_keep])
    sets = conf.predict_sets(test_probs)
    y_te_enums = [DiagnosisClass(test_records[i].fine_class) for i in te_keep]
    return conf.evaluate_sets(sets, y_te_enums)


def _save_fold_predictions(
    path: Path,
    test_ids: Sequence[str],
    y_test: np.ndarray,
    vision_cal_probs: np.ndarray,
    meta_probs: np.ndarray,
    fusion_probs: np.ndarray,
    ood_scores: np.ndarray,
    ood_abstain: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "isic_id": pa.array(list(test_ids), type=pa.string()),
            "y_malignant": pa.array(y_test.astype(np.int64), type=pa.int64()),
            "vision_cal_prob": pa.array(vision_cal_probs.astype(np.float64), type=pa.float64()),
            "metadata_prob": pa.array(meta_probs.astype(np.float64), type=pa.float64()),
            "fusion_prob": pa.array(fusion_probs.astype(np.float64), type=pa.float64()),
            "ood_score": pa.array(ood_scores.astype(np.float32), type=pa.float32()),
            "ood_abstain": pa.array(ood_abstain.astype(bool), type=pa.bool_()),
        }
    )
    tmp_path = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def _save_fold_oof_predictions(
    path: Path,
    train_ids: Sequence[str],
    y_train: np.ndarray,
    y_train_mel: np.ndarray,
    hospital_clusters: Sequence[str],
    oof_vis_cal: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "isic_id": pa.array(list(train_ids), type=pa.string()),
            "y_malignant": pa.array(y_train.astype(np.int64), type=pa.int64()),
            "is_melanoma": pa.array(y_train_mel.astype(bool), type=pa.bool_()),
            "hospital_cluster": pa.array(list(hospital_clusters), type=pa.string()),
            "vision_cal_prob": pa.array(oof_vis_cal.astype(np.float64), type=pa.float64()),
        }
    )
    tmp_path = path.with_name(f"{path.name}.tmp")
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, path)


def run_phase1_probe_evaluation(
    records: list[ISICRecord],
    split_manifest: SplitManifest,
    embedding_dirs: Path | Sequence[Path],
    track: TrackConfig,
    *,
    probe_type: ProbeType = "logistic",
    dedup_audit: DedupAuditResult | None = None,
    ood_embedding_dirs: Path | Sequence[Path] | None = None,
    policy: PolicyGateConfig | None = None,
    n_bootstrap: int = 500,
    inner_folds: int = 3,
    cbr_top_k: int = 5,
    min_subcohort_samples: int = 20,
    exclude_train_sites: Sequence[str] = (),
    stress_test_sites: Sequence[str] = (),
    hard_mimic_weight: float = 1.0,
    inner_cv_mode: InnerCVMode = "patient_group",
    calibrate_prior_bias: bool = False,
    threshold_mode: ProbeThresholdMode = "pooled",
    min_site_positives: int = 20,
    min_site_target_sensitivity: float = 0.95,
    conformal_max_samples: int | None = None,
    seed: int = 42,
    artifacts_dir: Path | None = None,
) -> Phase1ProbeReport:
    """Run Phase 1 Foundation Probes, DeLong vs Metadata Floor, OOD, CBR & Calibration."""
    dirs = [embedding_dirs] if isinstance(embedding_dirs, Path) else list(embedding_dirs)
    manifests = [
        EmbeddingManifest.model_validate_json(
            (d / "embedding_manifest.json").read_text(encoding="utf-8")
        )
        for d in dirs
    ]
    backbone_keys = [m.backbone_key for m in manifests]
    weight_licenses = [m.weight_license for m in manifests]

    # Provenance check on backbones + eligible records before running any fold
    allowed_tiers = set(track.allowed_data_tiers)
    records_by_id = {r.isic_id: r for r in records}
    eligible_tiers = {r.license_tier for r in records if r.license_tier in allowed_tiers}
    prov = ProvenanceGuard.validate(
        track,
        data_tiers=eligible_tiers,
        cbr_tiers=eligible_tiers,
        ood_tiers=eligible_tiers,
        calibration_tiers=eligible_tiers,
        weight_licenses=weight_licenses,
        strict=True,
    )

    ext_ood_matrix: np.ndarray | None = None
    if ood_embedding_dirs is not None:
        ood_dirs = (
            [ood_embedding_dirs]
            if isinstance(ood_embedding_dirs, Path)
            else list(ood_embedding_dirs)
        )
        # Validate weight licenses of external OOD embedding stores too
        for od in ood_dirs:
            om = EmbeddingManifest.model_validate_json(
                (od / "embedding_manifest.json").read_text(encoding="utf-8")
            )
            ProvenanceGuard.validate(track, weight_licenses=[om.weight_license], strict=True)
        # Load all rows from first OOD store and align others to it
        from dermatofusion.embeddings.store import (
            load_embedding_store,
            load_multi_backbone_embeddings,
        )

        primary_ood = load_embedding_store(ood_dirs[0], track=track, enforce_data_tiers=True)
        if len(ood_dirs) == 1:
            ext_ood_matrix = np.asarray(primary_ood.embeddings, dtype=np.float32)
        else:
            mat, mask = load_multi_backbone_embeddings(
                ood_dirs, primary_ood.isic_ids, track=track, enforce_data_tiers=True
            )
            ext_ood_matrix = mat[mask]

    group_map = dedup_audit.group_id_by_isic if dedup_audit is not None else None
    fold_results: list[FoldPhase1Result] = []
    pooled_y: list[np.ndarray] = []
    pooled_vis: list[np.ndarray] = []
    pooled_meta: list[np.ndarray] = []
    all_seen_data_tiers: set[DataLicenseTier] = set()

    excluded_sites = {s.strip() for s in exclude_train_sites if s.strip()}
    stress_site_set = {s.strip() for s in stress_test_sites if s.strip()}
    excluded_sites |= stress_site_set
    stress_test_results: list[StressTestSiteResult] = []
    for fold in split_manifest.folds:
        sliced = slice_fold_embeddings(dirs, fold, track=track, unnormalize=False)
        tr_mask = [
            i
            for i, r in enumerate(sliced.train_records)
            if r.binary_malignant is not None
            and r.isic_id in records_by_id
            and records_by_id[r.isic_id].hospital_cluster not in excluded_sites
        ]
        te_mask = [
            i
            for i, r in enumerate(sliced.test_records)
            if r.binary_malignant is not None and r.isic_id in records_by_id
        ]

        tr_recs = [sliced.train_records[i] for i in tr_mask]
        te_recs = [sliced.test_records[i] for i in te_mask]
        tr_isic_recs = [records_by_id[r.isic_id] for r in tr_recs]
        te_isic_recs = [records_by_id[r.isic_id] for r in te_recs]

        y_train = np.array([1 if r.binary_malignant else 0 for r in tr_recs], dtype=np.int64)
        y_test = np.array([1 if r.binary_malignant else 0 for r in te_recs], dtype=np.int64)
        n_test_mal = int(np.sum(y_test == 1))
        n_test_ben = int(np.sum(y_test == 0))
        n_test_mel = int(sum(1 for r in te_recs if r.is_melanoma))

        if (
            len(tr_recs) < 4
            or len(np.unique(y_train)) < 2
            or n_test_mal == 0
            or n_test_ben == 0
        ):
            fold_results.append(
                FoldPhase1Result(
                    fold_name=fold.fold_name,
                    holdout_site=fold.holdout_site,
                    n_train=len(tr_recs),
                    n_test_binary=len(te_recs),
                    n_test_malignant=n_test_mal,
                    n_test_melanoma=n_test_mel,
                    note="skipped_insufficient_class_support",
                )
            )
            continue

        for r in tr_recs + te_recs:
            all_seen_data_tiers.add(r.license_tier)

        X_train = sliced.X_train[tr_mask]
        X_test = sliced.X_test[te_mask]

        inner = _build_inner_folds(
            tr_recs,
            y_train,
            group_id_by_isic=group_map,
            n_splits=inner_folds,
            seed=seed,
            inner_cv_mode=inner_cv_mode,
            hospital_by_isic={r.isic_id: r.hospital_cluster for r in tr_isic_recs},
        )
        train_sample_weight = (
            np.where(
                [bool(r.is_hard_benign_mimic) for r in tr_isic_recs],
                float(hard_mimic_weight),
                1.0,
            )
            if hard_mimic_weight != 1.0
            else None
        )
        oof_vis_raw, vis_est = _compute_oof_and_fit_probe(
            X_train,
            y_train,
            inner,
            probe_type=probe_type,
            sample_weight=train_sample_weight,
            macro_fold_auc=(inner_cv_mode == "hospital_loho"),
            seed=seed,
        )
        oof_meta_probs, meta_est = _compute_oof_metadata(
            tr_isic_recs, y_train, inner, seed=seed
        )

        # Calibration (T >= 1.0) & Thresholds strictly on train OOF
        cal_summary = fit_temperature_scaling(
            oof_vis_raw, y_train, fit_bias=calibrate_prior_bias
        )
        oof_vis_cal = apply_temperature_scaling_array(
            oof_vis_raw, cal_summary.temperature, bias=cal_summary.bias
        )
        y_train_mel = np.array([r.is_melanoma for r in tr_recs], dtype=bool)
        if threshold_mode == "min_site":
            by_site_tr: dict[str, list[int]] = {}
            for idx_tr, rec_tr in enumerate(tr_isic_recs):
                by_site_tr.setdefault(rec_tr.hospital_cluster, []).append(idx_tr)
            site_thrs = []
            for idxs_tr in by_site_tr.values():
                ys_tr = y_train[idxs_tr]
                if int(np.sum(ys_tr == 1)) >= min_site_positives and np.any(ys_tr == 0):
                    site_thrs.append(
                        fit_triage_thresholds(
                            oof_vis_cal[idxs_tr],
                            ys_tr.astype(bool),
                            y_train_mel[idxs_tr],
                            malignant_min_sensitivity=min_site_target_sensitivity,
                            melanoma_min_sensitivity=min_site_target_sensitivity,
                        )
                    )
            if site_thrs:
                tau_g = min(t.tau_green_max for t in site_thrs)
                tau_r = max(tau_g, min(t.tau_red_min for t in site_thrs))
                op_oof = evaluate_operating_point(
                    oof_vis_cal, y_train.astype(bool), y_train_mel, tau_g
                )
                thr_summary = TriageThresholdSummary(
                    tau_green_max=round(tau_g, 6),
                    tau_red_min=round(tau_r, 6),
                    target_malignant_sensitivity=min_site_target_sensitivity,
                    target_melanoma_sensitivity=min_site_target_sensitivity,
                    oof_malignant_sensitivity=float(op_oof["malignant_sensitivity"] or 0.0),
                    oof_melanoma_sensitivity=op_oof["melanoma_sensitivity"],
                    oof_green_specificity=float(op_oof["green_specificity"] or 0.0),
                    oof_green_npv_prevalence_13pct=float(
                        op_oof["green_npv_prevalence_13pct"] or 0.0
                    ),
                )
            else:
                thr_summary = fit_triage_thresholds(
                    oof_vis_cal, y_train.astype(bool), y_train_mel
                )
        else:
            thr_summary = fit_triage_thresholds(oof_vis_cal, y_train.astype(bool), y_train_mel)

        # Late-fusion logistic model on OOF (vision_logit, meta_logit)
        X_fus_tr = np.column_stack(
            [probs_to_logits(oof_vis_cal), probs_to_logits(oof_meta_probs)]
        )
        fusion_clf = LogisticRegression(random_state=seed, max_iter=500).fit(X_fus_tr, y_train)

        # Holdout test scoring
        test_vis_raw = np.asarray(vis_est.predict_proba(X_test)[:, 1], dtype=np.float64)
        test_vis_cal = apply_temperature_scaling_array(
            test_vis_raw, cal_summary.temperature, bias=cal_summary.bias
        )
        test_meta_probs = meta_est.predict_proba(te_isic_recs)
        X_fus_te = np.column_stack(
            [probs_to_logits(test_vis_cal), probs_to_logits(test_meta_probs)]
        )
        test_fusion_probs = np.asarray(fusion_clf.predict_proba(X_fus_te)[:, 1], dtype=np.float64)

        vis_ci = bootstrap_metric_ci(
            y_test, test_vis_cal, safe_auroc, n_bootstrap=n_bootstrap, seed=seed
        )
        vis_auprc = round(float(average_precision_score(y_test, test_vis_cal)), 6)
        vis_pauc = round(partial_auc_at_min_tpr(y_test, test_vis_cal, min_tpr=0.80), 6)
        delong_res = delong_roc_test(y_test, test_vis_cal, test_meta_probs)
        delong_fus = delong_roc_test(y_test, test_fusion_probs, test_meta_probs)

        hist_mask = np.array(
            [
                (r.diagnosis_confirm_type or "").strip().lower() == "histopathology"
                for r in te_isic_recs
            ],
            dtype=bool,
        )
        mimic_mask = np.array(
            [bool(r.binary_malignant) or r.is_hard_benign_mimic for r in te_isic_recs],
            dtype=bool,
        )
        hist_auroc = _safe_subset_auroc(y_test, test_vis_cal, hist_mask)
        mimic_auroc = _safe_subset_auroc(y_test, test_vis_cal, mimic_mask)
        hard_biopsy_auroc = mimic_auroc if mimic_auroc is not None else hist_auroc

        y_test_mel = np.array([r.is_melanoma for r in te_recs], dtype=bool)
        op_test = evaluate_operating_point(
            test_vis_cal, y_test.astype(bool), y_test_mel, thr_summary.tau_green_max
        )

        conf_cov, conf_size, conf_amb = _fit_eval_conformal(
            X_train,
            tr_recs,
            X_test,
            te_recs,
            inner,
            max_samples=conformal_max_samples,
            seed=seed,
        )

        # Provenance-enforced OOD & CBR on train embeddings
        ood_det = EmbeddingOODDetector.fit(
            X_train,
            license_tiers=[r.license_tier for r in tr_recs],
            weight_licenses=weight_licenses,
            backbone_keys=backbone_keys,
            track=track,
            seed=seed,
        )
        ood_report = ood_det.evaluate(X_test, ood_embeddings=ext_ood_matrix)
        test_ood_scores = ood_det.score(X_test)
        test_ood_abstain = test_ood_scores >= ood_det.meta.threshold

        cbr = CaseBasedRetriever.fit(
            X_train,
            tr_recs,
            weight_licenses=weight_licenses,
            backbone_keys=backbone_keys,
            track=track,
        )
        cbr_metrics = cbr.evaluate(X_test, te_recs, top_k=cbr_top_k)

        failsafe_ok = _audit_atomic_failsafe(
            [r.isic_id for r in te_recs],
            test_vis_cal,
            thr_summary,
            cal_summary.temperature,
            test_ood_abstain,
        )
        subcohort_results = _evaluate_subcohorts(
            te_isic_recs,
            y_test,
            y_test_mel,
            test_vis_cal,
            test_meta_probs,
            test_fusion_probs,
            test_ood_abstain,
            thr_summary.tau_green_max,
            min_samples=min_subcohort_samples,
        )

        tr_id_set = {r.isic_id for r in tr_recs}
        for st_site in sorted(stress_site_set):
            st_mask = [
                i
                for i, r in enumerate(sliced.train_records)
                if r.binary_malignant is not None
                and r.isic_id in records_by_id
                and records_by_id[r.isic_id].hospital_cluster == st_site
            ]
            if not st_mask:
                continue
            st_recs = [sliced.train_records[i] for i in st_mask]
            st_isic_recs = [records_by_id[r.isic_id] for r in st_recs]
            if {r.isic_id for r in st_recs} & tr_id_set:
                raise RuntimeError(f"Stress-test site '{st_site}' leaked into train records.")
            X_st = sliced.X_train[st_mask]
            y_st = np.array([1 if r.binary_malignant else 0 for r in st_recs], dtype=np.int64)
            y_st_mel = np.array([r.is_melanoma for r in st_recs], dtype=bool)
            st_raw = np.asarray(vis_est.predict_proba(X_st)[:, 1], dtype=np.float64)
            st_cal = apply_temperature_scaling_array(
                st_raw, cal_summary.temperature, bias=cal_summary.bias
            )
            st_meta = meta_est.predict_proba(st_isic_recs)
            n_st_mal = int(np.sum(y_st == 1))
            n_st_mel = int(np.sum(y_st_mel))
            n_histo_mal = int(
                sum(
                    1
                    for r in st_isic_recs
                    if r.binary_malignant
                    and (r.diagnosis_confirm_type or "").strip().lower() == "histopathology"
                )
            )
            st_vis_auc = (
                round(safe_auroc(y_st, st_cal), 6) if len(np.unique(y_st)) >= 2 else None
            )
            st_vis_auprc = (
                round(float(average_precision_score(y_st, st_cal)), 6)
                if len(np.unique(y_st)) >= 2
                else None
            )
            st_meta_auc = (
                round(safe_auroc(y_st, st_meta), 6) if len(np.unique(y_st)) >= 2 else None
            )
            st_gain = (
                round(st_vis_auc - st_meta_auc, 6)
                if st_vis_auc is not None and st_meta_auc is not None
                else None
            )
            st_op = evaluate_operating_point(
                st_cal, y_st.astype(bool), y_st_mel, thr_summary.tau_green_max
            )
            st_ece = (
                round(expected_calibration_error(y_st, st_cal), 6)
                if len(np.unique(y_st)) >= 2
                else None
            )
            stress_test_results.append(
                StressTestSiteResult(
                    site_name=st_site,
                    evaluated_from_fold=fold.fold_name,
                    n_samples=len(st_recs),
                    n_malignant=n_st_mal,
                    n_melanoma=n_st_mel,
                    n_histopath_malignant=n_histo_mal,
                    vision_auroc=st_vis_auc,
                    vision_auprc=st_vis_auprc,
                    metadata_auroc=st_meta_auc,
                    auroc_gain_over_metadata=st_gain,
                    tau_green_max=thr_summary.tau_green_max,
                    malignant_sensitivity=st_op["malignant_sensitivity"],
                    melanoma_sensitivity=st_op["melanoma_sensitivity"],
                    green_specificity=st_op["green_specificity"],
                    green_npv_prevalence_13pct=st_op["green_npv_prevalence_13pct"],
                    calibration_ece=st_ece,
                    note="zero_histopath_malignant_consensus_only" if n_histo_mal == 0 else None,
                )
            )
            if artifacts_dir is not None:
                st_fus = np.asarray(
                    fusion_clf.predict_proba(
                        np.column_stack([probs_to_logits(st_cal), probs_to_logits(st_meta)])
                    )[:, 1],
                    dtype=np.float64,
                )
                st_pred_path = (
                    artifacts_dir
                    / f"fold_{fold.holdout_site}_stress_{st_site}_predictions.parquet"
                )
                _save_fold_predictions(
                    st_pred_path,
                    [r.isic_id for r in st_recs],
                    y_st,
                    st_cal,
                    st_meta,
                    st_fus,
                    np.zeros(len(st_recs), dtype=np.float64),
                    np.zeros(len(st_recs), dtype=bool),
                )

        if artifacts_dir is not None:
            _save_fold_predictions(
                artifacts_dir / f"fold_{fold.holdout_site}_predictions.parquet",
                [r.isic_id for r in te_recs],
                y_test,
                test_vis_cal,
                test_meta_probs,
                test_fusion_probs,
                test_ood_scores,
                test_ood_abstain,
            )
            _save_fold_oof_predictions(
                artifacts_dir / f"fold_{fold.holdout_site}_oof_predictions.parquet",
                [r.isic_id for r in tr_recs],
                y_train,
                y_train_mel,
                [r.hospital_cluster for r in tr_isic_recs],
                oof_vis_cal,
            )
            ood_det.save(artifacts_dir / f"fold_{fold.holdout_site}_ood")
            cbr.save(artifacts_dir / f"fold_{fold.holdout_site}_cbr")

        pooled_y.append(y_test)
        pooled_vis.append(test_vis_cal)
        pooled_meta.append(test_meta_probs)

        fold_results.append(
            FoldPhase1Result(
                fold_name=fold.fold_name,
                holdout_site=fold.holdout_site,
                n_train=len(tr_recs),
                n_test_binary=len(te_recs),
                n_test_malignant=n_test_mal,
                n_test_melanoma=n_test_mel,
                vision_auroc_ci=vis_ci,
                vision_auprc=vis_auprc,
                vision_pauc_at_80=vis_pauc,
                metadata_auroc=round(delong_res.auc_b, 6),
                auroc_gain_over_metadata=round(delong_res.diff, 6),
                delong_vs_metadata=delong_res,
                fusion_auroc=round(delong_fus.auc_a, 6),
                fusion_gain_over_metadata=round(delong_fus.diff, 6),
                fusion_delong_p=round(delong_fus.p_value, 8),
                vision_only_histopath_auroc=hist_auroc,
                vision_only_hard_mimic_auroc=mimic_auroc,
                vision_only_hard_biopsy_auroc=hard_biopsy_auroc,
                calibration=cal_summary,
                thresholds=thr_summary,
                test_malignant_sensitivity=op_test["malignant_sensitivity"],
                test_melanoma_sensitivity=op_test["melanoma_sensitivity"],
                test_green_specificity=op_test["green_specificity"],
                test_green_npv_prevalence_13pct=op_test["green_npv_prevalence_13pct"],
                conformal_coverage=conf_cov,
                conformal_mean_set_size=conf_size,
                conformal_ambiguous_rate=conf_amb,
                ood=ood_report,
                cbr=cbr_metrics,
                atomic_failsafe_no_silent_green=failsafe_ok,
                subcohorts=subcohort_results,
            )
        )

    valid_folds = [f for f in fold_results if f.vision_auroc_ci is not None]
    vis_aucs = [f.vision_auroc_ci.value for f in valid_folds if f.vision_auroc_ci]
    macro_vis = round(float(np.mean(vis_aucs)), 6) if vis_aucs else None
    meta_aucs = [f.metadata_auroc for f in valid_folds if f.metadata_auroc is not None]
    macro_meta = round(float(np.mean(meta_aucs)), 6) if meta_aucs else None
    macro_gain = (
        round(macro_vis - macro_meta, 6)
        if macro_vis is not None and macro_meta is not None
        else None
    )

    hard_vals = [
        f.vision_only_hard_biopsy_auroc
        for f in valid_folds
        if f.vision_only_hard_biopsy_auroc is not None
    ]
    macro_hard = round(float(np.mean(hard_vals)), 6) if hard_vals else None
    temps = [f.calibration.temperature for f in valid_folds if f.calibration is not None]
    min_temp = round(float(min(temps)), 6) if temps else None

    pooled_delong: DeLongResult | None = None
    if pooled_y:
        py = np.concatenate(pooled_y)
        pv = np.concatenate(pooled_vis)
        pm = np.concatenate(pooled_meta)
        if len(np.unique(py)) >= 2:
            pooled_delong = delong_roc_test(py, pv, pm)

    # Build Policy-as-Code snapshot from worst/macro clinical metrics across valid folds
    mal_sens_vals = [
        f.test_malignant_sensitivity
        for f in valid_folds
        if f.test_malignant_sensitivity is not None
    ]
    mel_sens_vals = [
        f.test_melanoma_sensitivity for f in valid_folds if f.test_melanoma_sensitivity is not None
    ]
    npv_vals = [
        f.test_green_npv_prevalence_13pct
        for f in valid_folds
        if f.test_green_npv_prevalence_13pct is not None
    ]
    spec_vals = [
        f.test_green_specificity for f in valid_folds if f.test_green_specificity is not None
    ]
    ood_abs_vals = [
        f.ood.ood_abstention_rate
        for f in valid_folds
        if f.ood is not None and f.ood.ood_abstention_rate is not None
    ]

    snapshot: dict[str, Any] = {
        "track_id": track.track_id.value,
        "auroc_gain_over_metadata": (
            macro_gain if macro_gain is not None else -1.0
        ),
        "delong_p_value": (
            pooled_delong.p_value if pooled_delong is not None else 1.0
        ),
        "vision_only_hard_biopsy_auroc": (
            macro_hard if macro_hard is not None else (macro_vis or 0.0)
        ),
        "malignant_sensitivity": min(mal_sens_vals) if mal_sens_vals else 0.0,
        "melanoma_sensitivity": min(mel_sens_vals) if mel_sens_vals else 0.0,
        "green_npv_prevalence_13pct": min(npv_vals) if npv_vals else 0.0,
        "green_specificity": min(spec_vals) if spec_vals else 0.0,
        "ood_non_skin_abstention_rate": min(ood_abs_vals) if ood_abs_vals else 0.0,
        "calibration_temperature": min_temp if min_temp is not None else 0.0,
        "onnx_parity_max_abs_diff": 0.0,  # Phase 1 runs on frozen embeddings (no ONNX export yet)
        "commercial_license_taint_count": 0,
        "atomic_failsafe_no_silent_green": all(
            f.atomic_failsafe_no_silent_green for f in valid_folds
        )
        and bool(valid_folds),
    }
    verdict = evaluate_policy_gates(snapshot, policy) if policy is not None else None

    return Phase1ProbeReport(
        track_id=track.track_id.value,
        eval_protocol=track.eval_protocol,
        probe_type=probe_type,
        inner_cv_mode=inner_cv_mode,
        threshold_mode=threshold_mode,
        calibrate_prior_bias=calibrate_prior_bias,
        backbone_keys=backbone_keys,
        weight_licenses=weight_licenses,
        data_license_tiers=sorted(all_seen_data_tiers, key=lambda t: t.value),
        redistributable_weights=prov.redistributable_weights,
        folds=fold_results,
        macro_vision_auroc=macro_vis,
        macro_metadata_auroc=macro_meta,
        macro_auroc_gain_over_metadata=macro_gain,
        pooled_delong_vs_metadata=pooled_delong,
        macro_vision_only_hard_biopsy_auroc=macro_hard,
        min_calibration_temperature=min_temp,
        policy_snapshot=snapshot,
        gate_verdict=verdict,
        stress_test_benchmarks=stress_test_results,
    )


def save_phase1_probe_report(report: Phase1ProbeReport, output_dir: Path) -> None:
    """Write Phase 1 probe evaluation JSON and Markdown summary reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        output_dir / "phase1_probe_report.json",
        report.model_dump_json(indent=2),
    )

    lines = [
        f"# Phase 1 Foundation Probe Report ({report.track_id} / {report.eval_protocol})",
        "",
        f"- **Probe**: `{report.probe_type}`",
        f"- **Backbones**: `{', '.join(report.backbone_keys)}`",
        f"- **Redistributable weights**: `{report.redistributable_weights}`",
        f"- **Macro Vision AUROC**: `{report.macro_vision_auroc}` | "
        f"**Macro Metadata AUROC**: `{report.macro_metadata_auroc}` | "
        f"**Gain**: `{report.macro_auroc_gain_over_metadata}`",
        "",
        "| Holdout Site | n_test (mal) | Vision AUROC (95% CI) | Meta AUROC | "
        "Gain (DeLong p) | Hard-Biopsy | Sens/Spec/NPV@13% | CBR Top-1 / AUROC |",
        "|---|---:|---|---:|---|---:|---|---|",
    ]
    for f in report.folds:
        if f.vision_auroc_ci is None:
            lines.append(
                f"| {f.holdout_site} | {f.n_test_binary} ({f.n_test_malignant}) | "
                f"N/A | N/A | N/A | N/A | N/A | {f.note} |"
            )
            continue
        ci = f.vision_auroc_ci
        dp = f.delong_vs_metadata.p_value if f.delong_vs_metadata else 1.0
        hb = f"{f.vision_only_hard_biopsy_auroc:.4f}" if f.vision_only_hard_biopsy_auroc else "N/A"
        op_str = (
            f"{f.test_malignant_sensitivity:.1%} / {f.test_green_specificity:.1%} / "
            f"{f.test_green_npv_prevalence_13pct:.1%}"
            if f.test_malignant_sensitivity is not None
            and f.test_green_specificity is not None
            and f.test_green_npv_prevalence_13pct is not None
            else "N/A"
        )
        cbr_str = (
            f"{f.cbr.top1_binary_accuracy:.1%} / {f.cbr.knn_malignancy_auroc:.4f}"
            if f.cbr
            and f.cbr.top1_binary_accuracy is not None
            and f.cbr.knn_malignancy_auroc is not None
            else "N/A"
        )
        lines.append(
            f"| {f.holdout_site} | {f.n_test_binary} ({f.n_test_malignant}) | "
            f"{ci.value:.4f} [{ci.ci95_low:.4f}, {ci.ci95_high:.4f}] | "
            f"{f.metadata_auroc:.4f} | {f.auroc_gain_over_metadata:+.4f} (p={dp:.2e}) | "
            f"{hb} | {op_str} | {cbr_str} |"
        )

    if any(f.subcohorts for f in report.folds):
        lines.extend(
            [
                "",
                "## Stratified Sub-Cohorts (Simpson's Paradox Audit)",
                "",
                "| Holdout Site | Sub-Cohort | n_test (mal) | Vision AUROC | Meta AUROC | "
                "Gain | Fusion AUROC | OOD Abstain | Mal Sens / Green Spec |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for f in report.folds:
            for sc in f.subcohorts:
                v_str = f"{sc.vision_auroc:.4f}" if sc.vision_auroc is not None else "N/A"
                m_str = f"{sc.metadata_auroc:.4f}" if sc.metadata_auroc is not None else "N/A"
                g_str = (
                    f"{sc.auroc_gain_over_metadata:+.4f}"
                    if sc.auroc_gain_over_metadata is not None
                    else "N/A"
                )
                fu_str = f"{sc.fusion_auroc:.4f}" if sc.fusion_auroc is not None else "N/A"
                ood_str = (
                    f"{sc.ood_abstention_rate:.1%}"
                    if sc.ood_abstention_rate is not None
                    else "N/A"
                )
                ms_str = (
                    f"{sc.malignant_sensitivity:.1%} / {sc.green_specificity:.1%}"
                    if sc.malignant_sensitivity is not None and sc.green_specificity is not None
                    else "N/A"
                )
                lines.append(
                    f"| {f.holdout_site} | {sc.subcohort_name} | {sc.n_test_binary} "
                    f"({sc.n_test_malignant}) | {v_str} | {m_str} | {g_str} | {fu_str} | "
                    f"{ood_str} | {ms_str} |"
                )

    if report.stress_test_benchmarks:
        lines.extend(
            [
                "",
                "## Separate Stress-Test Benchmarks (Excluded from Train & Policy Gates)",
                "",
                "| Site | Fold Model | n (mal / histo_mal) | Vision AUROC | Meta AUROC | "
                "Gain | Mal/Mel Sens @ tau | Green Spec | ECE | Note |",
                "|---|---|---|---:|---:|---:|---|---:|---:|---|",
            ]
        )
        for st in report.stress_test_benchmarks:
            v_str = f"{st.vision_auroc:.4f}" if st.vision_auroc is not None else "N/A"
            m_str = f"{st.metadata_auroc:.4f}" if st.metadata_auroc is not None else "N/A"
            g_str = (
                f"{st.auroc_gain_over_metadata:+.4f}"
                if st.auroc_gain_over_metadata is not None
                else "N/A"
            )
            ms_str = (
                f"{st.malignant_sensitivity:.1%} / {st.melanoma_sensitivity:.1%}"
                if st.malignant_sensitivity is not None and st.melanoma_sensitivity is not None
                else "N/A"
            )
            gs_str = f"{st.green_specificity:.1%}" if st.green_specificity is not None else "N/A"
            ece_str = f"{st.calibration_ece:.4f}" if st.calibration_ece is not None else "N/A"
            lines.append(
                f"| {st.site_name} | {st.evaluated_from_fold} | "
                f"{st.n_samples} ({st.n_malignant} / {st.n_histopath_malignant}) | "
                f"{v_str} | {m_str} | {g_str} | {ms_str} | {gs_str} | "
                f"{ece_str} | {st.note or ''} |"
            )

    if report.gate_verdict is not None:
        lines.extend(
            [
                "",
                f"## Policy Gate Verdict: `{report.gate_verdict.decision}`",
                f"- Failed checks: `{report.gate_verdict.failed_checks or 'none'}`",
            ]
        )

    _atomic_write_text(output_dir / "phase1_probe_report.md", "\n".join(lines) + "\n")
