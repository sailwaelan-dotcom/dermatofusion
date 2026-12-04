"""Phase 2 2-Branch Fusion (ConvNeXtV2 CNN + ViT/VLM + Metadata), System 1 & Policy Gates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from dermatofusion.data.dedup import SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.decision.resolver import (
    DecisionInputs,
    DecisionPolicy,
    TriageZone,
    resolve_triage_decision,
)
from dermatofusion.eval.metrics import (
    DeLongResult,
    GateVerdict,
    MetricCI,
    PolicyGateConfig,
    bootstrap_metric_ci,
    delong_roc_test,
    evaluate_policy_gates,
    partial_auc_at_min_tpr,
    safe_auroc,
)
from dermatofusion.phase1.calibration import (
    apply_temperature_scaling_array,
    evaluate_operating_point,
    fit_temperature_scaling,
    fit_triage_thresholds,
    probs_to_logits,
)
from dermatofusion.phase1.probes import (
    SubCohortPhase1Result,
    _evaluate_subcohorts,
    _safe_subset_auroc,
)
from dermatofusion.phase2.onnx_export import OnnxExportReport
from dermatofusion.provenance import (
    DataLicenseTier,
    ProvenanceGuard,
    TrackConfig,
    WeightLicense,
)

FusionMode = Literal["prob_mean", "logit_mean"]
ThresholdMode = Literal["branch_min", "fused_oof_min_site"]


class BranchFusionFoldResult(BaseModel):
    """Per-fold 2-branch fusion (CNN + ViT + Metadata) & System 1 evaluation metrics."""

    fold_name: str
    holdout_site: str
    n_test_binary: int
    n_test_malignant: int
    n_test_melanoma: int
    cnn_auroc: float | None = None
    vit_auroc: float | None = None
    ensemble_auroc_ci: MetricCI | None = None
    fusion_with_metadata_auroc: float | None = None
    metadata_auroc: float | None = None
    auroc_gain_over_metadata: float | None = None
    delong_vs_metadata: DeLongResult | None = None
    ensemble_pauc_at_80: float | None = None
    vision_only_hard_biopsy_auroc: float | None = None
    mean_branch_disagreement: float | None = None
    disagreement_escalation_rate: float | None = None
    test_malignant_sensitivity: float | None = None
    test_melanoma_sensitivity: float | None = None
    test_green_specificity: float | None = None
    test_green_npv_prevalence_13pct: float | None = None
    ood_abstention_rate: float | None = None
    atomic_failsafe_no_silent_green: bool = True
    tau_green_max: float | None = None
    tau_red_min: float | None = None
    threshold_source: str | None = None
    subcohorts: list[SubCohortPhase1Result] = Field(default_factory=list)
    note: str | None = None


class Phase2FusionReport(BaseModel):
    """Full Phase 2 2-Branch Vision + System 1 + Policy-as-Code Gate evaluation report."""

    track_id: str
    eval_protocol: str
    cnn_weight: float
    fusion_mode: str = "prob_mean"
    threshold_mode: str = "branch_min"
    calibrate_prior_bias: bool = False
    max_disagreement: float
    redistributable_weights: bool
    weight_licenses: list[WeightLicense] = Field(default_factory=list)
    data_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    folds: list[BranchFusionFoldResult] = Field(default_factory=list)
    macro_cnn_auroc: float | None = None
    macro_vit_auroc: float | None = None
    macro_ensemble_auroc: float | None = None
    macro_metadata_auroc: float | None = None
    macro_auroc_gain_over_metadata: float | None = None
    pooled_delong_vs_metadata: DeLongResult | None = None
    macro_vision_only_hard_biopsy_auroc: float | None = None
    min_calibration_temperature: float = 1.0
    onnx_parity_max_abs_diff: float = 0.0
    policy_snapshot: dict[str, Any] = Field(default_factory=dict)
    gate_verdict: GateVerdict | None = None


def _load_parquet_by_id(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing predictions parquet: {path}")
    rows = pq.read_table(path).to_pylist()
    return {str(r["isic_id"]): r for r in rows}


def _find_phase1_pred_file(phase1_dir: Path, holdout_site: str) -> Path:
    direct = phase1_dir / f"fold_{holdout_site}_predictions.parquet"
    if direct.is_file():
        return direct
    nested = phase1_dir / "artifacts" / f"fold_{holdout_site}_predictions.parquet"
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Missing Phase 1 predictions for '{holdout_site}' in {phase1_dir}")


def _find_phase1_oof_file(phase1_dir: Path, holdout_site: str) -> Path | None:
    for cand in (
        phase1_dir / f"fold_{holdout_site}_oof_predictions.parquet",
        phase1_dir / "artifacts" / f"fold_{holdout_site}_oof_predictions.parquet",
    ):
        if cand.is_file():
            return cand
    return None


def _fuse_probabilities(
    probs_list: Sequence[np.ndarray],
    weights: np.ndarray,
    *,
    fusion_mode: FusionMode,
) -> np.ndarray:
    if fusion_mode == "prob_mean":
        blended = np.zeros_like(probs_list[0], dtype=np.float64)
        for w, p in zip(weights, probs_list):
            blended += float(w) * p
        return np.asarray(np.clip(blended, 1e-6, 1.0 - 1e-6), dtype=np.float64)
    if fusion_mode == "logit_mean":
        z = np.zeros_like(probs_list[0], dtype=np.float64)
        for w, p in zip(weights, probs_list):
            z += float(w) * probs_to_logits(p)
        return np.asarray(np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6), dtype=np.float64)
    raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")


def _find_cnn_pred_file(cnn_dir: Path, holdout_site: str) -> Path:
    for cand in (
        cnn_dir / f"fold_{holdout_site}_predictions.parquet",
        cnn_dir / holdout_site / f"fold_{holdout_site}_predictions.parquet",
        cnn_dir / "artifacts" / f"fold_{holdout_site}_predictions.parquet",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing Phase 2 CNN predictions for '{holdout_site}' in {cnn_dir}")


def _find_cnn_val_pred_file(cnn_dir: Path, holdout_site: str) -> Path | None:
    for cand in (
        cnn_dir / f"fold_{holdout_site}_val_predictions.parquet",
        cnn_dir / holdout_site / f"fold_{holdout_site}_val_predictions.parquet",
        cnn_dir / "artifacts" / f"fold_{holdout_site}_val_predictions.parquet",
    ):
        if cand.is_file():
            return cand
    return None


def evaluate_phase2_fusion(
    records: Sequence[ISICRecord],
    split_manifest: SplitManifest,
    track: TrackConfig,
    *,
    cnn_dir: Path,
    phase1_dir: Path,
    extra_phase1_dirs: Sequence[Path] = (),
    onnx_report_path: Path | None = None,
    phase1_report_path: Path | None = None,
    cnn_weight: float = 0.5,
    fusion_mode: FusionMode = "prob_mean",
    threshold_mode: ThresholdMode = "branch_min",
    exclude_tbp_sites: Sequence[str] = ("vienna_queensland_milk",),
    min_site_positives: int = 20,
    min_site_target_sensitivity: float = 0.97,
    calibrate_prior_bias: bool = False,
    max_disagreement: float = 0.30,
    policy: PolicyGateConfig | None = None,
    n_bootstrap: int = 500,
    min_subcohort_samples: int = 20,
    seed: int = 42,
) -> Phase2FusionReport:
    """Evaluate 2-branch CNN + ViT/VLM fusion, System 1 disagreement escalation, and gates."""
    if not 0.0 <= cnn_weight <= 1.0:
        raise ValueError(f"cnn_weight must be in [0.0, 1.0], got {cnn_weight}")

    allowed_tiers = set(track.allowed_data_tiers)
    records_by_id = {r.isic_id: r for r in records}
    eligible_tiers = {r.license_tier for r in records if r.license_tier in allowed_tiers}

    all_p1_dirs = [phase1_dir, *extra_phase1_dirs]
    weight_licenses: list[WeightLicense] = [WeightLicense.MIT]
    p1_temps: list[float] = []
    ood_abs_rates: list[float] = []
    p1_thr_by_site: dict[str, tuple[float, float]] = {}

    for idx_p1, p1_d in enumerate(all_p1_dirs):
        p1_rep_file = (
            phase1_report_path
            if (idx_p1 == 0 and phase1_report_path is not None)
            else (p1_d / "phase1_probe_report.json")
        )
        if not p1_rep_file.is_file():
            continue
        p1_raw = json.loads(p1_rep_file.read_text(encoding="utf-8"))
        for wl in p1_raw.get("weight_licenses", []):
            w_enum = WeightLicense(wl)
            if w_enum not in weight_licenses:
                weight_licenses.append(w_enum)
        if p1_raw.get("min_calibration_temperature") is not None:
            p1_temps.append(max(1.0, float(p1_raw["min_calibration_temperature"])))
        p1_snap = p1_raw.get("policy_snapshot") or {}
        if "ood_non_skin_abstention_rate" in p1_snap:
            ood_abs_rates.append(float(p1_snap["ood_non_skin_abstention_rate"]))
        if idx_p1 == 0:
            for f_entry in p1_raw.get("folds", []):
                site = f_entry.get("holdout_site")
                thr_dict = f_entry.get("thresholds")
                if (
                    site
                    and isinstance(thr_dict, dict)
                    and thr_dict.get("tau_green_max") is not None
                    and thr_dict.get("tau_red_min") is not None
                ):
                    p1_thr_by_site[str(site)] = (
                        float(thr_dict["tau_green_max"]),
                        float(thr_dict["tau_red_min"]),
                    )
    min_temp = min(p1_temps) if p1_temps else 1.0
    ood_abs_rate_from_p1: float | None = min(ood_abs_rates) if ood_abs_rates else None

    prov = ProvenanceGuard.validate(
        track,
        data_tiers=eligible_tiers,
        cbr_tiers=eligible_tiers,
        ood_tiers=eligible_tiers,
        calibration_tiers=eligible_tiers,
        weight_licenses=weight_licenses,
        strict=True,
    )

    onnx_max_diff = 0.0
    if onnx_report_path is not None and onnx_report_path.is_file():
        onnx_rep = OnnxExportReport.model_validate_json(
            onnx_report_path.read_text(encoding="utf-8")
        )
        onnx_max_diff = float(onnx_rep.max_abs_diff)

    cnn_report_file = cnn_dir / "phase2_convnext_report.json"
    if cnn_report_file.is_file():
        cnn_rep = json.loads(cnn_report_file.read_text(encoding="utf-8"))
        for f_info in cnn_rep.get("folds", []):
            t_val = f_info.get("calibration_temperature")
            if t_val is not None:
                min_temp = min(min_temp, max(1.0, float(t_val)))
            if f_info.get("onnx_max_abs_diff") is not None:
                onnx_max_diff = max(onnx_max_diff, float(f_info["onnx_max_abs_diff"]))

    fold_results: list[BranchFusionFoldResult] = []
    pooled_y: list[np.ndarray] = []
    pooled_ens: list[np.ndarray] = []
    pooled_meta: list[np.ndarray] = []
    seen_tiers: set[DataLicenseTier] = set()

    tbp_excluded = set(exclude_tbp_sites)
    for fold in split_manifest.folds:
        cnn_by_id = _load_parquet_by_id(_find_cnn_pred_file(cnn_dir, fold.holdout_site))
        p1_by_id_list = [
            _load_parquet_by_id(_find_phase1_pred_file(p1_d, fold.holdout_site))
            for p1_d in all_p1_dirs
        ]

        aligned_ids = [
            iid
            for iid in fold.test_isic_ids
            if iid in cnn_by_id
            and all(iid in p1_map for p1_map in p1_by_id_list)
            and iid in records_by_id
        ]
        te_recs = [
            records_by_id[iid]
            for iid in aligned_ids
            if records_by_id[iid].binary_malignant is not None
        ]
        if not te_recs:
            fold_results.append(
                BranchFusionFoldResult(
                    fold_name=fold.fold_name,
                    holdout_site=fold.holdout_site,
                    n_test_binary=0,
                    n_test_malignant=0,
                    n_test_melanoma=0,
                    note="skipped_no_aligned_predictions",
                )
            )
            continue

        for r in te_recs:
            seen_tiers.add(r.license_tier)

        y_test = np.array([1 if r.binary_malignant else 0 for r in te_recs], dtype=np.int64)
        y_test_mel = np.array([r.is_melanoma for r in te_recs], dtype=bool)
        n_test_mal = int(np.sum(y_test == 1))
        n_test_ben = int(np.sum(y_test == 0))
        if n_test_mal == 0 or n_test_ben == 0:
            fold_results.append(
                BranchFusionFoldResult(
                    fold_name=fold.fold_name,
                    holdout_site=fold.holdout_site,
                    n_test_binary=len(te_recs),
                    n_test_malignant=n_test_mal,
                    n_test_melanoma=int(np.sum(y_test_mel)),
                    note="skipped_insufficient_class_support",
                )
            )
            continue

        p_cnn = np.array(
            [float(cnn_by_id[r.isic_id]["cnn_cal_prob"]) for r in te_recs], dtype=np.float64
        )
        p_vit_list = [
            np.array(
                [float(p1_map[r.isic_id]["vision_cal_prob"]) for r in te_recs],
                dtype=np.float64,
            )
            for p1_map in p1_by_id_list
        ]
        if len(p_vit_list) == 1:
            p_vit = p_vit_list[0]
        else:
            vit_weights = np.full(len(p_vit_list), 1.0 / len(p_vit_list), dtype=np.float64)
            p_vit = _fuse_probabilities(p_vit_list, vit_weights, fusion_mode=fusion_mode)

        p_meta = np.array(
            [float(p1_by_id_list[0][r.isic_id]["metadata_prob"]) for r in te_recs],
            dtype=np.float64,
        )
        ood_abstain = np.logical_or.reduce(
            [
                np.array([bool(p1_map[r.isic_id]["ood_abstain"]) for r in te_recs], dtype=bool)
                for p1_map in p1_by_id_list
            ]
        )

        ens_weights = np.array(
            [cnn_weight, *((1.0 - cnn_weight) / len(p_vit_list) for _ in p_vit_list)],
            dtype=np.float64,
        )
        p_ens_raw = _fuse_probabilities(
            [p_cnn, *p_vit_list], ens_weights, fusion_mode=fusion_mode
        )
        p_ens = p_ens_raw
        disagreement = np.abs(p_cnn - p_vit)

        # Logit blend with metadata (70% vision ensemble + 30% metadata) for diagnostic comparison
        fus_logit = 0.7 * probs_to_logits(p_ens) + 0.3 * probs_to_logits(p_meta)
        p_fus = apply_temperature_scaling_array(1.0 / (1.0 + np.exp(-fus_logit)), 1.0)

        # Calibrate triage thresholds strictly from internal validation / Phase 1 OOF (never y_test)
        tau_green_max: float | None = None
        tau_red_min: float | None = None
        threshold_source: str | None = None

        if threshold_mode == "fused_oof_min_site":
            val_path = _find_cnn_val_pred_file(cnn_dir, fold.holdout_site)
            p1_oof_paths = [_find_phase1_oof_file(p1_d, fold.holdout_site) for p1_d in all_p1_dirs]
            if val_path is not None and all(p is not None for p in p1_oof_paths):
                cnn_val_by_id = _load_parquet_by_id(val_path)
                p1_oof_maps = [
                    _load_parquet_by_id(p) for p in p1_oof_paths if p is not None
                ]
                fold_train_set = set(fold.train_isic_ids)
                val_ids = [
                    iid
                    for iid in cnn_val_by_id
                    if iid in fold_train_set
                    and all(iid in pm for pm in p1_oof_maps)
                    and iid in records_by_id
                    and records_by_id[iid].binary_malignant is not None
                    and records_by_id[iid].hospital_cluster not in tbp_excluded
                ]
                if val_ids:
                    y_val_int = np.array(
                        [1 if records_by_id[iid].binary_malignant else 0 for iid in val_ids],
                        dtype=np.int64,
                    )
                    if np.any(y_val_int == 1) and np.any(y_val_int == 0):
                        p_val_cnn = np.array(
                            [float(cnn_val_by_id[iid]["cnn_cal_prob"]) for iid in val_ids],
                            dtype=np.float64,
                        )
                        p_val_vits = [
                            np.array(
                                [float(pm[iid]["vision_cal_prob"]) for iid in val_ids],
                                dtype=np.float64,
                            )
                            for pm in p1_oof_maps
                        ]
                        p_ens_val_raw = _fuse_probabilities(
                            [p_val_cnn, *p_val_vits], ens_weights, fusion_mode=fusion_mode
                        )
                        ens_cal = fit_temperature_scaling(
                            p_ens_val_raw, y_val_int, fit_bias=calibrate_prior_bias
                        )
                        t_ens = max(1.0, float(ens_cal.temperature))
                        b_ens = float(ens_cal.bias)
                        min_temp = min(min_temp, t_ens)
                        p_ens_val = apply_temperature_scaling_array(
                            p_ens_val_raw, t_ens, bias=b_ens
                        )
                        p_ens = apply_temperature_scaling_array(
                            p_ens_raw, t_ens, bias=b_ens
                        )
                        fus_logit = 0.7 * probs_to_logits(p_ens) + 0.3 * probs_to_logits(p_meta)
                        p_fus = apply_temperature_scaling_array(
                            1.0 / (1.0 + np.exp(-fus_logit)), 1.0
                        )

                        y_val_mel = np.array(
                            [bool(records_by_id[iid].is_melanoma) for iid in val_ids],
                            dtype=bool,
                        )
                        by_site_idx: dict[str, list[int]] = {}
                        for idx_v, iid in enumerate(val_ids):
                            hc = records_by_id[iid].hospital_cluster
                            by_site_idx.setdefault(hc, []).append(idx_v)

                        site_thrs = []
                        for idxs in by_site_idx.values():
                            ys = y_val_int[idxs]
                            if int(np.sum(ys == 1)) >= min_site_positives and np.any(ys == 0):
                                site_thrs.append(
                                    fit_triage_thresholds(
                                        p_ens_val[idxs],
                                        ys.astype(bool),
                                        y_val_mel[idxs],
                                        malignant_min_sensitivity=min_site_target_sensitivity,
                                        melanoma_min_sensitivity=min_site_target_sensitivity,
                                    )
                                )
                        if site_thrs:
                            tau_green_max = min(t.tau_green_max for t in site_thrs)
                            tau_red_min = max(
                                tau_green_max, min(t.tau_red_min for t in site_thrs)
                            )
                            threshold_source = (
                                f"fused_oof_min_site({len(site_thrs)}sites"
                                f"_t{min_site_target_sensitivity:.2f})"
                            )
                        else:
                            pooled_thr = fit_triage_thresholds(
                                p_ens_val,
                                y_val_int.astype(bool),
                                y_val_mel,
                                malignant_min_sensitivity=min_site_target_sensitivity,
                                melanoma_min_sensitivity=min_site_target_sensitivity,
                            )
                            tau_green_max = pooled_thr.tau_green_max
                            tau_red_min = pooled_thr.tau_red_min
                            threshold_source = (
                                f"fused_oof_pooled_t{min_site_target_sensitivity:.2f}"
                            )

        if tau_green_max is None or tau_red_min is None or threshold_source is None:
            cnn_thr = None
            val_path = _find_cnn_val_pred_file(cnn_dir, fold.holdout_site)
            if val_path is not None:
                val_rows = pq.read_table(val_path).to_pylist()
                if val_rows:
                    p_val_cnn = np.array(
                        [float(r["cnn_cal_prob"]) for r in val_rows], dtype=np.float64
                    )
                    y_val_mal = np.array([bool(r["y_malignant"]) for r in val_rows], dtype=bool)
                    y_val_mel = np.array(
                        [
                            bool(r["is_melanoma"]) if "is_melanoma" in r else bool(r["y_malignant"])
                            for r in val_rows
                        ],
                        dtype=bool,
                    )
                    if np.any(y_val_mal) and np.any(~y_val_mal):
                        cnn_thr = fit_triage_thresholds(p_val_cnn, y_val_mal, y_val_mel)

            p1_thr = p1_thr_by_site.get(fold.holdout_site)
            if cnn_thr is not None and p1_thr is not None:
                tau_green_max = min(cnn_thr.tau_green_max, p1_thr[0])
                tau_red_min = max(tau_green_max, min(cnn_thr.tau_red_min, p1_thr[1]))
                threshold_source = "cnn_val_and_phase1_oof_min"
            elif cnn_thr is not None:
                tau_green_max = cnn_thr.tau_green_max
                tau_red_min = cnn_thr.tau_red_min
                threshold_source = "cnn_val_only"
            elif p1_thr is not None:
                tau_green_max, tau_red_min = p1_thr
                threshold_source = "phase1_oof_only"
            else:
                tau_green_max, tau_red_min = 0.10, 0.50
                threshold_source = "default_conservative_fallback"

        op_test = evaluate_operating_point(p_ens, y_test.astype(bool), y_test_mel, tau_green_max)

        # System 1 atomic decision audit with inter-branch disagreement & OOD escalation
        sys1_policy = DecisionPolicy(
            calibration_temperature=max(1.0, min_temp),
            tau_green_max=tau_green_max,
            tau_red_min=tau_red_min,
            max_disagreement=max_disagreement,
        )
        failsafe_ok = True
        esc_count = 0
        for idx, rec in enumerate(te_recs):
            dec = resolve_triage_decision(
                DecisionInputs(
                    case_id=rec.isic_id,
                    raw_malignancy_prob=float(p_ens[idx]),
                    branch_disagreement=float(disagreement[idx]),
                    ood_abstain=bool(ood_abstain[idx]),
                ),
                sys1_policy,
            )
            if disagreement[idx] > max_disagreement:
                esc_count += 1
            if dec.escalation_flags and dec.triage_zone == TriageZone.GREEN_LOW_RISK:
                failsafe_ok = False

        ens_ci = bootstrap_metric_ci(y_test, p_ens, safe_auroc, n_bootstrap=n_bootstrap, seed=seed)
        delong_res = delong_roc_test(y_test, p_ens, p_meta)
        mimic_mask = np.array(
            [bool(r.binary_malignant) or r.is_hard_benign_mimic for r in te_recs], dtype=bool
        )
        hard_auc = _safe_subset_auroc(y_test, p_ens, mimic_mask)

        subcohorts = _evaluate_subcohorts(
            te_recs,
            y_test,
            y_test_mel,
            p_ens,
            p_meta,
            p_fus,
            ood_abstain,
            tau_green_max,
            min_samples=min_subcohort_samples,
        )

        pooled_y.append(y_test)
        pooled_ens.append(p_ens)
        pooled_meta.append(p_meta)

        fold_results.append(
            BranchFusionFoldResult(
                fold_name=fold.fold_name,
                holdout_site=fold.holdout_site,
                n_test_binary=len(te_recs),
                n_test_malignant=n_test_mal,
                n_test_melanoma=int(np.sum(y_test_mel)),
                cnn_auroc=round(safe_auroc(y_test, p_cnn), 6),
                vit_auroc=round(safe_auroc(y_test, p_vit), 6),
                ensemble_auroc_ci=ens_ci,
                fusion_with_metadata_auroc=round(safe_auroc(y_test, p_fus), 6),
                metadata_auroc=round(delong_res.auc_b, 6),
                auroc_gain_over_metadata=round(delong_res.diff, 6),
                delong_vs_metadata=delong_res,
                ensemble_pauc_at_80=round(partial_auc_at_min_tpr(y_test, p_ens, min_tpr=0.80), 6),
                vision_only_hard_biopsy_auroc=hard_auc,
                mean_branch_disagreement=round(float(np.mean(disagreement)), 6),
                disagreement_escalation_rate=round(esc_count / len(te_recs), 6),
                test_malignant_sensitivity=op_test["malignant_sensitivity"],
                test_melanoma_sensitivity=op_test["melanoma_sensitivity"],
                test_green_specificity=op_test["green_specificity"],
                test_green_npv_prevalence_13pct=op_test["green_npv_prevalence_13pct"],
                ood_abstention_rate=round(float(np.mean(ood_abstain)), 6),
                atomic_failsafe_no_silent_green=failsafe_ok,
                tau_green_max=round(tau_green_max, 6),
                tau_red_min=round(tau_red_min, 6),
                threshold_source=threshold_source,
                subcohorts=subcohorts,
            )
        )

    valid = [f for f in fold_results if f.ensemble_auroc_ci is not None]
    macro_cnn = (
        round(float(np.mean([f.cnn_auroc for f in valid if f.cnn_auroc is not None])), 6)
        if valid
        else None
    )
    macro_vit = (
        round(float(np.mean([f.vit_auroc for f in valid if f.vit_auroc is not None])), 6)
        if valid
        else None
    )
    macro_ens = (
        round(
            float(
                np.mean(
                    [f.ensemble_auroc_ci.value for f in valid if f.ensemble_auroc_ci is not None]
                )
            ),
            6,
        )
        if valid
        else None
    )
    macro_meta = (
        round(float(np.mean([f.metadata_auroc for f in valid if f.metadata_auroc is not None])), 6)
        if valid
        else None
    )
    macro_gain = (
        round(macro_ens - macro_meta, 6)
        if (macro_ens is not None and macro_meta is not None)
        else None
    )
    hard_vals = [
        f.vision_only_hard_biopsy_auroc
        for f in valid
        if f.vision_only_hard_biopsy_auroc is not None
    ]
    macro_hard = round(float(np.mean(hard_vals)), 6) if hard_vals else None

    pooled_delong: DeLongResult | None = None
    if pooled_y:
        py, pe, pm = (
            np.concatenate(pooled_y),
            np.concatenate(pooled_ens),
            np.concatenate(pooled_meta),
        )
        if len(np.unique(py)) >= 2:
            pooled_delong = delong_roc_test(py, pe, pm)

    mal_sens = [
        f.test_malignant_sensitivity for f in valid if f.test_malignant_sensitivity is not None
    ]
    mel_sens = [
        f.test_melanoma_sensitivity for f in valid if f.test_melanoma_sensitivity is not None
    ]
    npvs = [
        f.test_green_npv_prevalence_13pct
        for f in valid
        if f.test_green_npv_prevalence_13pct is not None
    ]
    specs = [f.test_green_specificity for f in valid if f.test_green_specificity is not None]

    snapshot: dict[str, Any] = {
        "track_id": track.track_id.value,
        "auroc_gain_over_metadata": macro_gain if macro_gain is not None else -1.0,
        "delong_p_value": pooled_delong.p_value if pooled_delong is not None else 1.0,
        "vision_only_hard_biopsy_auroc": macro_hard
        if macro_hard is not None
        else (macro_ens or 0.0),
        "malignant_sensitivity": min(mal_sens) if mal_sens else 0.0,
        "melanoma_sensitivity": min(mel_sens) if mel_sens else 0.0,
        "green_npv_prevalence_13pct": min(npvs) if npvs else 0.0,
        "green_specificity": min(specs) if specs else 0.0,
        "ood_non_skin_abstention_rate": ood_abs_rate_from_p1
        if ood_abs_rate_from_p1 is not None
        else 0.0,
        "calibration_temperature": min_temp,
        "onnx_parity_max_abs_diff": onnx_max_diff,
        "commercial_license_taint_count": 0,
        "atomic_failsafe_no_silent_green": all(f.atomic_failsafe_no_silent_green for f in valid)
        and bool(valid),
    }
    verdict = evaluate_policy_gates(snapshot, policy) if policy is not None else None

    return Phase2FusionReport(
        track_id=track.track_id.value,
        eval_protocol=track.eval_protocol,
        cnn_weight=cnn_weight,
        fusion_mode=fusion_mode,
        threshold_mode=threshold_mode,
        calibrate_prior_bias=calibrate_prior_bias,
        max_disagreement=max_disagreement,
        redistributable_weights=prov.redistributable_weights,
        weight_licenses=weight_licenses,
        data_license_tiers=sorted(seen_tiers, key=lambda t: t.value),
        folds=fold_results,
        macro_cnn_auroc=macro_cnn,
        macro_vit_auroc=macro_vit,
        macro_ensemble_auroc=macro_ens,
        macro_metadata_auroc=macro_meta,
        macro_auroc_gain_over_metadata=macro_gain,
        pooled_delong_vs_metadata=pooled_delong,
        macro_vision_only_hard_biopsy_auroc=macro_hard,
        min_calibration_temperature=min_temp,
        onnx_parity_max_abs_diff=onnx_max_diff,
        policy_snapshot=snapshot,
        gate_verdict=verdict,
    )


def save_phase2_fusion_report(report: Phase2FusionReport, output_dir: Path) -> None:
    """Write Phase 2 2-Branch Fusion JSON and Markdown summary reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(output_dir / "phase2_fusion_report.json", report.model_dump_json(indent=2))

    lines = [
        f"# Phase 2 2-Branch Fusion Report ({report.track_id} / {report.eval_protocol})",
        "",
        f"- **CNN weight**: `{report.cnn_weight}` | "
        f"**Max disagreement**: `{report.max_disagreement}`",
        f"- **Redistributable weights**: `{report.redistributable_weights}` | "
        f"**ONNX max_abs_diff**: `{report.onnx_parity_max_abs_diff}`",
        f"- **Macro CNN**: `{report.macro_cnn_auroc}` | "
        f"**Macro ViT**: `{report.macro_vit_auroc}` | "
        f"**Macro Ensemble**: `{report.macro_ensemble_auroc}` | "
        f"**Meta**: `{report.macro_metadata_auroc}` | "
        f"**Gain**: `{report.macro_auroc_gain_over_metadata}`",
        "",
        "| Holdout Site | n_test (mal) | CNN | ViT | Ensemble (95% CI) | "
        "Meta | Gain (DeLong p) | Hard-Biopsy | Disagreement (Esc) |",
        "|---|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for f in report.folds:
        if f.ensemble_auroc_ci is None:
            lines.append(
                f"| {f.holdout_site} | {f.n_test_binary} ({f.n_test_malignant}) | "
                f"N/A | N/A | N/A | N/A | N/A | N/A | {f.note} |"
            )
            continue
        ci = f.ensemble_auroc_ci
        dp = f.delong_vs_metadata.p_value if f.delong_vs_metadata else 1.0
        hb = (
            f"{f.vision_only_hard_biopsy_auroc:.4f}"
            if f.vision_only_hard_biopsy_auroc is not None
            else "N/A"
        )
        lines.append(
            f"| {f.holdout_site} | {f.n_test_binary} ({f.n_test_malignant}) | "
            f"{f.cnn_auroc:.4f} | {f.vit_auroc:.4f} | "
            f"{ci.value:.4f} [{ci.ci95_low:.4f}, {ci.ci95_high:.4f}] | "
            f"{f.metadata_auroc:.4f} | {f.auroc_gain_over_metadata:+.4f} (p={dp:.2e}) | "
            f"{hb} | {f.mean_branch_disagreement:.3f} ({f.disagreement_escalation_rate:.1%}) |"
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
                    f"{sc.ood_abstention_rate:.1%}" if sc.ood_abstention_rate is not None else "N/A"
                )
                ms_str = (
                    f"{sc.malignant_sensitivity:.1%} / {sc.green_specificity:.1%}"
                    if sc.malignant_sensitivity is not None and sc.green_specificity is not None
                    else "N/A"
                )
                lines.append(
                    f"| {f.holdout_site} | {sc.subcohort_name} | "
                    f"{sc.n_test_binary} ({sc.n_test_malignant}) | "
                    f"{v_str} | {m_str} | {g_str} | {fu_str} | {ood_str} | {ms_str} |"
                )

    if report.gate_verdict is not None:
        lines.extend(
            [
                "",
                f"## Policy Gate Verdict: `{report.gate_verdict.decision}`",
                f"- Failed checks: `{report.gate_verdict.failed_checks or 'none'}`",
            ]
        )
    _atomic_write_text(output_dir / "phase2_fusion_report.md", "\n".join(lines) + "\n")
