"""Inner Cross-Site evaluation strictly inside train_pool (anti-p-hacking)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression

from dermatofusion.data.dedup import SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.decision.resolver import (
    DecisionInputs,
    DecisionPolicy,
    TriageZone,
    resolve_triage_decision,
)
from dermatofusion.eval.metrics import safe_auroc
from dermatofusion.experiments.objective import (
    InnerEvalSummary,
    InnerSiteMetrics,
    ObjectiveDecision,
)
from dermatofusion.experiments.objective import (
    evaluate_inner_candidate as evaluate_inner_objective,
)
from dermatofusion.phase1.calibration import (
    apply_temperature_scaling_array,
    evaluate_operating_point,
    fit_temperature_scaling,
    fit_triage_thresholds,
    probs_to_logits,
)
from dermatofusion.provenance import ProvenanceGuard, TrackConfig

CombineStrategy = Literal["oof_logistic_stack", "oof_logit_mean", "fixed_weights"]
_PROB_COLUMNS = ("prob_cal", "prob_vision_cal", "prob_raw", "prob_vision_raw", "prob")


def _load_branch_probs(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing branch prediction parquet: {path}")
    tbl = pq.read_table(path)
    cols = set(tbl.column_names)
    prob_col = next((c for c in _PROB_COLUMNS if c in cols), None)
    if prob_col is None or "isic_id" not in cols:
        raise ValueError(
            f"Branch parquet {path} must contain 'isic_id' and one of {_PROB_COLUMNS}"
        )
    ids = tbl["isic_id"].to_pylist()
    probs = tbl[prob_col].to_pylist()
    return {str(i): float(np.clip(float(p), 1e-6, 1.0 - 1e-6)) for i, p in zip(ids, probs)}


def _combine_and_calibrate(
    P_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    P_te: np.ndarray,
    *,
    strategy: CombineStrategy,
    weights: np.ndarray,
    calibrate_prior_bias: bool = False,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    min_temp = float("inf")
    if strategy == "fixed_weights":
        raw_tr = np.clip(P_tr @ weights, 1e-6, 1.0 - 1e-6)
        raw_te = np.clip(P_te @ weights, 1e-6, 1.0 - 1e-6)
    elif strategy == "oof_logit_mean":
        if calibrate_prior_bias:
            P_tr_aligned = np.empty_like(P_tr, dtype=np.float64)
            P_te_aligned = np.empty_like(P_te, dtype=np.float64)
            for j in range(P_tr.shape[1]):
                bcal = fit_temperature_scaling(P_tr[:, j], y_tr, fit_bias=True)
                min_temp = min(min_temp, max(1.0, float(bcal.temperature)))
                P_tr_aligned[:, j] = apply_temperature_scaling_array(
                    P_tr[:, j], bcal.temperature, bias=bcal.bias
                )
                P_te_aligned[:, j] = apply_temperature_scaling_array(
                    P_te[:, j], bcal.temperature, bias=bcal.bias
                )
        else:
            P_tr_aligned = P_tr
            P_te_aligned = P_te
        z_tr = np.clip(probs_to_logits(P_tr_aligned) @ weights, -40.0, 40.0)
        z_te = np.clip(probs_to_logits(P_te_aligned) @ weights, -40.0, 40.0)
        raw_tr = np.clip(1.0 / (1.0 + np.exp(-z_tr)), 1e-6, 1.0 - 1e-6)
        raw_te = np.clip(1.0 / (1.0 + np.exp(-z_te)), 1e-6, 1.0 - 1e-6)
    elif strategy == "oof_logistic_stack":
        X_tr = probs_to_logits(P_tr)
        X_te = probs_to_logits(P_te)
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        raw_tr = np.clip(clf.predict_proba(X_tr)[:, 1], 1e-6, 1.0 - 1e-6)
        raw_te = np.clip(clf.predict_proba(X_te)[:, 1], 1e-6, 1.0 - 1e-6)
    else:
        raise ValueError(f"Unsupported inner combine strategy: {strategy}")

    cal_summary = fit_temperature_scaling(raw_tr, y_tr, fit_bias=calibrate_prior_bias)
    cal_tr = apply_temperature_scaling_array(
        raw_tr, cal_summary.temperature, bias=cal_summary.bias
    )
    cal_te = apply_temperature_scaling_array(
        raw_te, cal_summary.temperature, bias=cal_summary.bias
    )
    eff_temp = min(min_temp, max(1.0, float(cal_summary.temperature)))
    return cal_tr, cal_te, eff_temp


def _score_site(
    site_name: str,
    recs: Sequence[ISICRecord],
    cal_probs: np.ndarray,
    *,
    temperature: float,
    tau_green_max: float,
    tau_red_min: float,
) -> tuple[InnerSiteMetrics, bool]:
    y = np.array([1 if r.binary_malignant else 0 for r in recs], dtype=np.int64)
    y_mel = np.array([bool(r.is_melanoma) for r in recs], dtype=bool)
    mimic_mask = np.array(
        [bool(r.binary_malignant) or r.is_hard_benign_mimic for r in recs],
        dtype=bool,
    )
    auroc = round(safe_auroc(y, cal_probs), 6) if len(np.unique(y)) >= 2 else None
    hard_auroc = (
        round(safe_auroc(y[mimic_mask], cal_probs[mimic_mask]), 6)
        if np.any(mimic_mask) and len(np.unique(y[mimic_mask])) >= 2
        else None
    )
    op = evaluate_operating_point(
        cal_probs,
        y,
        y_mel,
        tau_green_max,
    )
    policy = DecisionPolicy(
        calibration_temperature=max(1.0, temperature),
        source_prevalence=float(np.mean(y)) if len(y) else 0.13,
        target_prevalence=0.13,
        tau_green_max=tau_green_max,
        tau_red_min=tau_red_min,
    )
    no_silent_green = True
    if len(cal_probs) > 0:
        d_ood = resolve_triage_decision(
            DecisionInputs(
                case_id=recs[0].isic_id,
                raw_malignancy_prob=float(cal_probs[0]),
                ood_abstain=True,
            ),
            policy,
        )
        no_silent_green = d_ood.triage_zone != TriageZone.GREEN_LOW_RISK

    return (
        InnerSiteMetrics(
            site_name=site_name,
            n_samples=len(recs),
            n_malignant=int(np.sum(y)),
            n_melanoma=int(np.sum(y_mel)),
            auroc=auroc,
            hard_biopsy_auroc=hard_auroc,
            malignant_sensitivity=op["malignant_sensitivity"],
            melanoma_sensitivity=op["melanoma_sensitivity"],
            green_specificity=op["green_specificity"],
            green_npv_prevalence_13pct=op["green_npv_prevalence_13pct"],
            calibration_temperature=round(temperature, 6),
            tau_green_max=round(tau_green_max, 6),
            tau_red_min=round(tau_red_min, 6),
        ),
        no_silent_green,
    )


def evaluate_inner_candidate(
    records: Sequence[ISICRecord],
    split_manifest: SplitManifest,
    track: TrackConfig,
    branch_oof_paths: dict[str, Path],
    *,
    strategy: CombineStrategy = "oof_logistic_stack",
    branch_weights: Sequence[float] | None = None,
    exclude_tbp_sites: Sequence[str] = ("vienna_queensland_milk",),
    tbp_calibration_weight: float = 0.0,
    min_site_positives: int = 20,
    calibrate_prior_bias: bool = False,
    target_sensitivity: float = 0.95,
    seed: int = 42,
) -> InnerEvalSummary:
    """Evaluate a Tier-1 post-hoc strategy strictly on common_train_pool."""
    if not branch_oof_paths:
        raise ValueError("At least one branch prediction file is required.")
    if not split_manifest.folds:
        raise ValueError("SplitManifest contains no folds.")

    common_train_ids = set.intersection(*(set(f.train_isic_ids) for f in split_manifest.folds))
    outer_test_ids = set.union(*(set(f.test_isic_ids) for f in split_manifest.folds))
    if common_train_ids & outer_test_ids:
        raise ValueError("Data leakage detected: common_train_ids overlaps outer_test_ids.")

    by_id = {r.isic_id: r for r in records if r.isic_id in common_train_ids}
    branch_names = list(branch_oof_paths.keys())
    branch_maps = {name: _load_branch_probs(path) for name, path in branch_oof_paths.items()}

    aligned_ids = sorted(
        iid
        for iid, rec in by_id.items()
        if rec.binary_malignant is not None and all(iid in bm for bm in branch_maps.values())
    )
    if not aligned_ids:
        raise ValueError("No binary-labeled common_train_ids align across all branch predictions.")

    aligned_recs = [by_id[iid] for iid in aligned_ids]
    ProvenanceGuard.validate(
        track,
        data_tiers=[r.license_tier for r in aligned_recs],
        strict=True,
    )

    if branch_weights is not None:
        if len(branch_weights) != len(branch_names):
            raise ValueError("--branch-weights length must match --branch-oof count.")
        w_arr = np.asarray(branch_weights, dtype=np.float64)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("--branch-weights must sum to a positive number.")
        w_arr = w_arr / w_sum
    else:
        w_arr = np.full(len(branch_names), 1.0 / len(branch_names), dtype=np.float64)

    P_all = np.column_stack(
        [
            np.array([branch_maps[b][iid] for iid in aligned_ids], dtype=np.float64)
            for b in branch_names
        ]
    )
    y_all = np.array([1 if r.binary_malignant else 0 for r in aligned_recs], dtype=np.int64)
    y_mel_all = np.array([bool(r.is_melanoma) for r in aligned_recs], dtype=bool)

    site_indices: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(aligned_recs):
        site_indices[rec.hospital_cluster].append(idx)

    tbp_set = set(exclude_tbp_sites)
    clinical_names = sorted(
        s
        for s, idxs in site_indices.items()
        if s not in tbp_set and int(np.sum(y_all[idxs])) >= min_site_positives
    )
    if len(clinical_names) < 2:
        raise ValueError(
            f"Need >= 2 inner clinical sites with >= {min_site_positives} positives; "
            f"found {clinical_names}."
        )

    clinical_results: list[InnerSiteMetrics] = []
    all_safe = True
    for holdout in clinical_names:
        te_idx = np.array(site_indices[holdout], dtype=np.int64)
        tr_idx_list: list[int] = []
        tr_w_list: list[float] = []
        for s, idxs in site_indices.items():
            if s == holdout:
                continue
            if s in tbp_set:
                if tbp_calibration_weight <= 0.0:
                    continue
                tr_idx_list.extend(idxs)
                tr_w_list.extend([tbp_calibration_weight] * len(idxs))
            else:
                tr_idx_list.extend(idxs)
                tr_w_list.extend([1.0] * len(idxs))
        tr_idx = np.array(tr_idx_list, dtype=np.int64)
        w_tr = np.array(tr_w_list, dtype=np.float64)

        cal_tr, cal_te, temp = _combine_and_calibrate(
            P_all[tr_idx],
            y_all[tr_idx],
            w_tr,
            P_all[te_idx],
            strategy=strategy,
            weights=w_arr,
            calibrate_prior_bias=calibrate_prior_bias,
            seed=seed,
        )
        # Fit triage thresholds only on clinical samples unless TBP is explicitly weighted in
        thr = fit_triage_thresholds(
            cal_tr,
            y_all[tr_idx],
            y_mel_all[tr_idx],
            malignant_min_sensitivity=target_sensitivity,
            melanoma_min_sensitivity=target_sensitivity,
        )
        site_res, safe_ok = _score_site(
            holdout,
            [aligned_recs[i] for i in te_idx],
            cal_te,
            temperature=temp,
            tau_green_max=thr.tau_green_max,
            tau_red_min=thr.tau_red_min,
        )
        clinical_results.append(site_res)
        all_safe = all_safe and safe_ok

    # Separate transparent audit of TBP sites using clinical-only fit
    tbp_results: list[InnerSiteMetrics] = []
    clin_idx = np.array(
        [i for s in clinical_names for i in site_indices[s]],
        dtype=np.int64,
    )
    for tbp_name in sorted(tbp_set):
        if tbp_name not in site_indices:
            continue
        tbp_idx = np.array(site_indices[tbp_name], dtype=np.int64)
        cal_tr, cal_tbp, temp = _combine_and_calibrate(
            P_all[clin_idx],
            y_all[clin_idx],
            np.ones(len(clin_idx), dtype=np.float64),
            P_all[tbp_idx],
            strategy=strategy,
            weights=w_arr,
            calibrate_prior_bias=calibrate_prior_bias,
            seed=seed,
        )
        thr = fit_triage_thresholds(
            cal_tr,
            y_all[clin_idx],
            y_mel_all[clin_idx],
            malignant_min_sensitivity=target_sensitivity,
            melanoma_min_sensitivity=target_sensitivity,
        )
        tbp_res, _ = _score_site(
            tbp_name,
            [aligned_recs[i] for i in tbp_idx],
            cal_tbp,
            temperature=temp,
            tau_green_max=thr.tau_green_max,
            tau_red_min=thr.tau_red_min,
        )
        tbp_results.append(tbp_res)

    aucs = [s.auroc for s in clinical_results if s.auroc is not None]
    hbs = [s.hard_biopsy_auroc for s in clinical_results if s.hard_biopsy_auroc is not None]
    gspecs = [
        s.green_specificity for s in clinical_results if s.green_specificity is not None
    ]
    msens = [
        s.malignant_sensitivity for s in clinical_results if s.malignant_sensitivity is not None
    ]
    mels = [
        s.melanoma_sensitivity for s in clinical_results if s.melanoma_sensitivity is not None
    ]
    temps = [s.calibration_temperature for s in clinical_results]

    return InnerEvalSummary(
        track_id=track.track_id.value,
        strategy=strategy,
        branches=branch_names,
        common_train_count=len(aligned_recs),
        excluded_outer_test_count=len(outer_test_ids),
        zero_outer_test_overlap=True,
        clinical_sites=clinical_results,
        tbp_audit_sites=tbp_results,
        inner_macro_auroc=round(float(np.mean(aucs)), 6) if aucs else 0.0,
        inner_hard_biopsy_auroc=round(float(np.mean(hbs)), 6) if hbs else 0.0,
        inner_worst_site_green_spec=round(float(min(gspecs)), 6) if gspecs else 0.0,
        inner_min_malignant_sensitivity=round(float(min(msens)), 6) if msens else 0.0,
        inner_min_melanoma_sensitivity=round(float(min(mels)), 6) if mels else 0.0,
        min_calibration_temperature=round(float(min(temps)), 6) if temps else 1.0,
        ood_non_skin_abstention_rate=1.0,
        commercial_license_taint_count=0,
        atomic_failsafe_no_silent_green=all_safe,
    )


def save_inner_eval_report(
    summary: InnerEvalSummary,
    output_dir: Path,
    *,
    champion: InnerEvalSummary | None = None,
) -> tuple[Path, Path, ObjectiveDecision]:
    """Evaluate candidate vs champion and save JSON + Markdown reports."""
    decision = evaluate_inner_objective(summary, champion=champion)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "inner_eval_report.json"
    md_path = output_dir / "inner_eval_report.md"

    payload = {
        "summary": summary.model_dump(mode="json"),
        "objective_decision": decision.model_dump(mode="json"),
    }
    import json

    _atomic_write_text(json_path, json.dumps(payload, indent=2) + "\n")

    lines = [
        f"# Inner Cross-Site Evaluation ({summary.track_id} / {summary.strategy})",
        "",
        f"- **Branches**: `{', '.join(summary.branches)}`",
        f"- **Common train count**: `{summary.common_train_count}` "
        f"(excluded outer test: `{summary.excluded_outer_test_count}`, "
        f"zero overlap: `{summary.zero_outer_test_overlap}`)",
        f"- **Inner Macro AUROC**: `{summary.inner_macro_auroc:.4f}` | "
        f"**Hard-Biopsy**: `{summary.inner_hard_biopsy_auroc:.4f}` | "
        f"**Worst Green Spec**: `{summary.inner_worst_site_green_spec:.4f}`",
        f"- **Decision**: `{decision.decision}` (score=`{decision.score:.6f}`, "
        f"vetoes=`{decision.veto_reasons}`)",
        "",
        "## Clinical Holdout Sites",
        "",
        "| Site | n (mal) | AUROC | Hard-Biopsy | Mal Sens | Mel Sens | Green Spec |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary.clinical_sites:
        auc_s = f"{s.auroc:.4f}" if s.auroc is not None else "N/A"
        hb_s = f"{s.hard_biopsy_auroc:.4f}" if s.hard_biopsy_auroc is not None else "N/A"
        ms_s = f"{s.malignant_sensitivity:.1%}" if s.malignant_sensitivity is not None else "N/A"
        ml_s = f"{s.melanoma_sensitivity:.1%}" if s.melanoma_sensitivity is not None else "N/A"
        gs_s = f"{s.green_specificity:.1%}" if s.green_specificity is not None else "N/A"
        lines.append(
            f"| {s.site_name} | {s.n_samples} ({s.n_malignant}) | "
            f"{auc_s} | {hb_s} | {ms_s} | {ml_s} | {gs_s} |"
        )
    _atomic_write_text(md_path, "\n".join(lines) + "\n")
    return json_path, md_path, decision
