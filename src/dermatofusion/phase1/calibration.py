"""Phase 1 temperature calibration (T >= 1.0), conformal sets, and clinical threshold selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize, minimize_scalar

from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.decision.resolver import _MALIGNANT_CLASSES
from dermatofusion.eval.metrics import expected_calibration_error


class CalibrationSummary(BaseModel):
    """Logit temperature scaling summary with hard T >= 1.0 invariant."""

    temperature: float
    bias: float = 0.0
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    n_calibration: int


class TriageThresholdSummary(BaseModel):
    """OOF-selected clinical triage operating thresholds and metrics."""

    tau_green_max: float
    tau_red_min: float
    target_malignant_sensitivity: float
    target_melanoma_sensitivity: float
    oof_malignant_sensitivity: float
    oof_melanoma_sensitivity: float | None
    oof_green_specificity: float
    oof_green_npv_prevalence_13pct: float


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities in (0, 1) to numerically stable logits."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.asarray(np.log(p / (1.0 - p)), dtype=np.float64)


def apply_temperature_scaling_array(
    probs: np.ndarray,
    temperature: float,
    *,
    bias: float = 0.0,
) -> np.ndarray:
    """Apply logit temperature scaling (and optional prior bias) with hard T >= 1.0 guard."""
    if temperature < 1.0:
        raise ValueError("temperature must be >= 1.0")
    logits = probs_to_logits(probs) / float(temperature) + float(bias)
    logits = np.clip(logits, -40.0, 40.0)
    return np.asarray(1.0 / (1.0 + np.exp(-logits)), dtype=np.float64)


def fit_temperature_scaling(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    *,
    fit_bias: bool = False,
) -> CalibrationSummary:
    """Fit scalar temperature T >= 1.0 (and optional bias) minimizing binary NLL on OOF probs."""
    p = np.clip(np.asarray(oof_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=np.float64)
    logits = probs_to_logits(p)

    if not fit_bias:

        def _nll(temp: float) -> float:
            scaled = np.clip(logits / temp, -40.0, 40.0)
            q = np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

        res = minimize_scalar(_nll, bounds=(1.0, 10.0), method="bounded")
        temp = max(1.0, float(res.x))
        bias = 0.0
    elif len(np.unique(y)) < 2:
        temp = 1.0
        bias = 0.0
    else:

        def _nll_tb(params: np.ndarray) -> float:
            t_val = max(1.0, float(params[0]))
            b_val = float(params[1])
            scaled = np.clip(logits / t_val + b_val, -40.0, 40.0)
            q = np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))

        res_tb = minimize(
            _nll_tb,
            x0=np.array([1.2, 0.0], dtype=np.float64),
            bounds=[(1.0, 10.0), (-10.0, 10.0)],
            method="L-BFGS-B",
        )
        temp = max(1.0, float(res_tb.x[0]))
        bias = float(res_tb.x[1])

    cal = apply_temperature_scaling_array(p, temp, bias=bias)

    return CalibrationSummary(
        temperature=round(temp, 6),
        bias=round(bias, 6),
        ece_before=round(expected_calibration_error(y, p), 6),
        ece_after=round(expected_calibration_error(y, cal), 6),
        brier_before=round(float(np.mean((p - y) ** 2)), 6),
        brier_after=round(float(np.mean((cal - y) ** 2)), 6),
        n_calibration=len(y),
    )


def compute_prevalence_adjusted_npv(
    sensitivity: float,
    specificity: float,
    prevalence: float = 0.13,
) -> float:
    """Compute Bayes-adjusted Negative Predictive Value at target clinical prevalence."""
    tn_rate = specificity * (1.0 - prevalence)
    fn_rate = (1.0 - sensitivity) * prevalence
    denom = tn_rate + fn_rate
    if denom <= 0.0:
        return 0.0
    return float(tn_rate / denom)


def evaluate_operating_point(
    cal_probs: np.ndarray,
    y_malignant: np.ndarray,
    y_melanoma: np.ndarray | None,
    tau_green_max: float,
    *,
    prevalence_for_npv: float = 0.13,
) -> dict[str, float | None]:
    """Evaluate sensitivity, melanoma sensitivity, specificity, and NPV@13% at tau_green_max."""
    p = np.asarray(cal_probs, dtype=np.float64)
    y_mal = np.asarray(y_malignant, dtype=bool)
    pred_non_green = p >= tau_green_max

    n_mal = int(np.sum(y_mal))
    n_ben = int(np.sum(~y_mal))
    mal_sens = float(np.sum(pred_non_green & y_mal) / n_mal) if n_mal > 0 else 0.0
    green_spec = float(np.sum((~pred_non_green) & (~y_mal)) / n_ben) if n_ben > 0 else 0.0
    npv = compute_prevalence_adjusted_npv(mal_sens, green_spec, prevalence=prevalence_for_npv)

    mel_sens: float | None = None
    if y_melanoma is not None:
        y_mel = np.asarray(y_melanoma, dtype=bool)
        n_mel = int(np.sum(y_mel))
        if n_mel > 0:
            mel_sens = float(np.sum(pred_non_green & y_mel) / n_mel)

    return {
        "malignant_sensitivity": round(mal_sens, 6),
        "melanoma_sensitivity": round(mel_sens, 6) if mel_sens is not None else None,
        "green_specificity": round(green_spec, 6),
        "green_npv_prevalence_13pct": round(npv, 6),
    }


def fit_triage_thresholds(
    cal_probs: np.ndarray,
    y_malignant: np.ndarray,
    y_melanoma: np.ndarray | None = None,
    *,
    malignant_min_sensitivity: float = 0.95,
    melanoma_min_sensitivity: float = 0.95,
    target_red_specificity: float = 0.85,
    prevalence_for_npv: float = 0.13,
) -> TriageThresholdSummary:
    """Select tau_green_max and tau_red_min strictly on OOF calibrated probabilities."""
    p = np.asarray(cal_probs, dtype=np.float64)
    y_mal = np.asarray(y_malignant, dtype=bool)
    y_mel = np.asarray(y_melanoma, dtype=bool) if y_melanoma is not None else None
    has_mel = y_mel is not None and int(np.sum(y_mel)) > 0

    grid = np.linspace(0.01, 0.90, 90)
    cand_thrs = np.unique(np.concatenate([[1e-4], grid, np.clip(p, 1e-4, 0.90)]))
    cand_thrs.sort()

    best_tau_green: float | None = None
    best_fallback_score = (-1.0, -1.0)
    fallback_tau_green = 1e-4

    for thr in cand_thrs:
        if thr <= 0.0 or thr > 0.90:
            continue
        pred = p >= thr
        mal_sens = float(np.mean(pred[y_mal])) if np.any(y_mal) else 1.0
        mel_sens = float(np.mean(pred[y_mel])) if (has_mel and y_mel is not None) else mal_sens
        spec = float(np.mean(~pred[~y_mal])) if np.any(~y_mal) else 0.0

        if mal_sens >= malignant_min_sensitivity and (
            not has_mel or mel_sens >= melanoma_min_sensitivity
        ):
            best_tau_green = float(thr)

        min_sens = min(mal_sens, mel_sens)
        if (min_sens, spec) > best_fallback_score:
            best_fallback_score = (min_sens, spec)
            fallback_tau_green = min(float(thr), 0.50)

    tau_green = best_tau_green if best_tau_green is not None else max(1e-4, fallback_tau_green)

    # Select tau_red_min achieving high specificity while respecting 0 < tau_green <= tau_red < 1
    min_red = min(0.95, max(tau_green + 0.05, 0.50))
    tau_red = min_red
    for thr in np.linspace(min_red, 0.98, 99):
        spec = float(np.mean((p < thr)[~y_mal])) if np.any(~y_mal) else 1.0
        if spec >= target_red_specificity:
            tau_red = float(thr)
            break
    tau_red = min(max(tau_red, tau_green), 0.98)

    op = evaluate_operating_point(
        p, y_mal, y_mel, tau_green, prevalence_for_npv=prevalence_for_npv
    )
    return TriageThresholdSummary(
        tau_green_max=round(tau_green, 6),
        tau_red_min=round(tau_red, 6),
        target_malignant_sensitivity=malignant_min_sensitivity,
        target_melanoma_sensitivity=melanoma_min_sensitivity,
        oof_malignant_sensitivity=float(op["malignant_sensitivity"] or 0.0),
        oof_melanoma_sensitivity=op["melanoma_sensitivity"],
        oof_green_specificity=float(op["green_specificity"] or 0.0),
        oof_green_npv_prevalence_13pct=float(op["green_npv_prevalence_13pct"] or 0.0),
    )


class MulticlassConformalCalibrator:
    """Split/OOF-conformal prediction set calibrator for DiagnosisClass."""

    def __init__(self, classes: Sequence[DiagnosisClass], q_hat: float) -> None:
        self.classes = list(classes)
        self.q_hat = float(q_hat)

    @classmethod
    def fit(
        cls,
        oof_class_probs: np.ndarray,
        y_true_classes: Sequence[DiagnosisClass],
        classes: Sequence[DiagnosisClass],
        *,
        alpha: float = 0.05,
    ) -> MulticlassConformalCalibrator:
        if len(oof_class_probs) != len(y_true_classes) or len(oof_class_probs) == 0:
            raise ValueError("oof_class_probs and y_true_classes must be non-empty and aligned.")
        class_to_idx = {c: i for i, c in enumerate(classes)}
        scores = np.array(
            [
                1.0 - float(oof_class_probs[row, class_to_idx[y_cls]])
                for row, y_cls in enumerate(y_true_classes)
            ],
            dtype=np.float64,
        )
        n = len(scores)
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        q_hat = float(np.quantile(scores, level, method="higher"))
        return cls(classes=classes, q_hat=q_hat)

    def predict_sets(self, class_probs: np.ndarray) -> list[list[DiagnosisClass]]:
        probs = np.asarray(class_probs, dtype=np.float64)
        sets: list[list[DiagnosisClass]] = []
        for row in probs:
            nonconf = 1.0 - row
            included = [
                self.classes[i]
                for i, nc in enumerate(nonconf.tolist())
                if nc <= self.q_hat
            ]
            if not included:
                included = [self.classes[int(np.argmax(row))]]
            sets.append(included)
        return sets

    @staticmethod
    def evaluate_sets(
        sets: Sequence[Sequence[DiagnosisClass]],
        y_true_classes: Sequence[DiagnosisClass],
    ) -> tuple[float, float, float]:
        if not sets:
            return 0.0, 0.0, 0.0
        covered = sum(
            1 for s, y in zip(sets, y_true_classes, strict=True) if y in s
        )
        mean_size = sum(len(s) for s in sets) / len(sets)
        ambiguous = sum(
            1
            for s in sets
            if len(s) > 1 and any(c in _MALIGNANT_CLASSES for c in s)
        )
        return (
            round(covered / len(sets), 6),
            round(mean_size, 6),
            round(ambiguous / len(sets), 6),
        )
