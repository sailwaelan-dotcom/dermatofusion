"""Verify and reproduce DermaFusion README v2 metrics, DeLong tests, and Fitzpatrick audit."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from dermatofusion.eval.metrics import bootstrap_metric_ci, delong_roc_test

EXPECTED_README_V2_METRICS: dict[str, dict[str, object]] = {
    "floor_v2": {
        "macro_auroc": 0.7488,
        "mskcc": 0.7292,
        "hiba": 0.8470,
        "sydney_rpa": 0.6702,
    },
    "p1_v2_eva02": {
        "macro_auroc": 0.8263,
        "mskcc": (0.8833, 0.8789, 0.8883),
        "hiba": (0.9301, 0.9142, 0.9439),
        "sydney_rpa": (0.6655, 0.5856, 0.7433),
        "hard_biopsy": 0.7521,
        "min_sens": 0.9923,
        "min_gs": 0.0268,
        "verdict": "BLOCK_DEPLOY",
    },
    "rs_v2_dermlip": {
        "macro_auroc": 0.8950,
        "mskcc": (0.9356, 0.9313, 0.9396),
        "hiba": (0.9862, 0.9805, 0.9908),
        "sydney_rpa": (0.6923, 0.6570, 0.7266),
        "hard_biopsy": 0.8458,
        "min_sens": 0.8949,
        "min_gs": 0.0216,
        "verdict": "BLOCK_DEPLOY",
    },
    "rs_v2_medsiglip": {
        "macro_auroc": 0.8815,
        "mskcc": (0.8898, 0.8851, 0.8947),
        "hiba": (0.9408, 0.9281, 0.9536),
        "sydney_rpa": (0.7164, 0.6861, 0.7468),
        "hard_biopsy": 0.7852,
        "min_sens": 0.9816,
        "min_gs": 0.0292,
        "verdict": "BLOCK_DEPLOY",
    },
}


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256sums(root: Path, sums_path: Path) -> list[str]:
    """Verify SHA256SUMS.txt entries strictly confined under root."""
    if not sums_path.is_file():
        return [f"Missing checksum file: {sums_path}"]

    root_resolved = root.resolve()
    errors: list[str] = []
    for line_no, raw in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed checksum line {line_no}: {line}")
            continue
        expected_hash, rel_path = parts[0].lower(), parts[1].strip()
        candidate = Path(rel_path)
        if not rel_path or candidate.is_absolute() or ".." in candidate.parts:
            errors.append(f"Path traversal rejected in checksums: {rel_path}")
            continue
        resolved = (root_resolved / candidate).resolve()
        if not resolved.is_relative_to(root_resolved):
            errors.append(f"Path escapes artifacts root: {rel_path}")
            continue
        if not resolved.is_file():
            errors.append(f"Missing artifact file: {rel_path}")
            continue
        actual_hash = _sha256_file(resolved)
        if actual_hash != expected_hash:
            errors.append(
                f"Checksum mismatch for {rel_path} "
                f"(expected={expected_hash[:12]}, got={actual_hash[:12]})"
            )
    return errors


def _check_close(
    errors: list[str],
    label: str,
    actual: float | None,
    expected: float,
    tol: float,
) -> None:
    if actual is None:
        errors.append(f"Missing numeric metric: {label}")
        return
    if abs(actual - expected) > tol:
        errors.append(f"Metric drift on {label}: actual={actual:.4f}, expected={expected:.4f}")


def reproduce_readme_v2_table(root: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Load official v2 JSON reports, build README table rows, and assert zero drift."""
    reports_dir = root / "reports_v2"
    errors: list[str] = []
    rows: list[dict[str, object]] = []

    floor_path = reports_dir / "floor_v2" / "metadata_floor_report.json"
    if not floor_path.is_file():
        errors.append(f"Missing report: {floor_path}")
    else:
        floor_data = json.loads(floor_path.read_text(encoding="utf-8"))
        floor_by_site = {
            f["holdout_site"]: float(f["auroc_ci"]["value"])
            for f in floor_data.get("folds", [])
            if f.get("auroc_ci") is not None
        }
        exp_floor = EXPECTED_README_V2_METRICS["floor_v2"]
        macro_3 = (
            floor_by_site.get("mskcc", 0.0)
            + floor_by_site.get("hiba", 0.0)
            + floor_by_site.get("sydney_rpa", 0.0)
        ) / 3.0
        _check_close(errors, "floor_v2.macro_auroc", macro_3, float(exp_floor["macro_auroc"]), 5e-4)  # type: ignore[arg-type]
        for site in ("mskcc", "hiba", "sydney_rpa"):
            _check_close(
                errors,
                f"floor_v2.{site}",
                floor_by_site.get(site),
                float(exp_floor[site]),  # type: ignore[arg-type]
                5e-4,
            )
        rows.append(
            {
                "model": "Metadata Floor (floor_v2, 3 sites)",
                "macro_auroc": round(macro_3, 4),
                "mskcc": round(floor_by_site.get("mskcc", 0.0), 4),
                "hiba": round(floor_by_site.get("hiba", 0.0), 4),
                "sydney_rpa": round(floor_by_site.get("sydney_rpa", 0.0), 4),
                "hard_biopsy": None,
                "verdict": "Tabular baseline",
            }
        )

    for run_key, label in (
        ("p1_v2_eva02", "commercial_osi_v2 (EVA-02)"),
        ("rs_v2_dermlip", "research_sota_v2 (DermLIP)"),
        ("rs_v2_medsiglip", "research_sota_v2 (MedSigLIP-448)"),
    ):
        rp = reports_dir / run_key / "phase1_probe_report.json"
        if not rp.is_file():
            errors.append(f"Missing report: {rp}")
            continue
        data = json.loads(rp.read_text(encoding="utf-8"))
        exp = EXPECTED_README_V2_METRICS[run_key]
        macro_vis = data.get("macro_vision_auroc")
        _check_close(
            errors,
            f"{run_key}.macro_auroc",
            float(macro_vis) if macro_vis is not None else None,
            float(exp["macro_auroc"]),  # type: ignore[arg-type]
            5e-4,
        )

        by_site = {f["holdout_site"]: f for f in data.get("folds", [])}
        site_strs: dict[str, str] = {}
        for site in ("mskcc", "hiba", "sydney_rpa"):
            fold = by_site.get(site, {})
            ci = fold.get("vision_auroc_ci") or {}
            val = ci.get("value")
            lo = ci.get("ci95_low")
            hi = ci.get("ci95_high")
            exp_t = exp[site]
            assert isinstance(exp_t, tuple)  # noqa: S101 - static dict tuple
            _check_close(
                errors,
                f"{run_key}.{site}.val",
                float(val) if val is not None else None,
                float(exp_t[0]),
                5e-4,
            )
            _check_close(
                errors,
                f"{run_key}.{site}.lo",
                float(lo) if lo is not None else None,
                float(exp_t[1]),
                5e-4,
            )
            _check_close(
                errors,
                f"{run_key}.{site}.hi",
                float(hi) if hi is not None else None,
                float(exp_t[2]),
                5e-4,
            )
            site_strs[site] = (
                f"{float(val or 0.0):.4f} [{float(lo or 0.0):.3f}-{float(hi or 0.0):.3f}]"
            )

        hb_vals = [
            float(f["vision_only_hard_biopsy_auroc"])
            for f in data.get("folds", [])
            if f.get("vision_only_hard_biopsy_auroc") is not None
        ]
        macro_hb = (sum(hb_vals) / len(hb_vals)) if hb_vals else None
        _check_close(errors, f"{run_key}.hard_biopsy", macro_hb, float(exp["hard_biopsy"]), 5e-4)  # type: ignore[arg-type]

        sens_vals = [
            float(f["test_malignant_sensitivity"])
            for f in data.get("folds", [])
            if f.get("test_malignant_sensitivity") is not None
        ]
        gs_vals = [
            float(f["test_green_specificity"])
            for f in data.get("folds", [])
            if f.get("test_green_specificity") is not None
        ]
        min_sens = min(sens_vals) if sens_vals else None
        min_gs = min(gs_vals) if gs_vals else None
        _check_close(errors, f"{run_key}.min_sens", min_sens, float(exp["min_sens"]), 2e-3)  # type: ignore[arg-type]
        _check_close(errors, f"{run_key}.min_gs", min_gs, float(exp["min_gs"]), 2e-3)  # type: ignore[arg-type]

        verdict = (data.get("gate_verdict") or {}).get("decision")
        if verdict != exp["verdict"]:
            errors.append(
                f"Verdict mismatch on {run_key}: got={verdict}, expected={exp['verdict']}"
            )

        rows.append(
            {
                "model": label,
                "macro_auroc": round(float(macro_vis or 0.0), 4),
                "mskcc": site_strs["mskcc"],
                "hiba": site_strs["hiba"],
                "sydney_rpa": site_strs["sydney_rpa"],
                "hard_biopsy": round(float(macro_hb or 0.0), 4),
                "min_sens": round(float(min_sens or 0.0), 4),
                "min_gs": round(float(min_gs or 0.0), 4),
                "verdict": str(verdict),
            }
        )

    return rows, errors


def _load_pred_map(parquet_path: Path) -> dict[str, tuple[int, float]]:
    schema_cols = pq.read_schema(parquet_path).names
    y_col = "y_malignant" if "y_malignant" in schema_cols else "y_true"
    p_col = next(
        c for c in ("cnn_cal_prob", "cal_prob", "vision_cal_prob", "prob") if c in schema_cols
    )
    table = pq.read_table(parquet_path, columns=["isic_id", y_col, p_col])
    return {
        str(iid).upper(): (int(yi), float(pi))
        for iid, yi, pi in zip(
            table.column("isic_id").to_pylist(),
            table.column(y_col).to_pylist(),
            table.column(p_col).to_pylist(),
            strict=True,
        )
    }


def recompute_delong_and_fitzpatrick(
    root: Path,
    *,
    n_bootstrap: int = 400,
    strict_adr004: bool = True,
) -> tuple[dict[str, object], list[str]]:
    """Recompute pairwise DeLong tests & Fitzpatrick fairness from OSI parquets."""
    errors: list[str] = []
    pred_root = root / "predictions"
    meta_path = root / "metadata" / "registry_osi_metadata.parquet"
    if not meta_path.is_file():
        return {}, [f"Missing metadata parquet: {meta_path}"]

    delong_checks = [
        (
            "hiba:dinov2_vs_eva02_v1",
            pred_root / "commercial_osi_v1/dinov2/fold_hiba_predictions.parquet",
            pred_root / "commercial_osi_v1/eva02/fold_hiba_predictions.parquet",
        ),
        (
            "hiba:medsiglip_vs_dinov3_cp",
            pred_root / "commercial_plus_v1/medsiglip/fold_hiba_predictions.parquet",
            pred_root / "commercial_plus_v1/dinov3/fold_hiba_predictions.parquet",
        ),
        (
            "sydney_rpa:dinov2_vs_eva02_v1",
            pred_root / "commercial_osi_v1/dinov2/fold_sydney_rpa_predictions.parquet",
            pred_root / "commercial_osi_v1/eva02/fold_sydney_rpa_predictions.parquet",
        ),
        (
            "sydney_rpa:convnextv2_vs_dinov2_v1",
            pred_root / "commercial_osi_v1/convnextv2/fold_sydney_rpa_predictions.parquet",
            pred_root / "commercial_osi_v1/dinov2/fold_sydney_rpa_predictions.parquet",
        ),
    ]
    delong_out: dict[str, dict[str, float | int]] = {}
    for key, pa_path, pb_path in delong_checks:
        if not pa_path.is_file() or not pb_path.is_file():
            errors.append(f"Missing DeLong parquet for {key}")
            continue
        ma = _load_pred_map(pa_path)
        mb = _load_pred_map(pb_path)
        common = sorted(set(ma) & set(mb))
        ya = np.array([ma[k][0] for k in common], dtype=np.int64)
        pa_arr = np.array([ma[k][1] for k in common], dtype=np.float64)
        pb_arr = np.array([mb[k][1] for k in common], dtype=np.float64)
        dl = delong_roc_test(ya, pa_arr, pb_arr)
        delong_out[key] = {
            "n": len(common),
            "auc_a": round(dl.auc_a, 4),
            "auc_b": round(dl.auc_b, 4),
            "p_value": float(f"{dl.p_value:.4g}"),
        }

    if strict_adr004:
        if delong_out.get("hiba:dinov2_vs_eva02_v1", {}).get("p_value", 0.0) <= 0.05:
            errors.append("Unexpected DeLong significance on hiba dinov2 vs eva02")
        if delong_out.get("sydney_rpa:convnextv2_vs_dinov2_v1", {}).get("p_value", 1.0) >= 1e-3:
            errors.append("Expected ConvNeXtV2 > DINOv2 significance on sydney_rpa")

    reg_rows = pq.read_table(
        meta_path, columns=["isic_id", "fitzpatrick_skin_type"]
    ).to_pylist()
    fitz_map = {
        str(r["isic_id"]).upper(): str(r["fitzpatrick_skin_type"])
        for r in reg_rows
        if r["fitzpatrick_skin_type"] not in (None, "", "unknown")
    }

    fitz_out: dict[str, dict[str, object]] = {}
    for model_key, model_dir in (
        ("convnextv2_v1", pred_root / "commercial_osi_v1/convnextv2"),
        ("medsiglip_cp", pred_root / "commercial_plus_v1/medsiglip"),
    ):
        pool_y: list[int] = []
        pool_p: list[float] = []
        pool_g: list[str] = []
        for site in ("mskcc", "hiba", "sydney_rpa"):
            fp = model_dir / f"fold_{site}_predictions.parquet"
            if not fp.is_file():
                errors.append(f"Missing Fitzpatrick prediction parquet: {fp}")
                continue
            pmap = _load_pred_map(fp)
            for iid, (yi, pi) in pmap.items():
                fst = fitz_map.get(iid)
                if fst in ("I", "II", "III"):
                    pool_y.append(yi)
                    pool_p.append(pi)
                    pool_g.append("I-III")
                elif fst in ("IV", "V", "VI"):
                    pool_y.append(yi)
                    pool_p.append(pi)
                    pool_g.append("IV-VI")

        grp_res: dict[str, object] = {}
        for grp in ("I-III", "IV-VI"):
            idx = [i for i, g in enumerate(pool_g) if g == grp]
            if not idx:
                continue
            yg = np.array([pool_y[i] for i in idx], dtype=np.int64)
            pg = np.array([pool_p[i] for i in idx], dtype=np.float64)
            ci = bootstrap_metric_ci(yg, pg, roc_auc_score, n_bootstrap=n_bootstrap, seed=42)
            grp_res[grp] = {
                "n": len(yg),
                "n_malignant": int(yg.sum()),
                "auroc": round(ci.value, 4),
                "ci95": [round(ci.ci95_low, 4), round(ci.ci95_high, 4)],
            }
        fitz_out[model_key] = grp_res

    if strict_adr004:
        c_iv = fitz_out.get("convnextv2_v1", {}).get("IV-VI", {})
        c_i = fitz_out.get("convnextv2_v1", {}).get("I-III", {})
        m_i = fitz_out.get("medsiglip_cp", {}).get("I-III", {})
        if isinstance(c_iv, dict) and c_iv.get("n_malignant") != 3:
            errors.append(f"Expected n_malignant=3 in IV-VI, got {c_iv.get('n_malignant')}")
        if isinstance(c_i, dict):
            _check_close(errors, "fitzpatrick.convnextv2.I-III", float(c_i["auroc"]), 0.8846, 1e-3)
        if isinstance(m_i, dict):
            _check_close(errors, "fitzpatrick.medsiglip.I-III", float(m_i["auroc"]), 0.8638, 1e-3)

    return {"pairwise_delong": delong_out, "fitzpatrick_fairness": fitz_out}, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify SHA-256 checksums and reproduce DermaFusion README & ADR-004 metrics."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--verify-checksums", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verify-readme", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-bootstrap", type=int, default=400)
    args = parser.parse_args(argv)

    root = args.artifacts_dir
    if root is None:
        if not args.hf_repo:
            raise ValueError("Provide either --artifacts-dir or --hf-repo.")
        hf_hub = importlib.import_module("huggingface_hub")
        root = Path(hf_hub.snapshot_download(repo_id=args.hf_repo, repo_type="model"))

    all_errors: list[str] = []
    if args.verify_checksums:
        all_errors.extend(verify_sha256sums(root, root / "SHA256SUMS.txt"))

    if args.verify_readme:
        rows, readme_errs = reproduce_readme_v2_table(root)
        all_errors.extend(readme_errs)
        print("## Reproduced README v2 Table")
        for row in rows:
            print(json.dumps(row))

    audits, audit_errs = recompute_delong_and_fitzpatrick(
        root,
        n_bootstrap=args.n_bootstrap,
        strict_adr004=args.verify_readme,
    )
    all_errors.extend(audit_errs)
    print("## Recomputed Pairwise DeLong & Fitzpatrick Audit")
    print(json.dumps(audits, indent=2))

    if all_errors:
        print("REPRODUCIBILITY CHECK FAILED:")
        for err in all_errors:
            print(f"  - {err}")
        return 1

    print("ALL README & AUDIT REPRODUCIBILITY CHECKS VERIFIED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
