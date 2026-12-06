"""Unit tests for scripts/reproduce_table.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.reproduce_table import (
    EXPECTED_README_V2_METRICS,
    main,
    recompute_delong_and_fitzpatrick,
    reproduce_readme_v2_table,
    verify_sha256sums,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_sha256sums_confines_and_detects_tamper(tmp_path: Path) -> None:
    artifact = tmp_path / "data" / "sample.txt"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("ok", encoding="utf-8")

    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text(f"{_sha256(artifact)}  data/sample.txt\n", encoding="utf-8")
    assert verify_sha256sums(tmp_path, sums) == []

    # Tamper artifact
    artifact.write_text("tampered", encoding="utf-8")
    errs = verify_sha256sums(tmp_path, sums)
    assert len(errs) == 1 and "Checksum mismatch" in errs[0]

    # Traversal attempt
    sums.write_text(f"{'0' * 64}  ../secret.txt\n", encoding="utf-8")
    errs_trav = verify_sha256sums(tmp_path, sums)
    assert len(errs_trav) == 1 and "Path traversal" in errs_trav[0]

    # Missing file
    sums.write_text(f"{'0' * 64}  data/missing.txt\n", encoding="utf-8")
    errs_miss = verify_sha256sums(tmp_path, sums)
    assert len(errs_miss) == 1 and "Missing artifact" in errs_miss[0]


def test_reproduce_readme_v2_table_and_drift_detection(tmp_path: Path) -> None:
    rep_dir = tmp_path / "reports_v2"
    floor_dir = rep_dir / "floor_v2"
    floor_dir.mkdir(parents=True, exist_ok=True)
    floor_exp = EXPECTED_README_V2_METRICS["floor_v2"]
    floor_dir.joinpath("metadata_floor_report.json").write_text(
        json.dumps(
            {
                "folds": [
                    {"holdout_site": site, "auroc_ci": {"value": floor_exp[site]}}
                    for site in ("mskcc", "hiba", "sydney_rpa")
                ]
            }
        ),
        encoding="utf-8",
    )

    for run_key in ("p1_v2_eva02", "rs_v2_dermlip", "rs_v2_medsiglip"):
        exp = EXPECTED_README_V2_METRICS[run_key]
        rdir = rep_dir / run_key
        rdir.mkdir(parents=True, exist_ok=True)
        folds = []
        for site in ("mskcc", "hiba", "sydney_rpa"):
            val, lo, hi = exp[site]  # type: ignore[misc]
            folds.append(
                {
                    "holdout_site": site,
                    "vision_auroc_ci": {"value": val, "ci95_low": lo, "ci95_high": hi},
                    "vision_only_hard_biopsy_auroc": exp["hard_biopsy"],
                    "test_malignant_sensitivity": exp["min_sens"],
                    "test_green_specificity": exp["min_gs"],
                }
            )
        rdir.joinpath("phase1_probe_report.json").write_text(
            json.dumps(
                {
                    "macro_vision_auroc": exp["macro_auroc"],
                    "folds": folds,
                    "gate_verdict": {"decision": exp["verdict"]},
                }
            ),
            encoding="utf-8",
        )

    rows, errs = reproduce_readme_v2_table(tmp_path)
    assert errs == []
    assert len(rows) == 4

    # Introduce drift in rs_v2_dermlip
    dermlip_path = rep_dir / "rs_v2_dermlip" / "phase1_probe_report.json"
    bad_payload = json.loads(dermlip_path.read_text(encoding="utf-8"))
    bad_payload["macro_vision_auroc"] = 0.7000
    dermlip_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    _, drift_errs = reproduce_readme_v2_table(tmp_path)
    assert any("rs_v2_dermlip.macro_auroc" in e for e in drift_errs)


def test_recompute_delong_and_fitzpatrick_cli_main(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    meta_rows: list[dict[str, object]] = []
    pred_root = tmp_path / "predictions"

    sites_n = {"mskcc": 20, "hiba": 20, "sydney_rpa": 20}
    site_ids: dict[str, list[str]] = {}
    site_y: dict[str, list[int]] = {}
    idx = 0
    for site, count in sites_n.items():
        ids: list[str] = []
        ys: list[int] = []
        for k in range(count):
            iid = f"ISIC_REP_{idx:03d}"
            idx += 1
            y_val = 1 if k < 10 else 0
            fst = "IV" if (site == "mskcc" and k in (0, 1, 11, 12)) else "II"
            meta_rows.append({"isic_id": iid, "fitzpatrick_skin_type": fst})
            ids.append(iid)
            ys.append(y_val)
        site_ids[site] = ids
        site_y[site] = ys

    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(meta_rows), meta_dir / "registry_osi_metadata.parquet")

    for group, models in (
        ("commercial_osi_v1", ("convnextv2", "dinov2", "eva02")),
        ("commercial_plus_v1", ("medsiglip", "dinov2", "dinov3")),
    ):
        for model in models:
            mdir = pred_root / group / model
            mdir.mkdir(parents=True, exist_ok=True)
            for site in sites_n:
                ys = site_y[site]
                probs = [
                    float(np.clip((0.85 if y == 1 else 0.15) + rng.normal(0, 0.05), 0.01, 0.99))
                    for y in ys
                ]
                pq.write_table(
                    pa.table(
                        {
                            "isic_id": site_ids[site],
                            "y_malignant": ys,
                            "vision_cal_prob": probs,
                        }
                    ),
                    mdir / f"fold_{site}_predictions.parquet",
                )

    audits, errs = recompute_delong_and_fitzpatrick(tmp_path, n_bootstrap=20, strict_adr004=False)
    assert errs == []
    assert "hiba:dinov2_vs_eva02_v1" in audits["pairwise_delong"]  # type: ignore[operator]
    assert "convnextv2_v1" in audits["fitzpatrick_fairness"]  # type: ignore[operator]

    # Write valid SHA256SUMS.txt and verify CLI main exits 0
    sums_lines = []
    for p in sorted(tmp_path.rglob("*.parquet")):
        sums_lines.append(f"{_sha256(p)}  {p.relative_to(tmp_path).as_posix()}")
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    assert (
        main(
            [
                "--artifacts-dir",
                str(tmp_path),
                "--no-verify-readme",
                "--n-bootstrap",
                "20",
            ]
        )
        == 0
    )

    # Corrupt checksum -> main exits 1
    (tmp_path / "SHA256SUMS.txt").write_text(
        f"{'0' * 64}  metadata/registry_osi_metadata.parquet\n",
        encoding="utf-8",
    )
    assert main(["--artifacts-dir", str(tmp_path), "--no-verify-readme"]) == 1
