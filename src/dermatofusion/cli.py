"""Command-line interface for DermaFusion Phase 0 ingestion, splits, shards, floor, and gates."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

from dermatofusion.data.dedup import (
    build_leakage_free_splits,
    deduplicate_records,
    load_split_manifest,
    save_split_manifest,
)
from dermatofusion.data.isic_client import (
    ISICArchiveClient,
    ISICRecord,
    parquet_to_records,
    records_to_parquet,
)
from dermatofusion.data.webdataset_shards import build_webdataset_shards
from dermatofusion.eval.metadata_baseline import (
    run_metadata_floor_evaluation,
    save_metadata_floor_report,
)
from dermatofusion.eval.metrics import evaluate_policy_gates, load_policy_gate_config
from dermatofusion.provenance import load_track_config


def _cmd_ingest_isic(args: argparse.Namespace) -> int:
    collections = [int(c) for c in args.collections] if args.collections else None
    records: list[ISICRecord] = []
    with ISICArchiveClient() as client:
        for rec in client.iter_images(
            query=args.query,
            collections=collections,
            max_items=args.max_per_collection,
        ):
            records.append(rec)
    records_to_parquet(records, args.output)
    print(f"Ingested {len(records)} ISIC records -> {args.output}")
    return 0


def _cmd_audit_splits(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    track = load_track_config(args.track)
    embeddings = np.load(args.embeddings) if args.embeddings else None
    unique_records, dedup_audit = deduplicate_records(records, embeddings=embeddings)
    manifest = build_leakage_free_splits(unique_records, dedup_audit, track)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_split_manifest(manifest, args.output_dir / "split_manifest.json")
    (args.output_dir / "dedup_audit.json").write_text(
        dedup_audit.model_dump_json(indent=2), encoding="utf-8"
    )
    print(
        f"Track={manifest.track_id} ({manifest.eval_protocol}): "
        f"unique={dedup_audit.unique_isic_count}, groups={dedup_audit.num_groups}, "
        f"quarantined={len(manifest.quarantined_cross_site_groups)}, "
        f"sha256={manifest.manifest_sha256[:12]}"
    )
    for fold in manifest.folds:
        print(
            f"  - {fold.fold_name}: train={len(fold.train_isic_ids)}, "
            f"test={len(fold.test_isic_ids)}"
        )
    return 0


def _cmd_build_shards(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    with httpx.Client(timeout=30.0) as http_client:

        def _load_image(rec: ISICRecord) -> Image.Image | None:
            if not rec.image_url:
                return None
            resp = http_client.get(rec.image_url)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content))

        manifest = build_webdataset_shards(
            records,
            _load_image,
            args.output_dir,
            target_size=args.target_size,
            quality=args.quality,
            max_samples_per_shard=args.max_per_shard,
        )
    print(
        f"Built {len(manifest.shards)} shards "
        f"({manifest.total_samples} images) -> {args.output_dir}"
    )
    return 0


def _cmd_run_metadata_floor(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    manifest = load_split_manifest(args.splits)
    report = run_metadata_floor_evaluation(
        records,
        manifest,
        n_bootstrap=args.n_bootstrap,
    )
    save_metadata_floor_report(report, args.output_dir)
    for fold in report.folds:
        if fold.auroc_ci is None:
            print(f"  [{fold.holdout_site}] SKIPPED ({fold.note})")
        else:
            ci = fold.auroc_ci
            print(
                f"  [{fold.holdout_site}] n_test={fold.n_test_binary} "
                f"(mal={fold.n_test_malignant}) | AUROC={ci.value:.4f} "
                f"[{ci.ci95_low:.4f}, {ci.ci95_high:.4f}] | pAUC@80={fold.pauc_at_80:.4f}"
            )
    return 0


def _cmd_verify_gates(args: argparse.Namespace) -> int:
    policy = load_policy_gate_config(args.policy)
    payload = json.loads(args.snapshots.read_text(encoding="utf-8"))
    failures = 0
    for item in payload["snapshots"]:
        verdict = evaluate_policy_gates(item["metrics"], policy)
        expected = item["expected_decision"]
        status = "OK" if verdict.decision == expected else "DRIFT"
        if verdict.decision != expected:
            failures += 1
        print(f"  [{status}] {item['name']:34s} -> {verdict.decision:12s} (expected={expected})")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dermatofusion", description="DermaFusion CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest-isic", help="Ingest ISIC Archive v2 records to Parquet.")
    p_ing.add_argument("--query", default="image_type:dermoscopic")
    p_ing.add_argument("--collections", nargs="*", type=int, default=None)
    p_ing.add_argument("--max-per-collection", type=int, default=None)
    p_ing.add_argument("--output", type=Path, required=True)
    p_ing.set_defaults(func=_cmd_ingest_isic)

    p_spl = sub.add_parser("audit-splits", help="Run 4-level dedup and generate split manifest.")
    p_spl.add_argument("--registry", type=Path, required=True)
    p_spl.add_argument("--track", type=Path, required=True)
    p_spl.add_argument("--embeddings", type=Path, default=None)
    p_spl.add_argument("--output-dir", type=Path, required=True)
    p_spl.set_defaults(func=_cmd_audit_splits)

    p_sh = sub.add_parser("build-shards", help="Build 512px WebDataset .tar shards.")
    p_sh.add_argument("--registry", type=Path, required=True)
    p_sh.add_argument("--output-dir", type=Path, required=True)
    p_sh.add_argument("--target-size", type=int, default=512)
    p_sh.add_argument("--quality", type=int, default=90)
    p_sh.add_argument("--max-per-shard", type=int, default=1500)
    p_sh.set_defaults(func=_cmd_build_shards)

    p_mf = sub.add_parser("run-metadata-floor", help="Evaluate MetadataOnlyBaseline floor.")
    p_mf.add_argument("--registry", type=Path, required=True)
    p_mf.add_argument("--splits", type=Path, required=True)
    p_mf.add_argument("--output-dir", type=Path, required=True)
    p_mf.add_argument("--n-bootstrap", type=int, default=500)
    p_mf.set_defaults(func=_cmd_run_metadata_floor)

    p_vg = sub.add_parser("verify-gates", help="Verify Policy-as-Code snapshots.")
    p_vg.add_argument("--policy", type=Path, default=Path("configs/gates/policy_gates.yaml"))
    p_vg.add_argument(
        "--snapshots", type=Path, default=Path("configs/gates/reference_snapshots.json")
    )
    p_vg.set_defaults(func=_cmd_verify_gates)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
