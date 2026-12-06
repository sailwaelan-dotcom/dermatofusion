"""Command-line interface for DermaFusion ingestion, shards, embeddings, splits, and gates."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
from PIL import Image

from dermatofusion.bundles.manifest import (
    SignedBundleManifest,
    create_signed_bundle,
    generate_ed25519_keypair,
    verify_signed_bundle,
)
from dermatofusion.data.dedup import (
    DedupAuditResult,
    build_leakage_free_splits,
    deduplicate_records,
    load_split_manifest,
    merge_exact_isic_ids,
    save_split_manifest,
)
from dermatofusion.data.hospitals import recanonicalize_records
from dermatofusion.data.isic_client import (
    DEFAULT_KEY_COLLECTION_IDS,
    ISICArchiveClient,
    ISICRecord,
    enrich_records_with_collections,
    parquet_to_records,
    records_to_parquet,
)
from dermatofusion.data.webdataset_shards import ShardEntry, build_webdataset_shards
from dermatofusion.embeddings.encoders import build_encoder
from dermatofusion.embeddings.extractor import extract_embeddings_from_shards
from dermatofusion.embeddings.registry import BACKBONE_CATALOG, get_backbone_entry
from dermatofusion.embeddings.store import load_aligned_embeddings
from dermatofusion.eval.metadata_baseline import (
    run_metadata_floor_evaluation,
    save_metadata_floor_report,
)
from dermatofusion.eval.metrics import evaluate_policy_gates, load_policy_gate_config
from dermatofusion.experiments import (
    DEFAULT_REQUIRED_SURFACE_PATHS,
    CampaignPolicy,
    ExperimentLedger,
    InnerEvalSummary,
    LedgerEntry,
    authorize_holdout_evaluation,
    record_holdout_evaluation,
    run_inner_evaluation,
    save_inner_eval_report,
    verify_immutable_surface,
)
from dermatofusion.inference import InferenceEngine
from dermatofusion.longitudinal import LesionHistoryStore
from dermatofusion.phase1.probes import (
    run_phase1_probe_evaluation,
    save_phase1_probe_report,
)
from dermatofusion.phase2 import (
    ConvNeXtTrainConfig,
    Phase2FusionReport,
    evaluate_phase2_fusion,
    export_checkpoint_to_onnx,
    save_phase2_fusion_report,
    train_convnext_folds,
)
from dermatofusion.provenance import (
    BackboneSpec,
    ProvenanceGuard,
    TrackId,
    WeightLicense,
    load_track_config,
)


def _resolve_index_collection_ids(
    client: ISICArchiveClient,
    tokens: list[str],
) -> list[int]:
    resolved: set[int] = set()
    for raw in tokens:
        tok = raw.strip().lower()
        if not tok or tok == "none":
            continue
        if tok == "key":
            resolved.update(DEFAULT_KEY_COLLECTION_IDS)
        elif tok == "all":
            for item in client.list_public_collections():
                cid = item.get("id")
                if cid is not None:
                    resolved.add(int(cid))
        else:
            resolved.add(int(tok))
    return sorted(resolved)


def _cmd_ingest_isic(args: argparse.Namespace) -> int:
    collections = [int(c) for c in args.collections] if args.collections else None
    index_tokens: list[str]
    if args.index_collections is None:
        index_tokens = ["key"] if collections is None else ["none"]
    else:
        index_tokens = list(args.index_collections)

    records: list[ISICRecord] = []
    stats = None
    with ISICArchiveClient() as client:
        for rec in client.iter_images(
            query=args.query,
            collections=collections,
            max_items=args.max_per_collection,
        ):
            records.append(rec)

        target_index_ids = _resolve_index_collection_ids(client, index_tokens)
        if target_index_ids and records:
            coll_index = client.fetch_collection_index(
                target_index_ids,
                query=args.query,
                max_workers=args.workers,
            )
            records, stats = enrich_records_with_collections(records, coll_index)

    records_to_parquet(records, args.output)
    if args.collection_audit_out is not None and stats is not None:
        args.collection_audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.collection_audit_out.write_text(stats.model_dump_json(indent=2), encoding="utf-8")

    if stats is not None:
        print(
            f"Ingested {len(records)} ISIC records -> {args.output} "
            f"(with_collections={stats.records_with_collections}, "
            f"anonymous_promoted={stats.anonymous_promoted_total})"
        )
    else:
        print(f"Ingested {len(records)} ISIC records -> {args.output}")
    return 0


def _cmd_audit_splits(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    track = load_track_config(args.track)

    if args.recanonicalize_hospitals:
        records, transitions = recanonicalize_records(records)
        print(f"Recanonicalized hospital clusters: {transitions or 'none'}")
    if args.registry_out is not None:
        records_to_parquet(records, args.registry_out)
        print(f"Saved updated registry -> {args.registry_out}")

    if args.reuse_dedup_audit is not None:
        unique_records, _ = merge_exact_isic_ids(records)
        dedup_audit = DedupAuditResult.model_validate_json(
            args.reuse_dedup_audit.read_text(encoding="utf-8")
        )
        allowed_tiers = set(track.allowed_data_tiers)
        missing_ids = [
            r.isic_id
            for r in unique_records
            if r.license_tier in allowed_tiers and r.isic_id not in dedup_audit.group_id_by_isic
        ]
        if missing_ids:
            raise ValueError(
                f"Dedup audit '{args.reuse_dedup_audit}' missing {len(missing_ids)} "
                f"eligible isic_ids (first={missing_ids[0]})"
            )
    elif args.embeddings is not None:
        eff_phash_hamming = 2 if args.phash_max_hamming is None else args.phash_max_hamming
        unique_ids = sorted({r.isic_id for r in records})
        emb_matrix, present_mask = load_aligned_embeddings(
            args.embeddings,
            unique_ids,
            track=track,
            enforce_data_tiers=False,
        )
        unique_records, dedup_audit = deduplicate_records(
            records,
            embeddings=emb_matrix,
            embedding_present_mask=present_mask,
            phash_max_hamming=eff_phash_hamming,
            phash_confirm_cosine=args.phash_confirm_cosine,
            embedding_min_cosine=args.embedding_min_cosine,
            max_visual_merge_size=args.max_visual_merge_size,
        )
    else:
        if args.phash_max_hamming is None:
            eff_phash_hamming = -1
            print(
                "WARNING: --embeddings not provided; skipping unconfirmed Level-3 pHash "
                "(provisional L1+L2 splits only; re-run with --embeddings in Phase 1 to "
                "lock full 4-level splits)."
            )
        else:
            eff_phash_hamming = args.phash_max_hamming
        unique_records, dedup_audit = deduplicate_records(
            records,
            phash_max_hamming=eff_phash_hamming,
            phash_confirm_cosine=args.phash_confirm_cosine,
            embedding_min_cosine=args.embedding_min_cosine,
            max_visual_merge_size=args.max_visual_merge_size,
        )

    manifest = build_leakage_free_splits(unique_records, dedup_audit, track)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_split_manifest(manifest, args.output_dir / "split_manifest.json")
    (args.output_dir / "dedup_audit.json").write_text(
        dedup_audit.model_dump_json(indent=2), encoding="utf-8"
    )
    print(
        f"Track={manifest.track_id} ({manifest.eval_protocol}): "
        f"unique={dedup_audit.unique_isic_count}, groups={dedup_audit.num_groups}, "
        f"max_group={dedup_audit.max_group_size}, "
        f"l3_links={dedup_audit.level3_phash_links}, "
        f"l4_links={dedup_audit.level4_embedding_links}, "
        f"skipped_percolation={dedup_audit.skipped_percolation_links}, "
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
    limits = httpx.Limits(
        max_connections=max(32, args.workers * 2),
        max_keepalive_connections=max(16, args.workers),
    )
    with httpx.Client(timeout=args.timeout, limits=limits) as http_client:

        def _load_image(rec: ISICRecord) -> Image.Image | None:
            if not rec.image_url:
                return None
            last_exc: Exception | None = None
            for attempt in range(max(1, args.max_retries)):
                try:
                    resp = http_client.get(rec.image_url)
                    status = getattr(resp, "status_code", 200)
                    if status in (429, 500, 502, 503, 504):
                        if attempt < args.max_retries - 1:
                            time.sleep(min(10.0, 0.5 * (2**attempt)))
                            continue
                    resp.raise_for_status()
                    with Image.open(io.BytesIO(resp.content)) as img:
                        return img.convert("RGB")
                except httpx.HTTPError as exc:
                    last_exc = exc
                    if attempt < args.max_retries - 1:
                        time.sleep(min(10.0, 0.5 * (2**attempt)))
            raise RuntimeError(f"Failed downloading {rec.isic_id}: {last_exc}")

        def _on_shard(entry: ShardEntry, done: int, total: int, elapsed: float) -> None:
            mb = entry.size_bytes / (1024 * 1024)
            sync_tag = " [synced]" if args.sync_dir is not None else ""
            print(
                f"  [{done}/{total}] {entry.shard_name}: {entry.num_samples} imgs, "
                f"{mb:.1f} MiB, sha256={entry.sha256[:10]}, {elapsed:.1f}s{sync_tag}"
            )

        manifest = build_webdataset_shards(
            records,
            _load_image,
            args.output_dir,
            target_size=args.target_size,
            quality=args.quality,
            max_samples_per_shard=args.max_per_shard,
            num_workers=args.workers,
            resume=args.resume,
            sync_dir=args.sync_dir,
            verify_existing=args.verify_existing,
            on_shard_complete=_on_shard,
        )
    print(
        f"Built {len(manifest.shards)} shards "
        f"({manifest.total_samples} images, failed={manifest.failed_count}) -> {args.output_dir}"
    )
    return 0


def _cmd_extract_embeddings(args: argparse.Namespace) -> int:
    track = load_track_config(args.track) if args.track is not None else None
    spec = get_backbone_entry(args.backbone)
    if track is not None:
        ProvenanceGuard.validate(track, weight_licenses=[spec.weight_license], strict=True)

    encoder = build_encoder(
        args.backbone,
        model_id=args.model_id,
        device=args.device,
        precision=args.precision,
        img_size=args.img_size,
        checkpoint_path=args.checkpoint,
        panderm_repo=args.panderm_repo,
    )

    def _on_shard(
        shard_name: str,
        num_samples: int,
        done: int,
        total: int,
        elapsed: float,
    ) -> None:
        rate = (num_samples / elapsed) if elapsed > 1e-6 else 0.0
        sync_tag = " [synced]" if args.sync_dir is not None else ""
        print(
            f"  [{done}/{total}] {shard_name}: {num_samples} imgs "
            f"({elapsed:.1f}s, {rate:.1f} img/s){sync_tag}"
        )

    manifest = extract_embeddings_from_shards(
        args.shards_dir,
        encoder,
        args.output_dir,
        batch_size=args.batch_size,
        dtype=args.dtype,
        track=track,
        resume=args.resume,
        sync_dir=args.sync_dir,
        verify_existing=args.verify_existing,
        max_shards=args.max_shards,
        on_shard_complete=_on_shard,
    )
    print(
        f"Extracted {manifest.num_samples}x{manifest.embedding_dim} ({manifest.dtype}) "
        f"for {manifest.backbone_key} -> {args.output_dir} "
        f"(sha256={manifest.embeddings_sha256[:12]})"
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


def _cmd_run_phase1_probes(args: argparse.Namespace) -> int:
    manifest = load_split_manifest(args.splits)
    holdout_sites = [fold.holdout_site for fold in manifest.folds]
    touched_holdouts = authorize_holdout_evaluation(
        holdout_sites,
        ledger_path=args.ledger,
        hitl_approved_by=args.hitl_approved_by,
        surface_manifest=args.surface_manifest,
    )

    records = parquet_to_records(args.registry)
    track = load_track_config(args.track)
    policy = load_policy_gate_config(args.policy) if args.policy else None
    dedup_audit = (
        DedupAuditResult.model_validate_json(args.dedup_audit.read_text(encoding="utf-8"))
        if args.dedup_audit is not None
        else None
    )
    artifacts_dir = (args.output_dir / "artifacts") if args.save_artifacts else None

    report = run_phase1_probe_evaluation(
        records,
        manifest,
        args.embeddings,
        track,
        probe_type=args.probe,
        dedup_audit=dedup_audit,
        ood_embedding_dirs=args.ood_embeddings or None,
        policy=policy,
        n_bootstrap=args.n_bootstrap,
        inner_folds=args.inner_folds,
        cbr_top_k=args.cbr_top_k,
        exclude_train_sites=args.exclude_train_sites,
        stress_test_sites=args.stress_test_sites,
        hard_mimic_weight=args.hard_mimic_weight,
        inner_cv_mode=args.inner_cv_mode,
        calibrate_prior_bias=args.calibrate_prior_bias,
        threshold_mode=args.threshold_mode,
        min_site_positives=args.min_site_positives,
        min_site_target_sensitivity=args.min_site_target_sensitivity,
        conformal_max_samples=args.conformal_max_samples,
        artifacts_dir=artifacts_dir,
    )
    save_phase1_probe_report(report, args.output_dir)
    if touched_holdouts:
        hb_vals = [
            f.vision_only_hard_biopsy_auroc
            for f in report.folds
            if f.vision_only_hard_biopsy_auroc is not None
        ]
        gs_vals = [
            f.test_green_specificity for f in report.folds if f.test_green_specificity is not None
        ]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = args.run_id or f"holdout_phase1_{stamp}_{uuid.uuid4().hex[:6]}"
        status = record_holdout_evaluation(
            ledger_path=args.ledger,
            run_id=run_id,
            track_id=report.track_id,
            command_name="run-phase1-probes",
            touched_sites=touched_holdouts,
            hitl_approved_by=str(args.hitl_approved_by),
            external_report_path=str(args.output_dir / "phase1_probe_report.json"),
            gate_decision=report.gate_verdict.decision if report.gate_verdict else "BLOCK_DEPLOY",
            failed_checks=list(report.gate_verdict.failed_checks) if report.gate_verdict else [],
            macro_auroc=report.macro_vision_auroc,
            hard_biopsy_auroc=(sum(hb_vals) / len(hb_vals)) if hb_vals else None,
            worst_green_specificity=min(gs_vals) if gs_vals else None,
        )
        print(
            f"Recorded holdout audit '{run_id}' -> {args.ledger} "
            f"(global_promotions={status.external_promotions_used}/3)"
        )
    print(
        f"Phase 1 ({report.track_id} / {report.probe_type} / "
        f"backbones={','.join(report.backbone_keys)}): "
        f"macro_vision={report.macro_vision_auroc} vs meta={report.macro_metadata_auroc} "
        f"(gain={report.macro_auroc_gain_over_metadata})"
    )
    for fold in report.folds:
        if fold.vision_auroc_ci is None:
            print(f"  [{fold.holdout_site}] SKIPPED ({fold.note})")
        else:
            dp = fold.delong_vs_metadata.p_value if fold.delong_vs_metadata else 1.0
            print(
                f"  [{fold.holdout_site}] Vis={fold.vision_auroc_ci.value:.4f} | "
                f"Meta={fold.metadata_auroc:.4f} | Gain={fold.auroc_gain_over_metadata:+.4f} "
                f"(p={dp:.2e}) | HardBiopsy={fold.vision_only_hard_biopsy_auroc}"
            )
    if report.gate_verdict is not None:
        print(
            f"Policy Gate Verdict: {report.gate_verdict.decision} "
            f"(failed={report.gate_verdict.failed_checks})"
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


def _cmd_train_convnext(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    manifest = load_split_manifest(args.splits)
    track = load_track_config(args.track)
    dedup_audit = (
        DedupAuditResult.model_validate_json(args.dedup_audit.read_text(encoding="utf-8"))
        if args.dedup_audit is not None
        else None
    )
    cfg = ConvNeXtTrainConfig(
        model_name=args.model_name,
        img_size=args.img_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        precision=args.precision,
        grad_checkpointing=args.grad_checkpointing,
        num_workers=args.num_workers,
        exclude_train_sites=args.exclude_train_sites,
        hard_mimic_weight=args.hard_mimic_weight,
        val_mode=args.val_mode,
        val_min_site_positives=args.val_min_site_positives,
        val_num_sites=args.val_num_sites,
        calibrate_prior_bias=args.calibrate_prior_bias,
        use_scale_jitter=args.use_scale_jitter,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )
    report = train_convnext_folds(
        records,
        manifest,
        args.shards_dir,
        track,
        args.output_dir,
        config=cfg,
        dedup_audit=dedup_audit,
        fold_filter=args.folds or None,
        sync_dir=args.sync_dir,
        resume=args.resume,
        export_onnx=args.export_onnx,
    )
    print(
        f"Phase 2 ConvNeXtV2 ({report.track_id} / {report.model_name}): "
        f"folds={len(report.folds)}, macro_test_auroc={report.macro_test_auroc}"
    )
    return 0


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    rep = export_checkpoint_to_onnx(
        args.checkpoint,
        args.output,
        model_name=args.model_name,
        img_size=args.img_size,
        opset_version=args.opset,
        tolerance=args.tolerance,
    )
    print(
        f"Exported ONNX -> {rep.onnx_path} "
        f"(sha256={rep.onnx_sha256[:12]}, max_abs_diff={rep.max_abs_diff:.2e}, "
        f"parity_passed={rep.parity_passed})"
    )
    return 0


def _cmd_eval_phase2_fusion(args: argparse.Namespace) -> int:
    manifest = load_split_manifest(args.splits)
    holdout_sites = [fold.holdout_site for fold in manifest.folds]
    touched_holdouts = authorize_holdout_evaluation(
        holdout_sites,
        ledger_path=args.ledger,
        hitl_approved_by=args.hitl_approved_by,
        surface_manifest=args.surface_manifest,
    )

    records = parquet_to_records(args.registry)
    track = load_track_config(args.track)
    policy = load_policy_gate_config(args.policy) if args.policy else None
    report = evaluate_phase2_fusion(
        records,
        manifest,
        track,
        cnn_dir=args.cnn_dir,
        phase1_dir=args.phase1_dir,
        extra_phase1_dirs=args.extra_phase1_dirs,
        onnx_report_path=args.onnx_report,
        cnn_weight=args.cnn_weight,
        fusion_mode=args.fusion_mode,
        threshold_mode=args.threshold_mode,
        exclude_tbp_sites=args.exclude_tbp_sites,
        min_site_positives=args.min_site_positives,
        min_site_target_sensitivity=args.min_site_target_sensitivity,
        calibrate_prior_bias=args.calibrate_prior_bias,
        policy=policy,
    )
    save_phase2_fusion_report(report, args.output_dir)
    if touched_holdouts:
        hb_vals = [
            f.vision_only_hard_biopsy_auroc
            for f in report.folds
            if f.vision_only_hard_biopsy_auroc is not None
        ]
        gs_vals = [
            f.test_green_specificity for f in report.folds if f.test_green_specificity is not None
        ]
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_id = args.run_id or f"holdout_phase2_{stamp}_{uuid.uuid4().hex[:6]}"
        status = record_holdout_evaluation(
            ledger_path=args.ledger,
            run_id=run_id,
            track_id=report.track_id,
            command_name="eval-phase2-fusion",
            touched_sites=touched_holdouts,
            hitl_approved_by=str(args.hitl_approved_by),
            external_report_path=str(args.output_dir / "phase2_fusion_report.json"),
            gate_decision=report.gate_verdict.decision if report.gate_verdict else "BLOCK_DEPLOY",
            failed_checks=list(report.gate_verdict.failed_checks) if report.gate_verdict else [],
            macro_auroc=report.macro_ensemble_auroc,
            hard_biopsy_auroc=(sum(hb_vals) / len(hb_vals)) if hb_vals else None,
            worst_green_specificity=min(gs_vals) if gs_vals else None,
        )
        print(
            f"Recorded holdout audit '{run_id}' -> {args.ledger} "
            f"(global_promotions={status.external_promotions_used}/3)"
        )
    print(
        f"Phase 2 Fusion ({report.track_id}): macro_cnn={report.macro_cnn_auroc}, "
        f"macro_vit={report.macro_vit_auroc}, macro_ensemble={report.macro_ensemble_auroc}, "
        f"gain={report.macro_auroc_gain_over_metadata}"
    )
    if report.gate_verdict is not None:
        print(
            f"Policy Gate Verdict: {report.gate_verdict.decision} "
            f"(failed={report.gate_verdict.failed_checks})"
        )
    return 0


def _cmd_package_bundle(args: argparse.Namespace) -> int:
    track = load_track_config(args.track)
    fusion_rep = Phase2FusionReport.model_validate_json(
        args.fusion_report.read_text(encoding="utf-8")
    )
    verdict_str = fusion_rep.gate_verdict.decision if fusion_rep.gate_verdict else "BLOCK_DEPLOY"
    if args.generate_keys_dir is not None:
        args.generate_keys_dir.mkdir(parents=True, exist_ok=True)
        priv_pem, pub_pem = generate_ed25519_keypair()
        (args.generate_keys_dir / "bundle_ed25519_private.pem").write_bytes(priv_pem)
        (args.generate_keys_dir / "bundle_ed25519_public.pem").write_bytes(pub_pem)
    elif args.private_key is not None:
        priv_pem = args.private_key.read_bytes()
        if args.output_key_pub is None:
            raise ValueError("--output-key-pub is required when using --private-key")
        pub_pem = args.output_key_pub.read_bytes()
    else:
        raise ValueError(
            "Provide either --private-key (with --output-key-pub) or --generate-keys-dir"
        )

    backbones = [
        BackboneSpec(
            name=f"{track.track_id.value}_backbone_{i}",
            weight_license=wl,
            role="cnn_or_vit",
        )
        for i, wl in enumerate(fusion_rep.weight_licenses or [WeightLicense.MIT])
    ]
    manifest = SignedBundleManifest(
        bundle_id=args.bundle_id,
        track_id=TrackId(fusion_rep.track_id),
        backbones=backbones,
        data_license_tiers=fusion_rep.data_license_tiers,
        cbr_license_tiers=fusion_rep.data_license_tiers,
        ood_license_tiers=fusion_rep.data_license_tiers,
        calibration_license_tiers=fusion_rep.data_license_tiers,
        policy_gate_verdict=verdict_str,
        calibration_temperature=fusion_rep.min_calibration_temperature,
    )
    manifest_path = create_signed_bundle(args.bundle_dir, manifest, track, priv_pem)
    verified = verify_signed_bundle(args.bundle_dir, track, pub_pem)
    if args.output_key_pub is not None and args.generate_keys_dir is not None:
        args.output_key_pub.parent.mkdir(parents=True, exist_ok=True)
        args.output_key_pub.write_bytes(pub_pem)
    print(
        f"Signed & verified bundle '{verified.bundle_id}' ({verified.track_id.value}, "
        f"files={len(verified.files)}) -> {manifest_path}"
    )
    return 0


def _cmd_verify_surface(args: argparse.Namespace) -> int:
    default_manifest = (args.root / "configs/experiments/immutable_surface.json").resolve()
    expected_req = (
        DEFAULT_REQUIRED_SURFACE_PATHS if args.manifest.resolve() == default_manifest else None
    )
    res = verify_immutable_surface(
        args.manifest,
        root=args.root,
        require_optional=args.require_data,
        expected_required_paths=expected_req,
    )
    if not res.passed:
        print("IMMUTABLE SURFACE CHECK FAILED:")
        for item in res.missing_required:
            print(f"  - MISSING: {item}")
        for item in res.mismatches:
            print(f"  - HASH MISMATCH: {item}")
        return 1
    print(
        f"ALL IMMUTABLE SURFACE GATES VERIFIED "
        f"(checked={res.checked_count}, skipped_optional={len(res.skipped_optional)})."
    )
    return 0


def _parse_branch_oof_specs(tokens: list[str]) -> dict[str, Path]:
    specs: dict[str, Path] = {}
    for tok in tokens:
        if "=" not in tok:
            raise ValueError(f"Expected <name>=<path> for --branch-oof, got '{tok}'.")
        name, raw_path = tok.split("=", 1)
        clean_name = name.strip()
        if not clean_name or not raw_path.strip():
            raise ValueError(f"Invalid --branch-oof spec: '{tok}'.")
        specs[clean_name] = Path(raw_path.strip())
    return specs


def _cmd_eval_inner_candidate(args: argparse.Namespace) -> int:
    records = parquet_to_records(args.registry)
    manifest = load_split_manifest(args.splits)
    track = load_track_config(args.track)
    branch_paths = _parse_branch_oof_specs(args.branch_oof)

    champion: InnerEvalSummary | None = None
    if args.champion_report is not None:
        raw = json.loads(args.champion_report.read_text(encoding="utf-8"))
        champ_payload = raw["summary"] if "summary" in raw else raw
        champion = InnerEvalSummary.model_validate(champ_payload)

    summary = run_inner_evaluation(
        records,
        manifest,
        track,
        branch_paths,
        strategy=args.strategy,
        branch_weights=args.branch_weights,
        exclude_tbp_sites=args.exclude_tbp_sites,
        tbp_calibration_weight=args.tbp_calibration_weight,
        min_site_positives=args.min_site_positives,
        calibrate_prior_bias=args.calibrate_prior_bias,
        target_sensitivity=args.target_sensitivity,
    )
    json_path, md_path, decision = save_inner_eval_report(
        summary,
        args.output_dir,
        champion=champion,
    )
    print(
        f"Inner Eval ({summary.track_id} / {summary.strategy}): "
        f"macro={summary.inner_macro_auroc:.4f}, "
        f"hard_biopsy={summary.inner_hard_biopsy_auroc:.4f}, "
        f"worst_green_spec={summary.inner_worst_site_green_spec:.4f} -> "
        f"{decision.decision} (score={decision.score:.6f}, vetoes={decision.veto_reasons})"
    )
    print(f"Saved: {json_path} & {md_path}")
    return 0


def _cmd_ledger_status(args: argparse.Namespace) -> int:
    policy = CampaignPolicy(
        max_tier1_iterations=args.max_tier1,
        max_consecutive_stalls=args.max_stalls,
        max_external_promotions=args.max_external,
    )
    status = ExperimentLedger(args.ledger).status(policy)
    print(status.model_dump_json(indent=2))
    return 0


def _cmd_record_experiment(args: argparse.Namespace) -> int:
    default_manifest = Path("configs/experiments/immutable_surface.json").resolve()
    expected_req = (
        DEFAULT_REQUIRED_SURFACE_PATHS
        if args.surface_manifest.resolve() == default_manifest
        else None
    )
    res = verify_immutable_surface(
        args.surface_manifest,
        root=Path("."),
        expected_required_paths=expected_req,
    )
    if not res.passed:
        print("Refusing to record experiment: immutable surface check failed.")
        return 1
    policy = CampaignPolicy(
        max_tier1_iterations=args.max_tier1,
        max_consecutive_stalls=args.max_stalls,
        max_external_promotions=args.max_external,
    )
    entry = LedgerEntry.model_validate_json(args.entry_json.read_text(encoding="utf-8"))
    status = ExperimentLedger(args.ledger).record_entry(
        entry,
        policy,
        enforce_global_quota=True,
    )
    print(
        f"Recorded '{entry.hypothesis.run_id}' ({entry.final_status}). "
        f"Tier1={status.tier1_runs}/{policy.max_tier1_iterations}, "
        f"Promotions={status.external_promotions_used}/{policy.max_external_promotions}, "
        f"Champion={status.champion_run_id}"
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    engine = InferenceEngine(
        onnx_path=args.onnx,
        ood_dir=args.ood_dir,
        cbr_dir=args.cbr_dir,
        embeddings_dir=args.embeddings_dir,
        second_branch_parquet=args.second_branch_parquet,
        history_db=None if args.no_save else args.history_db,
        temperature=args.temperature,
        bias=args.bias,
    )
    report = engine.analyze_image(
        args.image,
        patient_id=args.patient_id,
        lesion_id=args.lesion_id,
        diameter_mm=args.diameter_mm,
        anatomical_site=args.anatomical_site,
        clinical_red_flag=args.clinical_red_flag,
        notes=args.notes,
        top_k=args.top_k,
        save_visit=not args.no_save,
    )
    rendered = (
        report.to_markdown()
        if args.format == "markdown"
        else json.dumps(report.to_dict(), indent=2)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    store = LesionHistoryStore(args.history_db)
    if args.patient_id and args.lesion_id:
        records = [
            r.to_dict()
            for r in store.get_lesion_timeline(args.patient_id, args.lesion_id)
        ]
        if args.format == "json":
            print(json.dumps(records, indent=2))
            return 0
        if not records:
            print(f"No visits recorded for {args.patient_id}/{args.lesion_id}.")
            return 0
        print(
            f"Timeline for {args.patient_id}/{args.lesion_id} "
            f"({len(records)} visit(s)):"
        )
        for rec in records:
            print(
                f"  T{rec['visit_index']} | {rec['recorded_at']} | "
                f"prob={rec['calibrated_malignancy_prob']:.4f} | "
                f"zone={rec['triage_zone']} | diam={rec['diameter_mm']}mm | "
                f"flags={rec['escalation_flags']}"
            )
        return 0

    lesions = store.list_lesions()
    if args.format == "json":
        print(json.dumps(lesions, indent=2))
        return 0
    if not lesions:
        print("No lesions recorded in history database.")
        return 0
    print(f"Tracked lesions ({len(lesions)}):")
    for item in lesions:
        print(
            f"  {item['patient_id']}/{item['lesion_id']} | "
            f"visits={item['visit_count']} | latest=T{item['latest_visit_index']} | "
            f"prob={item['latest_calibrated_prob']:.4f} | "
            f"zone={item['latest_triage_zone']}"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn and fastapi are required for 'dermatofusion serve'. "
            "Install with: pip install -e '.[edge]'"
        ) from exc

    from dermatofusion.app import create_app

    app = create_app(
        onnx_path=args.onnx,
        ood_dir=args.ood_dir,
        cbr_dir=args.cbr_dir,
        embeddings_dir=args.embeddings_dir,
        second_branch_parquet=args.second_branch_parquet,
        runtime_dir=args.runtime_dir,
        temperature=args.temperature,
        bias=args.bias,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dermatofusion", description="DermaFusion CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest-isic", help="Ingest ISIC Archive v2 records to Parquet.")
    p_ing.add_argument("--query", default="image_type:dermoscopic")
    p_ing.add_argument("--collections", nargs="*", type=int, default=None)
    p_ing.add_argument("--max-per-collection", type=int, default=None)
    p_ing.add_argument(
        "--index-collections",
        nargs="*",
        default=None,
        help="Collections to index into source_collection_ids ('key', 'all', 'none', or IDs).",
    )
    p_ing.add_argument("--workers", type=int, default=6)
    p_ing.add_argument("--collection-audit-out", type=Path, default=None)
    p_ing.add_argument("--output", type=Path, required=True)
    p_ing.set_defaults(func=_cmd_ingest_isic)

    p_spl = sub.add_parser("audit-splits", help="Run 4-level dedup and generate split manifest.")
    p_spl.add_argument("--registry", type=Path, required=True)
    p_spl.add_argument("--track", type=Path, required=True)
    p_spl.add_argument("--embeddings", type=Path, default=None)
    p_spl.add_argument(
        "--phash-max-hamming",
        type=int,
        default=None,
        help=(
            "Max Hamming distance for Level-3 pHash "
            "(default: 2 when --embeddings is set, -1 provisional L1+L2 when omitted)."
        ),
    )
    p_spl.add_argument("--phash-confirm-cosine", type=float, default=0.96)
    p_spl.add_argument("--embedding-min-cosine", type=float, default=0.985)
    p_spl.add_argument("--max-visual-merge-size", type=int, default=1000)
    p_spl.add_argument(
        "--recanonicalize-hospitals",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_spl.add_argument("--registry-out", type=Path, default=None)
    p_spl.add_argument("--reuse-dedup-audit", type=Path, default=None)
    p_spl.add_argument("--output-dir", type=Path, required=True)
    p_spl.set_defaults(func=_cmd_audit_splits)

    p_sh = sub.add_parser("build-shards", help="Build 512px WebDataset .tar shards.")
    p_sh.add_argument("--registry", type=Path, required=True)
    p_sh.add_argument("--output-dir", type=Path, required=True)
    p_sh.add_argument("--target-size", type=int, default=512)
    p_sh.add_argument("--quality", type=int, default=90)
    p_sh.add_argument("--max-per-shard", type=int, default=1500)
    p_sh.add_argument("--workers", type=int, default=16)
    p_sh.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_sh.add_argument("--sync-dir", type=Path, default=None)
    p_sh.add_argument("--max-retries", type=int, default=4)
    p_sh.add_argument("--timeout", type=float, default=30.0)
    p_sh.add_argument("--verify-existing", action=argparse.BooleanOptionalAction, default=True)
    p_sh.set_defaults(func=_cmd_build_shards)

    p_ext = sub.add_parser(
        "extract-embeddings",
        help="Extract Phase 1 L2-normalized embeddings from WebDataset shards.",
    )
    p_ext.add_argument("--shards-dir", type=Path, required=True)
    p_ext.add_argument(
        "--backbone",
        choices=sorted(BACKBONE_CATALOG),
        required=True,
    )
    p_ext.add_argument("--output-dir", type=Path, required=True)
    p_ext.add_argument("--sync-dir", type=Path, default=None)
    p_ext.add_argument("--track", type=Path, default=None)
    p_ext.add_argument("--model-id", default=None)
    p_ext.add_argument("--checkpoint", type=Path, default=None)
    p_ext.add_argument("--panderm-repo", type=Path, default=None)
    p_ext.add_argument("--img-size", type=int, default=None)
    p_ext.add_argument("--batch-size", type=int, default=64)
    p_ext.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    p_ext.add_argument("--device", default="auto")
    p_ext.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p_ext.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_ext.add_argument("--verify-existing", action=argparse.BooleanOptionalAction, default=True)
    p_ext.add_argument("--max-shards", type=int, default=None)
    p_ext.set_defaults(func=_cmd_extract_embeddings)

    p_mf = sub.add_parser("run-metadata-floor", help="Evaluate MetadataOnlyBaseline floor.")
    p_mf.add_argument("--registry", type=Path, required=True)
    p_mf.add_argument("--splits", type=Path, required=True)
    p_mf.add_argument("--output-dir", type=Path, required=True)
    p_mf.add_argument("--n-bootstrap", type=int, default=500)
    p_mf.set_defaults(func=_cmd_run_metadata_floor)

    p_p1 = sub.add_parser(
        "run-phase1-probes",
        help="Run Phase 1 Foundation Probes, DeLong vs Metadata Floor, OOD, CBR & Calibration.",
    )
    p_p1.add_argument("--registry", type=Path, required=True)
    p_p1.add_argument("--splits", type=Path, required=True)
    p_p1.add_argument("--track", type=Path, required=True)
    p_p1.add_argument("--embeddings", type=Path, nargs="+", required=True)
    p_p1.add_argument("--dedup-audit", type=Path, default=None)
    p_p1.add_argument("--ood-embeddings", type=Path, nargs="*", default=None)
    p_p1.add_argument(
        "--probe",
        choices=["logistic", "logistic_l2", "mlp", "lgbm"],
        default="logistic",
    )
    p_p1.add_argument("--exclude-train-sites", nargs="*", default=[])
    p_p1.add_argument("--stress-test-sites", nargs="*", default=[])
    p_p1.add_argument("--hard-mimic-weight", type=float, default=1.0)
    p_p1.add_argument(
        "--inner-cv-mode",
        choices=["patient_group", "hospital_loho"],
        default="patient_group",
    )
    p_p1.add_argument(
        "--calibrate-prior-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_p1.add_argument(
        "--threshold-mode",
        choices=["pooled", "min_site"],
        default="pooled",
    )
    p_p1.add_argument("--min-site-positives", type=int, default=20)
    p_p1.add_argument("--min-site-target-sensitivity", type=float, default=0.95)
    p_p1.add_argument("--conformal-max-samples", type=int, default=None)
    p_p1.add_argument("--n-bootstrap", type=int, default=500)
    p_p1.add_argument("--inner-folds", type=int, default=3)
    p_p1.add_argument("--cbr-top-k", type=int, default=5)
    p_p1.add_argument("--save-artifacts", action=argparse.BooleanOptionalAction, default=True)
    p_p1.add_argument("--policy", type=Path, default=Path("configs/gates/policy_gates.yaml"))
    p_p1.add_argument("--ledger", type=Path, default=Path("experiments/ledger.jsonl"))
    p_p1.add_argument("--hitl-approved-by", type=str, default=None)
    p_p1.add_argument("--run-id", type=str, default=None)
    p_p1.add_argument(
        "--surface-manifest",
        type=Path,
        default=Path("configs/experiments/immutable_surface.json"),
    )
    p_p1.add_argument("--output-dir", type=Path, required=True)
    p_p1.set_defaults(func=_cmd_run_phase1_probes)

    p_vg = sub.add_parser("verify-gates", help="Verify Policy-as-Code snapshots.")
    p_vg.add_argument("--policy", type=Path, default=Path("configs/gates/policy_gates.yaml"))
    p_vg.add_argument(
        "--snapshots", type=Path, default=Path("configs/gates/reference_snapshots.json")
    )
    p_vg.set_defaults(func=_cmd_verify_gates)

    p_cn = sub.add_parser("train-convnext", help="Fine-tune Phase 2 ConvNeXtV2-Base per fold.")
    p_cn.add_argument("--shards-dir", type=Path, required=True)
    p_cn.add_argument("--registry", type=Path, required=True)
    p_cn.add_argument("--splits", type=Path, required=True)
    p_cn.add_argument("--dedup-audit", type=Path, default=None)
    p_cn.add_argument("--track", type=Path, required=True)
    p_cn.add_argument("--output-dir", type=Path, required=True)
    p_cn.add_argument("--sync-dir", type=Path, default=None)
    p_cn.add_argument("--folds", nargs="*", default=None)
    p_cn.add_argument("--model-name", default="convnextv2_base.fcmae_ft_in22k_in1k_384")
    p_cn.add_argument("--img-size", type=int, default=384)
    p_cn.add_argument("--epochs", type=int, default=6)
    p_cn.add_argument("--batch-size", type=int, default=16)
    p_cn.add_argument("--grad-accum", type=int, default=2)
    p_cn.add_argument("--backbone-lr", type=float, default=3e-5)
    p_cn.add_argument("--head-lr", type=float, default=3e-4)
    p_cn.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p_cn.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p_cn.add_argument("--num-workers", type=int, default=2)
    p_cn.add_argument("--exclude-train-sites", nargs="*", default=[])
    p_cn.add_argument("--hard-mimic-weight", type=float, default=1.0)
    p_cn.add_argument(
        "--val-mode",
        choices=["patient_group", "cross_site"],
        default="patient_group",
    )
    p_cn.add_argument("--val-min-site-positives", type=int, default=20)
    p_cn.add_argument("--val-num-sites", type=int, default=2)
    p_cn.add_argument(
        "--calibrate-prior-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_cn.add_argument(
        "--use-scale-jitter",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_cn.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p_cn.add_argument("--export-onnx", action=argparse.BooleanOptionalAction, default=True)
    p_cn.add_argument("--max-train-samples", type=int, default=None)
    p_cn.add_argument("--max-test-samples", type=int, default=None)
    p_cn.set_defaults(func=_cmd_train_convnext)

    p_ox = sub.add_parser(
        "export-onnx", help="Export ConvNeXtV2 checkpoint to ONNX with parity check."
    )
    p_ox.add_argument("--checkpoint", type=Path, required=True)
    p_ox.add_argument("--model-name", default="convnextv2_base.fcmae_ft_in22k_in1k_384")
    p_ox.add_argument("--img-size", type=int, default=384)
    p_ox.add_argument("--opset", type=int, default=17)
    p_ox.add_argument("--tolerance", type=float, default=1e-4)
    p_ox.add_argument("--output", type=Path, required=True)
    p_ox.set_defaults(func=_cmd_export_onnx)

    p_f2 = sub.add_parser(
        "eval-phase2-fusion", help="Evaluate Phase 2 2-branch fusion & System 1 gates."
    )
    p_f2.add_argument("--registry", type=Path, required=True)
    p_f2.add_argument("--splits", type=Path, required=True)
    p_f2.add_argument("--track", type=Path, required=True)
    p_f2.add_argument("--cnn-dir", type=Path, required=True)
    p_f2.add_argument("--phase1-dir", type=Path, required=True)
    p_f2.add_argument("--extra-phase1-dirs", type=Path, nargs="*", default=[])
    p_f2.add_argument("--onnx-report", type=Path, default=None)
    p_f2.add_argument("--cnn-weight", type=float, default=0.5)
    p_f2.add_argument(
        "--fusion-mode",
        choices=["prob_mean", "logit_mean"],
        default="prob_mean",
    )
    p_f2.add_argument(
        "--threshold-mode",
        choices=["branch_min", "fused_oof_min_site"],
        default="branch_min",
    )
    p_f2.add_argument(
        "--exclude-tbp-sites",
        nargs="*",
        default=["vienna_queensland_milk"],
    )
    p_f2.add_argument("--min-site-positives", type=int, default=20)
    p_f2.add_argument("--min-site-target-sensitivity", type=float, default=0.97)
    p_f2.add_argument(
        "--calibrate-prior-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_f2.add_argument("--policy", type=Path, default=Path("configs/gates/policy_gates.yaml"))
    p_f2.add_argument("--ledger", type=Path, default=Path("experiments/ledger.jsonl"))
    p_f2.add_argument("--hitl-approved-by", type=str, default=None)
    p_f2.add_argument("--run-id", type=str, default=None)
    p_f2.add_argument(
        "--surface-manifest",
        type=Path,
        default=Path("configs/experiments/immutable_surface.json"),
    )
    p_f2.add_argument("--output-dir", type=Path, required=True)
    p_f2.set_defaults(func=_cmd_eval_phase2_fusion)

    p_pb = sub.add_parser("package-bundle", help="Sign and verify an Ed25519 Signed Model Bundle.")
    p_pb.add_argument("--bundle-dir", type=Path, required=True)
    p_pb.add_argument("--track", type=Path, required=True)
    p_pb.add_argument("--bundle-id", required=True)
    p_pb.add_argument("--fusion-report", type=Path, required=True)
    p_pb.add_argument("--private-key", type=Path, default=None)
    p_pb.add_argument("--generate-keys-dir", type=Path, default=None)
    p_pb.add_argument("--output-key-pub", type=Path, default=None)
    p_pb.set_defaults(func=_cmd_package_bundle)

    p_vs = sub.add_parser(
        "verify-surface",
        help="Verify SHA-256 integrity of the immutable evaluation and safety surface.",
    )
    p_vs.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/experiments/immutable_surface.json"),
    )
    p_vs.add_argument("--root", type=Path, default=Path("."))
    p_vs.add_argument("--require-data", action=argparse.BooleanOptionalAction, default=False)
    p_vs.set_defaults(func=_cmd_verify_surface)

    p_ei = sub.add_parser(
        "eval-inner-candidate",
        help="Evaluate a Tier-1 post-hoc strategy strictly inside common_train_pool.",
    )
    p_ei.add_argument("--registry", type=Path, required=True)
    p_ei.add_argument("--splits", type=Path, required=True)
    p_ei.add_argument("--track", type=Path, required=True)
    p_ei.add_argument(
        "--branch-oof",
        nargs="+",
        required=True,
        help="Branch prediction parquets as <name>=<path>.",
    )
    p_ei.add_argument(
        "--strategy",
        choices=["oof_logistic_stack", "oof_logit_mean", "fixed_weights"],
        default="oof_logistic_stack",
    )
    p_ei.add_argument("--branch-weights", type=float, nargs="*", default=None)
    p_ei.add_argument(
        "--exclude-tbp-sites",
        nargs="*",
        default=["vienna_queensland_milk"],
    )
    p_ei.add_argument("--tbp-calibration-weight", type=float, default=0.0)
    p_ei.add_argument("--min-site-positives", type=int, default=20)
    p_ei.add_argument(
        "--calibrate-prior-bias",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p_ei.add_argument("--target-sensitivity", type=float, default=0.95)
    p_ei.add_argument("--champion-report", type=Path, default=None)
    p_ei.add_argument("--output-dir", type=Path, required=True)
    p_ei.set_defaults(func=_cmd_eval_inner_candidate)

    p_ls = sub.add_parser(
        "ledger-status",
        help="Print current ML-agentic campaign status, champion, and remaining quotas.",
    )
    p_ls.add_argument("--ledger", type=Path, default=Path("experiments/ledger.jsonl"))
    p_ls.add_argument("--max-tier1", type=int, default=5)
    p_ls.add_argument("--max-stalls", type=int, default=3)
    p_ls.add_argument("--max-external", type=int, default=3)
    p_ls.set_defaults(func=_cmd_ledger_status)

    p_re = sub.add_parser(
        "record-experiment",
        help="Verify immutable surface, enforce quotas/circuit-breaker, and append ledger entry.",
    )
    p_re.add_argument("--ledger", type=Path, default=Path("experiments/ledger.jsonl"))
    p_re.add_argument(
        "--surface-manifest",
        type=Path,
        default=Path("configs/experiments/immutable_surface.json"),
    )
    p_re.add_argument("--entry-json", type=Path, required=True)
    p_re.add_argument("--max-tier1", type=int, default=5)
    p_re.add_argument("--max-stalls", type=int, default=3)
    p_re.add_argument("--max-external", type=int, default=3)
    p_re.set_defaults(func=_cmd_record_experiment)

    p_pred = sub.add_parser(
        "predict",
        help="Run local RUO inference (preflight + ONNX + longitudinal + System 1).",
    )
    p_pred.add_argument("--image", type=Path, required=True)
    p_pred.add_argument("--onnx", type=Path, default=None)
    p_pred.add_argument("--ood-dir", type=Path, default=None)
    p_pred.add_argument("--cbr-dir", type=Path, default=None)
    p_pred.add_argument("--embeddings-dir", type=Path, default=None)
    p_pred.add_argument("--second-branch-parquet", type=Path, default=None)
    p_pred.add_argument(
        "--history-db",
        type=Path,
        default=Path("runtime_data/dermatofusion.sqlite"),
    )
    p_pred.add_argument("--patient-id", type=str, default=None)
    p_pred.add_argument("--lesion-id", type=str, default=None)
    p_pred.add_argument("--diameter-mm", type=float, default=None)
    p_pred.add_argument("--anatomical-site", type=str, default=None)
    p_pred.add_argument("--clinical-red-flag", action="store_true")
    p_pred.add_argument("--notes", type=str, default="")
    p_pred.add_argument("--temperature", type=float, default=1.719557)
    p_pred.add_argument("--bias", type=float, default=-2.163619)
    p_pred.add_argument("--top-k", type=int, default=5)
    p_pred.add_argument("--no-save", action="store_true")
    p_pred.add_argument("--format", choices=["json", "markdown"], default="json")
    p_pred.add_argument("--output", type=Path, default=None)
    p_pred.set_defaults(func=_cmd_predict)

    p_hist = sub.add_parser(
        "history",
        help="Inspect tracked lesions or a patient/lesion longitudinal timeline.",
    )
    p_hist.add_argument(
        "--history-db",
        type=Path,
        default=Path("runtime_data/dermatofusion.sqlite"),
    )
    p_hist.add_argument("--patient-id", type=str, default=None)
    p_hist.add_argument("--lesion-id", type=str, default=None)
    p_hist.add_argument("--format", choices=["table", "json"], default="table")
    p_hist.set_defaults(func=_cmd_history)

    p_srv = sub.add_parser(
        "serve",
        help="Launch the local offline-first FastAPI RUO web application.",
    )
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--onnx", type=Path, default=None)
    p_srv.add_argument("--ood-dir", type=Path, default=None)
    p_srv.add_argument("--cbr-dir", type=Path, default=None)
    p_srv.add_argument("--embeddings-dir", type=Path, default=None)
    p_srv.add_argument("--second-branch-parquet", type=Path, default=None)
    p_srv.add_argument(
        "--runtime-dir",
        type=Path,
        default=Path("runtime_data"),
    )
    p_srv.add_argument("--temperature", type=float, default=1.719557)
    p_srv.add_argument("--bias", type=float, default=-2.163619)
    p_srv.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
