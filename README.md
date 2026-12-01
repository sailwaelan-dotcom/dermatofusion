# DermaFusion

Dual-Track SOTA dermatology vision + decision system (Research Use Only).

## Architecture Highlights

- **Track C (Dual-Track Airtight)**: Single Apache-2.0 codebase producing strictly isolated Signed Model Bundles:
  - `commercial_osi` / `commercial_plus`: `CC-0/CC-BY` data + commercial-compatible backbones (`ConvNeXtV2`, `DINOv2`/`DINOv3`, `MedSigLIP-448`), evaluated on 3 external sites (`MSKCC`, `HIBA`, `Sydney RPA`).
  - `research_sota`: adds `CC-BY-NC` (`BCN20000`, `MILK10k`, `HAM10000`, `BALD`) + `PanDerm`/`DermLIP`, evaluated with strict **5-fold Leave-One-Hospital-Out (LOHO)**.
- **4-Level Deduplication**: `isic_id` merge -> `patient_id`/`lesion_id` grouping -> 64-bit `pHash` Hamming clustering -> `DINOv2` cosine similarity clustering (`>= 0.95`).
- **Eval-First Discipline**: Mandatory `MetadataOnlyBaseline` (`age_approx`, `sex`, `anatom_site`, `clin_size_long_diam_mm`) floor with DeLong test (`p < 0.01`, `>= +0.08` AUROC) and stratified bootstrap 95% CI.
- **Atomic Decision Resolver**: Single pure state resolver enforcing `T >= 1.0`, Bayes prior-shift adaptation, and zero silent `GREEN` on `BRANCH_OFFLINE`, `OOD_ABSTAIN`, or longitudinal escalation.
- **Signed Model Bundles**: Ed25519 + SHA-256 verification coupled with `ProvenanceGuard`.

## Local Dev Setup (Windows / Linux, Python 3.12)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

## Colab + Google Drive WebDataset & Phase 1 Embeddings Workflow

1. **Key Collection Indexing (`ingest-isic`)**: `dermatofusion ingest-isic --query 'image_type:dermoscopic' --index-collections key` indexes key ISIC Archive v2 collections (`source_collection_ids`) and promotes anonymous site-specific cohorts (e.g. `MSK-1..5`) to their canonical `hospital_cluster`.
2. **Parallel Resumable Shards (`build-shards`)**: Google Drive stores sequential `512x512` WebDataset `.tar` shards (`~100 MB/shard`) and Parquet registries — never train on individual JPEGs over Drive FUSE. `dermatofusion build-shards --workers 24 --resume --sync-dir <DRIVE>/shards` downloads/resizes in parallel on local NVMe and atomically syncs each completed shard + manifest to Drive.
3. **Phase 1 Multi-Backbone Embeddings (`extract-embeddings`)**: Extracts L2-normalized embeddings (`dinov2_large_reg4`, `dinov3_large`, `medsiglip_448`, `dermlip`, `panderm_large`) shard-by-shard with Drive sync and `pre_norm_l2` preservation, feeding Level-4 dedup (`audit-splits --embeddings`), Foundation Probes, OOD, and CBR.
4. **Phase 1 Foundation Probes, OOD, CBR & Calibration (`run-phase1-probes`)**: Trains out-of-fold probes (`logistic`, `mlp`, `lgbm`), fits `T >= 1.0` calibration & conformal sets, evaluates paired DeLong vs `MetadataOnlyBaseline`, builds provenance-safe OOD + CBR indexes, and checks Policy-as-Code gates.
5. **Two-Stage Colab Launchers**: Run `runners/colab/phase0_cpu_ingest_and_shards.ipynb` on a **CPU** runtime first, then `runners/colab/phase1_gpu_embeddings_and_probes.ipynb` on a **GPU (L4/A100)** runtime; both sync shard-by-shard to Drive and call `runtime.unassign()` on completion.
