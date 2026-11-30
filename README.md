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

## Colab + Google Drive WebDataset Workflow

1. Google Drive stores sequential `512x512` WebDataset `.tar` shards (`~100 MB/shard`) and Parquet registries — never train on individual JPEGs over Drive FUSE.
2. Each Colab worker (`runners/colab/phase0_ingest_shards_and_dedup.ipynb`) copies shards to local NVMe (`/content/`), runs CLI commands, and syncs locked manifests and checkpoints back to Drive.
