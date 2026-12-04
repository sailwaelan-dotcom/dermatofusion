# DermaFusion

Dual-Track SOTA dermatology vision + decision system (Research Use Only).

## Architecture Overview

DermaFusion couples **2+ complementary vision branches** with a deterministic **System 1 atomic decision resolver** (`resolve_triage_decision`), protected by strict Dual-Track provenance isolation and Policy-as-Code CI gates:

- **Track C (Dual-Track Airtight)**: Single Apache-2.0 codebase producing strictly isolated Signed Model Bundles:
  - `commercial_osi` / `commercial_plus`: `OSI_PERMISSIVE` (`CC-0`/`CC-BY`) data + commercial-compatible backbones (`ConvNeXtV2-Base`, `DINOv2`/`DINOv3`, `MedSigLIP-448`), evaluated on 3 external sites (`MSKCC`, `HIBA`, `Sydney RPA`).
  - `research_sota`: adds `NC_RESEARCH` (`BCN20000`, `MILK10k`, `HAM10000`, `BALD`) + `PanDerm`/`DermLIP`, evaluated with strict **5-fold Leave-One-Hospital-Out (LOHO)**.
- **4-Level Deduplication**: `isic_id` merge (with 33 key ISIC collections indexed into `source_collection_ids`) -> `patient_id`/`lesion_id` grouping -> 64-bit `pHash` Hamming clustering -> `DINOv2` cosine similarity clustering (`>= 0.95`).
- **Eval-First Discipline**: Mandatory `MetadataOnlyBaseline` (`age_approx`, `sex`, `anatom_site`, `clin_size_long_diam_mm`) floor with paired Sun & Xu DeLong test (`p < 0.01`, `>= +0.08` AUROC) and stratified bootstrap 95% CI.
- **Phase 1 ML, OOD, CBR & Calibration**: Resumable multi-backbone embedding extraction, out-of-fold probes (`logistic`, `mlp`, `lgbm`), regularized Mahalanobis + cosine k-NN OOD detection, cosine Case-Based Retrieval (`CBR`), constrained `T >= 1.0` calibration, and conformal prediction sets.
- **System 1 Atomic Decision Resolver**: Single pure state resolver enforcing `T >= 1.0`, Bayes prior-shift adaptation, and zero silent `GREEN` on `BRANCH_OFFLINE`, `OOD_ABSTAIN`, high branch disagreement, or longitudinal escalation.
- **Signed Model Bundles**: Ed25519 + SHA-256 verification coupled with `ProvenanceGuard`.

## Project Status

| Stage | Scope | Status |
|---|---|---|
| **Phase 0** | ISIC v2 client, 33 key collections, `diagnosis_1`-first taxonomy, hospital canonicalization, parallel resumable 512px WebDataset shards, 4-level dedup, `MetadataOnlyBaseline` | **Verified (152,944 imgs / 102 shards)** |
| **Phase 1** | Multi-backbone embedding extractor (`DINOv2`, `EVA02-Large`, `DINOv3`, `MedSigLIP-448`, `DermLIP`, `PanDerm`), Foundation Probes, DeLong vs Metadata Floor, OOD, CBR, `T >= 1.0` & conformal calibration | **Ready** |
| **System 1 & Governance** | `resolve_triage_decision`, `ProvenanceGuard`, 12 Policy-as-Code gates, Ed25519 `SignedModelBundle` | **Ready** |
| **Phase 2** | End-to-end `ConvNeXtV2-Base` fine-tuning (`phase2/convnext_trainer.py`), multi-ViT + CNN logit fusion + System 1 (`fusion_eval.py`), ONNX export + parity (`<= 1e-4`), `package-bundle` Ed25519 CLI | **Executed on L4 (`macro_cnn=0.8563`); Promo 2/3 `macro_ens=0.8570` (`BLOCK_DEPLOY`: `hard_biopsy=0.7959`, `sydney_rpa` sens)** |
| **Phase 3** | Autonomous ML-Agentic Harness (`src/dermatofusion/experiments/`, SHA-256 immutable surface, Inner Cross-Site CV, Simpson veto, `experiments/ledger.jsonl` with 3-promotion quota, `ColabBackend`, `.agents/` workflow) | **Campaigns #1–#3 done; External Promos `2/3` recorded (`1/3` left)** |

## Documentation

- **[Architecture Technique Détaillée](docs/ARCHITECTURE.md)** — Vision, Dual-Track, taxonomie, dédup 4 niveaux, Phase 1 (Probes/OOD/CBR/Calibration), System 1 & Policy Gates.
- **[ADR-001 : Audit & Cleaning des 153k Données ISIC](docs/ADR_001_DATA_CLEANING.md)** — Retour d'expérience chiffré (33 collections, anti-percolation `pHash64`, quarantaine stricte, plancher métadonnées).
- **[ADR-002 : Étude Empirique Phase 2 & Phase 3 (`commercial_osi`)](docs/ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)** — Traçabilité complète des campagnes #1–#3, Promotions `1–2/3` (`BLOCK_DEPLOY`), autopsie `sydney_rpa_clinical`, Paradoxe de Simpson et incidents Colab headless.
- **[Runbook Google Colab (153k ISIC)](docs/COLAB_RUNBOOK.md)** — Procédure complète en 2 étapes (CPU puis GPU), Colab Secrets, reprise multi-VM et dépannage.
- **[Référence CLI](docs/CLI_REFERENCE.md)** — Toutes les commandes `dermatofusion` et leurs options.
- **[Politique de Sécurité](SECURITY.md)** — Règles RUO, hygiène des secrets/clés et confinement des données.

## Local Dev Setup (Windows / Linux, Python 3.12)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

## Colab + Google Drive Two-Stage Workflow

1. **Stage 1 (CPU Runtime)**: Run [phase0_cpu_ingest_and_shards.ipynb](runners/colab/phase0_cpu_ingest_and_shards.ipynb) to ingest ~153k ISIC records, index key collections, and build sequential `512x512` WebDataset `.tar` shards on NVMe with shard-by-shard atomic Drive sync and automatic `runtime.unassign()`.
2. **Stage 2 (GPU L4/A100 Runtime)**: Run [phase1_gpu_embeddings_and_probes.ipynb](runners/colab/phase1_gpu_embeddings_and_probes.ipynb) to `rsync` shards back to NVMe, extract Phase 1 embeddings (`dinov2_large_reg4`, `dinov3_large`, `medsiglip_448`, `dermlip`), run Level-4 `audit-splits`, `run-metadata-floor`, and `run-phase1-probes`, then release the GPU runtime automatically.
