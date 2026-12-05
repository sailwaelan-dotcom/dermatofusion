# DermaFusion

**English** | [Français](README.fr.md) | [Guide Médecins, CMO & DPO (Non-Tech)](README.clinical.md)

[![CI](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml/badge.svg)](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Status: Research Use Only](https://img.shields.io/badge/Status-Research%20Use%20Only%20(BLOCK__DEPLOY)-red)

> **Research Use Only (RUO) — Not a Medical Device (SaMD / CE / FDA).**  
> DermaFusion enforces a strict Policy-as-Code **`BLOCK_DEPLOY`** verdict across all tested single-image models (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`). It is published as an open, reproducible ML & clinical-safety engineering case study.

---

## Key Empirical Results (152,944 ISIC Images, Strict 5-Fold LOHO)

| Track & Model | Scope | Macro AUROC | `mskcc` | `hiba` | `sydney_rpa` | `Hard-Biopsy` | Min Sens | Min Green Spec | Gate Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Metadata Floor** (`floor_v2`) | `94k` / 3 sites | `0.7488` | `0.7292` | `0.8470` | `0.6702` | — | — | — | Tabular baseline |
| **`commercial_osi` Promo 2/3** (`0.75 ConvNeXtV2 + 0.25 ViT`) | `94k` / 3 *(v1)* | **`0.8570`** | `0.9109` | `0.9463` | `0.7166` | `0.7959` | `83.3%` | `40.6%` | `BLOCK_DEPLOY` |
| **`commercial_osi_v2`** (`EVA-02 clin_l2`, no `MEL-SELF`) | `94k` / 3 *(v2)* | `0.8263` | `0.8833` | `0.9301` | `0.6655` | `0.7521` | **`99.2%`** | `2.7%` | `BLOCK_DEPLOY` |
| **`commercial_plus_v2`** (`MedSigLIP-448 + DINOv2`) | `94k` / 3 *(v2)* | `0.8156` | `0.9032` | `0.9418` | `0.6017` | `0.7510` | **`98.7%`** | `6.2%` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`DermLIP`, 5-fold LOHO) | **`153k` / 5** | **`0.8950`** | `0.9356` | `0.9862` | `0.6923` | **`0.8458`** | `89.5%` | `2.2%` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`MedSigLIP-448`, 5-fold LOHO) | **`153k` / 5** | `0.8815` | `0.8898` | `0.9408` | **`0.7164`** | `0.7852` | **`98.2%`** *(5/5)* | `2.9%` | `BLOCK_DEPLOY` |

**Core Scientific Takeaway**: Across 4/5 hospital cohorts (`Barcelona`, `Vienna/Queensland/MILK`, `MSKCC`, `HIBA`), DermaFusion achieves `0.89–0.96` AUROC (`+0.15` to `+0.16` over metadata), `ECE = 0.003–0.015`, and `100%` non-skin OOD abstention. On `sydney_rpa` (millimetric *in situ* melanomas vs excised atypical nevi), single-image dermoscopy plateaus at `0.69–0.72` AUROC regardless of dataset size (`94k -> 153k`) or VLM specialization — motivating the empirically calibrated **longitudinal `T0 -> T1` engine** (`ADR-005`).

---

## Local RUO Workbench UI Showcase (3 System 1 Triage Verdicts)

> **Public-Domain & GDPR Notice**: The 3 screenshots below showcase real dual-branch inference (`ConvNeXtV2` ONNX + `DINOv2` + OOD/CBR) using **3 publicly accessible, de-identified `CC-0` (Public Domain) examples** from the ISIC Archive (`ISIC_0000409`, `ISIC_0000410`, `ISIC_0000393`, `Attribution: Anonymous`). No private patient data or clinical datasets are stored in this repository, and nothing breaches GDPR outside these 3 public illustrative examples.

| Verdict | Public `CC-0` Example | Screenshot |
|---|---|---|
| **Green (`GREEN_LOW_RISK`)** | `ISIC_0000409` (`CC-0`, `nevus`, fused prob `0.030`, `0` alerts) | ![DermaFusion Green Low Risk](docs/assets/ui_green_cc0.png) |
| **Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** | `ISIC_0000410` (`CC-0`, `melanoma`, `PREFLIGHT_FAILED` blocks silent green) | ![DermaFusion Amber Suspect](docs/assets/ui_amber_cc0.png) |
| **Red (`RED_PRIORITY_DERMATOLOGY`)** | `ISIC_0000393` (`CC-0`, `melanoma`, fused prob `0.639`, `HIGH_ENSEMBLE_DISAGREEMENT`) | ![DermaFusion Red Priority](docs/assets/ui_red_cc0.png) |

---

## Architecture Overview

DermaFusion couples **2+ complementary vision branches** with a deterministic **System 1 atomic decision resolver** ([resolver.py](src/dermatofusion/decision/resolver.py)), protected by strict Dual-Track provenance isolation and Policy-as-Code CI gates:

- **Track C (Dual-Track Airtight)**: Single Apache-2.0 codebase producing strictly isolated Signed Model Bundles:
  - `commercial_osi` / `commercial_plus`: `OSI_PERMISSIVE` (`CC-0`/`CC-BY`) data + commercial-compatible backbones (`ConvNeXtV2-Base`, `DINOv2`/`EVA-02`, `MedSigLIP-448`), evaluated on 3 external sites (`MSKCC`, `HIBA`, `Sydney RPA`).
  - `research_sota`: adds `NC_RESEARCH` (`BCN20000`, `MILK10k`, `HAM10000`, `BALD`) + `PanDerm`/`DermLIP`, evaluated with strict **5-fold Leave-One-Hospital-Out (LOHO)**.
- **4-Level Deduplication**: `isic_id` merge (33 key ISIC collections indexed into `source_collection_ids`) -> `patient_id`/`lesion_id` grouping -> 64-bit `pHash` Hamming clustering -> `DINOv2` cosine similarity clustering (`>= 0.95`).
- **Eval-First Discipline**: Mandatory `MetadataOnlyBaseline` floor with paired Sun & Xu DeLong test (`p < 0.01`, `>= +0.08` AUROC) and stratified bootstrap 95% CI.
- **System 1 Atomic Decision Resolver**: Enforces `T >= 1.0`, Bayes prior-shift adaptation, and **zero silent `GREEN_LOW_RISK`** on `BRANCH_OFFLINE`, `OOD_ABSTAIN`, `PREFLIGHT_FAILED`, high branch disagreement, or longitudinal escalation.
- **Local Offline-First RUO Workbench**: CPU ONNX (`ConvNeXtV2-Base`), optional verified `PrecomputedDINOv2Bank`, SQLite WAL longitudinal tracking (`T0 -> T1`, `0.18`/`0.35` calibrated visual drift), Top-K CBR, and hardened FastAPI UI.
- **Signed Model Bundles**: Ed25519 + SHA-256 verification coupled with `ProvenanceGuard`.

---

## Project Status

| Stage | Scope | Status |
|---|---|---|
| **Phase 0** | ISIC v2 client, 33 key collections, `diagnosis_1`-first taxonomy, hospital canonicalization, parallel resumable 512px WebDataset shards, 4-level dedup, `MetadataOnlyBaseline` | **Verified (152,944 imgs / 102 shards)** |
| **Phase 1** | Multi-backbone embedding extractor (`DINOv2`, `EVA02-Large`, `DINOv3`, `MedSigLIP-448`, `DermLIP`, `PanDerm`), Foundation Probes, DeLong vs Metadata Floor, OOD, CBR, `T >= 1.0` & conformal calibration | **Ready** |
| **System 1 & Governance** | `resolve_triage_decision`, `ProvenanceGuard`, 12 Policy-as-Code gates, Ed25519 `SignedModelBundle` | **Ready** |
| **Phase 2** | End-to-end `ConvNeXtV2-Base` fine-tuning (`phase2/convnext_trainer.py`), multi-ViT + CNN logit fusion + System 1 (`fusion_eval.py`), ONNX export + parity (`<= 1e-4`), `package-bundle` Ed25519 CLI | **Executed (v1 L4 `0.8563`; v2 A100 `0.8147`; Promo 2/3 `0.8570` `BLOCK_DEPLOY`)** |
| **Phase 3 & Splits v2** | Autonomous ML-Agentic Harness (`src/dermatofusion/experiments/`, SHA-256 immutable surface, `experiments/ledger.jsonl`), `mel_self_mobile` separation (`hospitals.py`) & `--stress-test-sites` | **Campaigns #1–#3, Promos `2/3` (`1/3` left), `commercial_osi_v2` (ADR-003), `commercial_plus_v2` & `research_sota_v2` 5-fold LOHO (ADR-004)** |
| **Full Package (RUO Local)** | Image preflight (`inference/preflight.py`), empirically calibrated SQLite WAL longitudinal engine (`longitudinal/`), ONNX + System 1 CLI (`predict`, `history`, `serve`), offline FastAPI RUO app (`app/`) | **Implemented & Verified (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`)** |

---

## 3-Minute Reviewer Guide (Architecture & Empirical ADRs)

- **[Architecture Technique Détaillée](docs/ARCHITECTURE.md)** — Dual-Track isolation, taxonomy, 4-level dedup, Phase 1 (Probes/OOD/CBR/Calibration), System 1 & Policy Gates.
- **[ADR-001 : Audit & Cleaning des 153k Données ISIC](docs/ADR_001_DATA_CLEANING.md)** — 33 collections, anti-percolation `pHash64`, strict quarantine, metadata floor.
- **[ADR-002 : Étude Empirique Phase 2 & Phase 3 (`commercial_osi`)](docs/ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)** — Full failure/revert traceability (`REVERT`, Simpson paradox, calibration ceiling, Colab incidents).
- **[ADR-003 : Séparation `MEL-SELF` & Splits Cliniques Propres (`commercial_osi_v2`)](docs/ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md)** — Smartphone vs histopathology autopsy & `--stress-test-sites`.
- **[ADR-004 : Benchmark Trans-Tracks `commercial_plus_v2` & `research_sota_v2`](docs/ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md)** — 5-fold LOHO `153k` (`DermLIP 0.8950`, `MedSigLIP-448 0.8815`), `2688-d` OOM, single-image `sydney_rpa` limit.
- **[ADR-005 : Moteur Longitudinal Calibré & Application Locale RUO](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)** — `48,956`-pair `DINOv2` drift calibration, `BRANCH_OFFLINE` fail-safe & local FastAPI workbench.
- **[Runbook Google Colab (153k ISIC)](docs/COLAB_RUNBOOK.md)** | **[Référence CLI](docs/CLI_REFERENCE.md)** | **[Politique de Sécurité](SECURITY.md)**

---

## Local Dev & RUO Workbench Setup (Windows / Linux, Python 3.12)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,edge]"

# Launch offline-first local RUO web workbench (127.0.0.1:8000)
.\.venv\Scripts\python.exe -m dermatofusion.cli serve --onnx path/to/convnextv2_base_hiba.onnx --runtime-dir runtime_data
```

## Colab + Google Drive Two-Stage Workflow

1. **Stage 1 (CPU Runtime)**: Run [phase0_cpu_ingest_and_shards.ipynb](runners/colab/phase0_cpu_ingest_and_shards.ipynb) to ingest ~153k ISIC records, index key collections, and build sequential `512x512` WebDataset `.tar` shards on NVMe with shard-by-shard atomic Drive sync and automatic `runtime.unassign()`.
2. **Stage 2 (GPU L4/A100 Runtime)**: Run [phase1_gpu_embeddings_and_probes.ipynb](runners/colab/phase1_gpu_embeddings_and_probes.ipynb) to `rsync` shards back to NVMe, extract Phase 1 embeddings (`dinov2_large_reg4`, `dinov3_large`, `medsiglip_448`, `dermlip`), run Level-4 `audit-splits`, `run-metadata-floor`, and `run-phase1-probes`, then release the GPU runtime automatically.
