# DermaFusion

**English** | [Français](README.fr.md) | [Guide Médecins, CMO & DPO (Non-Tech)](README.clinical.md)

[![CI](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml/badge.svg)](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Status: Research Use Only](https://img.shields.io/badge/Status-Research%20Use%20Only%20(BLOCK__DEPLOY)-red)

> **Research Use Only (RUO) — Not a Medical Device (SaMD / CE / FDA).**  
> **Bottom line**: At 98% sensitivity on the hardest hospital cohort (`sydney_rpa`), **93–98% of benign lesions are still routed to dermatologist review** (`Green Spec = 2–6%`). The single-image model does not safely clear low-risk cases yet, so our Policy-as-Code gates enforce **`BLOCK_DEPLOY`**.  
> **Lineage (Act II):** Built from the VLM-decoupling architecture derived in [medgemma-dermato](https://github.com/sailwaelan-dotcom/medgemma-dermato) ([ADR-002](https://github.com/sailwaelan-dotcom/medgemma-dermato/blob/main/docs/ADR_002_target_production_architecture.md)) — scaling from a single-hospital stress-test (`n=200`) to a 152,944-image, 5-hospital LOHO evaluation & deterministic safety system.

---

## Key Empirical Results (152,944 ISIC Images, 5-Fold LOHO)

| Model & Track | Macro AUROC | `mskcc` [95% CI] | `hiba` [95% CI] | `sydney_rpa` [95% CI] | `Hard-Biopsy` | Min Sens / Green Spec | Gate Verdict |
|---|---:|---|---|---|---:|---|---|
| **Metadata Floor** (`floor_v2`, 3 sites) | `0.7488` | `0.7292` | `0.8470` | `0.6702` | — | — | Tabular baseline |
| **`commercial_osi_v2`** (`EVA-02`, no `MEL-SELF`) | `0.8263` | `0.8833 [0.879–0.888]` | `0.9301 [0.914–0.944]` | `0.6655 [0.586–0.743]` | `0.7521` | `99.2%` / `2.7%` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`DermLIP`, 153k LOHO) | **`0.8950`** | `0.9356 [0.931–0.940]` | `0.9862 [0.981–0.991]` | `0.6923 [0.657–0.727]` | **`0.8458`** | `89.5%` / `2.2%` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`MedSigLIP-448`, 153k LOHO) | `0.8815` | `0.8898 [0.885–0.895]` | `0.9408 [0.928–0.954]` | **`0.7164 [0.686–0.747]`** | `0.7852` | **`98.2%`** *(5/5)* / `2.9%` | `BLOCK_DEPLOY` |

**Three Honest Conclusions**:
1. **Strong generalization on 4/5 hospitals, plateau on `sydney_rpa`**: Across `Barcelona` (`0.90`), `Vienna/Queensland/MILK` (`0.96`), `MSKCC` (`0.89–0.94`), and `HIBA` (`0.93–0.99`), vision beats metadata by `+0.15–0.16` AUROC (`ECE = 0.003–0.015`, `100%` non-skin OOD abstention). On `sydney_rpa` (millimetric *in situ* melanomas vs excised atypical nevi), single-image AUROC plateaus at `0.69–0.72` regardless of dataset size (`94k -> 153k`).
2. **Pairwise DeLong non-significance**: On `hiba` (`DINOv2` vs `EVA-02`, `p = 0.32`) and `sydney_rpa` (`DINOv2` vs `EVA-02`, `p = 0.54`; `MedSigLIP` vs `DINOv3`, `p = 0.12`), several probe rankings overlap within confidence intervals.
3. **Dark-skin fairness & longitudinal limits**: Held-out external sites contain only **3 malignant lesions in Fitzpatrick `IV–VI`** (`n = 1,836`, `CI95 = [0.70–0.99]`), making dark-skin fairness statistically underpowered. Likewise, `DINOv2` cosine drift detects lesion mismatches well (`0.9365` AUROC), but only separates malignant vs benign same-lesion pairs at `0.6590` AUROC (`ADR-005`).

---

## Local RUO Workbench UI Showcase (Held-Out `CC-0` Examples)

> **Public-Domain, Zero-Leakage & GDPR Notice**: All 3 screenshots below run live `convnextv2_base_mskcc.onnx` in **demo bi-branch mode** (live ONNX + precomputed `DINOv2` ID lookup; unknown images lock to `BRANCH_OFFLINE`) on **3 strictly held-out, publicly accessible `CC-0` (Public Domain) ISIC Archive test images** never seen during training (`ISIC_0000409`, `ISIC_0000397`, `ISIC_0000393`, `Attribution: Anonymous`, `Preflight = PASS` on all 3). No private patient data is stored in Git, and nothing breaches GDPR outside these 3 public examples.

| Verdict | Held-Out `CC-0` Test Case | Full-Page Screenshot (with Top-5 CBR) |
|---|---|---|
| **Green (`GREEN_LOW_RISK`)** | `ISIC_0000409` (`CC-0`, `nevus`, fused `0.016`, `0` alerts) | ![DermaFusion Green Low Risk](docs/assets/ui_green_cc0.png) |
| **Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** | `ISIC_0000397` (`CC-0`, `nevus`, fused `0.229`, `Preflight = PASS`) | ![DermaFusion Amber Suspect](docs/assets/ui_amber_cc0.png) |
| **Red (`RED_PRIORITY_DERMATOLOGY`)** | `ISIC_0000393` (`CC-0`, `melanoma`, fused `0.782`, `HIGH_ENSEMBLE_DISAGREEMENT`) | ![DermaFusion Red Priority](docs/assets/ui_red_cc0.png) |

---

## Architecture & Engineering Case Studies

DermaFusion couples **4-level patient/lesion/pHash64/DINOv2 deduplication**, **Dual-Track license isolation** (`commercial_osi`/`commercial_plus` vs `research_sota`), **Ed25519 Signed Model Bundles**, a **deterministic System 1 safety resolver** ([resolver.py](src/dermatofusion/decision/resolver.py)), and an **offline-first FastAPI + SQLite WAL workbench** ([server.py](src/dermatofusion/app/server.py)).

**Autonomous ML-Agentic Governance** ([experiments/](src/dermatofusion/experiments/)):
- **SHA-256 Immutable Surface**: `13` core safety/config/harness files + `4` v1/v2 split manifests sealed in [immutable_surface.json](configs/experiments/immutable_surface.json) and verified in CI.
- **4-Role Loop & Fail-Closed Critic**: `Diagnostician -> Implementer -> CloudRunner -> Adversarial Critic` orchestrated by [campaign.py](src/dermatofusion/experiments/campaign.py) and [run_ml_campaign.py](.agents/workflows/run_ml_campaign.py).
- **Binding Holdout Guard**: `run-phase1-probes` and `eval-phase2-fusion` enforce `--hitl-approved-by` and a global cap of `3` promotions across `experiments/*.jsonl` (**14 audited runs**, **11 `REVERT` / `PROMOTED_BLOCK`** archived in [ledger.jsonl](experiments/ledger.jsonl)).

- **[Technical Architecture](docs/ARCHITECTURE.md)** | **[CLI Reference](docs/CLI_REFERENCE.md)** | **[Colab Runbook](docs/COLAB_RUNBOOK.md)** | **[Security Policy](SECURITY.md)**
- **[ADR-001](docs/ADR_001_DATA_CLEANING.md)** — 152,944-image ISIC cleaning, 4-level dedup, metadata floor.
- **[ADR-002](docs/ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)** — Phase 2/3 empirical log (`REVERT`s, Simpson paradox, calibration ceiling).
- **[ADR-003](docs/ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md)** — Separating smartphone `MEL-SELF` from `sydney_rpa` clinical biopsies.
- **[ADR-004](docs/ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md)** — Cross-track 153k LOHO, pairwise DeLong, Fitzpatrick `IV–VI` gap & holdout exposure ledger.
- **[ADR-005](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)** — Calibrated longitudinal engine (`visual_drift` AUROC `0.659`/`0.937`) & local RUO app.

---

## Local Quickstart & Reproducibility (Python 3.12)

**Reproducibility & RUO-Gated Weights (Hugging Face)**: `convnextv2_base_mskcc.onnx` (`MIT`), `fold_mskcc_ood`, `fold_mskcc_cbr`, `OSI_PERMISSIVE` metadata/predictions (`CC-0`/`CC-BY`), and official v2 JSON reports are hosted on **[SChaf09/dermafusion-v1-ruo](https://huggingface.co/SChaf09/dermafusion-v1-ruo)** behind a `gated: auto` RUO click-through agreement (`BLOCK_DEPLOY`). Verify checksums and reproduce the table & DeLong/Fitzpatrick audits from scratch:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,edge]"

# Verify SHA-256 checksums, README table, DeLong p-values & Fitzpatrick audit
.\.venv\Scripts\python.exe scripts/reproduce_table.py --hf-repo SChaf09/dermafusion-v1-ruo

# Run local offline-first RUO workbench (127.0.0.1:8000; single-branch failsafe if no DINOv2 bank)
.\.venv\Scripts\python.exe -m dermatofusion.cli serve --onnx path/to/convnextv2_base_mskcc.onnx --runtime-dir runtime_data
```
