# DermaFusion

[English](README.md) | **Français** | [Guide Médecins, CMO & DPO (Non-Tech)](README.clinical.md)

[![CI](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml/badge.svg)](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Statut: Research Use Only](https://img.shields.io/badge/Statut-Research%20Use%20Only%20(BLOCK__DEPLOY)-red)

> **Research Use Only (RUO) — Prototype hors usage clinique (non certifié SaMD / CE / FDA).**  
> DermaFusion applique un verdict automatique **`BLOCK_DEPLOY`** (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`) sur tous les modèles mono-image évalués. Ce dépôt est publié comme preuve d'ingénierie ML reproductible et transparente.

---

## Résultats Empiriques Clés (152 944 Images ISIC, 5-Fold LOHO Strict)

| Track & Modèle | Périmètre | Macro AUROC | `mskcc` | `hiba` | `sydney_rpa` | `Hard-Biopsy` | Sens. min | Green Spec min | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Plancher Métadonnées** (`floor_v2`) | `94k` / 3 sites | `0,7488` | `0,7292` | `0,8470` | `0,6702` | — | — | — | Plancher tabulaire |
| **`commercial_osi` Promo 2/3** (`0.75 ConvNeXtV2 + 0.25 ViT`) | `94k` / 3 *(v1)* | **`0,8570`** | `0,9109` | `0,9463` | `0,7166` | `0,7959` | `83,3 %` | `40,6 %` | `BLOCK_DEPLOY` |
| **`commercial_osi_v2`** (`EVA-02 clin_l2`, hors `MEL-SELF`) | `94k` / 3 *(v2)* | `0,8263` | `0,8833` | `0,9301` | `0,6655` | `0,7521` | **`99,2 %`** | `2,7 %` | `BLOCK_DEPLOY` |
| **`commercial_plus_v2`** (`MedSigLIP-448 + DINOv2`) | `94k` / 3 *(v2)* | `0,8156` | `0,9032` | `0,9418` | `0,6017` | `0,7510` | **`98,7 %`** | `6,2 %` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`DermLIP`, 5-fold LOHO) | **`153k` / 5** | **`0,8950`** | `0,9356` | `0,9862` | `0,6923` | **`0,8458`** | `89,5 %` | `2,2 %` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`MedSigLIP-448`, 5-fold LOHO) | **`153k` / 5** | `0,8815` | `0,8898` | `0,9408` | **`0,7164`** | `0,7852` | **`98,2 %`** *(5/5)* | `2,9 %` | `BLOCK_DEPLOY` |

**Enseignement scientifique principal** : sur 4 hôpitaux sur 5 (`Barcelona`, `Vienna/Queensland/MILK`, `MSKCC`, `HIBA`), DermaFusion atteint `0,89–0,96` d'AUROC (`+0,15` à `+0,16` au-dessus des métadonnées), un `ECE = 0,003–0,015` et `100 %` d'abstention OOD hors-peau. Sur `sydney_rpa` (mélanomes *in situ* millimétriques vs nævus atypiques excisés), la dermoscopie mono-image plafonne à `0,69–0,72` AUROC quel que soit le volume (`94k -> 153k`) ou la spécialisation VLM — ce qui justifie le **moteur longitudinal `T0 -> T1`** calibré empiriquement ([ADR-005](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)).

---

## Aperçu de l'Interface Locale RUO (3 Verdicts System 1)

> **Notice Accès Public `CC-0` & RGPD** : Les 3 captures ci-dessous illustrent l'inférence bi-branche réelle (`ConvNeXtV2` ONNX + `DINOv2` + OOD/CBR) à l'aide de **3 images publiques anonymisées sous licence `CC-0` (Domaine Public)** issues de l'archive ISIC (`ISIC_0000409`, `ISIC_0000410`, `ISIC_0000393`, `Attribution: Anonymous`). Aucune donnée patient privée ni aucun dataset brut n'est stocké dans ce dépôt, et rien n'enfreint le RGPD hors ces 3 exemples publics d'illustration.

| Verdict | Exemple Public `CC-0` | Capture |
|---|---|---|
| **Vert (`GREEN_LOW_RISK`)** | `ISIC_0000409` (`CC-0`, `nevus`, prob. fusionnée `0.030`, `0` alerte) | ![DermaFusion Vert](docs/assets/ui_green_cc0.png) |
| **Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** | `ISIC_0000410` (`CC-0`, `melanoma`, `PREFLIGHT_FAILED` bloque le feu vert) | ![DermaFusion Suspect](docs/assets/ui_amber_cc0.png) |
| **Rouge (`RED_PRIORITY_DERMATOLOGY`)** | `ISIC_0000393` (`CC-0`, `melanoma`, prob. fusionnée `0.639`, `HIGH_ENSEMBLE_DISAGREEMENT`) | ![DermaFusion Rouge](docs/assets/ui_red_cc0.png) |

---

## Architecture Générale

DermaFusion couple **2+ branches de vision complémentaires** à un arbitre déterministe **System 1** ([resolver.py](src/dermatofusion/decision/resolver.py)), protégé par une isolation Dual-Track stricte et des Policy Gates CI :

- **Isolation Dual-Track** : une seule base de code Apache-2.0 produisant des bundles signés strictement séparés (`commercial_osi` / `commercial_plus` vs `research_sota` 5-fold LOHO).
- **Déduplication 4 Niveaux** : fusion `isic_id` (33 collections indexées) → regroupement `patient_id`/`lesion_id` → clustering `pHash` 64 bits → clustering cosinus `DINOv2` (`>= 0,95`).
- **Discipline Eval-First** : plancher `MetadataOnlyBaseline` obligatoire, test de DeLong apparié (`p < 0,01`, `>= +0,08` AUROC) et bootstrap stratifié 95 %.
- **Arbitre System 1** : température `T >= 1,0`, correction bayésienne de prévalence, et **zéro feu vert silencieux (`GREEN_LOW_RISK`)** en cas de `BRANCH_OFFLINE`, `OOD_ABSTAIN`, `PREFLIGHT_FAILED`, désaccord élevé ou escalade longitudinale.
- **Workbench Local RUO Hors-Ligne** : inférence CPU ONNX (`ConvNeXtV2-Base`), banque optionnelle `PrecomputedDINOv2Bank`, suivi longitudinal SQLite WAL (`T0 -> T1`, dérive `0,18`/`0,35`), CBR Top-K et interface FastAPI durcie.
- **Bundles Signés** : signature Ed25519 + intégrité SHA-256 + contrôle `ProvenanceGuard`.

---

## Guide de Lecture Rapide (3 minutes)

- **[Architecture Technique Détaillée](docs/ARCHITECTURE.md)**
- **[ADR-001 : Audit & Cleaning des 153k Données ISIC](docs/ADR_001_DATA_CLEANING.md)**
- **[ADR-002 : Étude Empirique Phase 2 & Phase 3 (`commercial_osi`)](docs/ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)**
- **[ADR-003 : Séparation `MEL-SELF` & Splits Cliniques Propres](docs/ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md)**
- **[ADR-004 : Benchmark Trans-Tracks `commercial_plus_v2` & `research_sota_v2`](docs/ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md)**
- **[ADR-005 : Moteur Longitudinal Calibré & Application Locale RUO](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)**
- **[Runbook Google Colab](docs/COLAB_RUNBOOK.md)** | **[Référence CLI](docs/CLI_REFERENCE.md)** | **[Politique de Sécurité](SECURITY.md)**

---

## Démarrage Local (Windows / Linux, Python 3.12)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,edge]"

# Lancer l'interface locale hors-ligne (127.0.0.1:8000)
.\.venv\Scripts\python.exe -m dermatofusion.cli serve --onnx path/to/convnextv2_base_hiba.onnx --runtime-dir runtime_data
```
