# DermaFusion

[English](README.md) | **Français** | [Guide Médecins, CMO & DPO (Non-Tech)](README.clinical.md)

[![CI](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml/badge.svg)](https://github.com/sailwaelan-dotcom/dermatofusion/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
![Statut: Research Use Only](https://img.shields.io/badge/Statut-Research%20Use%20Only%20(BLOCK__DEPLOY)-red)

> **Research Use Only (RUO) — Prototype hors usage clinique (non certifié SaMD / CE / FDA).**  
> **Constat direct** : à 98 % de sensibilité sur l'hôpital le plus difficile (`sydney_rpa`), **93 à 98 % des lésions bénignes partent encore en revue dermatologique** (`Green Spec = 2–6 %`). Le modèle mono-image ne trie pas encore de façon autonome, d'où le verrou automatique **`BLOCK_DEPLOY`**.  
> **Filiation (Acte II) :** Construit dans le prolongement de l'architecture de découplage dérivée dans [medgemma-dermato](https://github.com/sailwaelan-dotcom/medgemma-dermato) ([ADR-002](https://github.com/sailwaelan-dotcom/medgemma-dermato/blob/main/docs/ADR_002_target_production_architecture.md)) — passage d'un stress-test mono-hôpital (`n=200`) à une évaluation multi-hôpitaux 5-fold LOHO sur 152 944 images et son moteur déterministe.

---

## Résultats Empiriques Clés (152 944 Images ISIC, 5-Fold LOHO)

| Modèle & Track | Macro AUROC | `mskcc` [IC 95 %] | `hiba` [IC 95 %] | `sydney_rpa` [IC 95 %] | `Hard-Biopsy` | Sens. min / Green Spec | Verdict |
|---|---:|---|---|---|---:|---|---|
| **Plancher Métadonnées** (`floor_v2`, 3 sites) | `0,7488` | `0,7292` | `0,8470` | `0,6702` | — | — | Plancher tabulaire |
| **`commercial_osi_v2`** (`EVA-02`, hors `MEL-SELF`) | `0,8263` | `0,8833 [0,879–0,888]` | `0,9301 [0,914–0,944]` | `0,6655 [0,586–0,743]` | `0,7521` | `99,2 %` / `2,7 %` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`DermLIP`, 153k LOHO) | **`0,8950`** | `0,9356 [0,931–0,940]` | `0,9862 [0,981–0,991]` | `0,6923 [0,657–0,727]` | **`0,8458`** | `89,5 %` / `2,2 %` | `BLOCK_DEPLOY` |
| **`research_sota_v2`** (`MedSigLIP-448`, 153k LOHO) | `0,8815` | `0,8898 [0,885–0,895]` | `0,9408 [0,928–0,954]` | **`0,7164 [0,686–0,747]`** | `0,7852` | **`98,2 %`** *(5/5)* / `2,9 %` | `BLOCK_DEPLOY` |

**Trois conclusions factuelles** :
1. **Solide sur 4 hôpitaux sur 5, plafond sur `sydney_rpa`** : sur `Barcelona` (`0,90`), `Vienna/Queensland/MILK` (`0,96`), `MSKCC` (`0,89–0,94`) et `HIBA` (`0,93–0,99`), la vision bat les métadonnées de `+0,15–0,16` AUROC (`ECE = 0,003–0,015`, `100 %` d'abstention OOD hors-peau). Sur `sydney_rpa` (mélanomes *in situ* millimétriques vs nævus atypiques excisés), la photo unique plafonne à `0,69–0,72` AUROC même en passant à `153k` images.
2. **Écarts non significatifs entre probes (DeLong)** : sur `hiba` (`DINOv2` vs `EVA-02`, `p = 0,32`) et `sydney_rpa` (`DINOv2` vs `EVA-02`, `p = 0,54` ; `MedSigLIP` vs `DINOv3`, `p = 0,12`), plusieurs classements se chevauchent dans leurs intervalles de confiance.
3. **Limites équité Fitzpatrick & longitudinal** : les sites holdout ne comptent que **3 lésions malignes en phototypes `IV–VI`** (`n = 1 836`, `IC 95 % = [0,70–0,99]`), interdisant toute conclusion sur peaux foncées. De même, la dérive cosinus `DINOv2` détecte bien un changement de lésion (`0,9365` AUROC), mais ne sépare malin vs bénin sur même lésion qu'à `0,6590` AUROC ([ADR-005](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)).

---

## Aperçu de l'Interface Locale RUO (Cas Holdout `CC-0`)

> **Notice Accès Public `CC-0`, Zéro Fuite & RGPD** : Les 3 captures ci-dessous utilisent `convnextv2_base_mskcc.onnx` en **mode démo bi-branche** (ONNX live + lookup `DINOv2` pré-calculé par ID ; toute image inconnue passe en `BRANCH_OFFLINE`) sur **3 images publiques `CC-0` (Domaine Public) issues strictement du jeu de test holdout `MSKCC`**, jamais vues à l'entraînement (`ISIC_0000409`, `ISIC_0000397`, `ISIC_0000393`, `Attribution: Anonymous`, `Preflight = PASS` sur les 3). Aucune donnée patient privée n'est stockée dans Git, et rien n'enfreint le RGPD hors ces 3 exemples publics.

| Verdict | Cas Test Holdout `CC-0` | Capture Complète (avec CBR Top-5) |
|---|---|---|
| **Vert (`GREEN_LOW_RISK`)** | `ISIC_0000409` (`CC-0`, `nevus`, prob. `0.016`, `0` alerte) | ![DermaFusion Vert](docs/assets/ui_green_cc0.png) |
| **Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** | `ISIC_0000397` (`CC-0`, `nevus`, prob. `0.229`, `Preflight = PASS`) | ![DermaFusion Suspect](docs/assets/ui_amber_cc0.png) |
| **Rouge (`RED_PRIORITY_DERMATOLOGY`)** | `ISIC_0000393` (`CC-0`, `melanoma`, prob. `0.782`, `HIGH_ENSEMBLE_DISAGREEMENT`) | ![DermaFusion Rouge](docs/assets/ui_red_cc0.png) |

---

## Architecture & Études de Cas (ADRs)

DermaFusion associe une **déduplication 4 niveaux**, l'**isolation de licences Dual-Track**, des **bundles signés Ed25519**, un **arbitre déterministe System 1** ([resolver.py](src/dermatofusion/decision/resolver.py)) et une **interface locale FastAPI + SQLite WAL hors-ligne** ([server.py](src/dermatofusion/app/server.py)).

**Gouvernance ML-Agentique Autonome** ([experiments/](src/dermatofusion/experiments/)) :
- **Surface Immuable SHA-256** : `13` fichiers critiques (sécurité/config/harness) + `4` manifests v1/v2 scellés dans [immutable_surface.json](configs/experiments/immutable_surface.json) et vérifiés en CI.
- **Boucle 4 Rôles & Critic Fail-Closed** : `Diagnostician -> Implementer -> CloudRunner -> Adversarial Critic` orchestrés par [campaign.py](src/dermatofusion/experiments/campaign.py) et [run_ml_campaign.py](.agents/workflows/run_ml_campaign.py).
- **Verrou Holdout Contraignant** : `run-phase1-probes` et `eval-phase2-fusion` exigent `--hitl-approved-by` et un quota global de `3` promotions sur `experiments/*.jsonl` (**14 runs audités**, **11 `REVERT` / `PROMOTED_BLOCK`** archivés dans [ledger.jsonl](experiments/ledger.jsonl)).

- **[Architecture Technique](docs/ARCHITECTURE.md)** | **[Référence CLI](docs/CLI_REFERENCE.md)** | **[Runbook Colab](docs/COLAB_RUNBOOK.md)** | **[Politique de Sécurité](SECURITY.md)**
- **[ADR-001](docs/ADR_001_DATA_CLEANING.md)** — Nettoyage des 152 944 images ISIC, dédup 4 niveaux, plancher métadonnées.
- **[ADR-002](docs/ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)** — Journal empirique Phase 2/3 (`REVERT`s, Paradoxe de Simpson, plafond de calibration).
- **[ADR-003](docs/ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md)** — Séparation des auto-photos `MEL-SELF` et des biopsies cliniques `sydney_rpa`.
- **[ADR-004](docs/ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md)** — Benchmark trans-tracks 153k LOHO, DeLong inter-modèles, sous-puissance Fitzpatrick `IV–VI` & compteur d'exposition holdout.
- **[ADR-005](docs/ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md)** — Moteur longitudinal calibré (`visual_drift` AUROC `0,659`/`0,937`) & application locale RUO.

---

## Démarrage Local & Reproductibilité (Python 3.12)

**Reproductibilité & Poids RUO (Hugging Face)** : `convnextv2_base_mskcc.onnx` (`MIT`), `fold_mskcc_ood`, `fold_mskcc_cbr`, les métadonnées/prédictions `OSI_PERMISSIVE` (`CC-0`/`CC-BY`) et les rapports JSON v2 officiels sont publiés sur **[SChaf09/dermafusion-v1-ruo](https://huggingface.co/SChaf09/dermafusion-v1-ruo)** derrière un portail `gated: auto` RUO (`BLOCK_DEPLOY`). Vérifiez les empreintes SHA-256 et recalculez le tableau, les tests de DeLong et l'audit Fitzpatrick de zéro :

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev,edge]"

# Vérifier les empreintes SHA-256, le tableau README, DeLong & Fitzpatrick
.\.venv\Scripts\python.exe scripts/reproduce_table.py --hf-repo SChaf09/dermafusion-v1-ruo

# Lancer l'interface locale hors-ligne (127.0.0.1:8000 ; repli mono-branche sans banque DINOv2)
.\.venv\Scripts\python.exe -m dermatofusion.cli serve --onnx path/to/convnextv2_base_mskcc.onnx --runtime-dir runtime_data
```
