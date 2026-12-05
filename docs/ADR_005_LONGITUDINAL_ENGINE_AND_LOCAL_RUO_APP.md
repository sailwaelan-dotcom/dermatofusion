# ADR-005 : Moteur Longitudinal Calibré & Application Locale RUO

- **Statut** : Implémenté & Vérifié localement (Prototype **Research Use Only** — `RESEARCH_PROTOTYPE_BLOCK_DEPLOY`)
- **Date** : 2026-12-05
- **Scope** : `src/dermatofusion/inference/`, `src/dermatofusion/longitudinal/`, `src/dermatofusion/app/`, `src/dermatofusion/cli.py`

> **TL;DR (5 lignes)** :
> - **Question** : Comment passer du modèle mono-image bloqué à un démonstrateur produit local avec suivi longitudinal `T0 -> T1` et garde-fous stricts ?
> - **Réponse** : Moteur local CPU (`ONNX` + Preflight + SQLite WAL + System 1) + app FastAPI offline-first, avec seuils de dérive calibrés sur `48 956` paires bénignes ISIC.
> - **Chiffre clé** : `visual_drift` détecte un changement de lésion à **`0,9365` AUROC**, mais ne sépare les paires malignes vs bénignes qu'à **`0,6590` AUROC**.
> - **Limite** : Aucune paire temporelle `bénin -> malin` datée dans ISIC ; le mode bi-branche local (`PrecomputedDINOv2Bank`) est un lookup de démo par ID ISIC.
> - **Verdict** : **Architecture produit vérifiée** (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`).

---

## 1. Contexte & Motivation Métier

L'[ADR-004](ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md) a démontré qu'un modèle mono-image statique (`T0` isolé) atteint un plafond clinique sur des cohortes hétérogènes comme `sydney_rpa` (`AUROC 0.67–0.77`, `BLOCK_DEPLOY`), alors même que la logique métier dermatologique repose sur le suivi **longitudinal** d'une lésion dans le temps (`T0 -> T1 -> Tn`) et le contrôle qualité préalable de la prise de vue.

L'objectif de cette étape (Tranche 1 + Tranche 2) est double :
1. **Clôturer l'architecture produit locale** : relier l'export `ONNX` CPU, le contrôle qualité (`PREFLIGHT_FAILED`), l'OOD, le CBR et la mémoire patient/lésion au sein de l'arbitre immuable System 1 (`resolve_triage_decision`).
2. **Ancrer les seuils longitudinaux dans les données réelles ISIC** plutôt que de choisir des constantes arbitraires.

---

## 2. Calibration Empirique de la Dérive Visuelle (`DINOv2-Large Reg4`)

Sur `data/registry_v2.parquet` et `embeddings/dinov2_large_reg4/`, la distance cosinus $d = 1 - \cos(\mathbf{e}_{T_0}, \mathbf{e}_{T_1})$ entre paires d'images a été mesurée sur les séries longitudinales réelles :

| Cohorte ISIC | $n$ paires | Médiane | $p_{75}$ | $p_{90}$ | $p_{95}$ | $p_{99}$ |
|---|---:|---:|---:|---:|---:|---:|
| `basel_repeated_benign` (même lésion bénigne) | 339 | `0.0531` | `0.0743` | `0.1060` | `0.1330` | `0.2037` |
| `queensland_serial_no_change` (suivi bénin stable) | 32 165 | `0.0586` | `0.0905` | `0.1361` | `0.1719` | `0.2732` |
| `mskcc_benign_repeated` (même lésion bénigne) | 5 362 | `0.1027` | `0.1709` | `0.2637` | `0.3291` | `0.4803` |
| `all_benign_same_lesion` (toutes bénignes) | 48 956 | `0.0667` | `0.1124` | `0.1849` | `0.2479` | `0.4057` |
| `all_malignant_same_lesion` (toutes malignes) | 7 723 | `0.0987` | `0.1800` | `0.2813` | `0.3548` | `0.4929` |
| `diff_lesion_same_site_mskcc` (contrôle négatif : lésions différentes) | 2 000 | `0.2965` | `0.4021` | `0.5107` | `0.5796` | `0.7170` |

### Décision de Paramétrage (`LongitudinalPolicy`)
- `visual_drift_amber_threshold = 0.18` : calé au `p95` de `queensland_serial_no_change` (`0.1719`) et au `p90` de `all_benign_same_lesion` (`0.1849`). Déclenche `VISUAL_DRIFT_ELEVATED` (`CHANGE_DETECTED`).
- `visual_drift_mismatch_threshold = 0.35` : supérieur au `p99` de `queensland_serial_no_change` (`0.2732`) et recoupant la distribution `diff_lesion_same_site_mskcc` (`médiane = 0.2965`). Déclenche `POSSIBLE_LESION_MISMATCH`.
- `delta_risk_escalation_threshold = 0.10` : aligné avec le seuil immuable System 1 (`LONGITUDINAL_ESCALATION`).
- `diameter_growth_amber_mm = 1.5`, `diameter_growth_red_mm = 3.0` (`CLINICAL_RED_FLAG`), `diameter_growth_rel_threshold = 0.20` (+20 % relatif).

### Caveat Méthodologique & AUROC Réelle de `visual_drift` (Zéro Complaisance)
Les métadonnées publiques ISIC ne contiennent **pas d'horodatage d'acquisition** (`T0` vs `T1`) ni de paires chronologiques vérifiées documentant une transformation bénin $\to$ malin. Sur les paires de même lésion extraites d'ISIC :
- **Séparation malin (`n = 8 232`) vs bénin (`n = 41 674`) sur même lésion** : **`AUROC = 0,6590 [IC 95 % : 0,6504–0,6655]`**. Ce signal est modeste et ne constitue **pas** un classifieur autonome de progression tumorale.
- **Détection de lésion différente (`n = 2 000` MSKCC) vs même lésion bénigne (`n = 41 674`)** : **`AUROC = 0,9365 [IC 95 % : 0,9327–0,9397]`**. Les seuils `0.18` et `0.35` forment donc un **détecteur d'anomalie de stabilité et de changement de lésion**, en attendant une validation prospective horodatée.

---

## 3. Architecture, Invariants & Défauts Corrigés en Revue

1. **Preflight Déterministe (`src/dermatofusion/inference/preflight.py`)** : vérifie résolution minimale (`>= 128x128`), variance du Laplacien discret (`>= 15.0`), luminance (`[20.0, 240.0]`) et contraste (`>= 8.0`). Tout échec propage `preflight_failed=True` vers `resolve_triage_decision` (`PREFLIGHT_FAILED`).
2. **Mémoire SQLite WAL & Double Ancrage (`src/dermatofusion/longitudinal/`)** : stockage transactionnel des visites (`T0`, `T1`, ...), validation stricte par regex `^[A-Za-z0-9._-]{1,64}$` et requêtes paramétrées. Chaque nouvelle visite est comparée à la fois à la visite précédente ($T_{n-1}$) **et** à la baseline ($T_0$) pour prévenir l'effet « grenouille ébouillantée » (dérives graduelles cumulatives).
3. **Fail-Safe Mono-Branche & Pont System 1 (`src/dermatofusion/inference/engine.py`)** :
   - Auto-détection de la résolution d'entrée ONNX (`384x384` pour `convnextv2_base_hiba.onnx` au lieu d'un `224x224` codé en dur qui aurait provoqué un crash `onnxruntime`).
   - Garde-fou `DecisionPolicy(calibration_temperature=1.0)` évitant une double calibration par température sur des probabilités déjà calibrées (`T=1.719557`, `bias=-2.163619`).
   - En mode mono-branche locale, `branch_offline=True` est forcé : System 1 interdit tout verdict `GREEN_LOW_RISK`.
   - En mode **démo bi-branche pré-calculée** (`PrecomputedDINOv2Bank` via `--embeddings-dir` et `--second-branch-parquet`), les images ISIC identifiées par `ISIC_XXXX` associent le score live `ConvNeXtV2` ONNX au vecteur et au score `DINOv2` pré-calculés (`branch_offline=False`, fusion logit-mean, OOD + CBR Top-K) ; **il s'agit d'un lookup de démonstration par identifiant et non d'une inférence `DINOv2` temps réel** — toute image inconnue rebascule automatiquement sur `branch_offline=True`.
   - Justification du verrou `T >= 1.0` dans [resolver.py](../src/dermatofusion/decision/resolver.py) : interdire `T < 1.0` empêche le durcissement des logits en situation OOD ; le couplage avec un biais additif (`bias`) permet d'atteindre `ECE = 0,003–0,015` sans désactiver ce garde-fou, tandis qu'`InferenceEngine` passe `calibration_temperature=1.0` pour éviter toute double calibration.
   - Toute alerte longitudinale (`should_escalate_longitudinal=True`) force l'émission de `LONGITUDINAL_ESCALATION` même lorsque `delta_risk < 0.10`.
4. **Application Locale Offline-First (`src/dermatofusion/app/`)** : serveur FastAPI (`create_app`) + interface HTML/CSS/JS autonome (zéro CDN externe), classe CSS corrigée `.zone-AMBER_UNCERTAIN_TELEEXPERTISE`, échappement HTML5 `pattern="[A-Za-z0-9._\-]{1,64}"` compatible Chromium `/v`, champs `CBRNeighbor` réels (`cosine_similarity`, `binary_malignant`, `fine_class`, `hospital_cluster`), bannière non-fermable `RESEARCH USE ONLY (RUO)` / `RESEARCH_PROTOTYPE_BLOCK_DEPLOY`, comparatif `T0 vs T1`, jauge `0.18`/`0.35`, courbe SVG et exports JSON/Markdown.

---

## 4. Vérification Live Locale (ONNX FP32 351 Mo + OOD/CBR + HTTP)

Mesures relevées localement sur CPU avec `convnextv2_base_hiba.onnx` (`351 003 826` octets) + `fold_hiba_ood` + `fold_hiba_cbr` :
- **CLI `dermatofusion predict` (cold-start Python + chargement ONNX)** :
  - `T0` (`4.2 mm`) : `3967.8 ms`, `raw=0.033369`, `calibrated=0.015966`, zone `AMBER_UNCERTAIN_TELEEXPERTISE`, flags `['BRANCH_OFFLINE']`.
  - `T1` (`7.6 mm`, `diam_delta=+3.4 mm`) : `3793.5 ms`, `calibrated=0.017146`, status `ESCALATE`, flags `['BRANCH_OFFLINE', 'CLINICAL_RED_FLAG', 'LONGITUDINAL_ESCALATION']`.
- **Serveur HTTP `uvicorn` (`127.0.0.1:8765`, session chaude)** :
  - `GET /api/health` : `status='ok'`, `model_deployment_status='RESEARCH_PROTOTYPE_BLOCK_DEPLOY'`, `onnx_loaded=True`, `ood_loaded=True`, `cbr_loaded=True`.
  - `POST /api/analyze` (`T0`) : **`495.1 ms`** ; `POST /api/analyze` (`T1`, `+3.4 mm`) : **`590.6 ms`**, `T1_zone='RED_PRIORITY_DERMATOLOGY'`, `T1_status='ESCALATE'`, `T1_flags=['BRANCH_OFFLINE', 'CLINICAL_RED_FLAG', 'LONGITUDINAL_ESCALATION']`.
  - `GET /`, `GET /api/lesions`, `GET /api/lesions/{pid}/{lid}`, `GET /api/visits/{vid}/image`, `GET /api/visits/{vid}/export.md` : tous HTTP `200`.

---

## 5. Limites Connues & Écarts Réglementaires (EU MDR)

- **Statut clinique** : le prototype reste strictement bloqué pour tout usage clinique (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`, cf. [ADR-002](ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md) et [ADR-004](ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md)).
- **Écarts EU MDR Classe IIa/IIb** : l'homologation clinique nécessiterait une étude prospective multicentrique sur séries temporelles horodatées, la validation clinique de la sensibilité sur cohortes sombres/hétérogènes (dont `sydney_rpa`), un système de management de la qualité ISO 13485 et une documentation technique IEC 62304.
- **Dérive visuelle locale** : si aucun extracteur d'embeddings `DINOv2` n'est injecté au démarrage local, `visual_drift_cosine`, OOD et CBR sont gracieusement désactivés (`None` / liste vide) tout en maintenant le suivi `delta_risk`, `diameter_delta_mm` et `PRIOR_RED_ZONE_LOCK`.
