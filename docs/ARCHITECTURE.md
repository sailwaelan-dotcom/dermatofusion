# Architecture Technique Détaillée — DermaFusion

> **Statut** : Research Use Only (RUO) — Outil d'aide à la décision dermatoscopique et de recherche clinique, sans autonomie diagnostique certifiée.

---

## 1. Vue d'ensemble : Architecture « 2+ Branches Vision + System 1 Atomique »

DermaFusion repose sur un principe de séparation stricte entre **perception visuelle calibrée** (branches vision + détecteur OOD + index CBR) et **décision clinique atomique** (**System 1**, pur et déterministe, sans LLM dans la boucle critique) :

```
Image dermoscopique (+ métadonnées : âge, sexe, site anatomique, diamètre mm)
        │
        ├──► Branche Vision 1 (CNN local)       : ConvNeXtV2-Base        [Phase 2 : fine-tuning + ONNX]
        ├──► Branche Vision 2 (ViT fondation)   : DINOv2 / DINOv3        [Phase 1 : embeddings + OOD + CBR]
        └──► Branche 3 optionnelle (VLM méd.)   : MedSigLIP-448 / DermLIP [Alignement concepts médicaux]
                     │
                     ▼  (probabilité calibrée T >= 1.0, désaccord inter-branches,
                         score OOD, ensemble conformal, delta longitudinal)
        ┌────────────────────────────────────────────────────────────────────┐
        │   SYSTEM 1 — Résolveur Atomique (src/dermatofusion/decision/)      │
        │   Tranche en une passe : GREEN_LOW_RISK | AMBER_UNCERTAIN | RED    │
        │   Invariant dur : zéro GREEN silencieux si drapeau d'alerte actif  │
        └────────────────────────────────────────────────────────────────────┘
                     │
                     ▼  (optionnel en aval, sans droit de déclassement)
        [ System 2 / Rapport clinique : voisins CBR + concepts MedSigLIP ]
```

### Pourquoi deux familles de vision + System 1 ?
1. **Complémentarité inductive** : un ViT auto-supervisé (`DINOv2` / `DINOv3`) capture la morphologie globale, les structures symétriques et produit les meilleurs espaces géométriques pour la **déduplication visuelle (Niveau 4)**, la détection **OOD** et la recherche de cas similaires (**CBR**). Un CNN moderne (`ConvNeXtV2-Base`, Phase 2) capture les micro-textures locales (réseau pigmentaire fin, vaisseaux polymorphes, stries) et s'exporte de manière compacte en ONNX (~90 Mo INT8).
2. **Désaccord inter-branches (`branch_disagreement`)** : si le CNN et le ViT divergent au-delà de `max_disagreement` (défaut `0.30`), System 1 bloque automatiquement le feu vert (`GREEN_LOW_RISK`) et force `AMBER_UNCERTAIN_TELEEXPERTISE`.
3. **Décision atomique vérifiable** : `resolve_triage_decision` (`src/dermatofusion/decision/resolver.py`) applique la calibration `T >= 1.0`, la correction bayésienne de dérive de prévalence (Saerens et al.) et les garde-fous cliniques en une fonction pure validée par invariants Pydantic.

---

## 2. Architecture Dual-Track & ProvenanceGuard (`src/dermatofusion/provenance.py`)

Un même code Apache-2.0 produit des **Signed Model Bundles** strictement isolés selon trois profils (`configs/tracks/*.yaml`) :

| Profil (`track_id`) | Données autorisées (`DataLicenseTier`) | Licences poids autorisées (`WeightLicense`) | Protocole d'évaluation | `redistributable_weights` | Backbones configurés |
|---|---|---|---|---|---|
| **`commercial_osi`** | `OSI_PERMISSIVE` (`CC-0`, `CC-BY`, `CC-BY-4.0`) | `MIT`, `APACHE_2_0` | `three_site_external` (`mskcc`, `hiba`, `sydney_rpa`) | `True` | `convnextv2_base` (MIT), `dinov2_large_reg4` (Apache-2.0), `eva02_large` (MIT) |
| **`commercial_plus`** | `OSI_PERMISSIVE` | `MIT`, `APACHE_2_0`, `HAI_DEF_COMMERCIAL`, `META_DINOV3_COMMERCIAL` | `three_site_external` (`mskcc`, `hiba`, `sydney_rpa`) | `True` | `convnextv2_base` (MIT), `dinov3_large` (Meta DINOv3), `medsiglip_448` (HAI-DEF) |
| **`research_sota`** | `OSI_PERMISSIVE`, `NC_RESEARCH` (`CC-BY-NC*`) | `MIT`, `APACHE_2_0`, `HAI_DEF_COMMERCIAL`, `META_DINOV3_COMMERCIAL`, `CC_BY_NC_ND_4_0` | `five_fold_loho` (`barcelona`, `vienna_queensland_milk`, `mskcc`, `hiba`, `sydney_rpa`) | `False` (si `CC_BY_NC_ND_4_0` présent) | `convnextv2_base`, `dinov3_large`, `medsiglip_448`, `panderm_large`, `dermlip` |

### Règles d'isolation `ProvenanceGuard`
`ProvenanceGuard.validate(...)` vérifie **5 surfaces indépendantes** et lève `ProvenanceViolationError` en mode `strict=True` à la moindre contamination :
1. `data_tiers` (données d'entraînement/validation)
2. `cbr_tiers` (banque de cas similaires CBR)
3. `ood_tiers` (données de calibration/test OOD)
4. `calibration_tiers` (données de calibration de température et seuils)
5. `weight_licenses` (poids de chaque backbone)

Tout échantillon `UNKNOWN_FORBIDDEN` est rejeté sur **toutes** les pistes. Sur `commercial_osi` et `commercial_plus`, aucune image `NC_RESEARCH` (ex. `BCN20000`, `HAM10000`, `MILK10k`, `BALD`) ni aucun poids `CC_BY_NC_ND_4_0` (`PanDerm`, `DermLIP`) ne peut entrer ni dans l'entraînement, ni dans l'OOD, ni dans le CBR, ni dans la calibration.

---

## 3. Poids, dimensions et empreinte des modèles vision

| Clé catalogue (`BACKBONE_CATALOG`) | Backend | ID par défaut | Params (vision / total) | Disque (FP32) | Dim. embedding | Résolution | VRAM (`bs=64`, AMP) |
|---|---|---|---|---|---|---|---|
| `dinov2_large_reg4` | `timm` | `vit_large_patch14_reg4_dinov2.lvd142m` | 304 M / 304 M | ~1,22 Go | 1024 | 518 px *(ou 336 px)* | ~6–9 Go *(518)* · ~3–4 Go *(336)* |
| `eva02_large` | `timm` | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` | 305 M / 305 M | ~1,22 Go | 1024 | 448 px | ~6–9 Go |
| `dinov3_large` | `transformers_vit` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | ~303 M / ~303 M | ~1,21 Go | 1024 | 224 px | ~3–4 Go |
| `medsiglip_448` | `transformers_siglip` | `google/medsiglip-448` | 400 M / ~878 M | ~1,76 Go | 1152 | 448 px | ~6–9 Go |
| `dermlip` | `open_clip` | `hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256` | 86 M / ~196 M | ~780 Mo | 512 | 224 px | ~2–3 Go |
| `dermlip_vit_b16` | `open_clip` | `hf-hub:redlessone/DermLIP_ViT-B-16` | 86 M / ~196 M | ~780 Mo | 512 | 224 px | ~2–3 Go |
| `panderm_large` | `panderm` | `PanDerm_Large_LP` | ~304 M / ~304 M | ~1,22 Go | 1024 | 224 px | ~3–4 Go |
| `convnextv2_base` *(Phase 2)* | `timm` | `convnextv2_base` | ~89 M / ~89 M | ~355 Mo | — | 512 px | ~6–10 Go *(fine-tuning)* |

---

## 4. Phase 0 — Ingestion ISIC, Taxonomie, Hôpitaux, Shards & Déduplication 4 niveaux

### 4.1 Client ISIC Archive v2 & Indexation `source_collection_ids` (`src/dermatofusion/data/isic_client.py`)
- Pagination par curseur (`next` URL) sur `/api/v2/images/search/` (requête par défaut `image_type:dermoscopic`, ~152 944 images) avec retries exponentiels et respect de `Retry-After` sur `429`/`5xx`.
- **Indexation des collections clés (`KEY_ISIC_COLLECTIONS`, 33 collections vérifiées)** via `fetch_collection_index` (parallélisé par `ThreadPoolExecutor`) et `enrich_records_with_collections` :
  - **Collections mono-site / cohortes hospitalières** : `163`, `216`, `218`, `286..290` (`MSK-1..5`), `413` (`mskcc`) ; `175`, `176`, `251` (`hiba`) ; `212`, `424`, `425` (`vienna_queensland_milk`) ; `249` (`barcelona`) ; `215`, `485` (`sydney_rpa`) ; `399` (`imperial_derm12345`) ; `410` (`ids_bald_acral`) ; `534` (`chile_sk`) ; `328` (Basel).
  - **Collections multi-sites / benchmarks** : `65`, `66`, `67`, `68`, `70`, `72`, `291..294`, `571` — indexées dans `source_collection_ids` pour l'audit des chevauchements, mais **jamais** utilisées pour attribuer un hôpital.
- Écriture atomique de `registry.parquet` (`.tmp` + `os.replace`, compression `zstd`, schéma PyArrow fixe `_PARQUET_SCHEMA`).

### 4.2 Canonicalisation hospitalière (`src/dermatofusion/data/hospitals.py`)
`canonicalize_hospital(attribution, source_collection_id=..., source_collection_ids=...)` résout en priorité par les mots-clés de `attribution` (ASCII/NFKD normalisé), puis — uniquement si `attribution` est vide/`Anonymous` — par les IDs de collections **mono-site**. Cela sauve notamment les **9 185 images anonymes de `MSK-1..5`** vers `mskcc` pour éviter toute fuite train/test vers le holdout `mskcc`.

### 4.3 Taxonomie 11 classes `diagnosis_1`-first (`src/dermatofusion/data/taxonomy.py`)
`map_isic_taxonomy` inspecte **d'abord `diagnosis_1`** (`Malignant`, `Benign`, `Indeterminate`) avant `diagnosis_2..4` afin d'éviter la fuite d'étiquette (ex. *Adnexal epithelial* sous `Benign` = `BENIGN_ADNEXAL_OR_OTHER` avec `is_hard_benign_mimic=True`, et non `BASAL_CELL_CARCINOMA`). Flag `is_hard_benign_mimic` activé pour les kératoses bénignes (y compris `Pigmented benign keratosis`), dermatofibromes, tumeurs annexielles bénignes explicites, neurofibromes et tout bénin confirmé par histopathologie — mais **exclu** pour les bénins cliniques non spécifiés (`('Benign', None, None)` sous suivi sériel/consensus), ce qui évite de diluer `vision_only_hard_biopsy_auroc` (`21 707` hard mimics réels sur 152 944 images). `extract-embeddings` re-dérive ce mapping depuis `diagnosis_1..4` des sidecars JSON WebDataset.

### 4.4 Shards WebDataset 512px parallèles et résumables (`src/dermatofusion/data/webdataset_shards.py`)
- Partitionnement déterministe des records en chunks de `max_samples_per_shard` (défaut `1500` -> ~102 shards de ~80 Mo).
- **Parallélisme ordonné** : fenêtre glissante bornée (`num_workers * 4` futures) sur `ThreadPoolExecutor`, mais écriture dans `<shard>.tar.tmp` dans l'ordre exact des index -> SHA-256 **100 % déterministe** quel que soit `num_workers`.
- Chaque image est redimensionnée en préservant le ratio (`max_side <= 512`, LANCZOS, JPEG Q90) et son `phash64` (DCT 2D 32×32, 8×8 basses fréquences sans DC) est calculé en mémoire.
- **Reprise & Synchro atomique shard-par-shard (`--resume --sync-dir`)** : après chaque `.tar` fermé, copie atomique (`.tmp` + vérification taille + `os.replace` avec retries Drive FUSE) du `.tar`, de `shards_index.json`, de `shards_manifest.parquet` et des éventuelles erreurs `shards_failed.json`. En cas de coupure Colab, les shards valides en local ou sur `--sync-dir` sont sautés sans re-téléchargement HTTP.

### 4.5 Déduplication 4 niveaux & Splits sans fuite (`src/dermatofusion/data/dedup.py`)
1. **Niveau 1 (`isic_id`)** : fusion des doublons exacts, union des `source_collection_ids`, comptage des chevauchements (`collection_overlaps`) et promotion hospitalière si `anonymous` + collection mono-site.
2. **Niveau 2 (`patient_id` / `lesion_id`)** : regroupement Union-Find par `(hospital_cluster, patient_id)` et `lesion_id` global (`len >= 6`).
3. **Niveau 3 (`pHash64`)** : indexation par 4 bandes de 16 bits, distance de Hamming `<= 2` **lorsque `--embeddings` est fourni** (en CLI sans `--embeddings`, `audit-splits` désactive par défaut le Niveau 3 avec `phash_max_hamming = -1` pour éviter les faux positifs DCT dus au vignettage circulaire et aux naevus centrés). **Garde-fous anti-percolation** : sans embeddings (appel explicite), les hashes touchant `> 3` patients distincts connus (`max_phash_bucket_patients`) sont ignorés ; avec embeddings, toute arête `pHash` exige confirmation cosinus `>= 0.96` (`phash_confirm_cosine`).
4. **Niveau 4 (`embedding cosine`)** : alignement strict par `isic_id` (ou `embedding_present_mask`), matrice normalisée L2, similarité cosinus par blocs de `512` (accélération CUDA automatique si `N >= 2048` et GPU disponible) avec seuil calibré `>= 0.985` et plafond `max_visual_merge_size=1000` (toute fusion visuelle dépassant ce plafond est bloquée et comptée dans `skipped_percolation_links`).
5. **Quarantaine stricte & Promotion** : tout groupe relié touchant **> 1 site d'évaluation** ou mélangeant un **site d'évaluation et tout autre hôpital nommé** (même issu du `train_pool`) est mis en quarantaine (`quarantined_cross_site_groups`), avec assertion d'exécution interdisant toute fuite hors `{holdout_site, "anonymous"}`. Un enregistrement `anonymous` relié à un unique site d'évaluation (sans autre hôpital nommé) est promu vers ce site (`anonymous_promoted_to_site`). Voir l'analyse chiffrée dans [ADR_001_DATA_CLEANING.md](ADR_001_DATA_CLEANING.md).

### 4.6 Plancher Métadonnées Jour-1 (`src/dermatofusion/eval/metadata_baseline.py`)
`MetadataOnlyBaseline` utilise **exclusivement** `age_approx`, `sex`, `anatom_site`, `anatom_site_special`, `clin_size_long_diam_mm` (LightGBM ou régression logistique si `n < 30`) et rejette explicitement toute variable de fuite (`hospital_cluster`, `attribution`, `source_collection_ids`, `patient_id`, `lesion_id`, `diagnosis_confirm_type`, `concomitant_biopsy`, `license_tier`).

---

## 5. Phase 1 — Extracteur d'Embeddings, Probes, OOD, CBR & Calibration

### 5.1 Extracteur & Store d'Embeddings (`src/dermatofusion/embeddings/`)
- **Extraction résumable par shard** (`extractor.py`) : lit chaque `.tar` en streaming sans `extractall`, filtre optionnellement les `license_tier` selon `--track`, normalise L2 chaque vecteur en `float16` (ou `float32`) tout en conservant `pre_norm_l2` dans les métadonnées, écrit `shard_cache/<shard>.{emb.npy,meta.parquet,done.json}` atomiquement et synchronise vers `--sync-dir`.
- **Consolidation O(1) RAM** : assemblage final dans `embeddings.npy` via `np.lib.format.open_memmap` + `index.parquet` + `embedding_manifest.json` scellés par SHA-256.
- **Chargement & Slicing sécurisés (`store.py`)** : `load_embedding_store`, `load_aligned_embeddings`, `load_multi_backbone_embeddings` et `slice_fold_embeddings` appliquent `ProvenanceGuard` sur les poids **et** les données, et permettent `unnormalize=True` pour restituer les normes brutes (`pre_norm_l2`).

### 5.2 Foundation Probes & Test de DeLong (`src/dermatofusion/phase1/probes.py`)
`run_phase1_probe_evaluation` exécute par fold (externe ou LOHO) :
1. Validation `ProvenanceGuard` complète.
2. CV interne sur le train (`patient_group` via `StratifiedGroupKFold`/`StratifiedKFold`, ou `hospital_loho` en Leave-One-Hospital-Out strict par `hospital_cluster`) pour générer des prédictions **out-of-fold (OOF)** sans fuite pour `logistic` (grille `C ∈ {0.01, 0.1, 1.0, 10.0}`), `logistic_l2` (normalisation $L_2$ + grille `C ∈ {0.1, 1.0, 5.0}` avec support `--exclude-train-sites` et `--hard-mimic-weight`), `mlp` ou `lgbm`, ainsi que pour `MetadataOnlyBaseline`.
3. Calibration de température contrainte (`T >= 1.0`, avec option `--calibrate-prior-bias` ajustant conjointement `(T >= 1.0, bias)` par NLL binaire sur OOF pour réaligner le prior des probes `class_weight="balanced"` vers la prévalence clinique réelle) et sélection des seuils (`tau_green_max`, `tau_red_min`) **strictement sur les OOF du train** via `--threshold-mode pooled|min_site` (`--min-site-positives`, `--min-site-target-sensitivity`, plus `--conformal-max-samples` pour le sous-échantillonnage stratifié du calibrateur conformal ; export atomique `fold_<site>_oof_predictions.parquet` lorsque `--save-artifacts` est actif).
4. Fusion tardive logistique sur `(logit_vision_cal, logit_metadata)`. Pour la Phase 2 (`src/dermatofusion/phase2/fusion_eval.py`), `evaluate_phase2_fusion` supporte plusieurs répertoires Phase 1 (`--extra-phase1-dirs`), la fusion en espace logit (`--fusion-mode logit_mean`), l'alignement de prior (`--calibrate-prior-bias`) et la calibration des seuils directement sur les OOF fusionnés par minimum inter-sites cliniques (`--threshold-mode fused_oof_min_site`, TBP exclus).
5. Évaluation sur le fold holdout : AUROC avec IC 95 % bootstrap stratifié, AUPRC, pAUC@0.80, test de **DeLong apparié (Sun & Xu 2014)** contre `MetadataOnlyBaseline`, sous-groupes histopathologie & hard-mimics (`vision_only_hard_biopsy_auroc`), sensibilité/spécificité/NPV@13%, prédiction conformale multiclasse, OOD, CBR, audit fail-safe atomique et stratification automatique par sous-cohorte (`SubCohortPhase1Result`) dès qu'un holdout mélange plusieurs modalités/institutions (ex. `MEL-SELF` mobile vs `Sydney RPA Hospital` clinique).

### 5.3 Calibration, Ensembles Conformaux, OOD & CBR
- **Calibration (`calibration.py`)** : `fit_temperature_scaling` minimise la log-loss binaire via `scipy.optimize.minimize_scalar` borné à `[1.0, 10.0]` (`fit_bias=False`), ou conjointement `(T >= 1.0, bias)` via `L-BFGS-B` (`fit_bias=True`) pour réaligner les probabilités vers la prévalence empirique tout en garantissant `T >= 1.0`. `fit_triage_thresholds` maximise `tau_green_max` sous `malignant_sensitivity >= 0.95` et `melanoma_sensitivity >= 0.95`. `MulticlassConformalCalibrator` garantit une couverture empirique `>= 1 - alpha` (`alpha=0.05`).
- **OOD (`ood.py`)** : `EmbeddingOODDetector` fusionne (50/50 en z-score médiane/IQR) la distance de **Mahalanobis régularisée** (`shrinkage=0.10`) et la distance **cosinus k-NN** (`k=10` sur une banque train bornée à 8 192 vecteurs). Seuil calibré au quantile `id_quantile=0.99`.
- **CBR (`cbr.py`)** : `CaseBasedRetriever` stocke la banque train normalisée L2 en `float16`, retrouve les `top_k` cas par produit scalaire par blocs, calcule la probabilité k-NN softmax et vérifie strictement `cbr_tiers` + `weight_licenses` au `fit` et au `load`.

---

## 6. System 1, Policy-as-Code Gates & Signed Model Bundles

### 6.1 Résolveur Atomique System 1 (`src/dermatofusion/decision/resolver.py`)
`resolve_triage_decision(inputs, policy)` applique :
1. Scaling de température (`T >= 1.0`).
2. Adaptation bayésienne de prévalence : $p_{\text{adj}} = \frac{p \cdot r_1}{p \cdot r_1 + (1-p) \cdot r_0}$ avec $r_1 = \frac{\pi_{\text{target}}}{\pi_{\text{source}}}$, $r_0 = \frac{1-\pi_{\text{target}}}{1-\pi_{\text{source}}}$.
3. Détection des 8 drapeaux d'escalade (`BRANCH_OFFLINE`, `OOD_ABSTAIN`, `MODALITY_NON_SKIN`, `PREFLIGHT_FAILED`, `CLINICAL_RED_FLAG`, `HIGH_ENSEMBLE_DISAGREEMENT`, `LONGITUDINAL_ESCALATION`, `CONFORMAL_AMBIGUOUS_SET`).
4. Invariant Pydantic : si `escalation_flags` est non vide, `GREEN_LOW_RISK` lève `ValueError` ; tout non-`GREEN` impose `requires_dermatology_review=True`.

### 6.2 Policy-as-Code Gates (`configs/gates/policy_gates.yaml`)
Un modèle candidat passe (`PASS`) uniquement si **tous** les seuils sont respectés :
- `vision_beats_metadata_min_auroc_gain >= 0.08` & `vision_beats_metadata_max_delong_p <= 0.01`
- `vision_only_hard_biopsy_min_auroc >= 0.80`
- `malignant_min_sensitivity >= 0.95` & `melanoma_min_sensitivity >= 0.95`
- `green_min_npv_prevalence_13pct >= 0.90` & `green_min_specificity >= 0.20`
- `ood_non_skin_min_abstention_rate == 1.0`
- `calibration_min_temperature >= 1.0`
- `max_onnx_parity_abs_diff <= 0.0001`
- `require_zero_license_taint_commercial == true` & `require_atomic_failsafe_no_silent_green == true`

### 6.3 Signed Model Bundles (`src/dermatofusion/bundles/manifest.py`)
`create_signed_bundle` refuse toute signature si `policy_gate_verdict != "PASS"`, `calibration_temperature < 1.0`, ou en cas de violation `ProvenanceGuard`. Il calcule le SHA-256 de chaque fichier du bundle et signe `bundle_manifest.json` par **Ed25519** (`bundle_manifest.sig`).

### 6.4 Infrastructure ML-Agentique & Gouvernance Anti-p-Hacking (`src/dermatofusion/experiments/`)
- **Surface Immuable SHA-256 (`surface.py`)** : scelle `13` fichiers critiques requis (`policy_gates.yaml`, `reference_snapshots.json`, les 3 tracks `commercial_osi`/`commercial_plus`/`research_sota`, `metrics.py`, `provenance.py`, `resolver.py`, `dedup.py`, `preflight.py`, `surface.py`, `ledger.py`, `objective.py`) et `4` manifests de splits v1/v2 optionnels (`configs/experiments/immutable_surface.json`), avec rejet de toute traversée de chemin, doublon ou désactivation d'entrée requise.
- **Ledger Append-Only & Verrou Holdout CLI (`ledger.py`)** : borne strictement `CampaignPolicy` (`max_external_promotions <= 3`, `require_hitl_for_external_promotion=True`, `require_hitl_for_tier2_gpu=True`), rejette les jetons automatisés (`agent`, `auto`, `bot`, etc.) via `validate_hitl_approver`, agrège le quota global sur l'ensemble des `*.jsonl` d'un même répertoire (`collect_directory_ledger_entries`), et impose `authorize_holdout_evaluation` + `record_holdout_evaluation` directement dans `run-phase1-probes` et `eval-phase2-fusion` dès qu'un site holdout protégé (`mskcc`, `hiba`, `sydney_rpa`) est évalué.
- **Backend Cloud & Orchestrateur 4-Agents (`backends.py`, `campaign.py`)** : `ComputeJobSpec` valide `job_id`, l'allowlist GPU (`T4`/`L4`/`A100`/`V100`/`H100`) et le confinement `/content/`. `CampaignOrchestrator` enchaîne `Diagnostician -> Implementer -> CloudRunner -> Adversarial Critic` (avec fusion *fail-closed* : le Critic peut bloquer un `KEEP`, jamais annuler un `REVERT` déterministe de `objective.py`).

---

## 7. État d'avancement & Feuille de route

| Composant | Statut | Détail |
|---|---|---|
| Phase 0 : Client ISIC, 33 collections, taxonomie, hôpitaux, shards parallèles/résumables, dédup 4 niveaux, Metadata Floor | **Fait & testé** | Prêt pour le run CPU 153k |
| Phase 1 : Extracteur multi-backbone (`DINOv2/v3`, `MedSigLIP-448`, `DermLIP`, `PanDerm`), Store SHA-256, Probes (`logistic`/`mlp`/`lgbm`), DeLong, OOD, CBR, Calibration & Conformal | **Fait & testé** | Prêt pour le run GPU 153k |
| System 1 (`resolve_triage_decision`), `ProvenanceGuard`, Policy Gates, `SignedModelBundle` Ed25519 | **Fait & testé** | Couvert à >93 % en tests unitaires |
| Phase 2 : Fine-tuning PyTorch `ConvNeXtV2-Base` (`src/dermatofusion/phase2/convnext_trainer.py`, lecture O(1) par offset `.tar`, support `--exclude-train-sites`, `--hard-mimic-weight`, validation `--val-mode cross_site` et calibration `(T, bias)`), fusion 2-branches + System 1 sans fuite sur test (`fusion_eval.py`), export ONNX FP32 + parité `<= 1e-4` (`onnx_export.py`), CLI de packaging `SignedModelBundle` (`package-bundle`) | **Exécuté (v1 L4 & v2 A100)** | v1 : `macro_cnn = 0.8563`, `BLOCK_DEPLOY` ; v2 Option A A100 : `macro_cnn = 0.8147` (voir erratum [ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md](ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)) |
| Phase 3 & Splits v2 : Harness ML-Agentique autonome (`src/dermatofusion/experiments/` : `surface.py` SHA-256 v1/v2 `13+4`, `ledger.py` quota global + verrou holdout CLI, `backends.py`, `campaign.py` `CampaignOrchestrator`), séparation `mel_self_mobile` (`hospitals.py`) + `--stress-test-sites` (`probes.py`) | **Campagnes #1-#3, Promos 1-2/3, Benchmarks v2 & Durcissement Sécurité archivés** | [ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md](ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md) (`1/3` promo restante) ; [ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md](ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md) (`commercial_osi_v2`) ; [ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md](ADR_004_COMMERCIAL_PLUS_AND_RESEARCH_SOTA_V2.md) (`commercial_plus_v2` & `research_sota_v2` 5-fold LOHO : `DermLIP 0,8950`, `MedSigLIP 0,8815`, `BLOCK_DEPLOY` sur `sydney_rpa`, verrou holdout CLI contraignant) |
| Tranche 1 & 2 (Full Package RUO) : Preflight image (`inference/preflight.py`), moteur longitudinal calibré SQLite WAL (`longitudinal/`), moteur unifié ONNX + OOD + CBR + System 1 (`inference/engine.py`), CLI (`predict`, `history`, `serve`) et application locale FastAPI offline-first (`app/`) | **Implémenté & Vérifié (RUO `BLOCK_DEPLOY`)** | [ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md](ADR_005_LONGITUDINAL_ENGINE_AND_LOCAL_RUO_APP.md) (seuils de dérive DINOv2 calibrés sur ISIC ; garde-fou `BRANCH_OFFLINE` ; interface `T0 vs T1`) ; artefacts RUO `gated: auto` sur `SChaf09/dermafusion-v1-ruo` + vérifieur [scripts/reproduce_table.py](../scripts/reproduce_table.py) |
