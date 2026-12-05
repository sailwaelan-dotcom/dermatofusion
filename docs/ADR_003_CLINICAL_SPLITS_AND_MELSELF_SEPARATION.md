# ADR-003 — Séparation de `MEL-SELF` (`mel_self_mobile`) et Splits Cliniques Propres (`commercial_osi_v2`)

> **Statut** : Implémenté, vérifié en tests unitaires et mesuré sur Colab CPU `--high-mem` (`0` GPU CU, `0,20 CU` CPU).  
> **Surface immuable v1** : **intacte (`8/8` vérifiée)** — `splits/splits_commercial_osi/split_manifest.json` et `experiments/ledger.jsonl` (`1/3` promotion externe restante) n'ont pas été modifiés.  
> **Verdict Phase 1 `commercial_osi_v2`** : **`BLOCK_DEPLOY`** (`DINOv2`, `EVA-02`, `DINOv2+EVA-02`) — la séparation répare la sensibilité sur les 3 hôpitaux (`>= 97,3 %` partout) et supprime le Paradoxe de Simpson smartphone/hôpital, mais confirme la limite physique mono-image sur `sydney_rpa_clinical` (`n = 187`, `0,6461–0,6655` AUROC, `green_specificity = 1,8–4,5 %`).
>
> **TL;DR (5 lignes)** :
> - **Question** : L'échec de sensibilité sur `sydney_rpa` venait-il du mélange entre `3 008` photos smartphone patients (`MEL-SELF`) et `187` biopsies hospitalières RPA ?
> - **Réponse** : Oui pour la sensibilité (`>= 97,3 %` partout une fois séparés), mais non pour la spécificité Green.
> - **Chiffre clé** : Sur `sydney_rpa_clinical` (`n = 187`), `EVA-02` obtient `0,6655` AUROC (`100 %` sensibilité, mais `2,7 %` de spécificité Green).
> - **Limite** : À haute sensibilité, >95 % des nævus bénins partent en télé-expertise ; aucun probe généraliste ne bat les métadonnées (`0,6702`).
> - **Verdict** : **`BLOCK_DEPLOY`** — ouverture de l'audit trans-tracks `research_sota_v2` (ADR-004).

---

## 1. Cause Racine : Pourquoi `MEL-SELF` Contaminait `holdout_sydney_rpa`

1. **Origine matérielle & clinique** : dans `data/registry.parquet`, 100 % des `152 944` images portent `image_type == "dermoscopic"`, mais la collection ISIC **`485`** (`MEL-SELF Trial`, University of Sydney, `3 008` images en `commercial_osi`) provient d'un essai d'**auto-dermoscopie à domicile par des patients** via un embout smartphone clippé (`~2074×2078 px`), avec **`0` cancer confirmé par histopathologie** (`27` malins par `single image expert consensus` uniquement, prévalence `0,90 %`).
2. **Défaut du canonicalizer (`hospitals.py`)** : `485` figurait dans `_SYDNEY_COLLECTION_IDS` et le mot-clé `"sydney"` dans l'URL `sydney.edu.au` mappait ces `3 008` images dans le même cluster `sydney_rpa` que les **`187` lésions hospitalières biopsiées** du `Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital` (coll. `215`, `100 %` histopathologie : `75` mélanomes dont `64` *in situ* de diamètre médian `4,9 mm` vs `112` nævus excisés de `3,6 mm`).
3. **Effet mesuré** : mélanger ces deux populations (`0,9 %` smartphone non biopsié vs `40,1 %` excisions tertiaires) créait un Paradoxe de Simpson inversé artificiel (détaillé en [ADR-002](ADR_002_PHASE2_PHASE3_COMMERCIAL_OSI.md)).

---

## 2. Remédiation Technique & Préservation de la Surface Immuable

- **[src/dermatofusion/data/hospitals.py](../src/dermatofusion/data/hospitals.py)** :
  - Retrait de `485` de `_SYDNEY_COLLECTION_IDS` (`frozenset({215})`), ajout de `_MEL_SELF_COLLECTION_IDS = frozenset({485})`, règle explicite `mel_self_mobile` avant le mot-clé `"sydney"`, et helper `recanonicalize_records(...)`.
- **[src/dermatofusion/phase1/probes.py](../src/dermatofusion/phase1/probes.py) & [src/dermatofusion/cli.py](../src/dermatofusion/cli.py)** :
  - Ajout sur `audit-splits` de `--recanonicalize-hospitals`, `--registry-out` et `--reuse-dedup-audit` pour régénérer proprement `data/registry_v2.parquet` et `splits/splits_commercial_osi_v2/` (`3 008` transitions `sydney_rpa->mel_self_mobile`, `holdout_sydney_rpa: test=187`, `holdout_mskcc: test=30193`, `holdout_hiba: test=1280`) sans toucher aux splits v1 scellés.
  - Ajout sur `run-phase1-probes` de `--stress-test-sites`: tout site listé (ici `mel_self_mobile`) est **obligatoirement exclu du train, de la CV interne, de la calibration et des seuils**, puis évalué séparément hors `macro_*` et hors `gate_verdict` (`StressTestSiteResult`, avec `n_histopath_malignant`).

---

## 3. Résultats Empiriques Phase 1 sur `splits_commercial_osi_v2` (Colab CPU `--high-mem`, `0` GPU CU)

Configuration commune des probes : `--probe logistic_l2 --inner-cv-mode hospital_loho --calibrate-prior-bias --threshold-mode min_site --min-site-target-sensitivity 0.97 --hard-mimic-weight 2.0 --exclude-train-sites mel_self_mobile --stress-test-sites mel_self_mobile --conformal-max-samples 10000` (avec `vienna_queensland_milk` conservé en entraînement).

### 3.1 Plancher Métadonnées (`floor_v2`) & Probes Phase 1 Cliniques

| Modèle / Run | `Macro Vis` | `Macro Meta` | `Gain` | `mskcc` (Vis / Sens / GS) | `hiba` (Vis / Sens / GS) | `sydney_rpa` (`n=187`, Vis / Meta / Sens / GS) | `Macro HB` | Verdict (`failed_checks`) |
|---|---:|---:|---:|---|---|---|---|---|
| `MetadataOnlyBaseline` (`floor_v2`) | — | `0,7488` | — | `0,7292` | `0,8470` | `0,6702` | — | Plancher tabulaire |
| `p1_v2_dinov2` (`625,3 s`) | `0,8225` | `0,7468` | `+0,0757` | `0,8892` / `99,3 %` / `27,0 %` | `0,9323` / `100,0 %` / `36,9 %` | `0,6461` / `0,6632` / `97,3 %` / `1,8 %` | `0,7486` | `BLOCK_DEPLOY` (`gain`, `HB`, `npv13`, `GS`) |
| `p1_v2_eva02` (`597,3 s`) | `0,8263` | `0,7468` | `+0,0795` | `0,8833` / `99,2 %` / `33,0 %` | `0,9301` / `100,0 %` / `18,2 %` | `0,6655` / `0,6632` / `100,0 %` / `2,7 %` | `0,7521` | `BLOCK_DEPLOY` (`gain`, `HB`, `GS`) |
| `p1_v2_fused2` (`DINOv2+EVA-02`, `865,4 s`) | `0,8241` | `0,7468` | `+0,0773` | `0,8856` / `99,0 %` / `31,0 %` | `0,9384` / `100,0 %` / `26,3 %` | `0,6483` / `0,6632` / `100,0 %` / `4,5 %` | `0,7535` | `BLOCK_DEPLOY` (`gain`, `HB`, `GS`, `ood*`) |

*\*Note `ood*` sur `p1_v2_fused2` : `ood_non_skin_abstention_rate = 1,0` sur `p1_v2_dinov2` et `p1_v2_eva02` seuls, mais `None -> 0,0` en concaténation multi-backbone lorsque l'alignement OOD sur le premier store ne trouve pas d'intersection d'IDs commune.*

### 3.2 Audit Simpson sur `holdout_mskcc` (`mskcc` nommé vs `Anonymous`)
- `p1_v2_dinov2` : `mskcc` nommé (`20 542`, `626` mal) = `0,8633` AUROC, **`97,6 %` sensibilité / `34,1 %` GS** ; `Anonymous` (`8 707`, `3 291` mal) = `0,7279` AUROC, `99,6 %` sensibilité / `0,7 %` GS.
- `p1_v2_eva02` : `mskcc` nommé = `0,8517` AUROC, **`96,0 %` sensibilité / `41,8 %` GS** ; `Anonymous` = `0,7150` AUROC, `99,8 %` sensibilité / `0,6 %` GS.

### 3.3 Benchmark Stress-Test Séparé `mel_self_mobile` (`3 008` images, `27` malins, `0` histopathologie)

| Run | Fold modèle | Vision AUROC | Meta AUROC | Gain | Sensibilité (`mal/mel`) | Green Spec | ECE | Note |
|---|---|---:|---:|---:|---|---:|---:|---|
| `p1_v2_dinov2` | `holdout_mskcc / hiba / sydney_rpa` | `0,7535 / 0,7841 / 0,7673` | `0,6753–0,6904` | `+0,078–0,094` | `100,0 % / 100,0 %` | `0,2 % / 2,4 % / 6,8 %` | `0,106–0,136` | `zero_histopath_malignant_consensus_only` |
| `p1_v2_eva02` | `holdout_mskcc / hiba / sydney_rpa` | `0,7789 / 0,8226 / 0,8085` | `0,6753–0,6904` | `+0,104–0,132` | `100,0 % / 100,0 %` | `0,0 % / 0,6 % / 2,4 %` | `0,102–0,158` | `zero_histopath_malignant_consensus_only` |
| `p1_v2_fused2` | `holdout_mskcc / hiba / sydney_rpa` | `0,7602 / 0,8209 / 0,7997` | `0,6753–0,6904` | `+0,085–0,131` | `100,0 % / 100,0 %` | `0,0 % / 0,4 % / 2,4 %` | `0,129–0,189` | `zero_histopath_malignant_consensus_only` |

---

## 4. Conclusions & Suite

1. **Incident RAM CPU standard résolu** : sur VM CPU standard (`12,7 Go` RAM), `run-phase1-probes` avec `vienna_queensland_milk` inclus (`n_train ≈ 91k`) a déclenché un OOM (`rc=-9`). L'exécution sur VM CPU `--high-mem` (`8` vCPUs, `51 Go` RAM, `0,20 CU`) a résolu le blocage.
2. **Diagnostic propre confirmé** : la séparation `mel_self_mobile` permet à `DINOv2` et `EVA-02` de respecter la sensibilité `>= 95 %` sur les 3 hôpitaux cliniques (y compris `mskcc` nommé `96,0–97,6 %` et `sydney_rpa_clinical` `97,3–100,0 %`), mais les probes linéaires gelés généralistes (`DINOv2`, `EVA-02`) ne surpassent pas les métadonnées (`0,6461–0,6655` vs `0,6632–0,6702`) sur les 187 excisions *in situ* de `sydney_rpa_clinical`.
3. **Prochaine étape recommandée** : évaluer la piste `research_sota` (5-fold LOHO CPU avec `DermLIP + MedSigLIP-448 + DINOv2`, déjà extraits sur 152 944 images) pour mesurer si les backbones spécialisés dermatologie franchissent ce plafond clinique.
