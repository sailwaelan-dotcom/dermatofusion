# ADR-004 — Benchmark Trans-Tracks `commercial_plus_v2` & `research_sota_v2` (5-Fold LOHO 153k Images)

> **Statut** : Terminé sur Colab CPU `--high-mem` (`8` vCPU, `51` Go RAM, `0` GPU CU, `0,89 CU` consommées, solde `958,64 CU`).  
> **Surface immuable v1** : **intacte (`8/8` vérifiée)** — `splits/splits_commercial_osi/split_manifest.json` et `experiments/ledger.jsonl` (`1/3` promotion externe restante) inchangés.  
> **Verdict global** : **`BLOCK_DEPLOY`** sur tous les candidats testés, mais réponse scientifique définitive apportée sur le plafond `sydney_rpa` (`n = 187` en commercial, `n = 2 623` en `research_sota` 100 % clinique).
>
> **TL;DR (5 lignes)** :
> - **Question** : Passer de `94k` à `153k` images avec des VLMs spécialisés (`DermLIP`, `MedSigLIP-448`) résout-il le blocage clinique sur `sydney_rpa` ?
> - **Réponse** : Non — la performance progresse nettement sur 4 hôpitaux sur 5 (`0,89–0,99`), mais `sydney_rpa` plafonne à `0,69–0,72` AUROC.
> - **Chiffre clé** : `DermLIP` `0,8950` macro AUROC (`HB = 0,8458`) ; `MedSigLIP-448` `0,8815` (`>= 98,2 %` sensibilité sur 5/5 hôpitaux, `2,9 %` Green Spec sur `sydney_rpa`).
> - **Limite** : Tests de DeLong non significatifs entre plusieurs probes sur `hiba`/`sydney_rpa`, et audit Fitzpatrick `IV–VI` sous-alimenté (`n_malignant = 3` en holdout).
> - **Verdict** : **`BLOCK_DEPLOY`** — preuve empirique du plafond mono-image.

---

## 1. Périmètre, Splits Propres `v2` & Questions Posées

À partir de `data/registry_v2.parquet` (issu de [ADR-003](ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md), avec `mel_self_mobile` coll. `485` séparé de `sydney_rpa`), deux jeux de splits propres ont été générés en réutilisant les audits Niveau 4 vérifiés :
- **`splits_commercial_plus_v2`** (`94 328` images `OSI_PERMISSIVE`, 3 sites externes) : `holdout_mskcc` (`30 193`), `holdout_hiba` (`1 280`), `holdout_sydney_rpa` (`187` lésions histopathologiques RPA, `0` `MEL-SELF`).
- **`splits_research_v2`** (`152 944` images `OSI_PERMISSIVE + NC_RESEARCH`, 5-fold LOHO) : `barcelona` (`29 068`), `vienna_queensland_milk` (`61 025`), `mskcc` (`30 193`), `hiba` (`1 280`), `sydney_rpa` (`2 624` en manifeste dont `2 623` labellisées binaires : `187` `OSI_PERMISSIVE` + `2 436` `NC_RESEARCH` du *Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital, Pascale Guitera* — `2 004` suivis sans changement, `250` bénins biopsiés, `182` malins biopsiés — **`0` `MEL-SELF`**).

Configuration identique à [ADR-003](ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md) : `--probe logistic_l2 --inner-cv-mode hospital_loho --calibrate-prior-bias --threshold-mode min_site --min-site-target-sensitivity 0.97 --hard-mimic-weight 2.0 --exclude-train-sites mel_self_mobile --stress-test-sites mel_self_mobile --conformal-max-samples 10000`.

Deux questions précises étaient posées :
1. En périmètre commercialisable (`commercial_plus_v2`), `MedSigLIP-448` (`HAI_DEF_COMMERCIAL`) seul ou fusionné avec `DINOv2` franchit-il le plafond `sydney_rpa_clinical` (`n = 187`) ?
2. En recherche (`research_sota_v2`, `152 944` images), un VLM spécialisé dermatologie (`DermLIP`) ou médical (`MedSigLIP-448`) passe-t-il les 12/12 Policy Gates sur les 5 hôpitaux ?

---

## 2. Résultats `commercial_plus_v2` vs `commercial_osi_v2` (`0` GPU CU)

| Run (`commercial_*_v2`) | `Macro Vis` | `Gain vs Meta` | `mskcc` (Vis / Sens / GS) | `hiba` (Vis / Sens / GS) | `sydney_rpa` (`n=187`, Vis / Sens / GS) | `Macro HB` | `OOD` | Verdict (`failed_checks`) |
|---|---:|---:|---|---|---|---|---:|---|
| `p1_v2_dinov2` *(ref ADR-003)* | `0,8225` | `+0,0757` | `0,8892` / `99,3 %` / `27,0 %` | `0,9323` / `100,0 %` / `36,9 %` | `0,6461` / `97,3 %` / `1,8 %` | `0,7486` | `1,0` | `BLOCK_DEPLOY` (`gain`, `HB`, `npv13`, `GS`) |
| `p1_v2_eva02` *(ref ADR-003)* | `0,8263` | `+0,0795` | `0,8833` / `99,2 %` / `33,0 %` | `0,9301` / `100,0 %` / `18,2 %` | `0,6655` / `100,0 %` / `2,7 %` | `0,7521` | `1,0` | `BLOCK_DEPLOY` (`gain`, `HB`, `GS`) |
| `cp_v2_medsiglip` (`1 187 s`) | `0,8087` | `+0,0619` | `0,8886` / `99,2 %` / `35,6 %` | `0,9289` / `99,6 %` / `19,7 %` | **`0,6085`** / `98,7 %` / `4,5 %` | `0,7385` | `1,0` | `BLOCK_DEPLOY` (`gain`, `HB`, `GS`) |
| `cp_v2_fused_medsiglip_dinov2` (`1 266 s`) | `0,8156` | `+0,0688` | **`0,9032`** / `99,6 %` / `27,6 %` | **`0,9418`** / `99,6 %` / `41,9 %` | **`0,6017`** / `98,7 %` / `6,2 %` | `0,7510` | `1,0` | `BLOCK_DEPLOY` (`gain`, `HB`, `GS`) |

- **Audit Simpson `mskcc` sur `cp_v2_fused_medsiglip_dinov2`** : `mskcc` nommé (`20 542`, `626` mal) = `0,8849` AUROC, **`98,6 %` sensibilité / `34,8 %` GS** ; `Anonymous` (`8 707`, `3 291` mal) = `0,7646` AUROC, `99,8 %` sensibilité / `1,0 %` GS.
- **Constat net** : `MedSigLIP-448 + DINOv2` renforce `mskcc` (`0,9032`) et `hiba` (`0,9418`), mais **dégrade `sydney_rpa_clinical` (`0,6017` vs `0,6655` pour `EVA-02` et `0,6632` pour `Metadata`)**.

---

## 3. Résultats `research_sota_v2` (5-Fold LOHO, 152 944 Images)

### 3.1 Tableau Comparatif 5-Fold LOHO

| Run (`research_sota_v2`) | `Macro Vis` | `Gain vs Meta` | `barcelona` (`26 448`) | `vqm` (`59 806`) | `mskcc` (`29 249`) | `hiba` (`1 234`) | `sydney_rpa` (`2 623`) | `Macro HB` | Verdict (`failed_checks`) |
|---|---:|---:|---|---|---|---|---|---:|---|
| `rs_v2_floor` (`43,2 s`) | — | — | `0,7718` | `0,7693` | `0,6959` | `0,8583` | `0,5766` | — | Plancher tabulaire (`meta_macro = 0,7344`) |
| `rs_v2_dermlip` (`2 597,8 s`) | **`0,8950`** | **`+0,1610`** | `0,9013` (`HB=0,8039`) | `0,9595` (`HB=0,8688`) | `0,9356` (`HB=0,8954`) | `0,9862` (`HB=0,9734`) | `0,6923` (`HB=0,6877`) | **`0,8458`** | `BLOCK_DEPLOY` (`mal_sens`, `mel_sens`, `GS`) |
| `rs_v2_medsiglip` (`3 960,9 s`) | `0,8815` | `+0,1475` | `0,9003` (`HB=0,7944`) | `0,9600` (`HB=0,8234`) | `0,8898` (`HB=0,7728`) | `0,9408` (`HB=0,8826`) | **`0,7164`** (`HB=0,6526`) | `0,7852` | `BLOCK_DEPLOY` (`HB`, `GS`) |
| `rs_v2_fused3` (`2688-d`) | — | — | — | — | — | — | — | — | **Échec OOM (`rc=-9` après `185,4 s` sur `51 Go` RAM)** |

### 3.2 Détails Opératoires, Réserve Méthodologique & Incident OOM
1. **`rs_v2_dermlip` (`DermLIP`, `512-d`)** :
   - Franchit **`vision_only_hard_biopsy_auroc = 0,8458 >= 0,80` (PASS)**, **`gain = +0,1610 >= 0,08` (PASS)**, `OOD = 1,0`, `NPV@13% = 0,9370 >= 0,90` (PASS).
   - Échoue sur `sydney_rpa` (`mal_sens = 89,5 %`, `mel_sens = 89,5 %`, `GS = 23,3 %`) et sur la spécificité Green de `barcelona` (`2,2 %`), `vqm` (`12,0 %`) et `mskcc` (`13,1 %`).
   - **Réserve méthodologique obligatoire** : `DermLIP` repose sur `PanDerm-base`, pré-entraîné sur de grands corpus dermoscopiques publics pouvant recouvrir une fraction d'ISIC (`HAM10000`, `BCN20000`, `MSKCC`, `HIBA`). Les scores très élevés sur `hiba` (`0,9862`) et `mskcc` (`0,9356`) peuvent partiellement refléter un recouvrement de pré-entraînement amont — ce qui rend d'autant plus significatif son plafonnement à **`0,6923` (`HB=0,6877`) sur `sydney_rpa`**.
2. **`rs_v2_medsiglip` (`MedSigLIP-448`, `1152-d`)** :
   - **Respecte la sensibilité `>= 95 %` sur les 5/5 hôpitaux** (`barcelona 99,8 %`, `vqm 99,8 %`, `mskcc 98,2 %`, `hiba 99,3 %`, `sydney_rpa 98,8 %`, `mel_sens min = 97,0 %`, `NPV@13% = 0,9436`, `OOD = 1,0`).
   - Sur `sydney_rpa` (`2 623` images cliniques RPA), obtient la meilleure AUROC observée (`0,7164`, `+0,1428` vs Meta `0,5736`), mais chute à **`2,9 %` de spécificité Green** (et `HB = 0,7852 < 0,80` en macro).
3. **Incident OOM `rs_v2_fused3` (`2688-d × 150k`)** :
   - La concaténation brute `DermLIP + MedSigLIP-448 + DINOv2` (`2 688` dimensions sur `150 301` lignes d'entraînement) a été tuée par `SIGKILL` (`rc=-9`) au bout de `185,4 s` même sur VM `--high-mem` (`51 Go` RAM). Sur ce volume, seule la **fusion tardive par logits** (`eval-inner-candidate` / `eval-phase2-fusion`) reste viable en mémoire sur CPU.

---

## 4. Stress-Test Séparé `mel_self_mobile` (`3 008` images, `0` histopathologie) & Conclusion Trans-Tracks

- Sur `mel_self_mobile` (exclu du train, de la calibration et des gates) :
  - `cp_v2_medsiglip` : `0,7476–0,7564` AUROC, `100,0 %` sensibilité, `0,0–1,3 %` GS, `ECE = 0,187–0,305`.
  - `rs_v2_dermlip` : `0,7066–0,7238` AUROC, `96,3–100,0 %` sensibilité, `0,5–14,6 %` GS, `ECE = 0,109–0,155`.
  - `rs_v2_medsiglip` : `0,7375–0,8160` AUROC, `100,0 %` sensibilité, `0,4–1,3 %` GS, `ECE = 0,178–0,310`.

### Verdict Scientifique Final (Étape 2)
Même en passant de `94k` à `153k` images (`research_sota_v2`) et en utilisant un VLM spécialisé dermatologie (`DermLIP`) ou médical (`MedSigLIP-448`), **le site clinique `sydney_rpa` plafonne à `0,69–0,72` AUROC (`Hard-Biopsy 0,65–0,69`)**. Cela démontre empiriquement que la barrière restante n'est **pas** un problème de licence (`commercial_osi` vs `research_sota`), mais une **limite physique intrinsèque de la dermoscopie mono-image** sur des mélanomes *in situ* millimétriques excisés face à des nævus atypiques sans suivi temporel (`T0` vs `T+3 mois`).

---

## 5. Audits Statistiques Complémentaires (IC 95 %, DeLong Inter-Modèles, Fitzpatrick & Exposition Holdout)

### 5.1 Intervalles de Confiance Bootstrap 95 % & Tests de DeLong Inter-Modèles
- **IC 95 % (`sydney_rpa`)** :
  - `commercial_osi_v2` (`n = 187`) : `DINOv2` `0,6461 [0,5587–0,7327]`, `EVA-02` `0,6655 [0,5856–0,7433]`, `MedSigLIP-448` `0,6085 [0,5221–0,6914]`.
  - `research_sota_v2` (`n = 2 623`) : `DermLIP` `0,6923 [0,6570–0,7266]`, `MedSigLIP-448` `0,7164 [0,6861–0,7468]`.
- **Tests de DeLong appariés entre modèles (`delong_roc_test`)** :
  - Sur `hiba` (`n = 1 234`), l'écart entre `DINOv2` (`0,9405`) et `EVA-02` (`0,9365`) n'est **pas significatif** (`p = 0,3216`), pas plus que `MedSigLIP` vs `DINOv3` (`p = 0,5191`) ou `MedSigLIP` vs `DINOv2` (`p = 0,1257`).
  - Sur `sydney_rpa` (`v1`), l'écart entre `DINOv2` (`0,6495`) et `EVA-02` (`0,6397`) n'est **pas significatif** (`p = 0,5433`), ni `MedSigLIP` vs `DINOv3` (`p = 0,1202`), ni `DINOv2` vs `DINOv3` (`p = 0,1522`). Seul `ConvNeXtV2-Base` surpasse significativement `DINOv2`/`EVA-02` (`p < 1e-4`), tout en restant insuffisant en clinique (`0,7166`).

### 5.2 Audit d'Équité par Phototype Fitzpatrick (`I–III` vs `IV–VI`)
Sur `9 255` images labellisées dans `data/registry_v2.parquet` (`6,05 %` de la base), la jointure sur les prédictions holdout externes (`mskcc + hiba + sydney_rpa`) révèle un **déséquilibre critique de puissance statistique** :

| Modèle (Holdouts externes) | `I–III` ($n$ / malins) | AUROC `I–III` [IC 95 %] | `IV–VI` ($n$ / malins) | AUROC `IV–VI` [IC 95 %] | Constat |
|---|---:|---:|---:|---:|---|
| `ConvNeXtV2-Base` (`v1`) | `5 413` / `643` | `0,8846 [0,8697–0,8982]` | `1 836` / **`3`** | `0,8283 [0,6956–0,9913]` | Sous-puissance sévère (`3` malins) |
| `MedSigLIP-448` (`commercial_plus`) | `5 413` / `643` | `0,8638 [0,8481–0,8774]` | `1 836` / **`3`** | `0,9393 [0,8832–0,9747]` | IC trompeur (`3` malins seulement) |

> **Conclusion équité** : avec seulement **`3` lésions malignes en phototypes `IV–VI`** sur les sites holdout externes, **aucune garantie d'équité clinique sur peaux foncées ne peut être revendiquée** sur ISIC seul.

### 5.3 Compteur d'Exposition des Sites Holdout (Risque d'Overfitting Adaptatif)
- **Sites v1 (`commercial_osi`, ledger `experiments/ledger.jsonl`)** : `mskcc`, `hiba` et `sydney_rpa` ont été évalués `4` fois (Phase 2 v1, Promo `1/3`, Promo `2/3`, Option A `v2` A100 ; `1/3` promotion officielle restante).
- **Sites v2 (`commercial_osi_v2`, `commercial_plus_v2`, `research_sota_v2`)** : `mskcc` et `hiba` ont été évalués `5` fois en probes Phase 1 (`p1_v2_*`, `cp_v2_*`, `rs_v2_*`) et `sydney_rpa` `5` fois (sans tuning d'hyperparamètres sur test, mais avec un risque d'adaptation séquentielle documenté ici). Un futur jalon clinique devra être évalué **en un tir unique** sur une cohorte externe vierge hors ISIC (ex. `Derm7pt`).
- **Correctif structurel post-ADR-004** : `run-phase1-probes` et `eval-phase2-fusion` appliquent désormais un **verrou holdout CLI contraignant** (`authorize_holdout_evaluation` + `record_holdout_evaluation` dans `ledger.py`) : toute évaluation touchant `mskcc`, `hiba` ou `sydney_rpa` exige une surface SHA-256 intacte (`13` fichiers requis + `4` manifests v1/v2), un `--hitl-approved-by` humain non automatisé et un quota global `<= 3` agrégé sur l'ensemble de `experiments/*.jsonl`.
- **Reproductibilité externe (`v1.0-ruo`)** : les prédictions `OSI_PERMISSIVE`, `registry_osi_metadata.parquet` (`CC-0`/`CC-BY` uniquement), `convnextv2_base_mskcc.onnx` et les rapports JSON v2 sont publiés sur `SChaf09/dermafusion-v1-ruo` (`gated: auto` RUO) et vérifiables de bout en bout via `python scripts/reproduce_table.py --hf-repo SChaf09/dermafusion-v1-ruo`.
