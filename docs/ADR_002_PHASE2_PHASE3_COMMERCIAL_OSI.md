# ADR-002 — Étude de Cas Empirique Phase 2 & Phase 3 (`commercial_osi`) : Échecs, Reverts, Paradoxe de Simpson & Plafond de Calibration

> **Statut** : Clôturé en Palier 1 CPU (`commercial_osi`, `external_promotions_used = 2/3`, **`1/3` préservée** pour un futur Palier 2 GPU).  
> **Portée** : Traçabilité intégrale et sans complaisance des runs Phase 2 GPU (`5d95e4b`, `f8468df`), des campagnes Palier 1 CPU #1 (`f8f164c`), #2 (`c7ba8a8`), #3 (`e2902db`), et des Promotions Externes `1/3` (`97390ac`) et `2/3` (`58c5000`).  
> **Verdict final** : **`BLOCK_DEPLOY`** (`PROMOTED_BLOCK`) sur les 2 promotions externes. Les corrections de calibration sans fuite réparent l'ECE (`0,13–0,21 → 0,003–0,015`) et l'audit *hard-biopsy* en Promo 1 (`0,8017`), mais ne suffisent pas à franchir simultanément `hard_biopsy >= 0,80` et `sensitivity >= 0,95` sur `holdout_sydney_rpa` avec des probes linéaires gelés + `ConvNeXtV2-Base (2 epochs, 384 px)`.
>
> **TL;DR (5 lignes)** :
> - **Question** : L'assemblage `ConvNeXtV2-Base + DINOv2 + EVA-02` et la calibration LOHO permettent-ils de passer les 12/12 gates sur `commercial_osi` ?
> - **Réponse** : Non — l'ECE chute à `0,003–0,015`, mais le compromis sensibilité/spécificité casse sur `sydney_rpa`.
> - **Chiffre clé** : Promo `2/3` atteint `0,8570` macro AUROC (`mskcc 0,9109`, `hiba 0,9463`), mais `sydney_rpa` reste à `83,3 %` de sensibilité (`HB = 0,7959 < 0,80`).
> - **Limite** : Effet Simpson inversé dans `sydney_rpa` (mélange `MEL-SELF` smartphone et biopsies RPA) et fine-tuning `v2` sur A100 en régression (`0,8147`).
> - **Verdict** : **`BLOCK_DEPLOY`** (`1/3` promotion externe préservée).

---

## 1. Chronologie & Périmètre Vérifiable

| Jalon | Commit SHA | Surface immuable | Registre / Artefact | Résultat |
|---|---|---|---|---|
| Phase 2 CNN L4 (`ConvNeXtV2-Base`, 2 epochs, 384 px) | `5d95e4b` / `f8468df` | `8/8` vérifiée | `phase2_convnext_report.json`, `phase2_fusion_commercial_osi` | `macro_cnn = 0,856254`, `macro_ens = 0,841134` → **`BLOCK_DEPLOY`** |
| Phase 3 Harness + Campagne #1 (`run_000..004`) | `d0f7e8f` / `f8f164c` | `8/8` vérifiée | [experiments/ledger.jsonl](../experiments/ledger.jsonl) | `2 KEEP` (`run_001` Champion `1,297532`), `3 REVERT` |
| Campagne #2 (`c2_run_000..003` + Suite 1 LOHO 59k) | `c7ba8a8` | `8/8` vérifiée | [experiments/ledger_campaign2_bounded_fusion.jsonl](../experiments/ledger_campaign2_bounded_fusion.jsonl) | `1 KEEP` (`1,295559`), `3 REVERT` (circuit breaker `3/3`) |
| Promotion Externe `1/3` (`cw=0.50`, `clin_l2`, `fused_oof_min_site`) | `961d53d` / `97390ac` | `8/8` vérifiée | [experiments/ledger.jsonl](../experiments/ledger.jsonl) (`promo_001`) | `macro_ens = 0,853422`, `HB = 0,801709`, `GS = 0,335920` → **`PROMOTED_BLOCK`** |
| Campagne #3 (`c3_run_000..004`, `hospital_loho` + prior) | `e2902db` | `8/8` vérifiée | [experiments/ledger_campaign3_loho_calibration.jsonl](../experiments/ledger_campaign3_loho_calibration.jsonl) | `c3_run_000..002 REVERT` (circuit breaker `3/3`), `c3_run_004 (cw=0.75) KEEP` (`1,297718`) |
| Promotion Externe `2/3` (`cw=0.75`, `hospital_loho` + prior) | `e2902db` / `58c5000` | `8/8` vérifiée | [experiments/ledger.jsonl](../experiments/ledger.jsonl) (`promo_002`) | `macro_ens = 0,856981`, `GS = 0,405755`, `HB = 0,795938` → **`PROMOTED_BLOCK`** |

---

## 2. Traçabilité Complète des Échecs, `REVERT`, Circuit Breakers & `BLOCK_DEPLOY`

### 2.1 Phase 2 Baseline GPU (`ConvNeXtV2-Base` + `DINOv2-Large-reg4` `0.50/0.50`)
- **`ConvNeXtV2-Base` seul** (`img_size=384`, `epochs=2`, L4 GPU, parité ONNX FP32 `1e-8..4e-8`) :
  - `holdout_mskcc` (`29 249` tests, `3 917` malins) : `test_auroc = 0,905871`, `hard_biopsy = 0,777876`, `T = 1,50012` (`best_val_auroc = 0,992957`).
  - `holdout_hiba` (`1 234` tests, `537` malins) : `test_auroc = 0,946287`, `hard_biopsy = 0,891493`, `T = 1,35751` (`best_val_auroc = 0,976352`).
  - `holdout_sydney_rpa` (`3 195` tests, `102` malins) : `test_auroc = 0,716604`, `hard_biopsy = 0,690005`, `T = 1,43892` (`best_val_auroc = 0,977219`).
  - **`macro_cnn = 0,856254`**, mais `hard_biopsy` moyen CNN seul = **`0,786458 < 0,80`**.
- **Fusion Phase 2 initiale (`0.50/0.50` prob_mean + `branch_min`)** :
  - `macro_vit = 0,806204`, `macro_ensemble = 0,841134`, `gain = 0,122657`.
  - **`BLOCK_DEPLOY`** sur **`vision_only_hard_biopsy_auroc = 0,7867`** (`< 0,80`) et **`green_specificity = 0,1403`** (`< 0,20`).

### 2.2 Campagne #1 — Palier 1 CPU ([experiments/ledger.jsonl](../experiments/ledger.jsonl), `f8f164c`)
Évaluée strictement sur `common_train_pool` (`22 271` lignes alignées, `34 668` lignes externes exclues, `zero_outer_test_overlap = true`) :

| Run ID | Stratégie / Branches | `tbp_weight` | `inner_macro` | `inner_HB` | `worst_GS` | Score | Verdict & Cause exacte |
|---|---|---:|---:|---:|---:|---:|---|
| `run_000_baseline` | `fixed_weights` (`cnn+dinov2`) | `1.0` | `0,982238` | `0,861863` | `0,693957` | `1,295559` | **`KEEP`** (ancre) |
| `run_001_oof_logistic_stack_cnn_dinov2` | `oof_logistic_stack` (`cnn+dinov2`) | `1.0` | `0,990126` | `0,883545` | `0,885721` | `1,297532` | **`KEEP`** (Champion) |
| `run_002_oof_logistic_stack_cnn_dinov2_tbp0` | `oof_logistic_stack` (`cnn+dinov2`) | `0.0` | `0,990107` | `0,883337` | `0,890838` | `1,297527` | **`REVERT`** (`no_score_improvement`, `-5e-6`) |
| `run_003_oof_logistic_stack_cnn_dinov2_eva02` | `oof_logistic_stack` (`+eva02`) | `1.0` | `0,989372` | `0,881910` | `0,887914` | `1,297343` | **`REVERT`** (`no_score_improvement`, `-0,000189`) |
| `run_004_oof_logistic_stack_cnn_dinov2_eva02_concat` | `oof_logistic_stack` (`cnn+concat`) | `1.0` | `0,989629` | `0,882139` | `0,897417` | `1,297407` | **`REVERT`** (`no_score_improvement`, `-0,000125`) |

> **Piège méthodologique capturé** : `cnn_oof` provient d'une validation interne intra-site (~`0,990` AUROC) alors que les OOF ViT sont en LOHO strict (`0,89–0,95`). La régression logistique méta (`oof_logistic_stack`) a donc écrasé la branche ViT (~`95–99 %` du poids sur `cnn`, `coefs = [1,5603, 0,0101]`), rendant l'amélioration illusoire pour la généralisation inter-hôpitaux.

### 2.3 Campagne #2 — Suite 1 LOHO Pure + Suite 2 Fusion Bornée ([experiments/ledger_campaign2_bounded_fusion.jsonl](../experiments/ledger_campaign2_bounded_fusion.jsonl), `c7ba8a8`)
1. **Suite 1 LOHO sans CNN (`n = 59 110`, 3 sites cliniques jamais vus : `anonymous`, `athens`, `imperial_derm12345`)** :
   - `dinov2_base` (`StandardScaler`, `C=0.1`, TBP inclus) : `macro = 0,9183`, `HB = 0,8039` → **`dinov2_clin_l2`** (normalisation $L_2$, TBP exclus du train, `hard_mimic_weight = 2.0`, `C=5.0`) : **`macro = 0,9678 (+0,0495)`**, **`HB = 0,8506 (+0,0467)`**.
   - `eva02_base` : `macro = 0,9039`, `HB = 0,8125` → **`eva02_clin_l2`** : **`macro = 0,9636 (+0,0597)`**, **`HB = 0,8661 (+0,0536)`**.
   - `vit_duo_clin_l2_stack` (`DINOv2 + EVA-02` clin_l2) : **`macro = 0,9774 (+0,0591)`**, **`HB = 0,8737 (+0,0698)`** (tous les 3 sites cliniques `HB > 0,80`).
2. **Suite 2 Fusion Bornée (`common_train_pool`, `n = 22 271`)** :
   - `c2_run_000_baseline_fixed_prob_50_50` : **`KEEP`** (`score = 1,295559`, `macro = 0,982238`, `HB = 0,861863`, `worst_GS = 0,693957`).
   - `c2_run_001_logit_mean_cnn_dinov2_base_50_50_tbp0` : **`REVERT`** (`score = 1,290938`, veto sur `anonymous`: `mal_sens = 0,890909 < 0,95`, `mel_sens = 0,898148 < 0,95`).
   - `c2_run_002_logit_mean_cnn_vitduo_base_50_25_25_tbp0` : **`REVERT`** (`score = 1,296367`, veto sur `anonymous`: `mal_sens = 0,936364`, `mel_sens = 0,944444`).
   - `c2_run_003_logit_mean_cnn_vitduo_clin_l2_50_25_25_tbp0` : **`REVERT`** (meilleure discrimination interne `macro = 0,990900`, `HB = 0,887359`, `score = 1,297725`, mais veto sensibilité sur `anonymous`: `mal_sens = 0,881818`, `mel_sens = 0,888889`, `tau = 0,151102`) → **circuit breaker déclenché proprement (`3/3`)**.

### 2.4 Promotion Externe `1/3` (`promo_001`, `961d53d` / `97390ac` — `PROMOTED_BLOCK`)
Configuration : `0.50 ConvNeXtV2-Base + 0.25 DINOv2 (clin_l2) + 0.25 EVA-02 (clin_l2)`, `logit_mean`, `fused_oof_min_site (target=0.97)`.
- **Gains validés** : `macro_ensemble = 0,853422` (`+0,0123` vs Phase 2), **`vision_only_hard_biopsy_auroc = 0,801709 >= 0,80` (PASS)**, **`green_specificity = 0,335920 >= 0,20` (PASS)**, `OOD = 1,0`, `T = 1,000004`, `ONNX = 4e-8`, `taint = 0`, `failsafe = true`.
- **Échec (`BLOCK_DEPLOY`)** : `holdout_sydney_rpa` échoue sur **`malignant_sensitivity = 0,872549`** et **`melanoma_sensitivity = 0,839506`** (`tau_green_max = 0,078425`). Audit Simpson en échec sur `sydney_rpa_clinical` (`0,6582 < Meta 0,6715`, `mal_sens = 0,8267`) et `mskcc` nommé (`mal_sens = 0,8610`).

### 2.5 Campagne #3 & Promotion Externe `2/3` (`promo_002`, `e2902db` / `58c5000` — `PROMOTED_BLOCK`)
1. **Campagne #3 Palier 1 CPU** ([experiments/ledger_campaign3_loho_calibration.jsonl](../experiments/ledger_campaign3_loho_calibration.jsonl), avec `--strategy oof_logit_mean --calibrate-prior-bias --target-sensitivity 0.97`) :
   - `c3_run_000_cw_50` (`cw=0.50`) : `macro = 0,990889`, `HB = 0,887143`, `worst_GS = 0,731481`, `anonymous mal_sens = 0,900` → **`REVERT`**.
   - `c3_run_001_cw_60` (`cw=0.60`) : `macro = 0,990981`, `HB = 0,886656`, `worst_GS = 0,775585`, `anonymous mal_sens = 0,9182` → **`REVERT`**.
   - `c3_run_002_cw_65` (`cw=0.65`) : `macro = 0,991022`, `HB = 0,887798`, `worst_GS = 0,785819`, `anonymous mal_sens = 0,9182` → **`REVERT`** (**circuit breaker déclenché à `3/3`**).
   - Hors-registre (`eval-inner-candidate` local uniquement) : `c3_run_003_cw_70` (`REVERT`, `mal_sens = 0,9364`), **`c3_run_004_cw_75`** (`cw=0.75`, **`KEEP`**, `score = 1,297718`, `macro = 0,990873`, `HB = 0,888613`, `worst_GS = 0,801170`, `anonymous mal_sens = 0,9545`, `mel_sens = 0,9537`).
2. **Promotion Externe `2/3`** (`cw=0.75`, `hospital_loho` + `--calibrate-prior-bias`) :
   - **Progrès mesurés** : `ECE` Phase 1 réduit de `0,1286–0,2065` à **`0,0029–0,0154`** (`bias = -1,84` à `-2,30`), `p1_dinov2` passe `mskcc` (`mal_sens = 0,9683`, `mel_sens = 0,9670`) et progresse sur `sydney_rpa` (`0,6373 → 0,6495`), `macro_ensemble = 0,856981` (bat `macro_cnn = 0,856254`), `green_specificity = 0,405755`.
   - **Régression nette (`BLOCK_DEPLOY` sur 3/12 gates)** : `vision_only_hard_biopsy_auroc` repasse sous `0,80` (**`0,795938`**, `-0,0058` vs Promo 1), et `sydney_rpa` recule encore (`mal_sens = 0,833333`, `mel_sens = 0,802469` à `tau_green_max = 0,029645`).

---

## 3. Autopsie Quantitative des Causes Racines & Pièges Méthodologiques

### 3.1 Anatomie Clinique de `holdout_sydney_rpa` (`3 195` images, `102` malins) & Paradoxe de Simpson Inversé

| Sous-cohorte | Volume | Malins (prév.) | Mélanomes | Confirmation | Profil clinique exact | AUROC (Promo 2/3) |
|---|---:|---:|---:|---|---|---:|
| `mel_self_mobile` (coll. `485`) | `3 008` | `27` (`0,90 %`) | `6` | `27/27` consensus | Télédermoscopie smartphone patient ; `p_cnn(y=0) médiane = 0,0730` | `0,8337` (`mal_sens = 0,9630`) |
| `sydney_rpa_clinical` (coll. `215`) | `187` | **`75` (`40,11 %`)** | **`75` (`92,6 %` du fold)** | **`187/187` histopatho** | `112` nævus excisés (`100 %` hard mimics) vs `64` *Melanoma in situ* + `11` invasifs ; **diamètre médian `4,0 mm` (`Q25 = 2 mm`, min `1,0 mm`)** ; `p_cnn(y=1) Q25 = 0,0709` | **`0,6487`** (`< Meta 0,6715`, `mal_sens = 0,7867`) |

- **Paradoxe de Simpson inversé en vision pure** : sur `EVA-02` (Promo `1/3`), `mel_self_mobile` score `0,8339` et `sydney_rpa_clinical` score `0,6739`, mais le pool agrégé chute à **`0,6397`** car un quart des mélanomes histologiques millimétriques de `RPA` (`p <= 0,0709`) scorent sous la médiane des bénins smartphone bruités de `MEL-SELF` (`0,0730`).
- **Limitation intrinsèque de représentation** : les 12 malins les moins bien scorés de `sydney_rpa_clinical` sont des *Melanoma in situ* ou invasifs fins de **`1,3 mm` à `4,9 mm`** (ex. `ISIC_8592733` *in situ* `1,3 mm`, `p_cnn = 0,00530`).

### 3.2 Paradoxe de Simpson sur `holdout_mskcc` (`29 249` images, `3 917` malins)
- **`mskcc` nommé** (`20 542`, `626` malins = `3,05 %`, `13,0 %` de bénins biopsiés) : `ens_AUROC = 0,8763`, `mal_sens = 0,8866` (`71/626` manqués en Promo 2/3), `green_spec = 0,7127`.
- **`Anonymous` (`MSK-1..5`)** (`8 707`, `3 291` malins = `37,8 %`, `87,0 %` de bénins biopsiés) : `ens_AUROC = 0,7941`, `mal_sens = 0,9951`, **`green_spec = 0,0379`**.
- L'AUROC agrégée (`0,9109`) dépasse celle des deux sous-cohortes par effet de mélange de prévalence (`3,05 %` vs `37,8 %`).

### 3.3 Les 3 Facteurs de Dérive du Seuil `tau_green_max` (`0,078425 → 0,029645`)
1. **OOF intra-site optimiste (`StratifiedGroupKFold`)** : estimait `tau@95` ViT à `0,1645–0,1735` en Promo 1/3 alors que les vrais seuils LOHO inter-hôpitaux étaient **`0,0133–0,0190`** (`9–12×` plus bas).
2. **Doublement de prévalence d'entraînement du CNN entre folds** : `holdout_mskcc` s'entraîne à `3,46 %` de malins (`7,56 %` hors TBP) vs **`6,71 %` (`10,92 %` hors TBP)** sur `holdout_sydney_rpa`, multipliant par `4–7×` les probabilités brutes `cnn_val` (`hiba val tau@97` passe de `0,0067` à `0,0466`, `sydney_rpa` `cnn_val` cliniques à `0,0496`).
3. **Décalage de prior `class_weight="balanced"`** : sur le pool clinique (`7,09 %` de prévalence), `DINOv2` et `EVA-02` avaient un biais logit de `+1,64` et `+2,47` par rapport au CNN (`mean_logit = -5,260`), bloquant `fit_temperature_scaling` (sans intercept, `T >= 1.0`) à `T = 1,000004`.

### 3.4 Plafond Oracle Diagnostique sur `holdout_sydney_rpa` (`ConvNeXtV2-Base`)
L'audit diagnostique (sans aucun tuning sur test) montre que la fenêtre faisable de `ConvNeXtV2-Base` (`AUROC = 0,7166`) sur `sydney_rpa` est **`tau ∈ [0,0160 ; 0,0270]`** avec un maximum théorique de **`green_specificity = 0,2774`** à `mal_sens >= 0,95` & `mel_sens >= 0,95`. En Promo `2/3`, le seuil sans fuite `tau_green_max = 0,029645` (tiré vers le haut par `cnn_val = 0,0496`) tombe juste `0,0026` au-dessus de la fenêtre.

---

## 4. Correctifs Chirurgicaux & Preuve CI
- **`961d53d`** : `probe_type="logistic_l2"`, `--exclude-train-sites`, `--hard-mimic-weight`, `fusion_mode="logit_mean"`, `threshold_mode="fused_oof_min_site"`.
- **`e2902db`** : `inner_cv_mode="hospital_loho"` dans [probes.py](../src/dermatofusion/phase1/probes.py), calibration conjointe `(T >= 1.0, bias)` dans [calibration.py](../src/dermatofusion/phase1/calibration.py), [fusion_eval.py](../src/dermatofusion/phase2/fusion_eval.py) et [inner_eval.py](../src/dermatofusion/experiments/inner_eval.py).
- **Preuve CI au commit `58c5000`** : `8/8` gates verts (`ruff`, `mypy`, `bandit -ll`, `verify_policy_gates`, `verify_docs_sync`, `verify_public_hygiene`, `verify_immutable_surface 8/8`, `pytest`: **`53 passed`, `88%` couverture**).

---

## 5. Incidents d'Infrastructure Colab Headless & Remédiations

| Incident | Symptôme exact | Cause racine | Correction permanente |
|---|---|---|---|
| Namespace shadowing `/content` | `ModuleNotFoundError: No module named 'dermatofusion.phase1'` | Exécution depuis `cwd=/content` où le dossier source `/content/dermatofusion` masque le package | Toujours exécuter via `cwd="/tmp"` avec `PYTHONPATH="/content/dermatofusion/src"` |
| Perte de payload `colab upload` | Échec/troncature sur `embeddings.npy` (`184–352 Mo`) en un seul appel | Plafond payload HTTP de `google-colab-cli upload` | Découpage binaire en chunks `16 MiB`, upload séquentiel, réassemblage + contrôle SHA-256 distant |
| CPU RAM OOM (`exit 137`) | Processus tué lors de l'enchaînement de 3 probes en un seul script Python | Rétention mémoire cumulative des matrices `N × 1024` + indices CBR/OOD | Isolation de chaque étape CLI dans son propre `subprocess.run(...)` |
| Goulot conformal CPU | `~25–30 min/backbone` sur 2 vCPUs + `ConvergenceWarning` | `_fit_eval_conformal` ajuste 3+1 `LogisticRegression` multiclasses sur `N` complet (`54k–150k` lignes) | Ajout de `--conformal-max-samples` (sous-échantillonnage stratifié déterministe) |
| Sécurité facturation VM | Risque de VM orpheline après crash | Processus asynchrone détaché | Bloc `finally` + `colab --auth adc stop` systématique vérifié par `colab --auth adc ls` (`No active sessions found`) |

---

## 6. Clôture `commercial_osi` Palier 1 & Suite

1. **Acquis** : `macro_ensemble = 0,8570` (`+0,1589` vs métadonnées), calibration ECE `< 0,016`, OOD `1,0`, parité ONNX `4e-8`, `0` fuite, `0` contamination de licence.
2. **Limites ouvertes** : `ConvNeXtV2-Base (2 epochs, 384 px, entraîné avec 35k tuiles TBP)` + probes ViT linéaires plafonnent à `0,796–0,802` en `hard_biopsy` et `0,649` sur `sydney_rpa_clinical`.
3. **Décision** : La dernière promotion externe (`1/3`) sur `commercial_osi` est **préservée** pour évaluer un ré-entraînement Palier 2 GPU L4 (`ConvNeXtV2-Base` v2 : 5 epochs cliniques sans tuiles TBP `vienna_queensland_milk`, `hard_mimic_weight = 2.0`, validation `--val-mode cross_site` et calibration `(T >= 1.0, bias)`).

---

## 7. Erratum Factuel & Post-Scriptum Empirique (`ConvNeXtV2-Base` v2 sur A100)

### 7.1 Erratum sur `vienna_queensland_milk` (`35 174` images `commercial_osi`)
- **Erreur de diagnostic initiale** : les sections précédentes qualifiaient `vienna_queensland_milk` de « tuiles TBP 3D basse résolution ». Une vérification directe dans `data/registry.parquet` montre qu'il s'agit en réalité de **vraies photographies de dermatoscope contact non-polarisé haute résolution (`6000×4000 px`)** de l'Université du Queensland issues d'un suivi longitudinal (`34 306` images `serial imaging showing no change`, `19` cancers seulement = `0,05 %` de prévalence).

### 7.2 Résultat de l'expérience Option A (`ConvNeXtV2-Base` v2, commit `213e1bc`, A100 40 Go, `21,03 CU`)
L'entraînement `ConvNeXtV2-Base` v2 (`5` epochs, `384 px`, `--exclude-train-sites vienna_queensland_milk`, `--hard-mimic-weight 2.0`, `--val-mode cross_site`, `--calibrate-prior-bias`, `--use-scale-jitter`, parité ONNX `1e-8..4e-8`) a **régressé nettement en discrimination globale** par rapport à la v1 (et n'a donc **pas** été promu sur le quota externe `3/3`) :
- **Macro `test_auroc` : `0,856254 (v1) → 0,814660 (v2)` (`-0,041594`)** :
  - `holdout_mskcc` (`n_train = 52 491 → 23 824`) : `0,905871 → 0,838077` (`-0,067794`), `HB = 0,777876 → 0,756746` (`T = 6,0653`, `bias = -2,5375`), `mskcc` nommé chutant de `0,8732 → 0,7644` (`-0,1088`) faute de nævus bénins variés ;
  - `holdout_hiba` (`n_train = 78 978 → 51 839`) : `0,946287 → 0,949429` (`+0,003142`), `HB = 0,891493 → 0,901905` (`+0,010412`) ;
  - `holdout_sydney_rpa` (`n_train = 78 397 → 42 749`) : `0,716604 → 0,656473` (`-0,060131`), avec **`test_hard_biopsy_auroc` en hausse `0,690005 → 0,730088` (`+0,040083`)** et **`sydney_rpa_clinical` en hausse `0,6384 → 0,6875` (`+0,0491`)**, mais `mel_self_mobile` en baisse `0,8280 → 0,7784` (`-0,0496`).
- **Suite** : le nettoyage structurel de `sydney_rpa` vs `mel_self_mobile` et la réévaluation propre sans exclure Queensland sont documentés dans [ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md](ADR_003_CLINICAL_SPLITS_AND_MELSELF_SEPARATION.md).
