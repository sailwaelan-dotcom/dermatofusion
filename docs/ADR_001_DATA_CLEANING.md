# ADR-001 — Audit & Cleaning Empirique des 152 944 Images ISIC Archive v2

> **Statut** : Accepté & appliqué en Phase 0 (`152 944` images dermoscopiques, `5,06 Gio` en 102 shards WebDataset).  
> **Portée** : Intégrité des licences, attribution hospitalière, taxonomie clinique `diagnosis_1`-first, anti-percolation `pHash64`, quarantaine stricte et plancher tabulaire Jour-1.

---

## 1. Inventaire empirique de la cohorte (152 944 images)

L'ingestion complète de `/api/v2/images/search/?query=image_type:dermoscopic` a extrait **152 944** enregistrements dermoscopiques uniques (`level1_exact_merges = 0`), sans aucun enregistrement `UNKNOWN_FORBIDDEN`.

### 1.1 Répartition des licences & éligibilité Dual-Track

| Licence brute ISIC | Tier `ProvenanceGuard` | Volume | Part | Pistes autorisées |
|---|---|---:|---:|---|
| `CC-BY` | `OSI_PERMISSIVE` | 70 311 | 46,0 % | `commercial_osi`, `commercial_plus`, `research_sota` |
| `CC-0` | `OSI_PERMISSIVE` | 24 017 | 15,7 % | `commercial_osi`, `commercial_plus`, `research_sota` |
| `CC-BY-NC` | `NC_RESEARCH` | 58 616 | 38,3 % | `research_sota` uniquement |
| **Total** | — | **152 944** | **100,0 %** | `94 328` OSI (`61,7 %`) · `58 616` NC (`38,3 %`) |

### 1.2 Couverture des métadonnées & modes de confirmation diagnostique

| Champ / Signal | Enregistrements renseignés | Couverture | Remarque cleaning |
|---|---:|---:|---|
| `lesion_id` | 122 183 | 79,9 % | Clé principale Niveau 2 (`len >= 6`) |
| `patient_id` | 98 771 | 64,6 % | Clé Niveau 2 scopée par `(hospital_cluster, patient_id)` |
| `age_approx` | 137 943 | 90,2 % | Variable plancher métadonnées |
| `sex` | 138 089 | 90,3 % | Variable plancher métadonnées |
| `anatom_site` | 119 109 | 77,9 % | Variable plancher métadonnées |
| `clin_size_long_diam_mm` | 5 593 | 3,7 % | Très parcellaire — LightGBM gère les `NaN` nativement |
| `fitzpatrick_skin_type` | 9 255 | 6,1 % | Audit d'équité uniquement (hors features modèle) |
| `diagnosis_confirm_type` | 134 849 | 88,2 % | `57 976` suivi sériel, `42 225` histopathologie, `29 348` consensus expert |

Répartition binaire & cible clinique : `126 366` bénins, `21 653` malins (dont `10 483` mélanomes, `8 664` BCC, `2 404` SCC, `102` autres malins) et `4 925` indéterminés/sans étiquette (`2 316` kératoses actiniques/IEC + `2 609` indéterminés) exclus des métriques binaires.

---

## 2. Décision 1 — Indexation des 33 collections ISIC & Sauvetage des `MSK-1..5` anonymes

### Problème observé
L'endpoint `/api/v2/images/search/` de l'API ISIC Archive v2 **omet le champ `collections`** dans la réponse paginée. Sans indexation complémentaire, tous les enregistrements démarraient avec `source_collection_ids = []`. Or les cohortes historiques `MSK-1` à `MSK-5` (`collections 286..290`) portent une `attribution = "Anonymous"` : **9 185 images du MSKCC** étaient donc classées `anonymous` et risquaient d'être versées dans le pool d'entraînement tout en évaluant `holdout_mskcc`.

### Décision & Résultat
- `ingest-isic --index-collections key` interroge en parallèle (`ThreadPoolExecutor`) les **33 collections clés** (`KEY_ISIC_COLLECTIONS`) et sépare strictement :
  - les collections **mono-site** (`mskcc`: `163, 216, 218, 286..290, 413` ; `hiba`: `175, 176, 251` ; `vienna_queensland_milk`: `212, 424, 425` ; `barcelona`: `249` ; `sydney_rpa`: `215, 485` ; `imperial_derm12345`: `399` ; `ids_bald_acral`: `410` ; `chile_sk`: `534`) ;
  - les collections **multi-sites / challenges** (`65, 66, 67, 68, 70, 72, 291..294, 571`), indexées pour audit des chevauchements mais **jamais** utilisées pour attribuer un hôpital.
- **Impact mesuré (`data/collection_audit.json`)** : `151 625 / 152 944` enregistrements indexés (`99,1 %`), **9 185 images anonymes `MSK-1..5` promues vers `mskcc`**, portant la cohorte `mskcc` exacte de `20 830` à **`30 015`** images.
- Répartition finale des 5 clusters LOHO : `vienna_queensland_milk` (`61 036`), `mskcc` (`30 015`), `barcelona` (`29 066`), `sydney_rpa` (`5 632` total / `3 195` OSI), `hiba` (`1 280`). Le reste (`imperial_derm12345`: `12 345`, `anonymous`: `10 355`, `athens`: `1 801`, `ids_bald_acral`: `666`, Basel: `585`, `chile_sk`: `150`, autres: `8`) constitue le `train_pool` (avec avertissement `clinical_benign_only_no_biopsied_benign` sur `DERM12345`).

---

## 3. Décision 2 — Taxonomie `diagnosis_1`-first & Correction de l'inflation `is_hard_benign_mimic`

### Problème observé lors de l'audit
1. **Fuite de taxonomie historique** : dans ISIC, certaines lésions bénignes portent *Adnexal epithelial* en `diagnosis_2`. Vérifier `diagnosis_1` (`Malignant` / `Benign` / `Indeterminate`) **en premier** empêche de classer une tumeur annexielle bénigne en `BASAL_CELL_CARCINOMA`.
2. **Double anomalie détectée sur la cohorte réelle 153k** :
   - `_KERATOSIS_KEYWORDS` ne contenait pas `"benign keratosis"`, envoyant **1 338** `'Pigmented benign keratosis'` vers `benign_adnexal_or_other` au lieu de `benign_keratosis`.
   - `BENIGN_ADNEXAL_OR_OTHER` (classe fourre-tout pour `('Benign', None, None)`) était incluse sans condition dans `is_hard_benign_mimic`, marquant à tort **66 078 lésions bénignes cliniques faciles** (`serial imaging showing no change` ou `single image expert consensus` sans biopsie) comme *hard mimics* (`87 785` images au lieu de `21 707`). Cela aurait artificiellement gonflé la métrique critique `vision_only_hard_biopsy_auroc` (seuil Policy Gate `>= 0.80`).

### Décision & Propagation sans reconstruction des shards
- Ajout de `"benign keratosis"` à `_KERATOSIS_KEYWORDS` et retrait de `BENIGN_ADNEXAL_OR_OTHER` de l'ensemble inconditionnel de `is_hard_benign_mimic` dans [taxonomy.py](../src/dermatofusion/data/taxonomy.py) (tout `adnexal` explicite, `neurofibroma`, `benign_keratosis`, `dermatofibroma` et tout bénin confirmé par `histopathology` reste `is_hard_benign_mimic = True`).
- **Impact** : `is_hard_benign_mimic` passe de `87 785` à **`21 707`** cas difficiles authentiques (`12 958` naevus biopsiés, `6 427` kératoses bénignes, `1 371` dermatofibromes, `598` bénins/annexiels biopsiés, `351` vasculaires biopsiés).
- Pour éviter de re-télécharger/reconstruire les `5,06 Gio` de `.tar`, [extractor.py](../src/dermatofusion/embeddings/extractor.py) re-dérive dynamiquement la taxonomie depuis les champs bruts `diagnosis_1..4` présents dans chaque JSON WebDataset, et [probes.py](../src/dermatofusion/phase1/probes.py) lit `is_hard_benign_mimic` depuis `--registry` canonique (`te_isic_recs`).

---

## 4. Décision 3 — Analyse de la percolation `pHash64` en dermoscopie (Symétrie Radiale)

### Constat empirique sur les 152 944 images
Lors du premier essai `audit-splits` sans embeddings (`phash_max_hamming = 6`), **95 041 images (62 % du dataset)** se sont effondrées en une seule composante connexe (`grp_0000001`). Une inspection pixel-à-pixel des paires en collision exacte (`hamming = 0`) entre hôpitaux distincts a révélé la cause physique et mathématique :

1. **Symétrie radiale de la DCT 2D 32×32** : sur des dermoscopies centrées (diaphragme circulaire noir OU naevus rond centré sur peau homogène), le profil d'intensité est quasi radial $I(x,y) \approx g(r)$, ce qui force les 63 coefficients AC du bloc 8×8 basses fréquences à osciller autour de leur médiane selon des motifs en damier canoniques (`0x3333cccc3333ce89`, `0x669999666698df21`, `0xcc3333cccc3333c9`, `0x9999666699996761`).
2. **Parité imposée par seuillage médian** : binariser 63 coefficients par rapport à leur médiane force presque toutes les distances de Hamming entre motifs symétriques à être paires (`0, 2, 4, 6`).
3. **Effet de percolation** : dès qu'un patient possède un grand historique longitudinal (jusqu'à `906` images/patient à Vienne/MILK), une seule fausse collision `pHash` fusionne deux composantes entières et déclenche une transition de phase en composante géante.

Preuve mesurée sur des paires exactes `hamming = 0` inter-hôpitaux (`shards_manifest.parquet`) :
- Faux positifs majoritaires sur hashes en damier : ex. `ISIC_2670475` (Vienne) vs `ISIC_4676156` (Barcelone), `ph = 66d9996666999b21`, `mae_center = 51,0 / 255` (`full_r = 0,64`) — lésions totalement distinctes partageant la même géométrie centrée.
- **Vrais doublons cross-collection détectés sur hashes haute entropie** : ex. `ISIC_0033999` (Vienne, Benign/Malignant HAM10000) vs `ISIC_0253805` (IDS BALD), `ph = 79ca0e8bf30b823d`, `full_r = 0,98`, `center_r = 0,94`, `mae_center = 10,2 / 255`.

### Tableau comparatif empirique sur 152 944 images (avant embeddings DINOv2)

| Configuration Niveau 3 (`pHash64`) | Groupes | Taille max | Liens L3 | Arêtes bloquées (`skipped`) | Groupes cross-sites | Images perdues / contaminées (`research_sota`) |
|---|---:|---:|---:|---:|---:|---:|
| Sans garde-fous, `hamming <= 6` *(initial)* | 3 680 | **95 041** | 40 067 | 0 | — | > 95 000 (effondrement total) |
| Anti-percolation (`max_patients=3, cap=1000`), `hamming <= 2` | 41 487 | 1 000 | 2 260 | 6 010 | 120 | 40 877 (`26,7 %` quarantaine) |
| Anti-percolation, `hamming == 0` | 42 752 | 1 000 | 995 | 28 | 35 | 10 071 (`6,6 %` quarantaine) |
| **Provisoire Phase 0 : L1+L2 uniquement (`hamming = -1`)** | **43 747** | **906** | **0** | **0** | **0** | **0 (splits provisoires propres)** |

### Décision architecturale
1. **Sans `--embeddings` (Phase 0 CPU)** : le CLI `audit-splits` bascule par défaut sur `phash_max_hamming = -1` (niveaux L1+L2 uniquement, avertissement explicite) afin de produire des splits provisoires propres sans détruire `6,6 %` à `26,7 %` de la cohorte par faux positifs DCT.
2. **Avec `--embeddings` (Phase 1 GPU)** : `audit-splits --embeddings dinov2_large_reg4` réactive automatiquement `phash_max_hamming = 2` **couplé à la confirmation cosinus DINOv2 (`phash_confirm_cosine >= 0.90`)** et au Niveau 4 (`embedding_min_cosine >= 0.95`), conservant les vrais doublons haute entropie (`r = 0,98`) tout en rejetant 100 % des collisions de symétrie radiale.

---

## 5. Décision 4 — Quarantaine stricte des conflits avec tout hôpital nommé

### Post-mortem du bug de contamination (`commercial_plus`)
Dans la première version de `build_leakage_free_splits`, la quarantaine ne se déclenchait que si un groupe touchait `> 1` site **d'évaluation** (`len(named_eval_sites) > 1`). Conséquence sur `commercial_plus` (où `eval_sites = {mskcc, hiba, sydney_rpa}` et `vienna_queensland_milk` est dans le `train_pool`) : tout groupe mélangeant `mskcc` et `vienna_queensland_milk` n'avait que `len(named_eval_sites) == 1` et était envoyé tel quel dans **`holdout_mskcc`**, injectant **22 903 images de Vienne + 1 038 images `DERM12345` + 39 images d'Athènes (`45,8 %` de `holdout_mskcc` !)** dans le jeu de test externe.

### Règle formelle corrigée ([dedup.py](../src/dermatofusion/data/dedup.py))
Soient $H_{\text{named}}(g) = \{r.\text{hospital\_cluster} \mid r \in g\} \setminus \{\text{anonymous}\}$ et $H_{\text{eval}}(g) = H_{\text{named}}(g) \cap \mathcal{E}$ :
- **Quarantaine obligatoire** si $|H_{\text{eval}}(g)| > 1$ **ou** ($|H_{\text{eval}}(g)| = 1$ et $|H_{\text{named}}(g)| > 1$).
- **Promotion anonyme autorisée uniquement** si $|H_{\text{eval}}(g)| = 1$ et $|H_{\text{named}}(g)| = 1$ (tous les autres membres du groupe sont `anonymous`).
- **Assertion d'exécution** : tout enregistrement entrant dans un fold `holdout_site` vérifie `hospital_cluster in {holdout_site, "anonymous"}`, sinon `RuntimeError` immédiate.

---

## 6. Décision 5 — Plancher Tabulaire Jour-1 propre (`MetadataOnlyBaseline`)

Mesuré après correction complète sur les splits provisoires L1+L2 (LightGBM, `age_approx`, `sex`, `anatom_site`, `anatom_site_special`, `clin_size_long_diam_mm`, 500 bootstraps) :

### `research_sota` (5-fold LOHO, 152 944 éligibles)

| Holdout Site | `n_train` | `n_test_binary` | `n_test_malignant` | AUROC [IC 95 %] | pAUC@0.80 |
|---|---:|---:|---:|---|---:|
| `barcelona` | 123 878 | 26 446 | 9 287 | **0,7717** [0,7662 ; 0,7777] | 0,0711 |
| `vienna_queensland_milk` | 91 908 | 59 817 | 5 924 | **0,7690** [0,7627 ; 0,7757] | 0,0714 |
| `mskcc` | 122 929 | 29 071 | 3 850 | **0,6978** [0,6885 ; 0,7077] | 0,0355 |
| `hiba` | 151 664 | 1 234 | 537 | **0,8583** [0,8370 ; 0,8775] | 0,1121 |
| `sydney_rpa` | 147 312 | 5 631 | 284 | **0,5565** [0,5193 ; 0,5935] | 0,0083 |

### `commercial_plus` / `commercial_osi` (3 sites externes, 94 328 éligibles)

| Holdout Site | `n_train` | `n_test_binary` | `n_test_malignant` | AUROC [IC 95 %] | pAUC@0.80 |
|---|---:|---:|---:|---|---:|
| `mskcc` | 64 313 | 29 071 | 3 850 | **0,7270** [0,7195 ; 0,7352] | 0,0636 |
| `hiba` | 93 048 | 1 234 | 537 | **0,8470** [0,8250 ; 0,8674] | 0,1026 |
| `sydney_rpa` | 91 133 | 3 195 | 102 | **0,5793** [0,5185 ; 0,6383] | 0,0186 |

> **Enseignement clé** : sur des cohortes sélectionnées (`hiba`, `barcelona`), les métadonnées seules atteignent `0,77–0,86` AUROC (biais démographique/d'âge et sélection clinique). C'est précisément pourquoi les Policy Gates imposent un gain **apparié DeLong >= +0,08 AUROC (`p <= 0,01`)** et un audit isolé **`vision_only_hard_biopsy_min_auroc >= 0,80`** sur les `21 707` hard mimics + malins.

---

## 7. Risques résiduels & Checklist de verrouillage Phase 1 GPU

Les artefacts actuels sur Google Drive (`registry.parquet`, `102` `.tar` shards SHA-256 vérifiés, `shards_manifest.parquet`) sont **prêts pour l'extraction GPU Colab**. Toutefois, les splits restent **provisoires** jusqu'à exécution des 3 contrôles suivants en Phase 1 :
1. **Verrouiller la dédup 4 niveaux (`l4_links`)** : exécuter `audit-splits --embeddings dinov2_large_reg4` et inspecter `skipped_percolation_links` ainsi que `quarantined_cross_site_groups` (qui devraient rester faibles une fois la confirmation cosinus `>= 0.90` active).
2. **Contrôler `imperial_derm12345` (`12 345` images)** : cette cohorte ne contient que des bénins cliniques (`clinical_benign_only_no_biopsied_benign`) ; elle reste strictement confinée au `train_pool` mais son effet sur la calibration (`T >= 1.0`) sera vérifié hors-fold.
3. **Benchmark OOD non-skin externe** : la Policy Gate `ood_non_skin_min_abstention_rate == 1.0` exige de fournir `--ood-embeddings` sur un vrai jeu d'images non cutanées en Phase 1/2 pour valider `PASS`.
