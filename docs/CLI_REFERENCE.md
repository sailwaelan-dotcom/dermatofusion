# Référence CLI — `dermatofusion`

Point d'entrée : `dermatofusion <commande> [options]` (défini dans [src/dermatofusion/cli.py](../src/dermatofusion/cli.py)).

---

## 1. `ingest-isic` — Ingestion ISIC Archive v2 & Indexation Collections
Télécharge les métadonnées ISIC v2, indexe les appartenances aux collections (`source_collection_ids`), promeut les cohortes mono-site anonymes (ex. `MSK-1..5`) et écrit un Parquet atomique.

```bash
dermatofusion ingest-isic \
  --query 'image_type:dermoscopic' \
  --index-collections key \
  --workers 6 \
  --collection-audit-out /content/collection_audit.json \
  --output /content/registry.parquet
```

- `--query` *(str, défaut `image_type:dermoscopic`)* : filtre de recherche ISIC v2.
- `--collections` *(int..., défaut `None`)* : restreindre l'ingestion à une liste d'IDs de collections.
- `--max-per-collection` *(int, défaut `None`)* : plafond d'images par collection/requête (utile pour smoke tests).
- `--index-collections` *(str..., défaut `key` si `--collections` absent, sinon `none`)* : `key` (33 collections clés), `all` (toutes les collections publiques), `none`, ou liste d'IDs numériques.
- `--workers` *(int, défaut `6`)* : threads parallèles pour l'indexation des collections.
- `--collection-audit-out` *(Path, défaut `None`)* : chemin JSON pour `CollectionEnrichmentStats`.
- `--output` *(Path, requis)* : fichier Parquet de sortie.

---

## 2. `build-shards` — Construction parallèle & résumable des shards WebDataset
Télécharge les images, calcule `phash64`, redimensionne à `512px` JPEG Q90, écrit des `.tar` séquentiels déterministes et synchronise chaque shard atomiquement vers Drive.

```bash
dermatofusion build-shards \
  --registry /content/registry.parquet \
  --output-dir /content/shards \
  --sync-dir /content/drive/MyDrive/dermatofusion/shards \
  --workers 24 \
  --resume \
  --target-size 512 \
  --max-per-shard 1500
```

- `--registry` *(Path, requis)* : Parquet issu de `ingest-isic`.
- `--output-dir` *(Path, requis)* : répertoire NVMe local des shards.
- `--sync-dir` *(Path, défaut `None`)* : répertoire cible Drive pour synchronisation shard-par-shard.
- `--target-size` *(int, défaut `512`)* : côté maximal en pixels.
- `--quality` *(int, défaut `90`)* : qualité JPEG.
- `--max-per-shard` *(int, défaut `1500`)* : nombre maximal d'images par `.tar`.
- `--workers` *(int, défaut `16`)* : threads parallèles de téléchargement/encodage.
- `--resume / --no-resume` *(défaut `True`)* : saute les shards déjà validés en local ou sur `--sync-dir`.
- `--verify-existing / --no-verify-existing` *(défaut `True`)* : contrôle SHA-256 des shards repris.
- `--max-retries` *(int, défaut `4`)*, `--timeout` *(float, défaut `30.0`)*.

---

## 3. `extract-embeddings` — Extraction Phase 1 multi-backbone
Extrait des embeddings L2-normalisés depuis les shards `.tar`, avec cache par shard (`shard_cache/`), consolidation O(1) RAM (`embeddings.npy` + `index.parquet` avec `pre_norm_l2` + `embedding_manifest.json`) et contrôle `ProvenanceGuard`.

```bash
dermatofusion extract-embeddings \
  --shards-dir /content/shards \
  --backbone dinov2_large_reg4 \
  --output-dir /content/embeddings/dinov2_large_reg4 \
  --sync-dir /content/drive/MyDrive/dermatofusion/embeddings/dinov2_large_reg4 \
  --batch-size 64 \
  --dtype float16 \
  --resume
```

- `--shards-dir` *(Path, requis)* : répertoire contenant les `.tar` et `shards_index.json`.
- `--backbone` *(requis)* : `dinov2_large_reg4`, `eva02_large`, `dinov3_large`, `medsiglip_448`, `panderm_large`, `dermlip`, `dermlip_vit_b16`.
- `--output-dir` *(Path, requis)*, `--sync-dir` *(Path, défaut `None`)*.
- `--track` *(Path, défaut `None`)* : YAML track pour filtrer les `license_tier` dès l'extraction et bloquer les poids interdits.
- `--model-id` *(str, défaut `None`)* : surcharge de l'ID Hugging Face / `timm`.
- `--checkpoint` *(Path)* & `--panderm-repo` *(Path)* : requis pour `panderm_large` natif.
- `--img-size` *(int, défaut `None`)* : surcharge de la résolution d'entrée (ex. `336` pour `dinov2_large_reg4`).
- `--batch-size` *(int, défaut `64`)*, `--dtype` (`float16` | `float32`, défaut `float16`).
- `--device` *(str, défaut `auto`)*, `--precision` (`auto` | `fp32` | `fp16` | `bf16`, défaut `auto`).
- `--resume / --no-resume` *(défaut `True`)*, `--verify-existing / --no-verify-existing` *(défaut `True`)*, `--max-shards` *(int, défaut `None`)*.

---

## 4. `audit-splits` — Déduplication 4 niveaux & génération des splits sans fuite
Exécute les 4 niveaux de déduplication (`isic_id`, `patient/lesion`, `pHash64`, `embedding cosine`), met en quarantaine les groupes multi-sites et génère `split_manifest.json` + `dedup_audit.json`.

```bash
dermatofusion audit-splits \
  --registry /content/shards/shards_manifest.parquet \
  --track configs/tracks/commercial_plus.yaml \
  --embeddings /content/embeddings/dinov2_large_reg4 \
  --output-dir /content/splits_commercial_plus
```

- `--registry` *(Path, requis)*, `--track` *(Path, requis)*, `--output-dir` *(Path, requis)*.
- `--embeddings` *(Path, défaut `None`)* : store d'embeddings (dossier, `.npz` ou `.npy`) pour le Niveau 4 (et confirmation cosinus des arêtes `pHash`).
- `--phash-max-hamming` *(int, défaut `2` avec `--embeddings`, sinon `-1` provisoire L1+L2)*, `--phash-confirm-cosine` *(float, défaut `0.96`)*, `--embedding-min-cosine` *(float, défaut `0.985`)*, `--max-visual-merge-size` *(int, défaut `1000`)*.
- `--recanonicalize-hospitals / --no-recanonicalize-hospitals` *(défaut `False`)*, `--registry-out` *(Path, défaut `None`)* : recalcule les `hospital_cluster` à partir des règles courantes de `hospitals.py` (ex. séparation `mel_self_mobile`) et exporte un nouveau registre Parquet sans ré-ingérer l'API ISIC.
- `--reuse-dedup-audit` *(Path, défaut `None`)* : réutilise un `dedup_audit.json` déjà vérifié (Niveau 4) pour régénérer un `split_manifest.json` propre à partir d'un registre recanonicalisé.

---

## 5. `run-metadata-floor` — Évaluation du plancher tabulaire Jour-1
Évalue `MetadataOnlyBaseline` (`age_approx`, `sex`, `anatom_site`, `anatom_site_special`, `clin_size_long_diam_mm`) hors-fold avec IC 95 % bootstrap et pAUC@0.80.

```bash
dermatofusion run-metadata-floor \
  --registry /content/shards/shards_manifest.parquet \
  --splits /content/splits_commercial_plus/split_manifest.json \
  --output-dir /content/floor_commercial_plus \
  --n-bootstrap 500
```

---

## 6. `run-phase1-probes` — Probes Phase 1, DeLong, OOD, CBR & Calibration
Entraîne et évalue les probes Phase 1 (mono ou multi-backbone), compare au plancher métadonnées via le test de DeLong apparié, calibre `T >= 1.0`, construit OOD + CBR et vérifie les Policy Gates.

```bash
dermatofusion run-phase1-probes \
  --registry /content/shards/shards_manifest.parquet \
  --splits /content/splits_commercial_plus/split_manifest.json \
  --track configs/tracks/commercial_plus.yaml \
  --embeddings /content/embeddings/dinov3_large /content/embeddings/medsiglip_448 \
  --dedup-audit /content/splits_commercial_plus/dedup_audit.json \
  --probe logistic \
  --output-dir /content/phase1_commercial_plus_fused
```

- `--embeddings` *(Path..., requis)* : un ou plusieurs stores d'embeddings fusionnés horizontalement.
- `--dedup-audit` *(Path, défaut `None`)* : active la CV interne groupée par `group_id_by_isic`.
- `--ood-embeddings` *(Path..., défaut `None`)* : store(s) non-skin pour le benchmark d'abstention OOD.
- `--probe` (`logistic` | `logistic_l2` | `mlp` | `lgbm`, défaut `logistic`).
- `--exclude-train-sites` *(str..., défaut `[]`)* : exclut certains clusters hospitaliers (ex. `vienna_queensland_milk` ou `mel_self_mobile`) de l'entraînement du probe sans filtrer les sites de test.
- `--stress-test-sites` *(str..., défaut `[]`)* : exclut automatiquement ces sites de l'entraînement, de la CV interne, de la calibration et des seuils, puis les évalue séparément hors `macro_*` et hors `gate_verdict` (`StressTestSiteResult`).
- `--hard-mimic-weight` *(float, défaut `1.0`)* : surpondération d'échantillons pour les cas `is_hard_benign_mimic` lors de l'ajustement du probe.
- `--inner-cv-mode` (`patient_group` | `hospital_loho`, défaut `patient_group`) : sélectionne le découpage CV interne (groupes patients intra-site vs Leave-One-Hospital-Out strict par `hospital_cluster`).
- `--calibrate-prior-bias / --no-calibrate-prior-bias` *(défaut `False`)* : ajuste conjointement `(T >= 1.0, bias)` par NLL binaire sur l'OOF pour réaligner le prior des probes pondérés (`class_weight="balanced"`) vers la prévalence clinique réelle.
- `--threshold-mode` (`pooled` | `min_site`, défaut `pooled`), `--min-site-positives` *(int, défaut `20`)*, `--min-site-target-sensitivity` *(float, défaut `0.95`)* : sélectionne `tau_green_max` soit sur le pool OOF global (`pooled`), soit au minimum conservateur par site d'entraînement qualifiant (`min_site`).
- `--conformal-max-samples` *(int, défaut `None`)* : plafond optionnel de sous-échantillonnage stratifié déterministe sur l'ajustement conformal multiclasse (accélère les cohortes > 100k sur CPU).
- `--n-bootstrap` *(int, défaut `500`)*, `--inner-folds` *(int, défaut `3`)*, `--cbr-top-k` *(int, défaut `5`)*.
- `--save-artifacts / --no-save-artifacts` *(défaut `True`)* : sauvegarde prédictions Parquet + dossiers OOD/CBR par fold.
- `--policy` *(Path, défaut `configs/gates/policy_gates.yaml`)*.
- `--ledger` *(Path, défaut `experiments/ledger.jsonl`)*, `--hitl-approved-by` *(str, défaut `None`)*, `--run-id` *(str, défaut `None`)*, `--surface-manifest` *(Path, défaut `configs/experiments/immutable_surface.json`)* : **verrou holdout contraignant** — si le manifest touche `mskcc`, `hiba` ou `sydney_rpa`, exige une surface SHA-256 intacte, un identifiant humain `--hitl-approved-by` non automatisé et un quota global `<= 3` sur `experiments/*.jsonl`, puis journalise automatiquement l'exécution dans `--ledger`.

---

## 7. `verify-gates` — Vérification Policy-as-Code CI
Vérifie les snapshots de référence (`configs/gates/reference_snapshots.json`) contre `configs/gates/policy_gates.yaml`.

```bash
dermatofusion verify-gates \
  --policy configs/gates/policy_gates.yaml \
  --snapshots configs/gates/reference_snapshots.json
```

---

## 8. `train-convnext` — Fine-tuning Phase 2 `ConvNeXtV2-Base`
Entraîne la branche CNN locale `ConvNeXtV2-Base` par fold sur les shards `.tar` 512 px avec `ProvenanceGuard`, split interne train/val groupé, checkpointing résumable et export ONNX.

```bash
dermatofusion train-convnext \
  --shards-dir /content/shards \
  --registry /content/shards/shards_manifest.parquet \
  --splits /content/splits_commercial_osi/split_manifest.json \
  --dedup-audit /content/splits_commercial_osi/dedup_audit.json \
  --track configs/tracks/commercial_osi.yaml \
  --output-dir /content/phase2_cnn_osi
```

- `--shards-dir`, `--registry`, `--splits`, `--track`, `--output-dir` *(Path, requis)*.
- `--dedup-audit` *(Path, défaut `None`)*, `--sync-dir` *(Path, défaut `None`)*, `--folds` *(str..., défaut `None`)*.
- `--model-name` *(str, défaut `convnextv2_base.fcmae_ft_in22k_in1k_384`)*, `--img-size` *(int, défaut `384`)*.
- `--epochs` *(int, défaut `6`)*, `--batch-size` *(int, défaut `16`)*, `--grad-accum` *(int, défaut `2`)*.
- `--backbone-lr` *(float, défaut `3e-5`)*, `--head-lr` *(float, défaut `3e-4`)*.
- `--precision` (`auto` | `bf16` | `fp16` | `fp32`, défaut `auto`), `--num-workers` *(int, défaut `2`)*.
- `--exclude-train-sites` *(str..., défaut `[]`)* : exclut certains clusters hospitaliers (ex. `vienna_queensland_milk` TBP) du jeu d'entraînement CNN sans filtrer les sites de test.
- `--hard-mimic-weight` *(float, défaut `1.0`)* : pondération des cas `is_hard_benign_mimic` dans `BCEWithLogitsLoss`.
- `--val-mode` (`patient_group` | `cross_site`, défaut `patient_group`), `--val-min-site-positives` *(int, défaut `20`)*, `--val-num-sites` *(int, défaut `2`)* : sélectionne une validation inter-hôpitaux (`cross_site`) sur les plus petits sites qualifiants pour le choix du meilleur checkpoint et la calibration.
- `--calibrate-prior-bias / --no-calibrate-prior-bias` *(défaut `False`)*, `--use-scale-jitter / --no-use-scale-jitter` *(défaut `False`)* : active respectivement l'ajustement conjoint `(T >= 1.0, bias)` sur validation et `RandomResizedCrop(scale=(0.75, 1.0))` + `ColorJitter` renforcé.
- `--grad-checkpointing / --no-grad-checkpointing` *(défaut `True`)*, `--resume / --no-resume` *(défaut `True`)*, `--export-onnx / --no-export-onnx` *(défaut `True`)*.
- `--max-train-samples`, `--max-test-samples` *(int, défaut `None`)*.

---

## 9. `export-onnx` — Export ONNX FP32 & Parité `<= 1e-4`
Exporte un checkpoint `ConvNeXtV2-Base` en ONNX FP32 et vérifie la parité numérique CPU (`max_abs_diff <= tolerance`).

```bash
dermatofusion export-onnx \
  --checkpoint /content/phase2_cnn_osi/mskcc/best_model.pt \
  --output /content/phase2_cnn_osi/mskcc/convnextv2_base_mskcc.onnx
```

- `--checkpoint`, `--output` *(Path, requis)*, `--model-name`, `--img-size` *(défaut `384`)*, `--opset` *(int, défaut `17`)*, `--tolerance` *(float, défaut `1e-4`)*.

---

## 10. `eval-phase2-fusion` — Fusion 2-Branches & System 1
Combine les prédictions Phase 2 (`ConvNeXtV2-Base`) et Phase 1 (`ViT`/`VLM` + métadonnées), audite l'escalade sur désaccord inter-branches via `resolve_triage_decision`, stratifie les sous-cohortes et évalue les Policy Gates.

```bash
dermatofusion eval-phase2-fusion \
  --registry shards/shards_manifest.parquet \
  --splits splits/splits_commercial_osi/split_manifest.json \
  --track configs/tracks/commercial_osi.yaml \
  --cnn-dir reports/phase2_cnn_osi \
  --phase1-dir reports/phase1_l4_commercial_osi_dinov2_logistic \
  --output-dir reports/phase2_fusion_osi
```

- `--registry`, `--splits`, `--track`, `--cnn-dir`, `--phase1-dir`, `--output-dir` *(Path, requis)*.
- `--extra-phase1-dirs` *(Path..., défaut `[]`)* : répertoires Phase 1 additionnels (ex. `EVA-02-Large`) agrégés dans la branche ViT avant fusion avec le CNN.
- `--onnx-report` *(Path, défaut `None`)*, `--cnn-weight` *(float, défaut `0.5`)*, `--policy` *(Path, défaut `configs/gates/policy_gates.yaml`)*.
- `--fusion-mode` (`prob_mean` | `logit_mean`, défaut `prob_mean`), `--threshold-mode` (`branch_min` | `fused_oof_min_site`, défaut `branch_min`).
- `--exclude-tbp-sites` *(str..., défaut `vienna_queensland_milk`)*, `--min-site-positives` *(int, défaut `20`)*, `--min-site-target-sensitivity` *(float, défaut `0.97`)*, `--calibrate-prior-bias / --no-calibrate-prior-bias` *(défaut `False`)*.
- `--ledger` *(Path, défaut `experiments/ledger.jsonl`)*, `--hitl-approved-by` *(str, défaut `None`)*, `--run-id` *(str, défaut `None`)*, `--surface-manifest` *(Path, défaut `configs/experiments/immutable_surface.json`)* : même verrou holdout contraignant sur `mskcc`/`hiba`/`sydney_rpa` avec plafond dur global `<= 3`.

---

## 11. `package-bundle` — Signature Ed25519 `SignedModelBundle`
Vérifie `ProvenanceGuard`, `policy_gate_verdict == "PASS"` et `T >= 1.0`, hache les artefacts et signe `bundle_manifest.json` par Ed25519.

```bash
dermatofusion package-bundle \
  --bundle-dir bundles/dermafusion_osi_v1 \
  --track configs/tracks/commercial_osi.yaml \
  --bundle-id dermafusion-osi-v1 \
  --fusion-report reports/phase2_fusion_osi/phase2_fusion_report.json \
  --generate-keys-dir keys/ \
  --output-key-pub bundles/dermafusion_osi_v1_pub.pem
```

- `--bundle-dir`, `--track`, `--bundle-id`, `--fusion-report` *(requis)*, `--private-key`, `--generate-keys-dir`, `--output-key-pub` *(Path, optionnels)*.

---

## 12. `verify-surface` — Contrôle SHA-256 de la surface immuable
Vérifie que les fichiers scellés (`policy_gates.yaml`, `metrics.py`, `provenance.py`, `resolver.py`, `dedup.py`, etc.) n'ont pas été altérés.

```bash
dermatofusion verify-surface \
  --manifest configs/experiments/immutable_surface.json \
  --root .
```

- `--manifest` *(Path, défaut `configs/experiments/immutable_surface.json`)*, `--root` *(Path, défaut `.`)*, `--require-data / --no-require-data` *(défaut `False`)*.

---

## 13. `eval-inner-candidate` — Évaluation interne Cross-Site (Palier 1 CPU)
Évalue une stratégie post-hoc strictement dans `common_train_pool` (zéro chevauchement avec `mskcc`/`hiba`/`sydney_rpa`), en isolant les tuiles TBP et en appliquant l'objectif lexicographique + veto Paradoxe de Simpson.

```bash
dermatofusion eval-inner-candidate \
  --registry data/registry.parquet \
  --splits splits/splits_commercial_osi/split_manifest.json \
  --track configs/tracks/commercial_osi.yaml \
  --branch-oof cnn=reports/cnn_oof.parquet dinov2=reports/dinov2_oof.parquet \
  --strategy oof_logistic_stack \
  --output-dir outputs/inner_candidate
```

- `--registry`, `--splits`, `--track`, `--branch-oof` (`<name>=<path>`), `--output-dir` *(requis)*.
- `--strategy` (`oof_logistic_stack` | `oof_logit_mean` | `fixed_weights`, défaut `oof_logistic_stack`), `--branch-weights` *(float, optionnel)*, `--exclude-tbp-sites` *(défaut `vienna_queensland_milk`)*, `--tbp-calibration-weight` *(float, défaut `0.0`)*, `--min-site-positives` *(int, défaut `20`)*, `--calibrate-prior-bias / --no-calibrate-prior-bias` *(défaut `False`)*, `--target-sensitivity` *(float, défaut `0.95`)*, `--champion-report` *(Path, défaut `None`)*.

---

## 14. `ledger-status` — État de la campagne ML-Agentique
Affiche le champion courant, les itérations Palier 1, les plateaux consécutifs, le quota restant sur les 3 promotions externes et l'état du circuit breaker.

```bash
dermatofusion ledger-status --ledger experiments/ledger.jsonl
```

- `--ledger` *(Path, défaut `experiments/ledger.jsonl`)*, `--max-tier1` *(int, défaut `5`)*, `--max-stalls` *(int, défaut `3`)*, `--max-external` *(int, défaut `3`)*.

---

## 15. `record-experiment` — Enregistrement audité dans `ledger.jsonl`
Contrôle d'abord `verify_immutable_surface`, applique le quota de promotions externes, le circuit breaker et le verrou HITL, puis ajoute l'entrée en JSONL.

```bash
dermatofusion record-experiment \
  --ledger experiments/ledger.jsonl \
  --surface-manifest configs/experiments/immutable_surface.json \
  --entry-json outputs/inner_candidate/ledger_entry.json
```

- `--entry-json` *(Path, requis)*, `--ledger` *(Path, défaut `experiments/ledger.jsonl`)*, `--surface-manifest` *(Path, défaut `configs/experiments/immutable_surface.json`)*, `--max-tier1` *(int, défaut `5`)*, `--max-stalls` *(int, défaut `3`)*, `--max-external` *(int, défaut `3`)*.

---

## 16. `predict` — Inférence locale RUO (Preflight + ONNX + Longitudinal + System 1)
Exécute le contrôle qualité image (`run_image_preflight`), la branche ONNX CPU (`OnnxConvNeXtBranch`), la détection OOD / recherche CBR optionnelles, la comparaison longitudinale (`T0` -> `T1+`) et l'arbitre System 1 (`resolve_triage_decision`). En mode mono-branche locale, `branch_offline=True` interdit tout `GREEN_LOW_RISK`.

```bash
dermatofusion predict \
  --image path/to/lesion.png \
  --onnx path/to/convnextv2_base_hiba.onnx \
  --history-db runtime_data/dermatofusion.sqlite \
  --patient-id PAT_001 \
  --lesion-id LES_A \
  --diameter-mm 6.2 \
  --format markdown
```

- `--image` *(Path, requis)*.
- `--onnx`, `--ood-dir`, `--cbr-dir`, `--embeddings-dir`, `--second-branch-parquet`, `--output` *(Path, optionnels)*.
- `--history-db` *(Path, défaut `runtime_data/dermatofusion.sqlite`)*.
- `--patient-id`, `--lesion-id`, `--anatomical-site` *(str, optionnels)*, `--notes` *(str, défaut `""`)*.
- `--diameter-mm` *(float, optionnel)*, `--clinical-red-flag` *(flag booléen)*.
- `--temperature` *(float, défaut `1.719557`)*, `--bias` *(float, défaut `-2.163619`)*.
- `--top-k` *(int, défaut `5`)*, `--no-save` *(flag booléen)*, `--format` (`json` | `markdown`, défaut `json`).

---

## 17. `history` — Consultation de l'historique longitudinal SQLite
Liste les lésions suivies ou affiche la chronologie complète (`T0`, `T1`, ...) d'un couple `(patient_id, lesion_id)`.

```bash
dermatofusion history --history-db runtime_data/dermatofusion.sqlite --patient-id PAT_001 --lesion-id LES_A
```

- `--history-db` *(Path, défaut `runtime_data/dermatofusion.sqlite`)*.
- `--patient-id`, `--lesion-id` *(str, optionnels)*.
- `--format` (`table` | `json`, défaut `table`).

---

## 18. `serve` — Application web locale RUO (FastAPI offline-first)
Démarre le serveur local FastAPI (`src/dermatofusion/app/server.py`) et l'interface web offline-first (`T0` vs `T1`, sparkline SVG, drapeaux System 1, bannière `RESEARCH_PROTOTYPE_BLOCK_DEPLOY`, export JSON/Markdown).

```bash
dermatofusion serve \
  --host 127.0.0.1 \
  --port 8000 \
  --onnx path/to/convnextv2_base_hiba.onnx \
  --runtime-dir runtime_data
```

- `--host` *(str, défaut `127.0.0.1`)*, `--port` *(int, défaut `8000`)*.
- `--onnx`, `--ood-dir`, `--cbr-dir`, `--embeddings-dir`, `--second-branch-parquet` *(Path, optionnels)*, `--runtime-dir` *(Path, défaut `runtime_data`)*.
- `--temperature` *(float, défaut `1.719557`)*, `--bias` *(float, défaut `-2.163619`)*.
