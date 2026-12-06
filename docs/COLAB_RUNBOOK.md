# Runbook Opérationnel Google Colab (153k Images ISIC)

Ce guide décrit pas à pas l'exécution du pipeline complet sur les ~152 944 images dermoscopiques ISIC Archive v2 en deux étapes (**CPU puis GPU**) pour ne consommer aucune unité GPU pendant les téléchargements réseau.

---

## 1. Prérequis (à faire une seule fois)

1. **Google Drive** : prévoir ~12–15 Go libres minimum (davantage pour conserver l'historique `shard_cache/` et tous les backbones).
2. **Colab Secrets** (icône clé dans la barre latérale gauche de Google Colab) :
   - **`HF_TOKEN`** *(seul secret requis)* : Token Hugging Face (`Read`) requis pour les modèles gatés (`dinov3_large`, `medsiglip_448`, `dermlip`).
   - *Chargement du code source (3 modes)* : ① bundle source vérifié par SHA-256 sur Drive (`MyDrive/dermatofusion/src/dermatofusion-src.tar.gz` via `scripts/package_colab_source.py`, sans `GITHUB_TOKEN` même si le dépôt est privé) → ② repli `GITHUB_TOKEN` (`Contents: Read`) en en-tête HTTP éphémère → ③ `git clone` direct si le dépôt est public. **Ne jamais pousser de sorties de cellules Colab sur GitHub sans vider les outputs.**
3. **Licences Hugging Face à accepter** avant le run GPU (avec le compte lié à `HF_TOKEN`) :
   - `facebook/dinov3-vitl16-pretrain-lvd1689m`
   - `google/medsiglip-448`
   - `redlessone/DermLIP_PanDerm-base-w-PubMed-256`
4. *(Optionnel pour `panderm_large`)* : déposer `panderm_ll_data6_checkpoint-499.pth` dans `MyDrive/dermatofusion/checkpoints/`.

---

## 2. Arborescence Google Drive produite

```text
MyDrive/dermatofusion/
├── src/
│   ├── dermatofusion-src.tar.gz      # Export git archive propre (0 secret, 0 .git)
│   └── dermatofusion-src.tar.gz.sha256
├── data/
│   ├── registry.parquet              # ~152 944 enregistrements ISIC + source_collection_ids
│   └── collection_audit.json         # Stats d'indexation & promotions anonymous -> hôpital
├── shards/
│   ├── shard-000000.tar ... 000101   # ~102 shards WebDataset 512px Q90 (~80 Mo/shard)
│   ├── shards_index.json             # SHA-256 & tailles de chaque shard
│   ├── shards_manifest.parquet       # Métadonnées + phash64 des images écrites
│   └── shards_failed.json            # Éventuelles erreurs de téléchargement (si > 0)
├── embeddings/
│   ├── dinov2_large_reg4/            # embeddings.npy + index.parquet + embedding_manifest.json + shard_cache/
│   ├── dinov3_large/
│   ├── medsiglip_448/
│   └── dermlip/
├── splits/
│   ├── splits_research/              # split_manifest.json + dedup_audit.json (LOHO 5 folds)
│   ├── splits_commercial_plus/       # (3 sites externes)
│   └── splits_commercial_osi/        # (3 sites externes)
└── reports/
    ├── floor_research/               # metadata_floor_report.{json,md}
    ├── floor_commercial_plus/
    ├── phase1_commercial_osi_dinov2/ # phase1_probe_report.{json,md} + artifacts/
    ├── phase1_commercial_plus_fused/
    └── phase1_research_sota_fused/
```

---

## 3. Étape 1 — Runtime CPU : Ingestion & Shards (`phase0_cpu_ingest_and_shards.ipynb`)

1. Ouvrir [phase0_cpu_ingest_and_shards.ipynb](../runners/colab/phase0_cpu_ingest_and_shards.ipynb) dans Colab et sélectionner **Runtime -> Standard CPU** (0 unité GPU).
2. Exécuter toutes les cellules (`Run all`) :
   - Monte Drive et clone le dépôt privé via `GITHUB_TOKEN` (en-tête HTTP éphémère, rien n'est stocké dans `.git/config`).
   - Lance `dermatofusion ingest-isic --index-collections key --workers 6` (~5–7 min).
   - Lance `dermatofusion build-shards --workers 24 --resume --sync-dir ...` (~30–60 min). Chaque `.tar` terminé est immédiatement copié atomiquement sur Drive.
   - Vérifie le SHA-256 de tous les shards sur Drive (`verify_shard_integrity`).
   - Exécute `drive.flush_and_unmount()` puis `runtime.unassign()` automatiquement à la fin.

> **En cas de déconnexion Colab** : relance simplement le même notebook. `ingest-isic` réutilise `registry.parquet` sur Drive, et `build-shards --resume` saute tous les shards déjà validés sur Drive.

---

## 4. Étape 2 — Runtime GPU (L4 ou A100) : Embeddings & Phase 1 Probes (`phase1_gpu_embeddings_and_probes.ipynb`)

1. Ouvrir [phase1_gpu_embeddings_and_probes.ipynb](../runners/colab/phase1_gpu_embeddings_and_probes.ipynb) et sélectionner **GPU A100** *(recommandé, ~35–45 min au total)* ou **GPU L4** *(~1h15–1h45)*.
*(Alternative mono-session : [phase0_ingest_shards_and_dedup.ipynb](../runners/colab/phase0_ingest_shards_and_dedup.ipynb) combine les deux étapes, mais consomme du temps GPU pendant `build-shards`.)*
2. **Astuce vitesse sur L4/T4** : pour `dinov2_large_reg4`, tu peux passer `--img-size 336` dans la cellule `2a` (3× plus rapide que 518 px, avec perte minime pour la dédup Niveau 4). Sur A100, garde 518 px par défaut.
3. Le notebook exécute dans l'ordre :
   - Contrôle GPU (`SM >= 8.0`, alerte L4 `--img-size 336`), montage Drive et `HF_TOKEN` (`add_to_git_credential=False`).
   - Dépaquetage vérifié par SHA-256 de `src/dermatofusion-src.tar.gz` (`filter='data'`) ou repli `GITHUB_TOKEN`.
   - `rsync -ah --ignore-existing {DRIVE_ROOT}/shards/ /content/shards/` (indispensable pour la reprise multi-VM).
   - Extraction résumable shard-par-shard + synchro Drive pour `dinov2_large_reg4`, `eva02_large`, `dinov3_large`, `medsiglip_448` et `dermlip`.
   - `audit-splits` Niveau 4 avec `--embeddings /content/embeddings/dinov2_large_reg4` sur les 3 tracks (`research_sota`, `commercial_plus`, `commercial_osi`) + sauvegarde immédiate sur Drive (`{DRIVE_ROOT}/splits/`).
   - *(Cellule 4 — CPU-bound, optionnelle sur A100 pour économiser les CU)* : `run-metadata-floor` et `run-phase1-probes` sur les 3 tracks, puis copie des rapports vers `{DRIVE_ROOT}/reports/`, `drive.flush_and_unmount()` et `runtime.unassign()`.

---

## 5. Lire les résultats Phase 1 & Décider la suite

Consulte `MyDrive/dermatofusion/reports/phase1_*/phase1_probe_report.md` :
- **Gain sur le plancher métadonnées** : `Gain >= +0.08` AUROC et `DeLong p < 0.01` ?
- **Cas difficiles biopsiés (`Hard-Biopsy`)** : `>= 0.80` AUROC ?
- **Point opératoire clinique** : `Sensibilité >= 95 %`, `Spécificité >= 20 %`, `NPV@13% >= 90 %` ?
- **OOD & CBR** : `ood_non_skin_abstention_rate == 1.0`, `CBR Top-1` et `k-NN AUROC` cohérents ?
- **Verdict Policy Gate** : `PASS` ou `BLOCK_DEPLOY` avec la liste exacte des `failed_checks`.

---

## 6. Dépannage rapide

- **`Missing GITHUB_TOKEN in Colab Secrets`** : ajoute un fine-grained PAT (`Contents: Read`) sur `sailwaelan-dotcom/dermatofusion` dans Colab Secrets (activer l'accès notebook).
- **Erreur `401` / `403` / `gated repo` sur Hugging Face** : accepte la licence sur la page du modèle HF concerné et vérifie `HF_TOKEN` dans Colab Secrets.
- **CUDA Out-Of-Memory (`OOM`)** : réduis `--batch-size 64` à `--batch-size 32` (ou `16`) sur `extract-embeddings`.
- **Coupure en plein `extract-embeddings`** : relance la cellule avec `--resume --sync-dir ...` ; les shards déjà présents dans `shard_cache/` sur Drive ne sont pas ré-inférés.

---

## 7. Phase 3 — Boucle ML-Agentique Headless (`ColabBackend`) & Incidents Connus

L'adaptateur `ColabBackend` (`src/dermatofusion/experiments/backends.py`) et l'orchestrateur `CampaignOrchestrator` (`src/dermatofusion/experiments/campaign.py`) séparent les deux paliers d'exécution sans aucun calcul ML sur le poste local :
- **Palier 1 (`tier1_cpu`)** : provisionne une VM Colab CPU (`colab new -> upload -> exec -> download -> stop`), exécute `eval-inner-candidate` en validation interne hors tuiles TBP et coupe automatiquement la session en bloc `finally`. `ComputeJobSpec` valide strictement `job_id`, l'allowlist GPU et le confinement `/content/`.
- **Palier 2 (`tier2_gpu`) & Verrou Holdout CLI** : bloqués mécaniquement par `HitlApprovalRequiredError` tant qu'un approbateur humain non automatisé (`--hitl-approved-by`) n'a pas validé le job GPU ou l'évaluation `run-phase1-probes`/`eval-phase2-fusion` sur `mskcc`/`hiba`/`sydney_rpa` (quota global dur `<= 3` sur `experiments/*.jsonl` via `--ledger`).

### Bonnes pratiques d'exploitation `google-colab-cli` (retours d'expérience ADR-002)
- **Shadowing `/content/dermatofusion`** : toujours lancer les commandes Python distantes avec `cwd="/tmp"` et `PYTHONPATH="/content/dermatofusion/src"`, jamais depuis `/content`.
- **Fichiers `> 100 Mo` (`embeddings.npy`)** : découper en chunks binaires de `16 MiB`, uploader séquentiellement, réassembler puis vérifier le `embeddings_sha256` avant de lancer le calcul.
- **Isolation mémoire (`exit 137` / `rc=-9`)** : exécuter chaque commande `run-phase1-probes` / `eval-phase2-fusion` dans son propre `subprocess.run(...)`, et utiliser `colab new --high-mem` (`51 Go` RAM, `8` vCPUs) lorsque `n_train > 90k` (sur CPU standard `12,7 Go` RAM, `vienna_queensland_milk` inclus provoque un OOM). Au-delà de `2 688` dimensions concaténées sur `150k` lignes (`rs_v2_fused3`), même `51 Go` RAM OOM sur CPU : privilégier la **fusion tardive par logits** (`eval-inner-candidate` / `eval-phase2-fusion`).
- **Extinction garantie** : toujours enchaîner `uvx --from google-colab-cli colab --auth adc stop -s <session>` et vérifier `uvx --from google-colab-cli colab --auth adc ls` (`No active sessions found`).

## 8. Exécution locale post-Colab (ONNX + Workbench RUO)

Une fois le fichier `convnextv2_base_*.onnx` rapatrié depuis Google Drive (par ex. via `gdrive readonly download <DRIVE_FILE_ID> --out <local_models_dir>/convnextv2_base_hiba.onnx` sans consommer de CU Colab) — ou pour un relecteur externe depuis le dépôt Hugging Face `gated: auto` RUO **`SChaf09/dermafusion-v1-ruo`** (`models/convnextv2_base_mskcc.onnx`, `models/fold_mskcc_ood`, `models/fold_mskcc_cbr`) après acceptation des conditions RUO — l'inférence locale s'exécute sur CPU :

```bash
uv pip install --python .venv/Scripts/python.exe -e ".[dev,edge]"
dermatofusion serve --onnx <local_models_dir>/convnextv2_base_hiba.onnx --embeddings-dir embeddings/dinov2_large_reg4 --second-branch-parquet reports/phase1_l4_commercial_osi_dinov2_logistic/artifacts/fold_hiba_predictions.parquet --runtime-dir runtime_data
```
