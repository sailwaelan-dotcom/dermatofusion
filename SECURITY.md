# Security & Provenance Policy

## Research Use Only (RUO)
DermaFusion is a **Research Use Only** dermatology vision and decision-support research codebase. It is not a cleared or certified medical device and must not be used for autonomous clinical diagnosis.

## Secrets, Credentials & Signing Keys
- **Never commit** `.env` files, API keys, Hugging Face tokens (`HF_TOKEN`), GitHub PATs (`GITHUB_TOKEN`), OAuth client secrets (`*client_secret*.json`, `*service_account*.json`), or Ed25519 private keys (`*.pem`, `*.key`, `*.p12`, `*.pfx`).
- For Google Colab, source loading supports:
  1. SHA-256 verified `git archive` source bundle on Drive (`scripts/package_colab_source.py`, recommended when the repository is private);
  2. Ephemeral `http.https://github.com/.extraheader` with a read-only (`Contents: Read`) `GITHUB_TOKEN` Colab Secret (never written to `.git/config`);
  3. Direct `git clone` when the repository is public (`HF_TOKEN` only).
- Never embed credentials in `git remote` URLs, CLI arguments, or notebook outputs.

## Notebook Hygiene
- **Never commit** Colab/Jupyter cell `outputs` or `execution_count` values to Git, as runtime logs can leak mounted paths or token warnings.
- Enforced automatically by `scripts/verify_public_hygiene.py` in CI.

## Patient Data, PHI/PII & Third-Party Redistribution
- Never commit raw patient images, clinical records, Parquet registries (`/data/`), WebDataset shards (`/shards/`), embedding stores (`/embeddings/`), or model weights (`*.pth`, `*.pt`, `*.safetensors`, `*.onnx`).
- Only public ISIC Archive v2 metadata/collection IDs, synthetic unit-test fixtures, and **3 illustrative UI documentation screenshots** ([docs/assets/ui_green_cc0.png](docs/assets/ui_green_cc0.png), [docs/assets/ui_amber_cc0.png](docs/assets/ui_amber_cc0.png), [docs/assets/ui_red_cc0.png](docs/assets/ui_red_cc0.png)) displaying strictly held-out, publicly accessible, de-identified **`CC-0` (Public Domain)** ISIC Archive examples (`ISIC_0000409`, `ISIC_0000397`, `ISIC_0000393`) are permitted in source control — nothing breaches GDPR outside these 3 public illustrative examples.
- ISIC images and gated third-party weights (`DINOv3`, `MedSigLIP-448`, `PanDerm`, `DermLIP`) are **not redistributed** by this repository; users must accept upstream license terms directly.

## Dual-Track Provenance & Policy-as-Code Gates
- `ProvenanceGuard` enforces strict isolation between Commercial tracks (`commercial_osi`, `commercial_plus`) and Research-only non-commercial data/weights (`research_sota`).
- Release bundles require Ed25519 signature + SHA-256 verification and passing all Policy-as-Code gates (`scripts/verify_policy_gates.py`).

## Vulnerability Reporting
- If this repository is public, report security issues privately via **GitHub Private Vulnerability Reporting** (Security tab -> Report a vulnerability). Do **not** open public GitHub issues for security vulnerabilities.
