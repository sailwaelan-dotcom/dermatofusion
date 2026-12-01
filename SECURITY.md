# Security & Provenance Policy

## Research Use Only (RUO)
DermaFusion is a **Research Use Only** dermatology vision and decision-support research codebase. It is not a cleared or certified medical device and must not be used for autonomous clinical diagnosis.

## Secrets, Credentials & Signing Keys
- **Never commit** `.env` files, API keys, Hugging Face tokens (`HF_TOKEN`), GitHub PATs (`GITHUB_TOKEN`), or Ed25519 private keys (`*.pem`, `*.key`, `*.p12`, `*.pfx`).
- For private repository cloning on Google Colab, store a fine-grained **read-only** (`Contents: Read`) `GITHUB_TOKEN` in Colab Secrets and pass it via an ephemeral `http.https://github.com/.extraheader` header so credentials are never written to `.git/config`.
- Never embed credentials in `git remote` URLs or notebook outputs.

## Patient Data & PHI/PII Hygiene
- Never commit raw patient images, clinical records, Parquet registries (`/data/`), WebDataset shards (`/shards/`), or embedding stores (`/embeddings/`) to Git.
- Only public ISIC Archive v2 metadata/collection IDs and synthetic unit-test fixtures are permitted in source control.

## Dual-Track Provenance & Policy-as-Code Gates
- `ProvenanceGuard` enforces strict isolation between Commercial tracks (`commercial_osi`, `commercial_plus`) and Research-only non-commercial data/weights (`research_sota`).
- Release bundles require Ed25519 signature + SHA-256 verification and passing all Policy-as-Code gates (`scripts/verify_policy_gates.py`).
