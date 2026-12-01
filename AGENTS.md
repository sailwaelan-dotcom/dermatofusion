# DermaFusion Agent Instructions

## Documentation Synchronization Policy (Mandatory)

Whenever you add, modify, or remove any:
- Python module, public pipeline stage, or architecture component under `src/dermatofusion/`
- CLI subcommand or flag in `src/dermatofusion/cli.py`
- Backbone in `BACKBONE_CATALOG` (`src/dermatofusion/embeddings/registry.py`)
- Track config (`configs/tracks/*.yaml`) or Policy Gate (`configs/gates/policy_gates.yaml`)
- Colab notebook (`runners/colab/*.ipynb`)

you **MUST** update the corresponding documentation in the same change:
1. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — modules, Dual-Track configs, backbones, mathematical/safety invariants, Policy Gates, and roadmap status.
2. [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) — every CLI subcommand and every `--flag`.
3. [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md) — every Colab notebook under `runners/colab/`, Drive layout, secrets, and troubleshooting.
4. [README.md](README.md) — project status table and top-level links.

Before finishing any task, run:
```bash
python scripts/verify_docs_sync.py
```
and ensure it exits `0` (`ALL DOCUMENTATION SYNC GATES VERIFIED.`).
