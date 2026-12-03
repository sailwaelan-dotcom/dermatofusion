# DermaFusion Agent Instructions

## Documentation Synchronization Policy (Mandatory)

Whenever you add, modify, or remove any:
- Python module, public pipeline stage, or architecture component under `src/dermatofusion/`
- CLI subcommand or flag in `src/dermatofusion/cli.py`
- Backbone in `BACKBONE_CATALOG` (`src/dermatofusion/embeddings/registry.py`)
- Track config (`configs/tracks/*.yaml`) or Policy Gate (`configs/gates/policy_gates.yaml`)
- Colab notebook (`runners/colab/*.ipynb`) or experiment ledger (`experiments/*.jsonl`)

you **MUST** update the corresponding documentation in the same change:
1. [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — modules, Dual-Track configs, backbones, mathematical/safety invariants, Policy Gates, and roadmap status.
2. [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) — every CLI subcommand and every `--flag`.
3. [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md) — every Colab notebook under `runners/colab/`, Drive layout, secrets, and troubleshooting.
4. [README.md](README.md) — project status table and top-level links.

Note: `scripts/verify_docs_sync.py` is a mechanical minimum gate; it does not check architectural prose, Colab runbook procedures, or roadmap status tables — you must update all 4 files above whenever their domain changes.

## Empirical Case-Study, Failures & Reverts Policy (Mandatory)

Every ML campaign, external promotion, architectural pivot, or infrastructure incident **MUST** be documented transparently as a verifiable engineering case study in a dedicated `docs/ADR_XXX_*.md` (following [docs/ADR_001_DATA_CLEANING.md](docs/ADR_001_DATA_CLEANING.md), linked from [README.md](README.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)), with operational/infra incidents also recorded in [docs/COLAB_RUNBOOK.md](docs/COLAB_RUNBOOK.md):

1. **Full Failure & Revert Traceability**: Record every `REVERT`, `BLOCK_DEPLOY`, safety/Simpson veto, circuit-breaker trip, and broken run with exact run IDs, git SHAs, ledger paths (e.g., [experiments/ledger.jsonl](experiments/ledger.jsonl), `experiments/*.jsonl`), and raw metrics — never cherry-pick only `KEEP`/`PASS` runs.
2. **Quantitative Root-Cause & Traps**: Document exact root causes and methodological traps caught (e.g., within-site vs LOHO asymmetry, calibration/prevalence shift, sub-cohort regressions, infra/OOM/payload limits).
3. **Surgical Fix & Honest Before/After**: Document the fix, CI/test proof, and honest before/after comparison including remaining limitations and open risks.
4. **Zero-Complaisance Tone**: Write reproducible engineering proof of competence — never marketing spin or hindsight smoothing.

Before finishing any task, run:
```bash
python scripts/verify_docs_sync.py
```
and ensure it exits `0` (`ALL DOCUMENTATION SYNC GATES VERIFIED.`).
