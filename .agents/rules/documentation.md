---
trigger: always_on
description: Enforce synchronous documentation updates, empirical case-study / failure / revert post-mortems, and CI doc-sync verification on every change.
---

# Documentation Sync & Empirical Case-Study Rule

1. **Synchronous Technical Docs**: Every change to `src/dermatofusion/`, `configs/`, `runners/colab/`, or `experiments/` MUST keep `docs/ARCHITECTURE.md`, `docs/CLI_REFERENCE.md`, `docs/COLAB_RUNBOOK.md`, and `README.md` up to date in the same commit. Passing `scripts/verify_docs_sync.py` is necessary but NOT sufficient — it does not verify architectural prose, Colab runbook steps, or roadmap status tables.
2. **No Invented Identifiers**: Never invent undocumented CLI flags, backbones, tracks, or file paths.
3. **Empirical Case-Study, Failures & Reverts (Mandatory)**: Every ML campaign, external promotion, architectural pivot, or infrastructure incident MUST be documented transparently as a verifiable engineering case study in a dedicated `docs/ADR_XXX_*.md` (following `docs/ADR_001_DATA_CLEANING.md`, linked from `README.md` and `docs/ARCHITECTURE.md`), with operational/infra incidents also recorded in `docs/COLAB_RUNBOOK.md`:
   - Record every `REVERT`, `BLOCK_DEPLOY`, safety/Simpson veto, circuit-breaker trip, and broken run with exact run IDs, git SHAs, ledger paths (`experiments/*.jsonl`), and raw metrics — never cherry-pick only `KEEP`/`PASS` runs.
   - Provide quantitative root-cause diagnosis & methodological traps caught (e.g., within-site vs LOHO asymmetry, calibration/prevalence shift, sub-cohort regressions, infra/OOM/payload limits).
   - Document the surgical fix, CI/test proof, and honest before/after comparison including remaining limitations and open risks.
   - Maintain a strict, zero-complaisance engineering tone: reproducible proof of competence, never marketing or hindsight smoothing.
4. **Verification Gate**: Always run `python scripts/verify_docs_sync.py`, `python scripts/verify_public_hygiene.py`, `python scripts/verify_immutable_surface.py`, `python scripts/verify_policy_gates.py`, `ruff`, `mypy`, `bandit`, and `pytest` before reporting completion.
