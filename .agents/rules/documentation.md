---
trigger: always_on
description: Enforce synchronous documentation updates and CI doc-sync verification on every code or config change.
---

# Documentation Sync Rule

1. Every change to `src/dermatofusion/`, `configs/`, or `runners/colab/` MUST keep `docs/ARCHITECTURE.md`, `docs/CLI_REFERENCE.md`, `docs/COLAB_RUNBOOK.md`, and `README.md` up to date in the same commit.
2. Never invent undocumented CLI flags, backbones, tracks, or file paths.
3. Always run `python scripts/verify_docs_sync.py` alongside `ruff`, `mypy`, `bandit`, `pytest`, and `scripts/verify_policy_gates.py` before reporting completion.
