---
name: ml-experiment-loop
description: Autonomous ML-Agentic experiment loop for DermaFusion (`commercial_osi` first) enforcing SHA-256 immutable surface, Inner Cross-Site CV, Simpson's Paradox vetoes, ColabBackend CPU-first execution, and strict HITL gates before external promotion or GPU compute.
---

# DermaFusion Autonomous ML-Agentic Loop

## Core Non-Negotiable Rules
1. **Zero heavy ML compute on the local PC**: All model training, embedding inference, and 153k-scale evaluation run remotely through `ComputeBackend` (`ColabBackend` CPU-first for Tier-1, GPU only with explicit human approval for Tier-2). Local runs are restricted to lightweight CI (`ruff`, `mypy`, `bandit`, `pytest`, `verify_*`).
2. **Immutable Surface Sealed by SHA-256**: Before and after every experiment, verify `configs/experiments/immutable_surface.json` via `dermatofusion verify-surface`. Agents must NEVER edit any of the `13` required sealed files (`policy_gates.yaml`, `reference_snapshots.json`, `commercial_osi.yaml`, `commercial_plus.yaml`, `research_sota.yaml`, `metrics.py`, `provenance.py`, `resolver.py`, `dedup.py`, `preflight.py`, `surface.py`, `ledger.py`, `objective.py`) or `4` optional `splits/` manifests.
3. **Double-Loop Anti-p-Hacking & Binding Holdout Guard**:
   - **Inner Loop (Tier-1 CPU)**: Strictly inside `common_train_pool` (`train_isic_ids` intersected across all external folds), separating clinical sites (`imperial_derm12345`, `athens`, `anonymous`) from low-prevalence TBP tiles (`vienna_queensland_milk`).
   - **Outer Loop (3 external sites: `mskcc`, `hiba`, `sydney_rpa`)**: Enforced at CLI level (`run-phase1-probes` and `eval-phase2-fusion`) with global cross-ledger quota **<= 3 promotions** across `experiments/*.jsonl`, SHA-256 surface verification, and human `--hitl-approved-by`.
4. **Lexicographic Objective + Simpson's Paradox Veto**:
   - Immediate `REVERT` if `malignant_sensitivity < 0.95`, `melanoma_sensitivity < 0.95`, `T < 1.0`, `ood_non_skin < 1.0`, any license taint, any silent `GREEN`, or `> 0.01` AUROC regression on any clinical site.
   - Rank surviving candidates with capped score:
     `min(hard_biopsy, 0.85) + 0.5 * min(worst_green_spec, 0.40) + 0.25 * macro_auroc`.

## The 4 Specialized Agents
1. **Diagnostician** (`workspace="inherit"`, read-only): Reads `experiments/ledger.jsonl` and stratified sub-cohort reports, then outputs one falsifiable `ExperimentHypothesis`.
2. **Implementer** (`workspace="share"`): Applies the minimal patch in an isolated worktree and runs local CI gates (`ruff`, `mypy`, `bandit`, `pytest`, `verify_surface`, `verify_docs_sync`).
3. **CloudRunner** (`ColabBackend`): Runs Tier-1 CPU evaluation on Google Colab (`new -> upload -> exec -> download -> stop`), returning only compact JSON/MD metrics.
4. **Adversarial Critic** (`workspace="inherit"`, fresh context): Audits diff + inner metrics + Simpson sub-cohorts and emits `CriticVerdict` (`KEEP`, `REVERT`, or `PROPOSE_PROMOTION`). `CampaignOrchestrator` (`src/dermatofusion/experiments/campaign.py`) enforces fail-closed fusion: the Critic can veto a `KEEP`, never override a deterministic `REVERT`.

## Circuit Breakers & HITL Stop Conditions
- Stop Tier-1 automatically after `5` Tier-1 runs or `3` consecutive `REVERT`/`ABORTED` stalls.
- Pause and ask the human before:
  1. Consuming `1` of the `3` external test promotions (`eval-phase2-fusion` on `mskcc`/`hiba`/`sydney_rpa`).
  2. Launching any Tier-2 GPU Colab job (`ColabBackend` enforces `hitl_approved_by`).
