# Causal Structure Recovery Benchmark

## What This Is

A benchmarking study that compares semantic representations (CLIP-derived concept scores via PCBM) against statistical representations (PCA, ICA) and a supervised upper bound for causal structure recovery. The study runs three discovery algorithms (PC, GES, NOTEARS) on four representation modalities across Causal3DIdent and CUB-200-2011, evaluating the "Concept Pre-processing Hypothesis": whether semantic alignment with foundation models better satisfies the Causal Markov Condition than purely statistical compressions.

## Core Value

Produce a rigorous, reproducible benchmark that quantifies whether CLIP-derived semantic representations improve causal graph recovery (measured by SHD) over statistical baselines, with results ready for an academic submission by Apr 30.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Download and preprocess Causal3DIdent (250k images, 10 ground-truth latents)
- [ ] Download and preprocess CUB-200-2011 with 10-attribute expert subgraph
- [ ] Extract CLIP RN50 embeddings from both datasets
- [ ] Implement PCBM (semantic) representation pipeline with concept bank
- [ ] Implement ICA representation pipeline (statistical independence baseline)
- [ ] Implement PCA representation pipeline (compression baseline)
- [ ] Implement supervised linear probe pipeline (upper bound)
- [ ] Implement PC algorithm via causal-learn with Fisher-z test
- [ ] Implement GES via causal-learn with BIC scoring
- [ ] Implement NOTEARS continuous optimization discovery
- [ ] Compute SHD against ground-truth DAG for Causal3DIdent
- [ ] Compute Irrelevant Concept Contribution (ICC) metric
- [ ] Run 500 bootstrap resamples for statistical significance
- [ ] Concept Sufficiency ablation: 10-factor vs 50-factor concept banks on PC stability
- [ ] CUB-200 expert-subgraph qualitative analysis
- [ ] Generate comparison tables and visualization plots
- [ ] Write final report with orientation F1 and qualitative CUB subgraphs

### Out of Scope

- Training CLIP from scratch — using frozen CLIP RN50 backbone
- C2BM reimplementation — comparing against published results only
- Interventional/experimental data — observational discovery only
- Real-time or deployment concerns — this is a research benchmark
- Web UI or interactive tools — Python package with scripts

## Context

- Course project for ML808: Causality and Machine Learning, Spring 2026
- Two-person team: Majid (CLIP extraction, PCBM, supervised pipeline, bootstrap eval) and Hamdan (ICA/PCA, NOTEARS, PC/GES tuning, CUB-200 analysis)
- Original milestones (Apr 3/10/17/24/30) are already behind schedule; Apr 30 submission is the hard deadline
- Starting from scratch, no existing code
- Local GPU compute environment
- Primary benchmark: Causal3DIdent provides ground-truth DAG for objective SHD measurement
- Secondary benchmark: CUB-200-2011 for qualitative verification on real-world data
- Key libraries: causal-learn (discovery algorithms), CLIP (OpenAI), scikit-learn (PCA/ICA), PyTorch

## Constraints

- **Timeline**: Apr 30 hard deadline for submission; already behind original milestones
- **Compute**: Local GPU; need to handle 250k image embeddings efficiently (batch processing, caching)
- **Dependencies**: causal-learn library for PC/GES/NOTEARS; OpenAI CLIP for embeddings
- **Evaluation**: Must use SHD as primary metric against known ground-truth DAG
- **Reproducibility**: 500 bootstrap resamples required for statistical significance claims

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Frozen CLIP RN50 backbone | Feasibility within timeline; focus on representation comparison not model training | — Pending |
| Python package over notebooks | Modular, testable, reusable across team members | — Pending |
| causal-learn for all discovery | Single library for PC/GES/NOTEARS ensures consistent API | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-03-30 after initialization*
