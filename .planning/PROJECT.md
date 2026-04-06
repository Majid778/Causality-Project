# Causal Structure Recovery Benchmark

## What This Is

An empirical benchmarking study that compares semantic representations (CLIP-derived concept scores via PCBM) against statistical representations (PCA, ICA), a random-projection control, and a supervised oracle ceiling for causal structure recovery. The study runs three discovery algorithms (PC, GES, NOTEARS) on five representation modalities, primarily on Causal3DIdent (quantitative, ground-truth DAG) with CUB-200-2011 as a qualitative exploratory case study. The central question: do semantically grounded representations from foundation models yield more accurate causal graph recovery than purely statistical compressions of the same embedding space?

## Core Value

Produce a rigorous, reproducible benchmark that quantifies whether CLIP-derived semantic representations improve causal graph recovery (measured by SHD, edge precision/recall/F1) over statistical baselines, with results ready for an academic submission by Apr 30.

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [x] Download and preprocess iCITRIS Causal3DIdent (primary benchmark, 9 latents with 10-edge DAG)
- [x] Download original Causal3DIdent (supplementary independence analysis, 252k images)
- [ ] Download and preprocess CUB-200-2011 with 10-attribute expert subgraph
- [ ] Extract CLIP RN50 embeddings from both datasets
- [ ] Implement PCBM (semantic) representation pipeline with concept bank
- [ ] Implement ICA representation pipeline (statistical independence baseline)
- [ ] Implement PCA representation pipeline (compression baseline)
- [ ] Implement supervised linear probe pipeline (oracle ceiling; uses privileged ground-truth labels)
- [ ] Implement random projection baseline (null control for representation quality)
- [ ] Implement PC algorithm via causal-learn with Fisher-z test
- [ ] Implement GES via causal-learn with BIC scoring
- [ ] Implement NOTEARS continuous optimization discovery
- [ ] Compute SHD against ground-truth DAG for Causal3DIdent
- [ ] Compute edge precision, recall, and F1 alongside SHD
- [ ] Compute Irrelevant Concept Contribution (ICC) metric
- [ ] Run subsampling bootstrap (not naive row bootstrap) for statistical significance; report edge stability
- [ ] Concept Sufficiency ablation: 10-factor vs 50-factor concept banks on PC stability
- [ ] CUB-200 expert-subgraph qualitative analysis
- [ ] Generate comparison tables and visualization plots
- [ ] Write final report with edge metrics and qualitative CUB subgraphs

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
- Primary benchmark: iCITRIS Causal3DIdent provides 10-edge ground-truth DAG for quantitative evaluation (SHD, edge P/R/F1)
- Supplementary analysis: Original Causal3DIdent (independent latents) for false-positive rate under independence
- Qualitative case study: CUB-200-2011 for exploratory analysis on real-world data (expert-assumed subgraph, not ground truth)
- Key libraries: causal-learn (discovery algorithms), CLIP (OpenAI), scikit-learn (PCA/ICA), PyTorch

## Constraints

- **Timeline**: Apr 30 hard deadline for submission; already behind original milestones
- **Compute**: Local GPU; need to handle 250k image embeddings efficiently (batch processing, caching)
- **Dependencies**: causal-learn library for PC/GES/NOTEARS; OpenAI CLIP for embeddings
- **Evaluation**: SHD as primary metric plus edge precision/recall/F1; quantitative evaluation on Causal3DIdent only, CUB-200 is qualitative/exploratory
- **Reproducibility**: 500 subsampling bootstrap resamples with edge stability reporting
- **Baselines**: Supervised pipeline is an oracle ceiling (not a fair competitor); random projection provides null control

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
*Last updated: 2026-04-02 after Codex audit and design revisions*
