# Phase 1: Data Foundation - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-03-30
**Phase:** 01-data-foundation
**Areas discussed:** CUB-200 expert subgraph, Concept bank design, Project file structure

---

## CUB-200 Expert Subgraph

| Option | Description | Selected |
|--------|-------------|----------|
| Ecologically grounded | Pick attributes with known causal relationships from ornithology | ✓ |
| High-variance subset | Pick the 10 attributes with most variation across species | |
| You decide | Claude picks based on literature and CUB-200 attribute definitions | |

**User's choice:** Ecologically grounded
**Notes:** Attributes should have clear causal direction from biological knowledge

| Option | Description | Selected |
|--------|-------------|----------|
| Literature-cited | Each edge backed by an ornithology or ecology reference | ✓ |
| Expert consensus | Edges based on obvious causal reasoning without formal citations | |
| Both + discussion | Start with obvious edges, cite where possible, discuss limitations | |

**User's choice:** Literature-cited
**Notes:** Strongest approach for the report

| Option | Description | Selected |
|--------|-------------|----------|
| Derive from data | Start with CUB-200's attribute list, select 10 with clearest causal structure | ✓ |
| Proposal mentions some | Use Habitat → Plumage Color as anchor | |
| Let me specify | User has a specific list | |

**User's choice:** Derive from data

---

## Concept Bank Design

| Option | Description | Selected |
|--------|-------------|----------|
| Direct latent mapping | One text prompt per known latent | |
| Rich descriptions | Multiple text prompts per latent, averaged | |
| You decide | Claude designs based on PCBM paper methodology | ✓ |

**User's choice:** You decide (Claude's discretion)

| Option | Description | Selected |
|--------|-------------|----------|
| Semantically related noise | Plausible but irrelevant visual concepts | |
| Random CLIP directions | Random unit vectors in CLIP space | ✓ |
| You decide | Claude designs the noisy bank | |

**User's choice:** Random CLIP directions

---

## Project File Structure

| Option | Description | Selected |
|--------|-------------|----------|
| Flat modular | src/data/, src/representations/, etc. | ✓ |
| Single package | causalbench/ package with submodules | |
| You decide | Claude picks | |

**User's choice:** Flat modular

| Option | Description | Selected |
|--------|-------------|----------|
| data/ at project root | data/raw/, data/embeddings/, data/results/ gitignored | ✓ |
| Outside project | Configurable path via env var | |
| You decide | Claude picks | |

**User's choice:** data/ at project root

| Option | Description | Selected |
|--------|-------------|----------|
| YAML configs | configs/ directory with YAML files | ✓ |
| Python dataclasses | Config objects with CLI overrides | |
| You decide | Claude picks | |

**User's choice:** YAML configs

---

## Claude's Discretion

- 10-factor PCBM concept bank text prompt design
- CLIP RN50 batch size for extraction
- Data loader implementation details
- README content

## Deferred Ideas

None
