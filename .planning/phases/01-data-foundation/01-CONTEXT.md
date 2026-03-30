# Phase 1: Data Foundation - Context

**Gathered:** 2026-03-30
**Status:** Ready for planning

<domain>
## Phase Boundary

Download both datasets (Causal3DIdent, CUB-200-2011), define ground-truth DAG adjacency matrices, extract CLIP RN50 embeddings from all images, and cache them as .npy files for all downstream pipelines. Also establish the project file structure and configuration system.

</domain>

<decisions>
## Implementation Decisions

### CUB-200 Expert Subgraph
- **D-01:** Select 10 attributes from CUB-200's 312 binary attributes using an ecologically grounded approach: pick attributes with known causal relationships from ornithology (e.g., Habitat -> Plumage Color, Diet -> Bill Shape)
- **D-02:** Derive the specific 10 attributes from the CUB-200 attribute list, selecting those with the clearest causal structure
- **D-03:** Ground-truth DAG edges must be literature-cited: each edge backed by an ornithology or ecology reference for the report

### Concept Bank Design
- **D-04:** 10-factor "minimum sufficient" concept bank design is at Claude's discretion. Should follow PCBM paper methodology, constructing text prompts that align with Causal3DIdent's 10 known latents (object rotation, spotlight hue, etc.)
- **D-05:** 50-factor "redundant/noisy" concept bank: the extra 40 concepts are random unit vectors in CLIP embedding space (pure statistical noise baseline), not semantically meaningful text prompts

### Project File Structure
- **D-06:** Flat modular structure: src/data/, src/representations/, src/discovery/, src/evaluation/, src/experiments/ with one module per pipeline stage
- **D-07:** Large files in data/ at project root: data/raw/, data/embeddings/, data/results/, all gitignored and documented in README
- **D-08:** Experiment configurations managed via YAML files in a configs/ directory (readable, diffable)

### Claude's Discretion
- Exact text prompts for the 10-factor PCBM concept bank (should align with known Causal3DIdent latents)
- Specific CLIP RN50 batch size for embedding extraction (balance GPU memory vs speed)
- Data loader implementation details
- README content and documentation format

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

No external specs — requirements fully captured in decisions above and in:
- `.planning/PROJECT.md` — Project context, constraints, timeline
- `.planning/REQUIREMENTS.md` — DATA-01 through DATA-05 requirements
- `.planning/research/STACK.md` — Recommended libraries and versions (open_clip_torch, causal-learn, scikit-learn)
- `.planning/research/ARCHITECTURE.md` — Pipeline architecture and data flow
- `.planning/research/PITFALLS.md` — NOTEARS thresholding, PC alpha sensitivity, concept bank misalignment warnings

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- None (greenfield project)

### Established Patterns
- None (greenfield project)

### Integration Points
- CLIP embeddings (.npy files) are the primary output consumed by Phase 2 (representation pipelines)
- Ground-truth DAG adjacency matrices consumed by Phase 4 (evaluation) and Phase 6 (visualization)
- Project structure established here constrains all subsequent phases

</code_context>

<specifics>
## Specific Ideas

- Causal3DIdent has a published DAG from von Kugelgen et al. (2021); use it directly
- CUB-200 attribute selection should prioritize attributes where causal direction is unambiguous from biological knowledge
- CLIP RN50 produces 1024-dimensional embeddings; cache format should be (N, 1024) numpy arrays

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope

</deferred>

---

*Phase: 01-data-foundation*
*Context gathered: 2026-03-30*
