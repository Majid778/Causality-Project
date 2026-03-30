---
phase: 01-data-foundation
plan: 01
subsystem: data
tags: [numpy, networkx, yaml, pytest, causal3dident, cub200, dag]

requires:
  - phase: none
    provides: "Greenfield project"
provides:
  - "Project skeleton with flat modular layout (src/data, src/representations, etc.)"
  - "Ground-truth DAG adjacency matrices for Causal3DIdent (10x10) and CUB-200 (10x10)"
  - "Dataset download functions for both Causal3DIdent and CUB-200-2011"
  - "CUB-200 expert subgraph attribute extraction from 312 binary attributes to 10 groups"
  - "YAML configuration system with dataset URLs and embedding parameters"
affects: [01-02, 02-representation-pipelines, 04-evaluation-framework, 06-visualization-report]

tech-stack:
  added: [numpy, networkx, pyyaml, tqdm, pytest]
  patterns: [download-and-verify, dag-as-adjacency-matrix, yaml-config]

key-files:
  created:
    - src/data/ground_truth.py
    - src/data/causal3dident.py
    - src/data/cub200.py
    - scripts/download_datasets.py
    - configs/default.yaml
    - configs/paths.yaml
    - tests/test_ground_truth.py
    - tests/test_data.py
    - tests/conftest.py
    - pyproject.toml
    - requirements.txt
  modified: []

key-decisions:
  - "Causal3DIdent 10x10 DAG: intra-factor dimensions have no causal edges (co-determined, not causally related)"
  - "Causal3DIdent inter-factor edges: spotlight->object position (4 edges), spotlight/bg hue->object hue (2 edges), total 6"
  - "CUB-200 expert subgraph: 10 attribute groups mapped to CUB attribute prefixes via averaging for continuous values"

patterns-established:
  - "DAG as numpy adjacency matrix: adj[i,j]=1 means i causes j, paired with variable name list"
  - "Download-and-verify: check file count before re-downloading"
  - "YAML config: configs/default.yaml as single source of truth for dataset URLs and parameters"
  - "Test fixtures in conftest.py: project_root, data_dir, small_adj_matrix, dummy_embeddings"

requirements-completed: [DATA-01, DATA-02, DATA-03]

duration: 4min
completed: 2026-03-30
---

# Phase 1 Plan 01: Project Skeleton, Dataset Downloaders, and Ground-Truth DAGs Summary

**Flat modular project structure with Causal3DIdent and CUB-200 download scripts, two 10x10 ground-truth DAG adjacency matrices (6 edges from von Kugelgen et al. 2021, 11 literature-cited edges for CUB-200), and passing test suite**

## Performance

- **Duration:** 4 min
- **Started:** 2026-03-30T14:34:52Z
- **Completed:** 2026-03-30T14:39:20Z
- **Tasks:** 3
- **Files modified:** 17

## Accomplishments
- Project skeleton per D-06 flat modular layout with all src/ subdirectories, configs, and test scaffolding
- Ground-truth DAGs validated as acyclic via networkx: Causal3DIdent (6 inter-factor edges, 4 independent roots) and CUB-200 (11 ornithologically cited edges)
- Dataset download and loading modules for both Causal3DIdent (250k images from Zenodo) and CUB-200 (12k images from Caltech) with progress bars, skip-if-exists logic, and batch iteration
- CUB-200 expert subgraph attribute extraction: maps 312 binary attributes to 10 continuous group scores via prefix matching

## Task Commits

Each task was committed atomically:

1. **Task 1: Create project skeleton, configs, and test scaffolding** - `747fe1c` (feat)
2. **Task 2: Define ground-truth DAG adjacency matrices (TDD)** - `3662cda` (test: RED), `65f9580` (feat: GREEN)
3. **Task 3: Create dataset download scripts and data loaders** - `78eb5ed` (feat)

## Files Created/Modified
- `pyproject.toml` - Project metadata, pytest config with pythonpath=["."]
- `requirements.txt` - Pinned torch, open-clip-torch, numpy, networkx, pytest
- `.gitignore` - Excludes data/raw/, data/embeddings/, data/results/, *.npy
- `README.md` - Setup instructions and directory structure
- `configs/default.yaml` - Dataset URLs, embedding params (RN50, 1024-dim, batch 256)
- `configs/paths.yaml` - Local path overrides
- `src/__init__.py` - Package docstring
- `src/data/__init__.py` - Exports all data functions
- `src/data/ground_truth.py` - CAUSAL3D_VARIABLES, CUB200_VARIABLES, DAG builders, citation dict
- `src/data/causal3dident.py` - download, load, batch iterator for Causal3DIdent
- `src/data/cub200.py` - download, load, attributes, expert subgraph extraction for CUB-200
- `scripts/download_datasets.py` - CLI with --dataset {causal3dident, cub200, all}
- `tests/conftest.py` - Shared fixtures (project_root, data_dir, small_adj_matrix, dummy_embeddings)
- `tests/test_ground_truth.py` - 9 tests for DAG shape, acyclicity, edges, variable names, citations
- `tests/test_data.py` - 7 tests for data loading (5 unit, 2 integration-skipped)

## Decisions Made
- Causal3DIdent 10x10 DAG treats intra-factor dimensions as non-causal: obj_x/obj_y/obj_z share parents but have no edges between them, because the generative process co-determines them from the same latent factor
- Six inter-factor edges follow von Kugelgen et al. 2021: spotlight position influences object position (4 edges), spotlight hue and background hue influence object hue (2 edges)
- CUB-200 attribute groups averaged from binary attributes using prefix matching (e.g., all "has_size_*" attributes average to the "size" node value), producing continuous [0,1] scores for causal discovery

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 3 - Blocking] Added scripts/__init__.py for importability**
- **Found during:** Task 3
- **Issue:** scripts/download_datasets.py could not be imported in tests without an __init__.py
- **Fix:** Created scripts/__init__.py (empty)
- **Files modified:** scripts/__init__.py
- **Verification:** test_download_script_importable passes

---

**Total deviations:** 1 auto-fixed (1 blocking)
**Impact on plan:** Necessary for test importability. No scope creep.

## Known Stubs

None. All functions are fully implemented and wired. Download functions require network access and actual execution, which is expected and handled by skip-if-not-available test markers.

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- Project structure complete; all src/ subdirectories ready for Phase 2 representation pipelines
- Ground-truth DAGs available for Phase 4 evaluation (SHD computation)
- Dataset download scripts ready; actual download should be run before Phase 1 Plan 02 (CLIP embedding extraction)
- configs/default.yaml contains all parameters needed for embedding extraction (RN50, batch_size 256, embedding_dim 1024)

## Self-Check: PASSED

All 10 key files verified present on disk. All 4 commit hashes verified in git log.

---
*Phase: 01-data-foundation*
*Completed: 2026-03-30*
