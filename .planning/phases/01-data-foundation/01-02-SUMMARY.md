---
phase: 01-data-foundation
plan: 02
status: complete
completed: "2026-04-02T14:45:00Z"
duration: "~45 min active (code was pre-written; this session handled downloads + extraction)"
---

# Plan 01-02 Summary: CLIP RN50 Embedding Extraction

## What was built

CLIP RN50 embedding extraction pipeline producing cached `.npy` files for both datasets.

### Artifacts

| File | Purpose |
|------|---------|
| `src/data/embeddings.py` | `extract_clip_embeddings()` with batching, caching, auto device detection |
| `scripts/extract_embeddings.py` | CLI with `--dataset`, `--device`, `--batch-size` flags |
| `tests/test_embeddings.py` | 7 tests covering dimension, dtype, caching, roundtrip |
| `data/embeddings/causal3dident_clip_rn50.npy` | (252000, 1024) float32 — loads in 0.2s |
| `data/embeddings/cub200_clip_rn50.npy` | (11788, 1024) float32 — loads in 0.02s |

### Key details

- **Model**: CLIP RN50 via `open_clip_torch`, `pretrained="openai"`
- **Causal3DIdent**: 252,000 images (7 classes x 36,000), not 250,000 as originally estimated. All extracted successfully in ~20 min on GPU.
- **CUB-200**: 11,788 images across 200 species. Extracted in ~84s.
- **Caching**: `extract_clip_embeddings` skips re-extraction if output file exists.
- **Load times**: Both well under 5s requirement (0.2s and 0.02s).

### Commits

- `c3720d9` — Code implementation (src/data/embeddings.py, scripts/, tests/)
- Data files are gitignored (data/ directory)

## Verification

- All 23 tests pass (`python -m pytest tests/ -v`)
- Shapes verified: (252000, 1024) and (11788, 1024)
- Load times verified: <5s for both
- Human-verify checkpoint: passed

## Notes

- Causal3DIdent has 252k images, not 250k — 7 classes x 36k each. This is correct per the Zenodo dataset; the 250k figure was approximate.
- Zenodo download was slow (~3 MB/s average) with frequent stalls. Used `curl -C -` for reliable resuming.
- CUB-200 downloaded from Caltech servers at full speed.
