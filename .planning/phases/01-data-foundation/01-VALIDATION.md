---
phase: 1
slug: data-foundation
status: draft
nyquist_compliant: false
wave_0_complete: false
created: 2026-03-30
---

# Phase 1 — Validation Strategy

> Per-phase validation contract for feedback sampling during execution.

---

## Test Infrastructure

| Property | Value |
|----------|-------|
| **Framework** | pytest 8.x |
| **Config file** | none — Wave 0 installs |
| **Quick run command** | `pytest tests/ -x -q` |
| **Full suite command** | `pytest tests/ -v` |
| **Estimated runtime** | ~30 seconds |

---

## Sampling Rate

- **After every task commit:** Run `pytest tests/ -x -q`
- **After every plan wave:** Run `pytest tests/ -v`
- **Before `/gsd:verify-work`:** Full suite must be green
- **Max feedback latency:** 30 seconds

---

## Per-Task Verification Map

| Task ID | Plan | Wave | Requirement | Test Type | Automated Command | File Exists | Status |
|---------|------|------|-------------|-----------|-------------------|-------------|--------|
| 1-01-01 | 01 | 1 | DATA-01 | integration | `pytest tests/test_data.py::test_causal3dident_loadable -v` | ❌ W0 | ⬜ pending |
| 1-01-02 | 01 | 1 | DATA-02 | integration | `pytest tests/test_data.py::test_cub200_loadable -v` | ❌ W0 | ⬜ pending |
| 1-01-03 | 01 | 1 | DATA-03 | unit | `pytest tests/test_data.py::test_ground_truth_dags -v` | ❌ W0 | ⬜ pending |
| 1-02-01 | 02 | 2 | DATA-04 | integration | `pytest tests/test_embeddings.py::test_clip_extraction -v` | ❌ W0 | ⬜ pending |
| 1-02-02 | 02 | 2 | DATA-05 | integration | `pytest tests/test_embeddings.py::test_embeddings_cached -v` | ❌ W0 | ⬜ pending |

*Status: ⬜ pending · ✅ green · ❌ red · ⚠️ flaky*

---

## Wave 0 Requirements

- [ ] `tests/test_data.py` — stubs for DATA-01, DATA-02, DATA-03
- [ ] `tests/test_embeddings.py` — stubs for DATA-04, DATA-05
- [ ] `tests/conftest.py` — shared fixtures (paths, small test data)
- [ ] `pip install pytest` — if no framework detected

*Note: Integration tests require actual datasets. Unit tests for DAG structure can run without downloads.*

---

## Manual-Only Verifications

| Behavior | Requirement | Why Manual | Test Instructions |
|----------|-------------|------------|-------------------|
| Dataset downloads complete | DATA-01, DATA-02 | Network-dependent, large files | Verify data/raw/ contains expected directories and file counts |
| Embedding load time < 5s | DATA-04, DATA-05 | Performance benchmark | Time `np.load()` call on cached embeddings |

---

## Validation Sign-Off

- [ ] All tasks have `<automated>` verify or Wave 0 dependencies
- [ ] Sampling continuity: no 3 consecutive tasks without automated verify
- [ ] Wave 0 covers all MISSING references
- [ ] No watch-mode flags
- [ ] Feedback latency < 30s
- [ ] `nyquist_compliant: true` set in frontmatter

**Approval:** pending
