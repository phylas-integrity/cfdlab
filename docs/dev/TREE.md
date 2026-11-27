# Repository tree

The layout follows KICKOFF_FULL.md Appendix B. Packages under `src/cfdlab/` exist from Phase 0
with a docstring naming the phase that fills them.

| Path | Contents |
| --- | --- |
| `src/cfdlab/core/` | abstract interfaces (`interfaces.py`) |
| `src/cfdlab/registry/` | explicit immutable tuple of SolverEntry (`entries.py`) and `select()` |
| `src/cfdlab/time/integrate.py` | nested-scan driver with two-level checkpointing |
| `src/cfdlab/testing/` | tolerances, provenance, invariants catalog, strategies, fixtures |
| `src/cfdlab/references/` | reference registry with provenance, tabular data |
| `scripts/` | gate.py, guard_tests.py, regen_golden.py, autorun.sh, vast/ GPU queue |
| `tests/harness/` | harness tests (gate, guard, hooks, provenance, init, docs) |
| `tests/unit/` | unit tests mirroring `src/cfdlab/` |
| `tests/{verification,invariants,validation,ad,regression,perf}/` | tier tests, filled from Phase 1 |
| `packages/cfdlab-foam/` | separate OpenFOAM interop package (Phase 14); cfdlab never imports it |
| `docs/` | Sphinx + MyST-NB site: theory, API, standards, design contracts, decisions |
| `artifacts/gates/` | committed gate results; the rest of `artifacts/` is ignored |
