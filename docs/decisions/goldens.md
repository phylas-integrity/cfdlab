# Golden file changes

Goldens under `tests/regression/_golden/` change only through
`uv run python scripts/regen_golden.py <node id> --reason "<physics or numerics change>"`, which
appends an entry here with per-key max absolute and relative changes, the reason, the git SHA
and the date. The verifier approves each entry in the next gate review.

No goldens exist yet (Phase 0).

## 2026-11-24 tests/regression/test_double_mach.py::test_double_mach_golden_compressible
- Reason: Phase 04: first DMR golden
- Git SHA before regeneration: 62d4b0b80109c209112a3688f3a569050be2d834
- Verifier approval: APPROVED (Phase 04 gate review, 2026-11-26: created by regen_golden.py in c087833; ndarrays_regression per Phase 04 amendment 18; reran without a golden write)
- `tests/regression/_golden/test_double_mach/fields.npz`
  - energy: max_abs=nan max_rel=nan
  - mass: max_abs=nan max_rel=nan
  - min_p: max_abs=nan max_rel=nan
  - min_rho: max_abs=nan max_rel=nan
  - momentum_x: max_abs=nan max_rel=nan
  - momentum_y: max_abs=nan max_rel=nan
  - rho_blocks: max_abs=nan max_rel=nan

