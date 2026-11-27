# Phase 01 contract amendments

Deviations from docs/design/phase-01.md accepted by the conductor during the build. The Phase 01
gate verifier reviews each one.

## 2026-11-17 Step 10 (bc/ghost)

1. Ghost-closure polynomial-exactness scale. The contract's `scale = sum|c_k| max|u|` is quadratic
   in the coefficients, so small Hypothesis draws fell below round-off (p=6: defect 9.10e-15 vs
   tolerance 8.98e-15 at scale 1.16). The test uses the summed term magnitudes
   `max over walls and ghosts of sum_i |w_i||v_i|` with weights from an independent NumPy Vandermonde
   solve, `n_ops = p + 1` unchanged. This is the standard dot-product bound (Higham 2002, eq. 3.5) and
   matches how the contract scales the wall-flux tests. Measured: worst example at 0.22 of tolerance.
2. Convective-outflow order test. The contract's levels 16..128 with a 2 pi wavenumber are
   pre-asymptotic (observed 5.11 for p=6 and 3.47 for p=4, outside the 0.15 band). The test uses
   `sin(3 (x - c t))` on levels 32..256: observed 1.98, 3.96, 5.93 for p = 2, 4, 6, finest errors
   2.9e-4, 3.7e-8, 4.6e-12. The tolerance band is unchanged.
3. `BoundaryData` alias. bc/ghost.py first defined it as `Callable[..., Any]` and bc/weak.py held a
   private copy of the contract form. Both now use the contract form, defined once in bc/ghost.py
   (pyright 0 errors, tests/unit/bc 126 passed).
4. `GhostBC.pad` wrapped a `Periodic` side on a `StaggeredGrid` axis without checking
   `grid.periodic[d]`. Fixed in step 14 (merge 07b7268): it raises ValueError ("cannot wrap"), with a
   test in tests/unit/bc/test_bc_ghost.py.

## 2026-11-18 Step 22 (testing/invariants free_stream)

5. `cfdlab.testing.fixtures.RK4` annotations changed from `Float[Array, " n"]` to
   `Float[Array, "*shape"]`. The jaxtyping/beartype hook rejected the (16, 12, 1) state of the new
   `StretchedAdvection` harness model. The RK4 arithmetic is unchanged and remains elementwise.
6. The step 22 branch commit message has no magnitudes. Measured: the free_stream defect of the
   `StretchedAdvection` smoke case is 0.0 (reference max|s| = 1.0, tolerance
   roundoff_atol(1280, 1.0, float64) = 1.42e-12).

## 2026-11-18 Step 18 (2D MMS)

7. None: the manufactured solution, levels 16/24/32/48, and the closures are as in contract section
   10 P01-C09 (observed 2.011 and 3.971).

## 2026-11-18 Final review fixes

8. free_stream uniform-state convention (fixes D, 345b914). Contract section 9 averages a raw array
   of ndim >= 2 over all but its last axis. A bare 2D array cannot be told apart from an
   (nx, ncomp) state, so it now raises ValueError ("component axis"). Field leaves and arrays with
   ndim <= 1 or ndim >= 3 are accepted. This is stricter than the contract and is recorded in
   docs/decisions/invariants.md.
9. free_stream scope (fixes D). With the paired-antisymmetric stencil a uniform state is preserved
   bitwise for any Jacobian, so the check verifies uniform-state preservation, not the discrete
   GCL (that is P04-C03 and P7F-C06). A metric-dependent negative control
   (InconsistentMetricAdvection, not in HARNESS_ENTRIES) now fails it, as it should.
10. Derivative accepts any ghost-kind boundary condition that exposes `rules` (fixes C, 4f655e3), so
    the corner-NaN test uses a delegating AbstractBoundaryCondition instead of subclassing the
    final GhostBC.

## 2026-11-18 Gate review 1 findings

11. Item 2 is completed: `test_convective_outflow_rate_order` now uses the contract's
    `reference_abs = sum|w| max|u| / h_finest` with the staggered first-derivative weights (it had used
    an undeclared K c = 2.4). Measured: p=2 1.981, p=4 3.957 (4 levels each); p=6 drops n=256
    (4.63e-12 below the floor 7.06e-11) and fits 5.901 on 3 levels (local 5.858, 5.943).
12. Gate review 2 (blocking): `test_solve_residual_small` covered only 2D ND at the first three levels, so six
    2D order fits (DD, DN) and the finest 2D levels had no residual check, contrary to contract section 10
    P01-C04 ("logs max |R(u_h)| per level"). The residual is now asserted at every level inside the shared
    order-test helper for all 18 cases: 81 residual records (39 in 2D), all ok, worst 2D ratio
    4.33e-13 / 8.82e-10. test_solve_residual_small is unchanged.
