# Phase 07 contract amendments

## 2026-11-23 Step 0 and wave A: conductor rulings

1. `delaunay_box_mesh(n_boundary, ...)`: each side owns `n_boundary` boundary points (spacing 1/n_boundary, so
   4 n_boundary boundary points, corners counted once); this is the reading that gives the contract's 50 cells and
   h_0 = 0.38121 for (6, 14, 3), refining to 200, 800, 3200, 12800 cells.
2. The refinement test computes cell areas in NumPy instead of calling Phase 01 `measure` and `check_simplex_mesh` in
   the loop (about 2.7 s per call pushed it past 10 s); child area = parent / 4 (worst 1.36e-18, tolerance
   3.05e-18) and h halving are still asserted.
3. Wave B API choices where the contract is silent: `SparsePattern(rows, cols, free, shape, *, symmetric=False,
   free_cols=None)` with jax index arrays (`symmetric` is declared by the caller: structural symmetry does not imply
   symmetric values); `DofMap` carries private `_facet_cell`, `_facet_local` arrays so `boundary_facets()` can be
   computed; `StokesExact` carries static `problem`, `eta_ratio`, `x_jump`, `contrast` and `derivation` (mpmath
   `fields_mp`, `viscosity_mp`, `term_magnitudes_mp`, `ode`) for the 40-digit test; the residual test is named
   `test_momentum_residual` (section 9 name). `test_matches_dense` and `test_batched_transforms_raise` use a
   test-local P1 stand-in assembly (kappa = 1 + c x y, skew 0.05 sign(col - row)) because forms land at step 8; the
   dense-comparison scale is therefore 11.3 instead of 12.6. SuperLU overview (doi:10.1145/1089014.1089017) is cited.
4. Wave C choices: `DGMesh1D(elements, order, lower, upper)` and `DGTriangleMesh(shape, order, lower, upper)` (as
   Phase 06 `SEMMesh`); dg/reference2d.py imports sem.gll (edge nodes are the Phase 06 GLL points exactly); periodic
   partner faces are matched by shifting the partner face by the period vector that maps its midpoint onto this
   face's midpoint (plain modulo-period matching fails for a shape entry of 1), and tests assert partner faces run in
   opposite directions; DG triangle face f is the edge from vertex f to f + 1 (counterclockwise; differs from the
   Phase 01 opposite-vertex facet numbering); a `"cell"` location (cell areas, centroids) is added to
   `FunctionSpace.measure` and the DG meshes; `ReferenceInterval.M` is built as V^-T V^-1 and symmetrized. cond(V) for
   p = 1..8: 2.00, 4.15, 5.90, 6.78, 7.83, 9.73, 11.33, 13.97 (orders above 8 raise).
5. Wave D. (a) Section 3.15 limiter slope defect: for p = 1 the 2-point GLL rule does not integrate u r exactly, so
   `c_1 = 3 (2/h) sum_j w_j r_j u_j` is 3 times too large (nodal (0, 1) gives 3/h, true slope 1/h); the limiter uses
   the exact Legendre mode-1 slope `(3/h) r^T M u` (identical for p >= 2); every contract measurement reproduces.
   (b) P07-C02 `test_stiffness_symmetric`: "max|K| 3.9 to 23.3" in the contract is the lam_max range; max|K| is 2.68 to
   13.5. (c) `ReferenceInterval.mean_weights` equal the GLL weights / 2 only to round-off, so M = 0 flags constant cells
   on round-off (values unchanged to round-off). (d) API: `MassForm`, `DiffusionForm`, `ViscousForm` take one space
   (trial = test); `DivergenceForm(trial, test)`; `LoadForm(space)(params)`; a private `_symmetric` ClassVar sets
   `pattern(...).symmetric`; `DirichletConstraint` keeps a private `_free`; coefficients `c`, `kappa` default to 1,
   `eta`, `f` are required (KeyError); ValueError for `ViscousForm` / `free_slip_dofs` with components != 2 and
   `DivergenceForm` unless trial has 2 components and test 1; walls are detected within 64 eps max(1, |bound|).
6. Wave E. (a) `discrete_inf_sup(..., c=None)`: an optional C block so the PSPG inf-sup row (B A^-1 B^T + C, step 14)
   is expressible; it returns the `n_eigs` smallest eigenvalues and the zero count (threshold 1e3 n_p eps lam_max);
   step 14 passes `n_eigs = n_p` to get lam_max as its scale. (b) PSPG tau_K = delta h_K^2 / eta_K with eta_K the cell
   mean of `params["eta"]` (the contract's undefined nu; equal for unit viscosity). (c) `NitscheDirichlet` raises
   ValueError for kappa <= 0 and for vector spaces (scalar only); Stokes walls are homogeneous; the problem classes
   keep private `_constraint`, `_pattern` / `_system` so the sparsity pattern is concrete under jit; `blocks(params)`
   ignores params (forms read coefficients at apply time). Runtime: many fem unit tests measured 10-22 s under load
   (only test_pspg_velocity_order, 47 s, marked slow); re-timed on an idle machine before the Phase 07 gate.
7. Wave F. (a) `NitscheDirichlet.kappa` is a static constant while `PoissonProblem` reads `params["kappa"]` as a
   callable, so Nitsche mode is consistent only where kappa equals the Nitsche constant on the boundary. Conductor
   ruling: no silent inconsistency; `PoissonProblem` in Nitsche mode raises ValueError when `params["kappa"]` is
   supplied (the default kappa = 1 is the only accepted case), with a unit test (wave G step, first commit). Every
   contract Nitsche case uses kappa = 1. (b) 1D `jump_dissipation` computes sum_faces [u](F - a{u}) (no theta field),
   equal to -(theta |a|/2) sum [u]^2 for Rusanov and central (tested); TypeError for laws other than LinearAdvection.
   (c) dg/operators.py imports dg.reference1d (1D GLL face mass). (d) `PoissonProblem` keeps private
   `_constraint`, `_pattern`, `_nitsche`, `_element_matrices`. (e) fem unit tests measured 10-12 s under load are
   re-timed on an idle machine before the gate (amendment 6).
8. Supersedes the ruling in item 7(a). A guard rejecting `params["kappa"]` in Nitsche mode would break the existing
   `test_check_grads_residual[nitsche]` and `test_check_grads_solve[nitsche]` (they differentiate through a variable
   kappa) and removing kappa from them would weaken coverage. Ruling: implement Nitsche with variable kappa
   consistently instead: the Nitsche boundary terms (penalty gamma kappa p^2 / h and the consistency terms
   -int kappa grad u . n v and its symmetric counterpart) evaluate `params["kappa"]` at the boundary quadrature
   points (the static `NitscheDirichlet.kappa` becomes the default when params carries no kappa). New test: an exact
   V_h field with variable kappa is reproduced to round-off in Nitsche mode. The existing tests stay unchanged.
9. Step 14/15 rulings. (a) P07-C05: PSPG lam_max is 9.42 to 9.60 (the C block adds to the spectrum), not the
   contract's 0.993 to 1.000 (that range is the Taylor-Hood Schur complement); the zero-eigenvalue tolerance uses the
   measured lam_max. (b) P07-C03 runtime rule: under a 3-agent load the fast cases measured P1 structured 12.4 s,
   P2 structured 12.5 s, P1 unstructured 11.8 s (P2 unstructured 9.7 s; file 56.6 s). Loaded timings have been
   1.5-2x the idle ones in Phases 03 and 05, so the step is committed as measured and the conductor re-times it on an
   idle machine before the Phase 07 gate; if a case still exceeds 10 s there, its finest level is marked slow (the
   contract's stop-and-mark rule), recorded here.
10. P07-C04 boundary-layer test: worst ratio 0.0043 (n = 16, kappa = 1e-2) against the contract's stated maximum 0.0018
    (factor 2.4, just past the factor-2 reproduction rule); the absolute errors (6.7e-16 to 3.7e-15) are inside the
    contract's range and only the error/scale pairing per case differs; accepted as measured. P07-C03 durations under
    load: fast 12.4 / 12.5 / 11.8 / 9.7 s (file 56.6 s), slow 159.9 s total; idle re-time before the gate (item 9).
11. Step 18 (open question 6 ruling, `test_navier_stokes.py::test_solve_exact_linear_solution`). (a) Stopping form:
    the extra-step form. `NewtonSolver` (rtol 1e-12, atol 1e-14, max_steps 20, optimistix Cauchy test,
    `ImplicitAdjoint`) converged in 5 steps; `solve` then takes one further Newton step (update max 3.7e-15, not
    exactly zero). Measured (nu = 1e-1, 200 cells): free residual 1.28e-16 (scale 0.162, tol 2.16e-15); forward error
    2.53e-15 against the bound 9.78e-11 (`max|(u, p)|` 1.30, `s_fwd = ||J^-1||_inf max_i scale_i` 1.81e3,
    `2 max_row_nnz` 48). (b) Defect: Phase 02 `NewtonSolver.linear_solver` admits only DenseLU, GMRES, BiCGStab and
    `SparseDirect` stores fixed CSR values, so `SparseDirect` cannot be optimistix's inner Newton solver. Choice:
    the Newton iterations use the nonlinear solver's own `DenseLU`; the injected `linear` solves the extra step, and
    a `SparseDirect` is re-valued with the Jacobian's CSR values at the iterate (element Jacobians by `jax.jacfwd`
    on the private nonsymmetric `_pattern`); `StokesSolution.solve` is that step's `LinearSolution`. Dirichlet
    velocity on the whole boundary from `params["g"]` (default 0), pressure dof 0 pinned, zero-mean output.
    (c) Consistency scale: the summed per-quadrature-point term magnitudes carry the cell area, 6.6e-4 to 4.7e-3,
    not the contract's ">= 1"; residuals 1.19e-17 (nu 1e-1) and 1.75e-17 (nu 1e-4) against 2.81e-17 and 6.27e-17
    (ratios 0.42, 0.28). (d) `test_solve_exact_linear_solution` measured 33 s under load: marked slow.
12. Step 25/27. (a) Section 4 claim "no limiter flag fires during either limited smoke run" is false for Burgers: a flag
    fires at step 25 of 32 (stages 1 and 3, one cell each) because u'' grows like (1 - t u0')^-3, so M = sup|u0''|
    stops bounding it before T = 0.48; Euler stays unflagged (limited equals plain SSPRK3 bitwise). The Burgers smoke
    case keeps the flag (cell means preserved: conservation holds, totals differ by 3.3e-16) and its test asserts the
    flag fires. Ruling for step 26: the Burgers AD Taylor test must show the limiter is inactive along its whole
    perturbation sequence; if it is not, that test runs to a final time before the first flag (stated and measured),
    because a limiter switch is not differentiable. (b) 2D `max_stable_dt = 2 / (|beta| max Fscale (2p + 1))`, which
    reduces to the 1D bound h / (max|lambda| (2p + 1)); "cfl" read as CFL number 1. (c) Conservation tolerances from
    the ops_per_step formula: Euler 8.1e-11, 2D 2.3e-10 (contract text 2.7e-11, 3.4e-10). (d) API: `row_law` / `row_flux`
    ClassVars, a `limiter` field on the TVB models, one `make_*` factory and smoke case per row, `dg_objective`,
    `unrolled_objective`, `SMOKE_TVB_M`, `DG_MODELS`. (e) Budget: +8.2 s for the 7 new generated cases on a loaded
    machine (14 processes), each at most 3.33 s cold alone; idle re-time before the gate.
13. Idle re-time before the Phase 07 gate (amendments 6, 7(e), 9, 10, 12(e); method as Phase 05 amendment 25, main at
    de942e5, no agent running). Fast tier wall s, spread: tests/unit/fem 308.4 / 306.4 / 305.5 (1.0 %; load 10/19,
    18/33, 22/9), 420 passed, largest files test_nitsche 54.4 s and test_stokes_unit 49.0 s, no test over 8 s (the
    10-22 s loaded measurements of amendments 6 and 7(e) were load); tests/verification/fem 37.1 / 37.8 / 37.0 (2.4 %),
    P07-C03 cases P1 structured 3.4 s, P2 structured 3.4 s, P1 unstructured 3.3 s (amendment 9's 12.4 / 12.5 / 11.8 s
    were load; no level is marked slow), test_supg 19.4 s, test_poisson_order 12.7 s; tests/unit/dg 70.3 / 70.8 /
    71.7 (1.9 %), largest file test_operators 16.7 s; tests/verification/dg 22.9 / 22.6 / 23.6 (4.6 %). Generated
    invariants (amendment 12(e)): the 7 DG cases total 3.3 s (dg1d 2.35 s, dg2d 0.94 s) against the +15 s allowance,
    each under 10 s.
