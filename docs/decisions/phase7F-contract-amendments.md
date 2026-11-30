# Phase 7F contract amendments

## 1. Coupling adjoint solver type and gap fills (2026-11-28, conductor, from step 2, 91aef58)
Section 3.2 types `adjoint_solver` as `lx.AbstractLinearSolver` but calls `.as_lineax()`, which only cfdlab
solvers provide, and section 5 forbids importing `cfdlab.linalg` in coupling. Ruling: `adjoint_solver` accepts
`lx.AbstractLinearSolver | cfdlab.core.interfaces.AbstractLinearSolver`; a cfdlab solver is converted through its
`as_lineax()` (duck-typed, so no `cfdlab.linalg` import). Gap fills accepted: `n_iter` counts accelerator updates
(0 when `x0` passes, `max_iter` when the budget is exhausted); a non-converged exit spends one extra `F` evaluation
under `stop_gradient` for `residual_norm`; `COUPLING_ATOL = 1e-14` per unit interface scale; `omega_max > 0` is
validated. The implicit-gradient test is marked slow (11.2 s loaded); decided at the idle re-time.

## 2. Closed forms step 4 gap fills (2026-11-28, conductor, from d1d6e5c)
Accepted: every `piston_frequencies` physical argument must be positive and `n_roots >= 1`; the measure-zero case
of sqrt(k/m) on a tangent pole is documented as a limitation; all reference values are derived in the tests
(SymPy and 40-digit mpmath), replacing the prototype's printed roots. Four tests marked slow on loaded timings,
decided at the step 23 idle re-time.

## 3. Beam step 6 load reading (2026-11-28, conductor, from b163963)
Section 3.10 leaves the load ambiguous. Ruling: `L` is nodal pressure at the wetted nodes (the nodes with free
deflection: `n_if = n_elements - 1` clamped-clamped, `n_elements` clamped-free), and the structural force is
`f = B L` with moment rows dropped. The exact discrete energy identity is therefore `E^{n+1} - E^n = dt (B L) .
v^{n+1/2}`. Steps 9 to 11 (interface, energy and coupling-stability tests) use `load_matrix()` for B. An unknown
`supports` literal may raise TypeCheckError (hook) or ValueError; the test accepts either for that rule only.

## 4. Potential step 7 (2026-11-28, conductor, from 17edc7e)
Accepted: `solve`, `interface_work` and `added_mass_operator` are `eqx.filter_jit` boundaries (an eager solve
re-traced lineax and cost 85 s); private setup fields. `M_A` is symmetric for evenly spaced wall nodes only
(documented; all structured meshes used qualify). 9 tests marked slow on loaded timings, decided at step 23.

## 5. ALE 1D step 5 (2026-11-28, conductor, from d417010)
Accepted: `linear_solver: lx.AbstractLinearSolver` field (default dense LU; section 3.4 injection);
wrong node shapes rejected by the jaxtyping hook (no separate ValueError); `linear_nodes` annotated `" n_nodes"`;
`ops_per_solve = 40 n_cells` (section 8 C06 convention). The standing-wave order test uses n = 8 to 64 (dense LU
inside `fori_loop` is slow at n = 128); step 8's `dt_independence` case must check this cost (R4). Slow marks
decided at step 23.

## 6. SVK step 17 (2026-11-28, conductor, from 527a08a) -- open item
- Accepted gap fills: `L` is a nodal force at each wet node (plain dot product of section 2.2); dynamic body force
  from `params["body_force"]` (zero when absent); material rule `lambda + mu > 0`; `eqx.filter_jit` on `solve`,
  `static_solve`, `energy`, `predict`.
- Open: the contract's O(dt^3) per-step energy-defect order test was not committed. Two ladders failed (random data
  slope 5.1; smooth data 2.67, local 2.10, 2.97, 2.82). The worker substituted an exact midpoint energy-split
  identity; that identity is kept as an additional test but does not replace the order claim. The order test is
  restored by a debugger session (pre-registered ladder: smooth initial data, dt halving from a stated dt0 until
  local slopes settle, with `ORDER_SLACK`) before `gate.py --check 7F`; if it cannot pass, the O(dt^3) claim is
  withdrawn from the docstring by amendment and reported at the gate. No tolerance changes.
- Pre-registered ladder (debugger session, 2026-11-28, written before any run). Claim tested: per step, not
  accumulated. For a quartic stored energy the midpoint step has `K^{n+1} - K^n = -(u^{n+1} - u^n) . R_int(u^{n+1/2})`
  exactly, so the one-step defect `delta = E^{n+1} - E^n` (no load, no body force) is the midpoint quadrature error
  `W'''(u^{n+1/2})[du, du, du] / 24` with `du = dt v^{n+1/2}`: `O(dt^3)` per step (a fixed-T sum is `O(dt^2)`, which
  is what section 3.11 states). Setup: the test-file cantilever (2 x 1 Q2 cells on `[0, 2] x [0, 1]`, `rho_s = 2`,
  `mu = 1`, `lambda = 2`, left edge clamped; measured `omega_max = 12.8`). Smooth initial data on the free nodes:
  `u^0 = 0.1 (x / 2)^2 (1, 1)`, `v^0 = (x / 2)^2 (1, -1)`. `dt0 = 0.02` (`omega_max dt0 = 0.26`), 4 halvings (5 levels,
  0.02 to 0.00125), Newton `rtol = atol = 1e-13` of the test file. Expected per-step order 3 by
  `assert_convergence_order` (`ORDER_SLACK`, monotone), `reference_abs = E^0 + E^1`, `n_ops_hint = N_OPS_RES`.
  Diagnostic run alongside: `delta` against the closed form `W'''[du, du, du] / 24` (by nested `jax.jvp`) and the
  final Newton residual, to separate solver/round-off pollution from the truncation term.
- Result (same session, 1 debug cycle): PASS. Defects 3.746e-6, 4.847e-7, 6.157e-8, 7.755e-9, 9.730e-10 (E^0 =
  0.8187); fitted order 2.979, local 2.950, 2.977, 2.989, 2.995, monotone; all 5 levels above the plateau floor.
  The defect matches `W'''[du, du, du] / 24` to relative 1e-11 to 1.7e-7, and the final Newton residual is below
  1.6e-18, so neither the solver nor round-off pollutes it. Diagnosis of the earlier ladders: `dt0 = 0.05` gave
  `omega_max dt0 = 0.64`, and random data excite the top modes, so those levels were pre-asymptotic (slope 5.1 and
  the 2.10 first local slope). Committed as `test_energy_defect_order_per_step` (slow, 132 s on the loaded laptop).
  The section 3.11 claim stands unchanged. The docstring now states `O(dt^3)` per step and `O(dt^2)` over a fixed
  time.

## 7. Steps 8 and 12 (2026-11-30, conductor)
- Step 8 (03aa3a7): `fsi.stepping` imports `ale1d`, `rigid`, `closed_forms` and `cfdlab.linalg.dense` for the row's
  smoke case (section 5 lists base and coupling only; accepted for the smoke case builder). Private `eqx.filter_jit`
  boundary inside `step_with_coupling`. The fixed-point map carries model, states, dt and params through `params`,
  so state gradients use the implicit adjoint. Sweeps: Taylor `vjp_implicit` ratio 17.84, p0 0.981, p1 2.007;
  dot-product defect 1.24e-14 (tol 3.94e-8). Generated `dt_independence` order 1.995.
- The generated `fsi` `dt_independence` case took 48.1 s loaded against the 10 s per-case rule, and generated cases
  may not be marked slow. Ruling: the smoke case is reduced (fewer cells and steps, same claims) by a follow-up
  commit that measures the new case; the reduced parameters are recorded here before the run, and the idle re-time
  decides. R4's "mark slow" does not apply to generated cases.
- Step 12 (511aff9, 628b44e): `step` and `__call__` are `eqx.filter_jit`; GMRES on the system scaled by mean |phi|
  (atol 1e-15 mean |phi|, tolerance floor 10 eps, max_steps 64); `negative_control=False` keyword on
  `ALETransport2D`; two shape ValueError cases dropped as hook-enforced. 10 ale2d cases marked slow (commit message
  says 9).
- FSI smoke reduction, parameters fixed before the run (2026-11-30, worker p7fB1): `n = 8` cells (was 16),
  `dt = 0.5 h / c = 1/16` (was 1/32), 4 steps (was 8); `eps = 1e-6`, `IQNILS(0.5, 4)`, DenseLU and the coupling
  tolerances unchanged. Why the claims hold: the final time `T = 4 dt = 0.25` and the acoustic CFL `c dt / h = 0.5`
  are unchanged, so the run covers the same physical interval at the same ratio of `dt` to the fastest grid mode;
  the initial state is still the sampled first piston mode (smooth, `omega dt` about 0.15 at the coarsest level),
  so `dt_independence` still measures the temporal order 2 of the coupled implicit midpoint on a fixed grid (the
  spatial resolution does not enter the dt-differences). Doubling `dt` raises the dt-differences by about 4x at
  every level and halves `n_ops_hint`, so the levels above the round-off floor do not decrease. The 5 levels run
  4 to 64 steps (124 steps total, was 248) on a 16-unknown fluid system (was 32). The Phase 11 Taylor and
  dot-product sweeps use the same row and the same smoke case; their claims (slopes 1 and 2, defect at round-off)
  do not depend on `n` or the step count.

## 8. C06 2D DGCL round-off scale (2026-11-30, conductor, from step 15)
The 2D DGCL area defect is formed by the shoelace formula, whose operands are node coordinates of size about 1, not
the cell areas (about 4e-3 at 16 x 16). Under the tolerance policy (scale is the size of the operands, as in
Phase 10 amendment 8) the round-off scale is the maximum coordinate magnitude, with `n_ops = 16`; the contract's
`scale = max A` was below the prototype's own measured defect (2.2e-16 at area scale 4.9e-3). Measured: 2.46e-16
(harmonic) and 2.19e-16 (prescribed) against 1.78e-14; the negative control (2.55e-6) still fails. Uniform-phi
checks use `n_ops = 320` (contract silent). The harmonic case moves boundaries in x only, so cell areas change
linearly and old-time geometry is also exact there: it cannot detect the negative-control bug. The prescribed case
is the discriminating one; the harmonic case is kept as a consistency check and documented as such.

## 9. Step 11 (C05) interpretation and a coupling defect (2026-11-30, conductor, from 9a45207)
- "Random load normal(key(0))" is read as a random beam displacement `u^n ~ normal(key(0))` at rest, so `r_0` is the
  response to that elastic load (the beam has no separate load input).
- Defect found in `fsi/coupling.py`: once the iterate overflows to inf, the exit test `inf <= atol + rtol inf`
  passes and `solve_interface` reports `converged=True` with residual inf (probe: Gauss-Seidel, max_iter 200, r 0.1
  and 0.01). C05 caps Gauss-Seidel at K = 30 and is unaffected. Fix: the exit test also requires a finite residual
  and iterate; a non-finite iterate ends the loop with `converged=False`. Fixed test-first in a follow-up commit.
