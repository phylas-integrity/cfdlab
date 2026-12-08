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

## 10. Step 9 (C01) gap fills (2026-11-30, conductor, from 24ae1c4)
Channel "random load" is an external wall pressure `normal(key(0))` through a test-local fluid wrapper; the channel
monolithic system is solved on the beam's free dofs with `load_matrix()` (rotations kept); the piston monolithic
system is solved by repeating the joint (2n+2) solve with the mesh updated until X is stationary (3 solves);
momentum change equals dt L with spring and stiffness forces included. The file takes 108 to 116 s loaded; two
cases marked slow; decided at step 23.

## 11. Step 18 (C10) (2026-11-30, conductor, from d8bfa3a)
`assert_roundoff` with the condition number folded into the scale replaces `assert_array_roundoff` (which takes its
scale from the reference and cannot carry kappa); the test builds the joint midpoint residual itself and solves it
by dense Newton (the C01 monolithic helper is test-local, not on main). Coupled-step Taylor p1 2.000; implicit vs
monolithic gradient defect 1.11e-16 (tol 4.85e-11).
## 12. Step 14 R1 ring added-mass debug (2026-11-30, debugger p7fD1)
Human ruling: at most 3 debug cycles; the R1 bound (geometry `c = 1/2`, time lag `omega dt / 2 + (omega dt)^2 / 12`,
Stokes layer at `beta = 1e4`, `A / R`) and the Phase 05 `RETRACTION_OVER_H = 0.42` stay unchanged. Before the
cycles: error 0.4736 / 0.2130 against bounds 0.3358 / 0.1982 at `D / h = 16 / 32`; fitted `M / m_a` 1.469 / 1.210.
Rule for every cycle (fixed here): a cycle runs `D / h = 16` first; it passes only if the error is within the
unchanged bound at both `D / h = 16` and `32`, so `D / h = 32` runs only after a pass at 16.
- Pre-cycle diagnostic (no change; debugger scratch script, not committed, `D / h = 16`, `t = T / 4`, peak body velocity `U`):
  on `theta = 0` the fluid `u_r / U` inside the cylinder is 0.83 to 0.97 and 1.07 at `r = R` (rigid: 1); on
  `theta = 90 deg` the inner `u_theta / U` is -1.71 / -1.66 at `r - R = -1.5 h / -0.5 h` (rigid: -1), and the
  fluid outside the ring moves (`u_theta / U = -0.20`). A potential fit `u_r = a - b / r^2` over the 5 annulus
  points at least `2 h` from both marker circles gives effective walls `R_e - R = +0.60 h` and `R_oe - R_o =
  -0.89 h` (markers at `-0.42 h` and `+0.42 h`). So the inner fluid is not rigid (the Couette calibration had a
  rigidly rotating interior) and both effective walls sit more than `h / 2` from their nominal radii.
- Cycle 1 hypothesis: the load's inner-fluid term assumes a rigid interior (`rho_f V_b (U^{n+1} - U^n) / dt` from
  the marker velocities, Uhlmann 2005), which the diagnostic contradicts; Kempe and Frohlich (2012) form it from
  the Eulerian field, `rho_f d/dt int_{r < R} u dV`. Pre-registered change: replace the rigid inner term by the
  Eulerian integral over the nominal disk (face volume fractions of the disk at the midpoint position, 8 x 8
  sub-samples per face cell), evaluated first by the diagnostic script; if it passes at both levels it moves into
  `fsi.ibm_fluid`. Expected from the fit (written before the run): the potential load with `R_e, R_oe` is `1.36
  m_a`, so the error at `D / h = 16` stays near 0.36, above 0.3358; a fail is the expected outcome.
- Cycle 1 result (scratch script, `D / h = 16`): Eulerian inner term peak 0.6252 of `m_a A omega^2`
  (rigid 0.5995, `pi R^2 / m_a = 0.6`); error 0.4480 against 0.3358 (rigid form 0.4736), fitted `M / m_a` 1.443.
  Fails at 16; `D / h = 32` not run; no `src` change. The inner term is not the cause (it moves the error by 0.026).
- Cycle 2 hypothesis: the effective walls drift because the fictitious fluid (inside the cylinder, and between the
  ring and the box walls) is free to move, while the Couette calibration of `r_d` had a rigidly rotating interior;
  the kernel-averaged no-slip constraint is then met by a counter-flow on the fictitious side (inner `u_theta / U =
  -1.7`, outside-ring `-0.2`) instead of by the fluid side. Pre-registered change: fictitious-domain fill markers
  (Glowinski et al. 1999 rigid-motion constraint, discretized as markers) on the cell centres at least `h` inside
  the marker circles (cylinder interior, moving rigidly with the body; ring exterior out to `2 h` from the box
  walls, fixed), weights `h^2`, surface markers and `r_d` unchanged; the load sums all moving markers (the inner
  term is then exactly rigid). Evaluated by a scratch script (the test geometry joined with the fills via
  `join_bodies`); if it passes at both levels the fills move into the test's `_ring_case`.
- Cycle 2 result (`D / h = 16`): no load measured. With fills at spacing `h` (inner and outer fills as registered)
  the option b force solve does not converge (CG `max_steps = 2000` reached in the first steps): fill markers at
  grid spacing make `J P S` nearly singular (spread forces whose projection vanishes, a discrete-gradient null
  space). The pre-registered change is not solvable as written; the cycle fails and `D / h = 32` is not run.
- Cycle 3 hypothesis: the same as cycle 2 (the free fictitious fluid lets the effective walls drift beyond
  `h / 2`). Pre-registered change: the cycle 2 fills on a lattice of spacing `2 h` (cell centres with even indices,
  at least `h` inside the marker circles, weights `4 h^2`), which keeps `J P S` well conditioned (at most half a
  constraint per cell) while still pinning the fictitious fluid to the rigid motion; everything else as cycle 2.
- Cycle 3 result (`D / h = 16`, fills 35 inner and 86 outer at spacing `2 h`): the option b force solve again
  reaches CG `max_steps = 2000`; no load measured; `D / h = 32` not run. Fictitious-domain fills on top of the
  calibrated surface markers are not solvable with the Phase 05 option b CG at these settings.
- Outcome (3 cycles spent, none principled-and-passing): R1 stays failing with the bound unchanged, measured error
  0.4736 / 0.2130 against 0.3358 / 0.1982 at `D / h = 16 / 32` (`M / m_a` 1.469 / 1.210, order 1.16; the
  no-inner-term control 1.0703 at 16 still misses the bound). `test_ring_added_mass_load` is marked `slow` and
  left failing (no skip, no xfail); `fsi.ibm_fluid` and its tests are committed unchanged otherwise. Diagnosis for
  the human: at `beta = 1e4` the Stokes layer (`0.11 h` at `D / h = 16`) is unresolved, the kernel-averaged
  no-slip constraint is met partly by counter-flow of the free fictitious fluid, and the effective walls of this
  oscillatory flow sit `+0.60 h` / `-0.89 h` from the nominal radii (about `1.0 h` / `1.3 h` from the markers),
  against `0.42 h` in the steady Couette calibration; so `c = 1/2` does not hold for this flow. No implementation
  error was found in the moving-body force or the inner term (Eulerian inner term changes the error by 0.026).
  Open options need a human ruling: a resolved Stokes number in R1 (the C03 values `beta = 250, 1000`), or a bound
  whose geometric constant is measured for oscillatory flow.

## 13. C01 coupling residual-norm round-off scale (2026-11-30, conductor, CI fix from 5ffb40e)
`test_converged_solution_fields` compared `residual_norm` with the recomputed `||F(x) - x||_2` using the residual
itself as the round-off scale (about 2e-12 for Aitken at exit). The residual is formed by cancelling `F(x)` and `x`,
both of interface size (`||x|| = 4.897`), so under the tolerance policy (scale is the size of the operands, as in
Phase 10 amendment 8 and amendment 8 above) the scale is `max(||x||, ||F(x)||)`, with `n_ops = 16` unchanged. The
Linux CI run of 5ffb40e measured a defect of 2.79e-17 for Aitken (residual 2.03e-12), against an atol of 3.6e-26 at
the old scale and 8.7e-14 at the new one; Windows measures 0.0 for all three accelerators (the jitted and eager
matrix-vector products agree bitwise there). The exit-criterion assertion is unchanged.

## 14. Step 14 R1 ring re-run at the C03 Stokes numbers (2026-12-01, worker p7fE1, human ruling of 2026-12-01)
Human ruling (gates.md, "Human rulings of 2026-12-01"): re-run the R1 ring added-mass check at the Stokes numbers
C03 uses, where the oscillating layer is resolved; fixed before running; bound formula unchanged; if it still
fails, C03 is blocked with kind `other`. Run plan, registered before any run:
- Stokes numbers `beta = omega R^2 / nu = 250` and `1000` (replacing `1e4`); every other setting unchanged: the
  amendment 12 geometry (`R = 0.5`, `R_o = 2 R`, box `[-1.25, 1.25]^2` with walls, `r_d / h = 0.42` for both
  rings), `A = 0.01 R`, `X(t) = A (1 - cos omega t)` for one period, `N = 4 D / h` steps per period, option b CG
  forcing solve, steps `n >= 1` compared.
- Levels `D / h = 16` and `32` at each `beta`.
- Bound formula unchanged (`_ring_bound`): `(h / 2)(|dm_a/dR| + |dm_a/dR_o|) / m_a + omega dt / 2 + (omega dt)^2 /
  12 + delta (|dm_a/dR| + |dm_a/dR_o|) / m_a + A / R`, with `delta = R sqrt(2 / beta)` and `m_a = rho pi R^2 (R_o^2
  + R^2) / (R_o^2 - R^2)`; only `beta` changes. Values it gives (computed before the run): `beta = 1000`: 0.4459 /
  0.3082 at `D / h = 16 / 32`; `beta = 250`: 0.6069 / 0.4692 (`delta / h` = 0.36 / 0.72 and 0.72 / 1.43).
- Test change: `test_ring_added_mass_load` is parametrized over `beta in (250, 1000)` (`RING_BETA = 1e4` replaced
  by `RING_BETAS`, `beta` passed to `_ring_run` and `_ring_bound`); the assertions are unchanged: at each level the
  error is within the bound (`assert_within_band`, proposed), the load without the inner-fluid term misses the
  bound, and the error decreases from `D / h = 16` to `32`.
- Pass rule: R1 passes only if every assertion holds at both levels for both `beta`. Then the `slow` test leaves
  its failing state and step 16 (S-AM, then P7F-C03) is built. Otherwise the measured values are recorded here
  and the work stops (C03 blocked, kind `other`, by the human). No `src` change, no debug cycle.
- Result (2026-12-01; `tests/unit/fsi/test_ibm_fluid.py -k ring_added_mass`, 1 passed, 1 failed, 2444 s loaded):
  `beta = 250`: error 0.5524 / 0.3829 against bounds 0.6069 / 0.4692 at `D / h = 16 / 32` (no-inner error 1.1278
  / 0.9295, decreasing): passes. `beta = 1000`: error 0.4846 against 0.4459 at `D / h = 16`: fails
  (`ToleranceError ibm.ring.b1000.dh16`); the test stops there, so `D / h = 32` was measured by a scratch script
  that calls the test's `_ring_run` and `_ring_bound` unchanged: error 0.2473 against 0.3082 (no-inner 0.8333).
  R1 fails under the pass rule above (one level of one `beta` out of bound). Run times: 2234 s for `beta = 250`,
  164 s for `beta = 1000` at `D / h = 16` (loaded laptop, informational). No `src` change; step 16 (S-AM, C03) is
  not built. `test_ring_added_mass_load[1000.0]` stays `slow` and failing (no skip, no xfail); the human blocks C03
  with kind `other`.

## 15. Step 16 spike S-AM (2026-12-02, worker p7fS16, human ruling of 2026-12-02)
Scope (human ruling, gates.md "Human rulings of 2026-12-02"): P7F-C03 is accepted at `beta = 250` only; the R1 ring
check at `beta = 1000` stays a recorded shortfall (`known_shortfall`, bound unchanged). S-AM itself is run as
pre-registered in section 9, at `beta = 250` and `1000`, because its pass criteria (2) and (3) and the C03 band
(`f_inf = 2 f(1000) - f(250)`, `b_visc = |f(1000) - f(250)| / f_0`) need both runs; no criterion, level, bound or
tolerance was changed.
- Setup (section 8 C03, unchanged): walled box `[-1.25, 1.25]^2`, cylinder `R = 0.5` (`circle_body`, inward
  `r_d = 0.42 h`) and fixed ring `R_o = 2 R` (`ring_body`, outward), option b forcing with CG (`rtol 1e-10`, `atol
  1e-12`, 2000 steps, the R1 ring values), `rho_f = 1`, `m_s = 2 rho_f pi R^2`, `k = (2 pi)^2 (m_s + m_a)`,
  `X(0) = (0.01 R, 0)`, fluid and body at rest, `SpringMountedRigidBody` (no damping), `PartitionedMidpoint` with
  `IQNILS(0.5, 4)` on `X`, `COUPLING_RTOL`, `COUPLING_ATOL x 0.01 R`, `COUPLING_MAX_ITER`. Time step (the contract
  leaves it open): `N = 4 D / h` steps per nominal period, as the R1 ring check (amendment 14). Frequency by the
  section 8 rule (zero crossings over the measured periods after the first, log-decrement damping correction).
- Budget fallback (section 9, applied by measurement before the full run): at `D / h = 32` a coupled step took
  52 s after compile (4 IQN-ILS iterations), so 3 periods (384 steps) would take about 5.5 h per `beta`, above 2 h.
  The pre-registered fallback `D / h = 24`, 2 periods (192 steps, window `t in [1, 2]`) was run, with `b_geom`
  recomputed at `h = 1/24`: 0.0341 (0.0256 at `D / h = 32`). Run times 4983 s (`beta = 250`) and 5010 s (`beta =
  1000`), run in parallel on the loaded laptop.
- Result: (1) stable, every step `converged = True` at both `beta` (IQN-ILS iterations 2 to 6, mean 4.3 / 4.5):
  pass. (2) `f(250) / f_0 = 0.92773` (`zeta = 0.0495`, damped 0.92660), `f(1000) / f_0 = 0.93773` (`zeta =
  0.0203`, damped 0.93754); `f(1000) > f(250)`: pass. (3) `f_inf / f_0 = 0.94772`, `|f_inf / f_0 - 1| = 0.0523`
  against `b_geom + b_visc = 0.0341 + 0.0100 = 0.0441`: fail. S-AM fails.
- Effective added mass from `k / omega^2 - m_s`: `1.25 m_a` at `f_inf` (`1.36 m_a` at `beta = 250`), consistent
  with the R1 ring diagnosis of amendment 12 (fitted `M / m_a = 1.21` at `D / h = 32`; effective walls `+0.60 h`
  and `-0.89 h` from the nominal radii in oscillatory flow, against the `c = 1/2` assumed by `b_geom`). At the
  ruled `beta = 250` scope alone the band cannot be formed (`b_visc` and `f_inf` need `beta = 1000`); the
  single-`beta` error `|f(250) / f_0 - 1| = 0.0723` also exceeds both `b_geom` and `b_geom + b_visc`.
- Debug cycles: none spent. The miss is the effective-wall offset that amendment 12's three cycles on the same
  geometry, forcing and retraction already investigated without finding a `src` defect (the inner-fluid term moved
  the load by 0.026; fictitious-domain fills made the option b force solve unsolvable); another `src` cycle would
  repeat those hypotheses at about 2.8 h of CPU per cycle. No `src` change; `tests/validation/fsi/test_added_mass.py`
  is not committed (step 16 stops here). The spike harness (C03 case builder, coupled run and frequency rule,
  written as the test helpers) is kept uncommitted in `.scratch/` of worktree wt/p7fS16. P7F-C03 is for the human
  to block with kind `other` (section 15).
## 16. Step 19 spike S-TH and Turek-Hron gap fills (renumbered from a duplicate 15) (2026-12-02, worker p7fE2, from 49596ad and 160596f)
- S-TH (section 9, pass rule unchanged). Before any cycle the option b CG forcing solve hit `max_steps = 20000` at
  `D / h = 10` (CFD1). Cycle 1: `J P S` was non-symmetric (asym 2.1e-2, 5 negative eigenvalues) because marker
  weights differed; ruling of the cycle: one common weight `S h / n` (it only rescales the unknowns, so the body force
  `-sum_k F_k dV_k` is unchanged). Still failed: two exact null modes (2e-15), alternating x-forces on the two flag
  rows at spacing h. Cycle 2: flag marker spacing `FLAG_SPACING_OVER_H = 1.25` h (smallest scanned value with full
  rank at `D / h = 10`); `J P S` condition 2.0e4, 2.3e4, 8.7e4, 1.2e5 at `D / h` 10, 16, 20, 32 (cylinder alone 1.1e4
  to 8.8e4). Follow-up 160596f: flag markers at uniform arclength along the wet polyline, independent of the node
  subdivision (per-segment placement at SVK 8 x 2 left the C08 fluid solve at CG `max_steps`).
- Timing (CFD1 to `0.5 STEADY_TOL`, assembled `J P S`, loaded laptop): `D / h = 10` 401.5 s (drag 15.1181, lift
  1.1549), 16 920.9 s (14.6478, 1.2651), 20 2242.7 s (14.5133, 1.1332). Measured `p = log2(2242.7 / 401.5) = 2.48 < 3`,
  so `p = 3`: `t_40 = 4.98 h > 4 h`, primary fails; fallback `t_32 = 921 x 8 s = 2.05 h <= 4 h`: S-TH passes on the
  pre-registered fallback. C07 CFD and C08 run at `D / h = 16, 32`, the 16 -> 32 difference printed as the measured
  gap. The matrix-free `IBMFluid` path did not finish 2000 steps in 15.4 min at `D / h = 10` (> 0.46 s/step, against
  0.138 s/step assembled).
- Gap fills: public `flag_boundary`, `flag_kinematics` and `FLAG_SPACING_OVER_H` in `fsi.turek_hron`; `drag_lift`
  takes `record = (marker_force, body)` and `params = {"rho_f": ...}`; geometry from the trailing nine columns of any
  `turek_hron2006_*.params` row. The fixed-marker CFD runs (and each fixed-marker steady FSI1 fluid solve) use
  `DirectForcingSSPRK3` with the assembled `J P S` (the P05-C08 option b solve) instead of `IBMFluid`, which forbids
  a forcing matrix; the equations are identical. C07 and C08 repeat the P05-C08 flux-corrected outflow BC (a test-local
  subclass, as in Phase 05). At `D / h = 16, 32`, `H / h` is not an integer, so `h_y` differs from `h_x` by under
  0.7 percent. FSI1 relative steady residual: `max |u^{n+1} - u^n| / (dt U^2 / D)`. CSM3 runs 10 s; frequency from
  parabola-refined maxima over the last 2 periods. A band miss with VERIFIED keys is the section 16 H2 kind-other
  block; bands unchanged.
