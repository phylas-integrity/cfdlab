# Phase 05 contract amendments

## 2026-11-19 Wave A (steps 0, 2, 3, 6): conductor rulings

1. Step 2 contract defect: `StaggeredVelocityBC.apply_normal`, `pad_velocity` and `outflow_tendency` take
   `(u, grid, t, params)`. As specified they received only `(u, t, params)` and could not evaluate `Inflow` data
   at face coordinates or form the one-sided normal difference, which needs `h_n`. `pad` already reaches the grid
   through the field's domain; the explicit `grid` argument is the same information for the methods that take raw
   arrays. No class field is added, so one BC instance serves every grid level.
2. Step 3 gauge tests (`P_shifted u` vs `P u`, and the matching `G`-gauge check) use the section 2.2 summed-term
   scale `2 (max |phi| + |c|) / min h`. The contract's `max |G phi|` (about 2.2) is not a summed-term scale, and its
   own measured 1.4e-14 fails against it (tolerance 4.8e-15). Measured after the change: 7.0e-15 to 3.7e-14
   against 2.7e-13 to 1.4e-12.
3. Step 3 `ProjectionResult.solve.residual_norm` is `max |b - A phi|` against the original right-hand side `b`.
   The section 4.2 algorithm subtracts the mean of `b` before the solve, and recomputing against the original `b`
   keeps the tests' reading of the residual meaningful instead of being identically zero.
4. Step 3 `__check_init__` compares the boundary kinds, shape, bounds and sigma of the twin `PoissonProblem`, not
   its halo: the twin halo is `max(grid.halo, 1)`, because `PoissonProblem` requires a halo of at least 1.
5. The build order is section 14 of the contract; section 15 holds risks and open questions. Q5 (collocated
   solver periodic-only) was accepted by the contract verifier in review 1 and is recorded here: the collocated
   solver supports periodic boundaries only in Phase 05.
6. Step 20 (`testing/ad.py` `require_mode`) is dropped. Per the contract's own Q8 ("reuse a Phase 03 AD helper if one
   lands first") and the Phase 06 ruling, every Phase 05 AD test uses Phase 03's
   `cfdlab.registry.admodes.require_ad_mode(entry, mode) -> Case` (Phase 03 contract section 8). Steps that
   depended on 20 depend on Phase 03 step 9 being on main instead.

## 2026-11-19 Steps 2 and 14: conductor rulings

7. `StaggeredVelocityBC` raises ValueError for a NoSlip `wall_velocity` whose length differs from `grid.ndim` and for
   a velocity component of the wrong shape (section 2.2 additions). `pad` writes boundary-face values from the
   rules, so its interior equals `apply_normal` and `pad` and `pad_velocity` agree. The order-p one-sided staggered
   difference is the Fornberg one-sided first derivative over faces s = 0..p. The Inflow field is `profile` (the
   Phase 01 name), not `data`.
8. `ConstantBodyForce` applies `params["force"]` on every face; the final model zeroes the tendency on boundary-data
   faces (section 4.1, 2.2). `affine_part(t, params)` returns one 0-d array per component, which broadcasts against
   the face arrays; a test checks f(u, t) = linear_part(u) + affine_part(t). `cfdlab.incompressible` has one
   `MACState` alias, the dimension-generic one in projection.py (base.py imports it; 48bd6f2).
9. Step 10 collocated operators are the finite-volume form divided by the cell volume (d_cell = 1/a_P; correction
   operator sum_f d_f (p_N - p_P)/h_f^2), identical to the contract form on square cells. `explicit_rhs` has no body
   force (section 4.7 lists none); step 11's forced Taylor-Green case builds its own right-hand side. The `bc` field
   is validated (Periodic only, Q5) and neighbours come from periodic shifts. Step 10 converted `ALL = ()` to the
   multi-line literal (interfaces.md ruling). Step 15 `spread` returns a one-component Field named "f" and
   `interpolate` requires one. Risk: tests/unit/ibm/test_transfer.py took 66 s on the loaded laptop (slowest test
   6.3 to 9.95 s); re-time on an idle machine before the gate, and if it stays over 60 s the conductor amends.
10. Section 4.6 sign defect: `VorticityStreamfunction.explicit_rhs = +J(psi, omega) + nu L omega`. With the
    contract's own conventions (u = psi_y, v = -psi_x from `mac_curl_potential`; -L psi = omega) the physical advection
    term is +J(psi, omega). Evidence: `test_sign_matches_mac_model` (curl of the MAC tendency) agrees with +J at O(h^2)
    (6.2e-2, 1.7e-2, 4.3e-3, order 1.92) and is off by 0.53 with -J. The energy and enstrophy identities hold for
    either sign, so no claim changes. Further rulings for steps 7, 9, 13: ValueError for `projection.grid != grid`
    (MAC, Boussinesq), a Galilean boost along a wall axis, and a non-periodic twin of the vorticity problem; each row
    module imports RK4 and FFTPoissonSolver for its smoke case (collocated precedent; section 7's "never imports time
    steppers" applies to the operator modules); `BoussinesqMAC.conserved_totals` returns heat content (conserved with
    periodic and adiabatic boundaries only); the vorticity Laplacian is written with rolls (same operator; generated
    translation case 9.13 s -> 6.31 s).
11. P05-C05 `test_simple_independent_of_relaxation` (contract section 10, line ~958) runs at `nu = 0.2` instead of
    0.1; every other parameter, the pairs (0.7, 0.3), (0.6, 0.4), (0.8, 0.2), the tolerances, the assertion and the
    negative control are unchanged. Reason: at nu = 0.1 the forced Taylor-Green fixed point is linearly unstable
    under the SIMPLE/SIMPLEC iteration (spectral radius of the one-iteration Jacobian at the converged state, n = 16,
    excluding the three neutral mean modes of u, v, p: SIMPLE 1.0256 / 1.0119 / 1.0627, SIMPLEC 1.0239 / 1.0098 /
    1.0740), so SIMPLEC (0.8, 0.2) never converged and SIMPLE converged only transiently; the contract prototype
    measured SIMPLE only. nu = 0.2 is the smallest of {0.2, 0.25, 0.5} with every radius below 1 (SIMPLE 0.9648 /
    0.9737 / 0.9525, SIMPLEC 0.9614 / 0.9730 / 0.9656). The test checks relaxation independence of the Rhie-Chow
    solution, not high-Re physics. "Maximum over the pairs" means over all pairwise differences. New reproduction
    baseline (n = 16, DenseLU): SIMPLE 4.688e-8, 5.361e-10, 6.064e-12 (fit 0.972; iterations 75 to 183); SIMPLEC
    8.197e-8, 9.033e-10, 1.207e-11 (fit 0.958; iterations 133 to 430). Both cases are marked slow (30.0 s, 10.7 s).
    Revised after verifier review: every SIMPLE/SIMPLEC test on the forced Taylor-Green fixed point moves to
    nu = 0.2 as well (`test_no_checkerboard[simple|simplec]`, `test_correction_operator_null_space` and the
    test_simple.py convergence cases), because at nu = 0.1 they could pass only on transient convergence (verifier:
    SIMPLEC (0.7, 0.3) at nu = 0.1, tol 1e-12, residual 0.20 after 3000 iterations). The "no checkerboard" property
    is structural (unrelaxed d = 1/a_P) and independent of Re. PISO (`test_no_checkerboard_piso`, test_piso.py)
    is time stepping, not a fixed-point iteration, and keeps nu = 0.1; amendment 12 is exercised by step 12's tests.
12. Step 12 PISO momentum solve uses `GMRES(rtol = 1e-13, atol = 0)`: after amendment 9 (per-volume operators) the
    absolute 1e-13 asks for relative accuracy below machine precision at n = 64 (lineax hit its step limit). Step 11
    rulings: SIMPLE reads an optional `params["force"]` (pair of cell arrays or scalars); the pressure systems are
    solved as `-M + c mean(p)` with c the mean diagonal (deflation; SPD, so DenseLU and CG both apply).
    Verifier review (2026-11-20): APPROVED after one revision; the fast tests reproduce (18 passed); the two slow
    relaxation cases exceeded the verifier's 238 s limit on the loaded laptop, so they are re-run on an idle machine
    before the Phase 05 gate.
13. The PISO pressure CG (tests of step 12, and step 22's P05-C02 verification test) uses `CG(rtol = 1e-13,
    atol = 1e-13)` instead of `atol = 0`. lineax tests convergence pointwise, scaled by the right-hand side and the
    solution; the pressure right-hand side is a divergence near zero everywhere, so `atol = 0` never converges
    (max_steps hit in both tests). This is a solver setting, not an assertion tolerance (Phase 02 amendment 22);
    every assertion still uses cfdlab.testing.tolerances. Further step 11/12/16 rulings: the deflated pressure solve
    returns the zero-mean pressure, so the uniform-flow test compares p up to its mean; Brinkman enforces the
    mask-shape rule as solid velocity vs mask at construction and velocity vs mask at call (the class holds no
    grid); the solid is where the level set is negative, and the interface counts as fluid; the SIMPLE docstring
    example uses tol 1e-5 so it runs in float32 (bd33296).
14. Step 19 (merged 00f0d9a): the fixtures `RotatingHarmonic`, `LeakyEnergy`, `ViscousBurgers1D` live in
    cfdlab.testing.fixtures (contract sections 6.1 and 15 Q7). The re-deferral the contract prescribes for step 19
    (section 6.1, Q4, invariants.md step-0 entry) was applied by the conductor afterwards: `similarity` now defers to
    Phase 13 and `limits` to Phase 10, in CATALOG and in the test's DEFERRED_PHASES (a phase label only; both checks
    still raise NotImplementedError). Step 8 limitations, stated in its docstring: boundary-data faces carry over
    from the input state (the model hooks expose no BC, as in the method-of-lines model), and the solver warm start
    is under stop_gradient (lineax does not differentiate its initial guess).
15. Steps 17/18 rulings and a step-14 fix. (a) `ImmersedForce` and the four observables of section 4.11
    (`KineticEnergy`, `Enstrophy`, `WallNusselt`, `CenterlineProfile`) carry a `model` field:
    `AbstractObservable.__call__(s, t, params)` has no model argument, and they need the grid, BCs, `velocity()` or
    `marker_force`. (b) observables.py imports incompressible.convection (for `mac_enstrophy`); no ibm import, no
    cycle. (c) The direct-forcing predictor uses `model.explicit_rhs` (the projected tendency including the outflow
    tendency); `marker_force` weights the SSPRK3 stage forces 1/6, 1/6, 2/3; `WallNusselt` uses the contract's sign
    (heat flux into the fluid), so the cold wall reads -1. (d) Step 17 implements single-pass (Uhlmann) and
    multi-direct forcing (`n_forcing_iterations` 3 or 5: S1 options a3, a5); the implicit force solve (S1 option b)
    is built only if S1 needs it, and Brinkman (option c) exists from step 16. (e) Step-14 defect fixed (merge of
    wt/p5k): `jnp.clip` in `Peskin4.phi` and `Roma3.phi` halved jax.grad at the exact breakpoints (|r| = 1: -0.25
    instead of -0.5; Roma3 |r| = 1/2: -0.5 instead of -1) because min/max ties split the gradient; the clamps are
    now `jnp.where`, and `test_derivative_exact_at_breakpoint` checks the analytic value at round-off.
16. Step 21 and gate tests 24-26 (merge of wt/p5h). The energy_budget closure and identity in
    cfdlab.testing.invariants run as jitted chunked rollouts that compile once (same math; max difference to the
    previous host loop 0 to 5.6e-15; MAC closure d_j reproduces section 9 exactly). The step-21 claim upgrade updated
    three step-7/9 pins that the contract change itself invalidates (MAC and vorticity claim sets; MAC `refine` now
    checked as the 38/75/149/297-step family). The galilean check samples `reference_abs = 2 pi + max|s0|` (7.207)
    rather than the pinned 2 pi + 1 (7.283); it only sets the round-off floor (9.1e-8 against errors 5e-1 to 8e-3),
    so the 1 percent difference cannot change a result. Negative-control magnitudes (12.06 at 16x16, 1.149 at 64x64)
    differ from the contract's (2.77, 12.4) because the random fields use a different key split; both exceed the
    1000 atol bound by orders of magnitude. Runtime check of test_generated_invariants.py moves to the idle re-time
    before the Phase 05 gate (MAC galilean 14.78 s under a 1.4-1.75x loaded machine).
17. Idle re-time (2026-11-20, main at b242080): tests/invariants/test_generated_invariants.py 47 passed in 50.79 s,
    slowest case 7.13 s (MAC galilean), vorticity energy_budget 2.28 s, MAC energy_budget 1.88 s;
    tests/unit/ibm/test_transfer.py 33 passed in 31.13 s. Both meet the budgets, closing the risks of items 9 and 16.
18. Gate tests 22, 23, 27 solver settings (solver configuration, not assertion tolerances; Phase 02 amendment 22):
    (a) P05-C02 IPC pressure CG uses `rtol = CG_RTOL, atol = 1e-13` instead of `atol = 0`: lineax tests convergence
    pointwise (atol + rtol |y|) and the Taylor-Green field is exactly zero on the x = 0 faces, so atol = 0 never
    converges (2000-step limit hit); same remedy as item 13 for PISO. With it the IPC errors 2.666e-3, 7.084e-4,
    1.823e-4, 4.622e-5 reproduce the contract exactly. (b) P05-C14 Brinkman implicit solve uses CG without the Jacobi
    preconditioner: `JacobiPreconditioner` takes a single array and cannot act on the (u, v) face pair (lineax
    structure mismatch); unpreconditioned, the errors 1.0986e-1 ... 6.3082e-3 reproduce the contract. (c) P05-C03
    Kovasznay "removed mean" is mean(-D u) of the initial field with its boundary data (net boundary flux over the
    area); the projected tendencies have zero boundary faces, so the mean the model solve removes is trivially zero.
19. Step 29 rulings. (a) The Boussinesq AD tests (29d) evaluate about `s0 + 1e-2 d`, with s0 the conduction state
    and d a random direction from `jax.random.key(4)`: conduction is steady for every Ra, so about s0 dJ/dRa is
    -3.1e-21 and the params gradient scale 4.3e-16, which makes the Ra Taylor check and the params part of the
    checkpointed comparison vacuous (same remedy as Phase 03 amendment 12). About the perturbed state dJ/dRa = 2.19e-4
    (step ratio 200); the state sequence starts at h0 = 1e-5 (ratio 10.21 >= 10). (b) PISO's AD cases move from 29a to
    29c: PISO steps the collocated model, so `require_ad_mode` admits them only once that row declares its modes.
    (c) Taylor sequences for MAC, Chorin, IPC, vorticity, collocated and PISO start at h0 = 5e-4 (the h0 |dJ|/r1 >= 10
    rule; at 1e-2 the ratios were 0.94 to 3.56); directions key(2), key(3) unchanged. Each row's docstring sentence
    on its AD modes and one pinned ad_modes assertion per row follow the upgrade.
20. Corrects item 19(c): only the Taylor sequences whose step ratio failed at h0 = 1e-2 start at h0 = 5e-4 (MAC state,
    Chorin and IPC one-step jvp, vorticity, collocated, PISO jvp); every other sequence keeps h0 = 1e-2 and meets the
    h0 |dJ|/r1 >= 10 rule. Smallest ratios per row (state / parameter / one-step jvp): MAC 18.9 / 83.2 / 12.8, Chorin
    44.7 / 38.6 / 23.1, IPC 52.2 / 39.5 / 23.1, vorticity 65.6 / 92.3 / 56.7, collocated 71.3 / 317 / 46.5, PISO
    26.8 / 143 / 22.6, Boussinesq 186 / 4.0e3 / 75. Commit messages of 29a and 29c misstate the slow counts (actual 9
    and 6); history is not rewritten.
21. Spike S2 outcome (scratch, scripts in the session scratchpad p5s2): all 12 levels reach res <= 0.5 STEADY_TOL
    (cavity, 5e-9) or 0.5 STEADY_TOL_NU (RB, 5e-8) within the step budget at the contract dt, so the pre-registered
    fallback (2x steps, then Newton/GMRES) was not needed. Step counts: cavity Re 100 3000 / 6600 / 26100, Re 1000
    18100 / 34900 / 69400; RB Ra 1e4 3200 / 12600 / 50200, Ra 1e5 8000 / 15000 / 50900 (n = 32 / 64 / 128). The
    n = 32 and 64 results reproduce the NumPy prototype to the printed digits. Conductor ruling on the runtime flag:
    the pre-registered S2 criterion is the step count; wall time was an estimate (3-4 ms per step at n = 128) and
    measured 20-33 ms per step on the loaded laptop (9 to 31 minutes per n = 128 run). The n = 128 gate tests of C07
    and C12 are slow-tier and run in the background under gate.py. Risks recorded: Ra 1e5 at n = 32 and 64 cross at
    exactly the budgeted counts (8000, 15000); cavity Re 1000 on 32/64/128 is not in the asymptotic range (observed p
    down to -0.89), so p is clipped to 1 and u_num is the conservative 1.25 |f64 - f128| (max 2.33e-2 for u). Cavity
    QoIs (u_min at x = 0.5): Re 100 -0.20893 / -0.21279 / -0.21374; Re 1000 -0.31724 / -0.36614 / -0.38249.
22. Spike S1 outcome (scratch; session scratchpad p5s1). Pre-registered order a1 (reference only), a3, a5, b, c; a3
    selected because it is the first option meeting (i)-(iii): c_D 6.24706 / 5.92844 / 5.76758 and c_L 0.021091 /
    0.013365 / 0.011215 at D/h = 10 / 20 / 40 (monotone), c_D order 0.986 (in [0.8, 2.2]), |dc_L| ratio 0.28. Steady
    residual max|u^{n+1} - u^n|/dt <= 0.5 STEADY_TOL at every level (the forcing makes explicit_rhs nonzero at steady
    state); outflow flux correction by subtracting the mean Orlanski outflow tendency (scratch; not yet in src).
    Max marker slip 1.2e-2 to 1.7e-2 (4-6 percent of U_max), not decreasing with h. a1: c_D 6.336 / 5.993 at D/h = 10
    / 20. a5, b, c not run (rule stops at the first passing option). After selection only: the finest a3 values lie
    outside the VERIFIED published intervals (c_D 5.7676 vs 5.58 +/- 0.01; c_L 0.011215 vs 0.0107 +/- 0.0003), so the
    P05-C08 gate test with a3 would fail. The conductor treats this as a failing criterion (code/numerics, not a
    reference issue) and routes it to the debugger (KICKOFF failure procedure): the persistent slip and first-order
    convergence to a biased value point to the force model. Debug cycles may change src (force model, a5, option b,
    published remedies) but never the test, the levels, the band or the selection rule. If 3 cycles make no progress,
    P05-C08 (and P05-C09) are blocked with kind `other` and reported to the human (outside the standing rules).
23. P05-C08 debug cycle 2 outcome (2026-11-24). Force passes on J P u~ (projection-consistent forcing, Taira and
    Colonius 2007, 12 Richardson passes on J P S) with a regularized retraction r_d/h = 0.40 calibrated by circular
    Couette torque zeros (0.443 / 0.412 / 0.399 at D/h = 10 / 20 / 40; no Schafer-Turek data used): c_D 5.63706 /
    5.58898 / 5.58486, c_L 0.017106 / 0.012161 / 0.010884, slip 1.29e-3 / 2.17e-3 / 1.79e-3. D/h = 40 lies inside
    both VERIFIED intervals, but S1 (ii) fails (observed c_D order 3.54, outside [0.8, 2.2]); (i) and (iii) pass.
    Verifier V1: REJECTED under the selection rule as written (no room for a ruling); the J P u~ pass is a consistent
    discretization and the Couette calibration is independent, but the retraction lives only in scratch and the
    fixed 12 passes leave a slip that does not shrink with h. Cycle 2 made progress (finest c_D bias 0.19 to 0.005),
    so amendment 22 allows cycle 3. Cycle 3 (after the quiet window, gates.md 2026-11-23): commit the force model
    and the retraction in src with r_d fixed before any DFG run, add pre-registered option b (exact CG solve of the
    forcing system), rerun D/h = 10 / 20 / 40, and apply (i)-(iii) unchanged. If it fails, P05-C08 and P05-C09 are
    blocked with kind `other` and reported to the human. Contract section 5.3 (`F = (U_b - J u~)/(b dt)`) needs a
    written amendment if the J P u~ form is kept.
24. Steps 33 and 30 rulings (conductor, 2026-11-24). (a) P05-C12 builds its D2 band from the recorded D2 inputs
    (references.md "D2", the printed 5-decimal Nu values) and separately asserts its runs reproduce those inputs
    (within 5e-6); the frozen bands stay (Ra 1e4: 9.247e-4). Full precision would give 9.293e-4 at Ra 1e4, a wider
    band; widening a frozen band after the runs would loosen it, so it is not adopted. (b) The steady-residual scale
    sums |linear part| and |boundary lift| separately; it only sets the round-off floor of a 0-excess check and is
    kept. (c) P05-C07 data format: the ghia1982 CSVs carry three columns `(coord, value, q)`, q the number of decimals
    Ghia prints for that entry, because `reference()` strips comment headers; this replaces the contract's header
    form for q. The auditor writes this format when the key is verified.
25. Idle re-time (quiet window, gates.md 2026-11-23; main at de942e5, no agent running; harness
    scratchpad idle/retime.py: 3 fresh-process repeats per target, CPU load (Win32 LoadPercentage, 3-sample mean)
    before and after each run, accepted only at <= 5 % wall spread; a first pass without warm-up showed 39 % spread on
    the generated file (cold disk cache), so the second pass adds one discarded warm-up run per target; compile is
    still inside every timed process). Fast tier ("not slow and not gpu"), wall s per repeat, spread, load before/after:
    tests/unit/incompressible 241.3 / 243.3 / 243.1 (0.8 %; 15/15, 16/5, 2/0); tests/unit/ibm 88.3 / 85.7 / 84.6
    (4.3 %; 3/15, 33/12, 13/10), no file over 60 s; tests/verification/incompressible 16.6 / 16.6 / 16.7 (0.3 %);
    tests/verification/ibm 4.6 / 4.8 / 4.8 (4.8 %); test_energy_budget + test_galilean + test_steady_state 21.1 / 21.1
    / 20.3 (3.8 %); tests/invariants/test_generated_invariants.py 40.3 / 39.8 / 39.8 (1.2 %; 14/14, 17/1, 3/14), 54
    passed, slowest case 4.6 s (MAC galilean), fd2d rows 15.6 s. No test over 10 s anywhere. One file over the ~60 s
    file budget: tests/unit/incompressible/test_fractional_step.py 68.2 s (30 tests); per the contract's stop-and-mark
    rule the two slowest cases, test_check_grads[ipc] (6.2 s) and [ipc_rotational] (7.3 s), move to the slow tier
    (assertions unchanged; 2 passed under -m slow in 16.3 s); the fast file re-timed 59.6 / 59.4 / 59.8 s (0.8 %; load
    13/20, 20/19, 19/15).
26. P05-C08 debug cycle 3 outcome (2026-11-25; wt/p5dbg commits 6bb314b retraction, 23783e2 J P u~ passes and
    option b exact CG forcing; not merged to main pending the human decision). r_d/h fixed per option before any DFG
    run as the finest-level circular-Couette torque zero (a3 0.39, a5 0.40, b 0.42). c_D at D/h = 10 / 20 / 40: a3
    5.69536 / 5.63812 / 5.61780, a5 5.65787 / 5.60966 / 5.59945, b 5.63776 / 5.57408 / 5.58357; c_L: a3 0.015140 /
    0.011063 / 0.010221, a5 0.016166 / 0.011638 / 0.010564, b 0.019184 / 0.012573 / 0.010772; slip b 3.6e-14 to
    2.4e-15 (round-off). S1 unchanged: a3 passes (i)-(iii) (order 1.50) and is selected, but its D/h = 40 values lie
    outside both VERIFIED intervals; a5 fails (ii) (order 2.24); b lies inside both intervals at D/h = 40 but fails
    (i) (c_D not monotone). Three cycles are spent (amendment 22), so per amendment 23 P05-C08 and P05-C09 are
    blocked with kind `other` and reported to the human; only the human can change the selection rule.
27. Human ruling (2026-11-25, docs/decisions/gates.md): P05-C08 selects option b (exact CG solve of the forcing
    system, J P u~ forcing, regularized retraction r_d/h = 0.42 fixed before any DFG run by the finest-level Couette
    zero; wt/p5dbg commits 6bb314b and 23783e2), replacing S1 criterion (i) for this case with a pre-registered D/h =
    80 confirmation: c_D inside 5.58 +/- 0.01 at D/h = 40 and D/h = 80, and |c_D(80) - c_D(40)| < 0.01. The C08 gate
    test runs option b at D/h = 40 (5.58357 / 0.010772, both inside); the D/h = 80 run is recorded here when done.
    Contract section 5.3 text is amended to the step form proposed in amendment 26's debugger report (J P u~ passes or
    the force_solver CG solve, then x_{i+1} = P u~; markers retracted by r_d). P05-C09 (gpu) follows the same ruling.
    The kind-other blocks on C08 and C09 are lifted when the gate test and the D/h = 80 confirmation pass.
28. D/h = 80 confirmation of option b (amendment 27; run 2026-11-26 to 2026-11-27, warm start from the D/h = 40
    option-b steady state, r_d/h = 0.42, 53000 steps to T = 16.56, residual 4.9e-9, slip 5.0e-16): c_D 5.57757471
    (inside 5.58 +/- 0.01), c_L 0.01068355 (inside 0.0107 +/- 0.0003); |c_D(80) - c_D(40)| = |5.57757 - 5.58357| =
    0.0060 < 0.01. The pre-registered confirmation passes: P05-C08 and P05-C09 are unblocked (C09 stays gpu pending);
    the C08 gate test (option b at D/h = 40) decides at the gate.

29. Correction to amendment 26 (2026-11-30, from the Phase 05 verifier): option b fails S1 criteria (i) and (ii);
    (ii) measures observed order 2.75 against [0.8, 2.2] (c_D 5.63776, 5.57408, 5.58357 at D/h 10, 20, 40). Both are
    waived by the human ruling (gates.md, 2026-11-26 and 2026-11-30); (iii) passes.
    Reproduction (added 2026-12-01, Phase 05 verifier finding): `scripts/repro/p05_couette_calibration.py` recomputes the
    circular-Couette torque zero of `r_d/h` (RETRACTION_OVER_H = 0.42, option b, D/h = 40) and
    `scripts/repro/p05_dfg_dh80.py` recomputes the D/h = 80 confirmation (c_D 5.57757471 of amendment 28). Both are
    reconstructions: the original calibration lived only in scratch, so the Couette geometry (annulus R_o = 2R in a
    no-slip box) is the script's own; its agreement with 0.42 is stated by the script output, not assumed here.
    Reproduction result (2026-12-11 and 2026-12-14, worktree wt/p05repro): the reconstruction does not reproduce
    0.42. Command `.venv/Scripts/python.exe scripts/repro/p05_couette_calibration.py --dh 40 --option b`, log
    `artifacts/repro/p05_couette_dh40_b.log` (2026-12-11, 1027 s): secant zero r_d/h = 0.3687 (torque error +9.8e-5,
    steady residual 3.0e-8), rounding to 0.37 against the recorded 0.42. At r_d/h = 0.42 the same script gives a
    torque error of -1.85 % (scratch rerun with the steady tolerance tightened to 1e-9, which also leaves the zero at
    0.3687, error +1.1e-4). Three script fixes were needed before option b ran at all (commit 1736757); none changes
    the solved system or a tolerance: (1) one common marker weight on both rings, because `J P S` is symmetric only
    for equal weights and the two rings' arc spacings differ (the exact solve sees only `F_k Delta V_k`); (2) the
    warm start co-rotates the fluid inside the inner cylinder (the exact steady state; it was at rest); (3) the
    forcing system is solved by an LU factorization made once (`FactoredSolve`) instead of `CG(rtol 1e-12, atol
    1e-10)`, because lineax CG cannot meet its solution-space test on this two-ring matrix (condition number about
    4e5) and reaches `max_steps` at the first step; every LU solve is checked against the CG's own residual test
    with the same atol and rtol. Geometry sensitivity (commit 7a84460, `--outer-on-ro`, outer ring markers on R_o
    instead of R_o + r_d, log `artifacts/repro/p05_couette_dh40_b_outer_on_ro.log`, 2026-12-14, 708 s): r_d/h =
    0.3228. So the outer-wall treatment alone moves the zero by 0.046 h, and the zero is a property of the
    calibration geometry as well as of the kernel and force model. Likely causes of the gap, none confirmed: the
    original scratch geometry (box, gap ratio, outer-wall treatment) is unknown and differs from this
    reconstruction; the original solver path differed (the recorded CG configuration fails on this script's
    geometry, so the original was not this exact setup with that solver); and the zero measured here moves with the
    geometry by about as much as the gap. The evidence does not show 0.42 to be wrong or right; it shows that the
    calibration is not reproducible from the record, and that a different, equally plausible Couette setup gives
    0.32 to 0.37.
    DFG D/h = 80 (amendment 28): REPRODUCED. Finished 2026-12-17 10:19 PST (wall 267125 s, exit 0), log
    `artifacts/repro/p05_dfg_dh80.log`: D/h = 40 c_D 5.58356604, c_L 0.01077156 (identical to amendment 26);
    D/h = 80 c_D 5.57718445, c_L 0.01067713 with the test's own forcing CG (no fallback), against the recorded
    5.57757471 and 0.01068355; |c_D(80) - c_D(40)| = 0.0064 < 0.01, the pre-registered confirmation passes.
    Run history: started 2026-12-14 08:07 PST (commit 6b043e8), log
    `artifacts/repro/p05_dfg_dh80.log`. The earlier attempt (libfix worktree, 2026-12-01) logged only the D/h = 40
    line (c_D 5.58356604, matching amendment 26) and died; a 20-step probe shows that the test's forcing CG reaches
    `max_steps` at D/h = 80 from a cold start, the likely cause. The script runs D/h = 80 with that CG first and
    falls back to `FactoredSolve` (same matrix and residual test) if it fails; the log names the solver used.
    Human ruling (2026-12-24): RETRACTION_OVER_H stays 0.42. The Couette calibration gap recorded above (0.3687 at
    D/h = 40 option b, 0.3228 with the outer ring on R_o) is disclosed, not acted on; P05-C08, P05-C09, amendments
    26, 28 and 29 and the Phase 7F runs that use 0.42 are not rerun.
