# Phase 09 contract amendments

1. Step 1 (particles.cell_list) under load (2026-11-24, CPU saturated): tests/unit/particles/test_neighbours.py fast
   part 100.73 s (no fast case above 7.7 s; mostly per-spec compilation), and 10 cases marked slow from loaded
   timings (the six P09-C02 `test_equals_brute_force` parametrizations 32 to 80 s at 200 Hypothesis examples, and
   four checklist cases 10.5 to 25.2 s). Conductor ruling (Phase 04 amendment 13, Phase 11 amendment 1 precedent):
   committed as measured; the idle re-time before the Phase 09 gate decides both the 60 s file rule and each slow
   mark (a mark stays only above 10 s idle; no example count or level is reduced). `gate.py --check` runs every
   marker, so the P09-C02 gate cases stay in the gate. The two guard findings against gate-07 (Phase 11 test files
   "deleted") are an artifact of the branch predating those merges and vanish at merge.

2. Step P outcome (ba15a3c, 2026-11-24). VERIFIED: `johnson1985_hertz` (derived, t_c = 2.8682656991953315 from
   Hertz 1882 pp. 166-170, GDZ open copy), `lamb_kirchhoff_ellipse` (derived, 2/9, Lamb 1906 Art. 158 eq. 9),
   `ergun1952.viscous` = 150 and `.inertial` = 1.75 (tabulated, Chem. Eng. Prog. 48 p. 91), `martin_moyce1952`
   (tabulated, Phil. Trans. R. Soc. A 244 Table 2 p. 317, n^2 = 2, the a = 2 1/4 in. mean column, the only series
   reaching Z = 14; 25 rows Z = 1.11 to 14.0). UNVERIFIED: `richardson_zaki1954.n_low_re` (P09-C11 reference-blocked,
   BLOCKERS.md). P09-C05 band (conductor ruling, fixed before any run): Martin and Moyce state no scatter, so the
   band is `band_kind = "proposed"`, derived from the source alone: at each tabulated T, half the spread of Z across
   the Table 2 series that reach that T (the experimental run-to-run scatter); where only the a = 2 1/4 in. series
   exists, half its last printed digit. The provenance auditor records the band leaf from the table (a follow-up
   step P commit) before step 11 runs; the test must apply the source's time normalisation (T = 1.19 at Z = 1.44 in
   every run, not release time). If the table does not support a per-T spread, P09-C05 is blocked with kind other and
   reported (no band is chosen from the simulation).

3. Step 3 (sph.kernels): fast part of tests/unit/sph/test_kernels.py about 65 to 80 s on the loaded laptop (58
   passed; two `test_lattice_zeroth_moment_order` cases 13.7 to 19.6 s marked slow from loaded timings). Same ruling
   as amendment 1: committed as measured, decided at the idle re-time before the gate. `test_symmetry` compares `dw`
   with `jax.grad(w)` for Wendland near q = 0, where the `jax.grad` form has two cancelling product-rule terms
   (2 t^3 (2q + 1) and 2 t^4, t = 1 - q/2); the scale is the summed magnitude of the cancelling terms, which is the
   contract section 2.2 round-off scale rule, not a new tolerance (accepted).
4. Corrects amendment 2 (P09-C05 band axis). Martin and Moyce's Table 2 tabulates T at fixed Z (the a = 1 1/8 in.
   and a = 2 1/4 in. series), so the source's run-to-run scatter is a spread of T at each tabulated Z, not of Z at
   each T (step P follow-up 028ea65). Conductor ruling, fixed before any simulation run: P09-C05 compares the
   computed front-arrival time T_h(Z) with T_ref(Z) at the tabulated Z values (the source's own axis; T_h(Z) from
   the time history of `front_position`, interpolated linearly in time between output steps), with the source's
   normalisation (T = 1.19 at Z = 1.44). Band at each Z: the larger of half the spread of T between the two series
   where both are printed (Z = 1.22 to 5.89; 0 to 0.085 recorded by the auditor) and half the last printed digit of
   the a = 2 1/4 in. column (the reading precision); band_kind "proposed". The provenance auditor records this band
   as a per-row column from Table 2; contract section 8 P09-C05 reads `assert_within_band(T_h(Z), ref=T_ref(Z),
   ...)` accordingly. Nothing in the band comes from the simulation.

5. Step 16 (dem.contact). (a) Runtime: tests/unit/dem/test_contact.py about 260 s fast part on the loaded laptop
   (58 cases; four cases 12.7 to 40.1 s marked slow from loaded timings); same ruling as amendment 1. (b) Accepted
   interpretations: with `LinearSpringDashpot`, `ContactModel` requires `k_t_linear` (ValueError if None); with
   Hertz, `k_t_linear = None` uses the Mindlin stiffness and a number overrides it. Added ValueError rules (`alpha_T <
   0`, wall `point` or `normal` without 3 entries, `damping_from_restitution` argument ranges) are stricter checks.
   (c) `contact_forces` evaluates each pair once (upper triangle) and applies it with opposite sign to the partner
   (tangential and rolling terms likewise), so pair antisymmetry, Newton's third law, holds exactly under jit
   (compiled evaluation of (i, j) and (j, i) separately differed by about 2e-16); this is the standard DEM pair
   loop, not a masking of a defect, and the momentum and angular-momentum tests still exercise every force term.
   (d) The rolling spring is not projected onto the tangent plane (only its rate is), the literal contract text;
   `potential_energy` is the normal elastic energy only; `ContactResult` has no rolling-torque field, so step 19's
   `|M_r|` check rebuilds it from `theta_r` (the step 19 worker states this in its test docstring).

6. Step 2 (8361ca9, particles.kdk): 20 passed; equals Phase 02 `VelocityVerlet` bitwise; momentum and angular
   momentum at round-off over 200 steps; order 1.975 on the damped oscillator. Recorded interpretations: the drift
   uses `v_half` (dx/dt = v), so the position part of the model right-hand side is ignored; the auxiliary update
   `aux + dt r` is first order (documented in the docstring; the gate criteria that use auxiliary fields state their
   own order). Groot and Warren 1997 (doi:10.1063/1.474784) is cited for the velocity predictor in addition to the
   section 12 references.

7. Step 4 (29fa79a, sph.eos and sph.operators): 92 passed; momentum and angular momentum at round-off, adjoint pair
   `gradient_sum` / `divergence_difference` to 4.4e-16; negative controls (Morris angular momentum 1.8e-3,
   non-symmetric Morris linear momentum 1.5e-2) raise. Fast part of test_operators.py about 80 s loaded, three cases
   10.1 to 14.0 s marked slow from loaded timings: ruling as amendment 1. Accepted: `pair_geometry` raises ValueError
   when `kernel.ndim != spec.ndim` (stricter); non-positive densities of inactive slots are replaced by 1 before any
   division; `TaitEOS.density` returns 0 at or below the cavitation pressure `p <= -B` (guarded power); batched use
   goes through `vmap`.

8. Step 23 (b5c5acb, dem.cfd_dem.resolved, exchange operators only per decision 10): 22 passed; force and torque
   exchange balance at round-off with both Phase 05 kernels. Interface addition (contract gap): `rigid_marker_velocity`
   and `particle_load` take an `owner` argument that no contract function produced, so the public
   `sphere_marker_owner(particles, radius, h, capacity) -> Int[Array, " m"]` returns each marker's owning particle
   slot (0 for inactive slots) from the same Fibonacci-lattice layout as `sphere_markers`; the three contract
   signatures are unchanged. `sphere_markers` is a setup function (radius and active mask concrete). Added ValueError
   rules (ndim, h, radius shape and value, capacity, n_particles) are stricter. File 67 to 100 s loaded; ruling as
   amendment 1. The `test_resolved_exchange` case of tests/invariants/test_cfd_dem.py remains with step 24.

9. Step 21 (2a14d4d, dem.cfd_dem.drag and voidage): 73 passed; volume consistency at round-off (Peskin4 and Roma3,
   cells and faces). Accepted interpretations: `StokesDrag(mu)` and `VoidageStokes(mu, n)` carry no `rho_f`;
   `ErgunWenYu` has the Wen-Yu single-particle coefficients `c1`, `c2` (`C_D = 24/Re (1 + c1 Re^c2)`) as required
   fields with no default (decision 9: no unverified library constant; the values a gate test uses come from a
   VERIFIED key, see OQ15'); Wen-Yu and Di Felice use `Re = eps rho_f |s| d / mu`, Di Felice includes eps^2 from the
   superficial velocity, both converted per particle by `V_p / (1 - eps)` (the section 8 Ergun form);
   `check_void_fraction(eps_cells, eps_min)` is a module function raising RuntimeError naming the smallest-eps cell;
   no integer lies in (0, 1), so test_voidage.py's int-config test is `test_eps_min_static_float`. Runtimes under load
   (test_drag 69 s; three voidage cases 12.7 to 52.7 s marked slow): ruling as amendment 1.

10. Step 5 (4bc136a, sph.walls): 29 passed; `wall_layers` reproduces the tank wall counts 90 / 168 / 318 (side walls
    to y = 1.5 H, which the tank setup uses). Interface addition (contract gap): `AbstractSPHWall.refresh(s) ->
    SPHState` (abstract), because mirror ghosts must be repositioned before the neighbour list is built and
    `wall_values` cannot return positions; `DummyWall.refresh` returns `s` unchanged; step 6's `explicit_rhs` calls
    `wall.refresh(s)` before `neighbour_list`. Accepted: `MirrorWall(normal, position, h, n_ghost)` handles one plane
    (several planes and corner ghosts `# PHASE2:`), ghosts for fluid within 2h of the plane fill the first `n_ghost`
    wall slots with overflow recorded in the sticky flag, values copied from their sources; `DummyWall` closure from
    fluid neighbours only (no fluid neighbour: p = 0, rho = rho0); added ValueError rules are stricter; 7 cases marked
    slow from loaded timings (ruling as amendment 1).

11. Contract revision 5 (47cf9b6, CONTRACT-OK, single verifier pass under the faster-path ruling) closes the step B
    defects (TVF dense pairs and TVFKDK, FloatRK4, VICRemeshStepper, merge_flags, ISPH eta, fixed row parameters,
    halving covers VIC) and adds `wen_yu1966` (human OQ15' ruling). Step B's budget proof is deferred to the final idle
    window (gates.md 2026-11-25); its loaded measurement (about 20 s cold, 16 s in one process against +15 s) means the
    section 14 fallback is expected there. Build-time notes from the verifier: (a) step 25 derives the Wen-Yu exponent
    for model A's per-particle beta from the form the auditor quotes (with locator), not by passing the stored leaf
    straight into VoidageStokes(a); (b) the C11 Wen-Yu test is written only after `wen_yu1966` exists in
    registry.toml with its leaf names fixed.

12. Step 6 (b9ca0c8, SPH rows): 39 passed; 2 new generated cases. Open defect: particles/kdk.py (step 2) predates
    revision 5 and `PredictorKDK.step` does not call `model.merge_flags`, so the sticky `nl_overflow` flag is lost
    after each step; a follow-up commit to kdk.py adds the call and the section 3.2 unit test (overflow at step 2,
    integrate, check_overflow raises), before step 7. Accepted: required static `cap` on WCSPH and DeltaWCSPH (for
    `ops_per_step()`), shared module-level helpers instead of subclassing a final class, stricter ValueError rules,
    and the builder signatures as committed (tank and dam-break builders return config dicts).

12. Step 6 (b9ca0c8, SPH rows): 39 passed; 2 new generated cases. Open defect: particles/kdk.py (step 2) predates
    revision 5 and `PredictorKDK.step` does not call `model.merge_flags`, so the sticky `nl_overflow` flag is lost
    after each step; a follow-up commit to kdk.py adds the call and the section 3.2 unit test (overflow at step 2,
    integrate, check_overflow raises), before step 7. Accepted: required static `cap` on WCSPH and DeltaWCSPH (for
    `ops_per_step()`), shared module-level helpers instead of subclassing a final class, stricter ValueError rules,
    and the builder signatures as committed (tank and dam-break builders return config dicts).

13. kdk follow-up (6ceb455): `PredictorKDK.step` calls `model.merge_flags`, so the sticky `nl_overflow` flag
    survives every step (test: overflow at step 2 of 4, `check_overflow` raises; failed first). Ruling: `merge_flags`
    is optional on the runtime-checkable `KDKModel` protocol (called when the model defines it; every SPH model
    does), because making it mandatory breaks the existing structural-protocol test whose flag-free models need no
    flags; the behaviour section 3.2 requires is unchanged.

14. Spike S-TANK (2026-11-26, main ccd79cd, scratch only): PASS on the first run, no debug cycle, no src change.
    DeltaWCSPH (WendlandC2, alpha 0.1, delta 0.1), PredictorKDK, dt = 0.25 h / c0, to t = 20 sqrt(H/g); error = RMS
    of fluid pressure minus rho0 g (H - y), over rho0 g H, averaged over every step of t in [18, 20] sqrt(H/g):
    0.10108 / 0.04085 / 0.02429 at nx = 10 / 20 / 40 (monotone; fit 1.029, local 1.31 and 0.75; expected 1 +/- 0.15).
    No-g-term wall control: 0.6395 / 0.5676 / 0.5768 (fit 0.075, not monotone), raises ToleranceError at every
    level. The every-step average on the cell-list path is the run of record (the prototype's two-snapshot values
    were higher). Reported to the human at the gate (section 17): at nx = 40, max|v| / sqrt(gH) grows from 1.85e-2
    (first half) to 3.22e-2 (second half); "at rest" is not asserted on velocity. Step 9 implements this gate.

15. Step 11 (de5e392, P09-C05): the two fast tests pass; both slow front-arrival tests fail. T_h(Z) is late by 0.02
    to 0.27 against per-row bands 0.005 to 0.085 at the 12 tabulated Z from 1.11 to 3.67 (Z = 1.44 excluded: equal by
    normalisation), at na20 and na40 alike; the history reproduces the section 10 prototype. The run stops at release
    time T = 3 (before the far wall), so Z >= 3.89 is not compared (the contract names no end time). Section 8 P09-C05
    text still describes the pre-amendment-4 comparison; amendment 4 governs. Failing criterion: routed to the
    debugger (KICKOFF failure procedure; at most 3 cycles, src formulation only, never the test, band or reference); if
    no progress, P09-C05 is blocked with kind other and reported to the human.

16. delta-SPH reverse AD modes withdrawn (a508499), pending step 26: in the Phase 11 Taylor sweep the
    `sph.deltawcsph.wendland2.kdk` row gave p0 1.0036, p1 1.6903 in both reverse modes at h0 1e-4 (start ratio 83.4),
    with uneven remainder ratios (5.8, 2.0, 3.3, 3.7): a non-smooth rollout, not a precision floor; its dot product
    passed (4.5e-13 and 1.5e-11 against 3.7e-3). No fallback was pre-registered and no tolerance or step is retuned:
    the row declares `jvp` only until step 26 (tests/ad/test_particle_ad.py) finds the non-smooth term; restoring
    the reverse modes requires the row to pass both P11-C01 files (Phase 11 Q2). Reported at the gate.
