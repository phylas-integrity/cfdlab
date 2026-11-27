# Phase 04 contract amendments

## 2026-11-23 Steps 3, 4, 6: conductor rulings

1. Section 4.2 HLLC transverse-upwind test uses the P03-C04 summed-term scale S_F of the transverse component; the
   contract's |F_rho|(|v_tL| + |v_tR|) omits cancellation inside the star-state sum (failed 20-27 of 20000 draws per
   component, worst 21.9x / 63.9x its tolerance in 2D / 3D; with S_F worst ratio 2.1e-3).
2. Section 4.2 HLLC reduction to Euler1D is bitwise in eager mode only; under jit the sweep and Euler1D programs differ
   in 3.4 percent of entries (risk R7), so the jit check is a round-off assertion.
3. Section 4.3: `pressure` is written in Euler1D's operation order (same formula), and Roe-averaged velocities are
   computed one component at a time; with `conserved_to_primitive` or a broadcast divide, XLA rounding differed in
   10321 / 20000 pressures and 41 percent of Roe velocities, which breaks the eager bitwise reduction.
4. Section 6 `widths`: interior widths of length n_d per axis; ghost cells continue the boundary-cell width (as the
   StateGhost ghost centres); cell centres are node midpoints (O(h^2) from StretchedGrid "cell" coordinates); periodic
   axes with non-uniform widths are not wrapped (limitation). Step 8 passes widths in this form.
5. tests/unit/compressible/test_laws.py keeps its contract name (basename also in tests/unit/fv; importlib mode).
   Further ValueErrors beyond section 2.3: Periodic inside a Split, FarField state length, trailing axis not D + 2,
   unsupported grid or location, any axis shorter than g, face_flux shape / axis / halo checks.

## 2026-11-23 Steps 7, 10, 12: conductor rulings

6. `admissible_gas_states` (and the other gas strategies) draw no subnormal floats (`allow_subnormal=False`): XLA on
   CPU flushes subnormals to zero, so a subnormal velocity made the P04-C01 round trip fail at 2.2e-311 against a
   4.9e-322 tolerance (same root cause as Phase 03 amendments 6 and 15). The P04-C01 test then compares directly with
   no zeroing workaround; applied as the first commit of the next Phase 04 worker step.
7. `ZhangShuLimiter` with eps 1e-13 is a float64 configuration; in float32 `rho_bar - eps_c == rho_bar`, so the float32
   test uses eps 1e-6 (module limitation). `check_grads` on a density-limited face differentiates rho and E only (the
   pressure Hessian at rho = eps_c is -(gamma - 1)/eps_c).
8. problems.py also imports `cfdlab.core.interfaces.AbstractGrid`; `vortex_cell_averages(eos, grid, t, *, n_gauss)`
   fixes the P04-C02 vortex (beta 5, mean flow (1, 1), centre at the domain midpoint, period = extents; a 3D grid
   gives the planar vortex with n_2 >= 2g); `double_mach_data` returns `(initial(x), left, bottom, top)` with the
   StateGhost signature and primitive values; added ValueErrors: mach <= 1, k = 0, odd Sedov shape, bad axis, height
   or density.
9. Corrects item 6: `allow_subnormal=False` keeps drawn floats normal, but the strategies multiply them, and products
   can still be subnormal (|v| = 2.225e-308 with rho down to 1e-2 gives a subnormal momentum; the face offset
   a(|u| + rho) likewise). Ruling: keep `allow_subnormal=False` and also map any drawn velocity or offset with
   |x| < 1e-150 to exactly 0.0, so rho v >= 1e-152, rho v^2 >= 1e-302 and offsets >= 1e-152 stay normal; exact zero
   remains a drawn edge case. `test_gas_strategies_draw_no_subnormal` asserts no subnormal in any derived quantity.
10. P04-C10 (human decision, 2026-11-23; docs/decisions/references.md "P04-C10 reference"): the criterion compares
    against the benchmark-named incompressible spectral solution, as split leaves of `tgv_compressible_reference`
    (`.series` with t, Ek and eps; `.peak_dissipation`; `.peak_time`). tests/validation/compressible/test_tgv.py
    compares the dissipation-rate and kinetic-energy histories and logs absolute deviations at the peak and over
    t in [0, 20]; reruns at Ma 0.05 (check (b)); runs N = 64, 128, 256 at Ma 0.10 (check (c)); and asserts the
    peak deviation within 1.5 g_peak (band_kind "proposed"). Env gpu. The step 23 test (7f7d6fc) is replaced by it.
11. P04-C10 rewrite (535f242): the row factory `make_model` (section 9.3) has no Mach parameter; Mach enters only
    through the initial data, as C3.5 section 3 defines it (p_0 = 1/(gamma Ma^2), T_0 = p_0, mu = 1/1600), so
    `taylor_green_state` takes `mach` and no API is added. eps is -dE_k/dt by second-order differences of the E_k
    history (every 0.1). Checks (b) and (c) are asserted for both metrics the ruling names (peak and max over t).
    The per-run and per-check records are written with the private `cfdlab.testing.tolerances._log` (with a `# why:`
    comment), because no public helper logs a value without asserting it; a public record helper would need the
    protected tolerances procedure (step T order) and is deferred, not required for the gate.
12. Step B outcome (37f1a46, 2026-11-24, quiet window, the only agent running; method as Phase 05 amendment 25).
    Idle, cold, compile included, max of 3 accepted repeats (spreads 0.5 to 2.8 %, CPU load 1 to 24 %): per-row
    conservation 1.914 / 2.083 / 2.187 / 2.312 / 2.682 s, free_stream 0.112 to 0.140 s, rotation_reflection 0.161 to
    0.236 s, translation 0.032 to 0.053 s, row 2 positivity recorder 1.294 s. Sum over the 21 new cases: 13.68 / 14.01
    / 13.62 s with each row cold in its own process (the stricter figure), 10.16 to 10.67 s with all five rows in one
    process; largest case 2.68 s. Baseline file (53 generated cases plus test_every_claimed_invariant_is_generated) 39.11 / 40.28 / 40.16 s wall. Accepted under section 14.3
    (every case <= 10 s, sum <= 15 s): the section 14.4 reduction is not triggered, and step 9 registers all five rows
    with the claims of section 9.2 (conservation, translation, free_stream, rotation_reflection; row 2 also
    positivity). Contract corrections found by step B: (a) section 9.1 `symmetry_actions`: an action is offered only if the boundary data are invariant under it: for
    every side of every axis, the rule maps to the rule of its image side, and every FarField state velocity and
    every NoSlipWall velocity (with temperature) is invariant under the action's velocity map (`reflect{d}`:
    v_d -> -v_d; `rotate{a}{b}`: (v_a, v_b) -> (-v_b, v_a); `swap{a}{b}`: v_a <-> v_b). This applies to the axes
    not moved by the action too (a lid-driven cavity is not offered `reflect0`; in 3D `rotate01` checks axis 2's
    rules); it only removes actions that are not symmetries, and no Phase 04 test uses such boundaries (verifier
    review of this item, 2026-11-24); (b) section 2.3 lists "law" among the checked components, but
    `CompressibleComponents` has no law field: the law is `EulerSweep2D` or `EulerSweep3D` chosen from `ndim`, and
    the check compares the scheme's law with that choice. The step 9 worker reuses the step B scratch code
    (session scratchpad p4b_stepb) except `symmetry_actions`, which it rewrites to the rule of (a) (the scratch copy
    checks only the moved axes and the normal velocity component), and step 9 adds negative cases to
    `test_symmetry_actions_compressible`: a moving-lid NoSlipWall grid and a FarField grid with v_0 != 0 on an axis
    other than 0 are not offered `reflect0`, and a 3D grid whose axis-2 FarField carries v_0 != 0 is not offered
    `rotate01`.
13. Step 9 under load (2026-11-24, CPU 100 %, 36 python processes): the five 10 s smoke-budget cases of the new
    tests/unit/registry/test_compressible_rows.py measured 12 to 35 s, and the existing Phase 03
    tests/unit/registry/test_entries.py::test_smoke_case_fast_and_finite fails the same way on main at the same time
    (fv1d.euler rows about 20 s each), while step B measured the same programs at 2 to 3 s idle. Conductor ruling: a
    wall-clock budget failure on a saturated machine is informational, not a test failure of the step; step 9 is
    committed with every non-timing assertion passing, and the idle re-time before the Phase 04 gate (quiet-window
    method, Phase 05 amendment 25) is the evidence for both budget files. The 8 unit tests that step 9 marked slow
    from loaded timings (11 to 31 s) are re-measured in that re-time; a mark stays only if the idle time exceeds 10 s
    (marking slow never removes a test from the gate, which runs every marker).
14. Step 15 (f3d4a66, P04-C03): `_farfield` and `_transmissive` over the five `.compressible.` rows, 11 passed,
    defects at most 8.9e-16 against tolerances 6.2e-8 to 2.5e-7 (scales 2.328 in 2D and 2.334 in 3D, matching the
    contract); failing-first by a ghost-layer break plugin (1.3e-4 and 1.1e-3 against 6.2e-8). Unstated parameters
    fixed as gamma = SMOKE_GAMMA = 1.4, R = 1, lower corner 0 (they reproduce the contract scales); exact step counts
    via `t_end = (N - 0.5) dt0` with the count asserted. Open item: section 12 P04-C03 also lists
    `test_inconsistent_metric_breaks_free_stream_compressible` (the negative control), not written by step 15; it is
    owned by a follow-up commit of the step 15 worker before the Phase 04 gate. Both tests are marked slow from loaded
    timings (28 to 152 s per case at 100 % CPU), re-checked at the idle re-time (amendment 13).
15. Step 16 (1c8fbbc, P04-C04): 11 passed; smoke defects 4.4e-16 (tol 1.3e-9 to 4.6e-9), discontinuous defects at
    most 5.5e-14 (tol 6.6e-7 to 2.8e-6); failing-first by a reflect-without-sign-flip plugin (6.8e-2 against 2.3e-9).
    The `riemann_data` draw order, unstated in section 12, is fixed by the test as rho (8), then v (8, D), then p
    (8); with it the discontinuous scales are 5.84 to 6.50 (prototype 5.085 and 5.081) and the smoke scales 3.161 and
    3.163 (contract 3.152 and 3.207): the tolerances follow from the measured scales by the unchanged rule, so no
    margin depends on the difference. Open items owned by follow-up commits before the Phase 04 gate (the conductor
    scoped steps 15 and 16 too narrowly): P04-C04 `test_biased_scheme_breaks_symmetry_compressible` (step 16 worker)
    and P04-C03 `test_inconsistent_metric_breaks_free_stream_compressible` (step 15 worker, amendment 14), each with
    its contract-specified expected failure.
16. Step 18 (7940b12, P04-C06 acoustic): both tests pass and reproduce the prototype (axis fit 1.924, diagonal
    1.908). Contract defect found by the step 18 worker: a phase-speed error cannot separate order 1 from order 2
    (first-order upwind has a second-order phase error, sin(kh)/h = k - k^3 h^2 / 6), so a first-order regression
    (VanLeer slope set to 0) still passes P04-C06 (fit 2.000), its order loss appearing only as amplitude loss
    (ratio 0.73 at N = 64). Conductor ruling (strengthening, no loosening): P04-C06 additionally asserts the
    amplitude error 1 - |a(T)| / |a(0)| with `assert_convergence_order` and a negative control in which the
    first-order break must fail it. The expected amplitude order is fixed from theory before the measurement is
    accepted: 2 for a second-order scheme on a smooth wave; the step 18 worker measures it on the real scheme and on
    the break and reports both. If the real scheme does not reach 2 within ORDER_SLACK (limiter clipping at the
    extrema), that is recorded as a measured limitation for a follow-up ruling, never by lowering the expected order.
17. Corrects amendment 16 (the conductor's expected amplitude order was wrong theory). For a second-order
    upwind-biased scheme the leading truncation term (h^2 u_xxx) is dispersive and the leading dissipative term is
    O(h^3) (u_xxxx; modified-equation analysis, e.g. Hirsch 2007 vol. 1 ch. 8, Warming and Hyett 1974); the
    phase-speed error therefore converges at about 2 and the amplitude error at about 3. Measured by the step 18
    worker (scratch, before any commit): real scheme e(N) = 1.7961e-3, 2.1567e-4, 2.6034e-5, 3.1663e-6, fit 3.049,
    local 3.058 / 3.050 / 3.040; first-order break fit 0.938. Ruling: P04-C06 asserts the amplitude error with
    `assert_convergence_order` at expected order 3 and ORDER_SLACK, and the exponent is derived inside the test (rule
    1): a SymPy modified-wavenumber expansion of the unlimited MUSCL (kappa = 0, Fromm) semi-discrete operator shows
    the real (dissipative) part of the symbol is O((kh)^4) / h, i.e. third order in h for a fixed wave, and the test
    asserts that leading exponent before comparing; the first-order break must raise `ToleranceError`.
18. Step 21 (b0a3cff, P04-C09): the successive-difference test passes and reproduces the prototype exactly (D 0.8931,
    0.4378, 0.2763; ratios 2.040 and 1.585 against 2^(2/3 - 0.15) = 1.4306; step counts 153 / 305 / 610 / 1219).
    The golden test as written used `num_regression`, which needs pandas, absent from pyproject.toml and uv.lock.
    Conductor ruling (no dependency change): the golden uses pytest-regressions `ndarrays_regression` with
    `basename="fields"` and the same per-key `golden_tolerances` dict; it writes
    tests/regression/_golden/test_double_mach/fields.npz, the path test_hooks already protects and regen_golden.py
    already diffs. The column scales (rho_blocks 17.09, mass 31.451, momentum_x 213.03, |momentum_y| 67.78) are
    recorded in the test docstring (pytest-regressions has no sidecar). Initial data are exact point values at cell
    centres (unstated in section 12; reproduces every prototype number). Step G then runs
    `uv run python scripts/regen_golden.py tests/regression/test_double_mach.py::test_double_mach_golden_compressible
    --reason "Phase 04: first DMR golden"`.
19. Gate idle re-time of tests/invariants/test_generated_invariants.py (2026-11-25, quiet window, no agent running;
    same-session baseline at the pre-step-9 commit de6ed16 in a detached worktree; 3 repeats each, spreads 1.8 % and
    2.6 %, CPU load 1 to 19 %): baseline 64.7 / 64.9 / 65.9 s wall (54 passed), main 82.9 / 83.6 / 85.0 s (75 passed);
    Phase 04's 21 cases sum to 17.5 to 18.0 s, over the +15 s ruling, although step B measured 10.2 to 10.7 s in one
    process. The machine ran about 1.7x slower than in the step B session for every family (fd2d 26.8 s against
    15.6 s; fv1d 15.6 against 9.7), and the ruling is in absolute seconds against a same-session baseline, so the
    budget fails as measured and the pre-registered section 14.4 remedy applies. Per-row cost (max of 3, this session):
    2D Euler 3.38 s, 2D ZS 4.66 s (positivity recorder 2.37 s), 2D NS 2.51 s, 3D Euler 4.46 s, 3D NS 3.56 s. Section
    14.4 keep order: row 1 (2D Euler) keeps conservation, translation, free_stream, rotation_reflection; row 2 (2D ZS)
    keeps positivity only; rows 3 to 5 keep no generated claim; kept cost about 5.8 s (within 15 s). Every dropped
    claim stays gated by the test that selects rows by key (section 14.4 table: P04-C05 conservation, P04-C03 free
    stream, P04-C04 symmetry, tests/unit/compressible/test_models.py translation). Each row's docstring lists its
    dropped claims and the test that checks them. Applied by a worker after the quiet window; the verifier checks it at
    the gate.
20. Idle re-time evidence for the gate (amendment 13; quiet window 2026-11-25, main 73f010b, harness scratchpad
    idle/retime.py with 3 repeats plus a discarded warm-up, CPU load logged, accepted at <= 5 % spread): tests/unit/
    compressible fast tier 194.1 / 193.7 / 194.0 s (0.2 %), largest case 9.5 s; tests/unit/registry 35.9 / 36.0 /
    35.4 s (1.7 %); the four invariant files 50.1 / 49.9 / 50.0 s; tests/invariants/test_generated_invariants.py
    against the same-session pre-step-9 baseline in amendment 19. The slow-marked cases were run once idle
    (scratchpad idle/out6) and the per-file mark plan (scratchpad idle/mark_plan.json) was applied by cb176a9 (marks
    removed only where the idle case was under 10 s and the file's fast part stayed within 60 s). The smoke-budget
    assertion (SMOKE_BUDGET_S = 10) is unchanged; the verifier's loaded rerun of the five smoke cases passed.
