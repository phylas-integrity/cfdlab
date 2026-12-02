# Phase 08 contract amendments

1. Step 1 (4430a9c, lbm.lattices): fast part of tests/unit/lbm/test_lattices.py about 120 s on the loaded laptop
   (54 passed; three check_grads cases 18.9 to 28.4 s marked slow from loaded timings). Ruling as Phase 09 amendment
   1 and Phase 11 amendment 1: committed as measured, decided at the idle re-time before the Phase 08 gate. Added
   ValueError rules (velocity not in the set, direction index outside 0..d-1 in `index`, `weight_moment`,
   `isotropic_tensor`, `moment`) are stricter checks and accepted; check_grads uses order 2 on `equilibrium`.

2. Step 2 (15dbcc3, lbm.forcing) and step 3 (42352db, lbm.streaming). Accepted: `force_field` returns None when
   `params` itself is None; `guo_source` requires `u` and `force` on the same grid (jaxtyping), broadcasting is left to
   `force_field`; the added second-moment test (sum S c c = u F + F u, the naive source misses by about 1e-3) is a
   stricter check and bears on Q5. `stream` accepts and returns `Float | Int` arrays (P08-C02 streams an integer
   label array under the beartype hook; dtype preserved); the added shape ValueError rules are stricter checks.

3. Step 4 (32cb154, lbm.boundaries): 91 passed. Accepted: axis-range and vector-length checks run in `incoming()` /
   `apply()` where the lattice is known (construction checks axis in 0..2 and length 2 or 3); `apply` also raises on
   populations not shaped `(*grid, q)` (stricter); the moving-wall term is evaluated in Python float64 as
   `2.0 * w_i * rho_wall * cu_i / (1/3)` and cast to the population dtype, in that order (documented in the class
   Notes; step 12's bitwise test computes it the same way); `ZouHePressure` uses the prescribed `rho` directly.

4. Step 5 (55538ef, lbm.collision): 75 passed; TRT (magic = (tau - 1/2)^2) and MRT (all rates 1/tau) reduce to BGK
   at round-off; `kbc_gamma == 2` asserted only on a constructed state with `<dh|dh> == 0` exactly, KBC unchanged at
   equilibrium at round-off (review-1 gap 2 ruling). `check_grads` for KBC uses finite-difference step eps = 1e-6 (at
   the default step D3Q27 KBC differed by 1.0e-2 from the JVP because of gamma's curvature, the section 6 reason for
   h0 = 1e-5); the check's rtol and atol are unchanged, and a smaller FD step is a more accurate comparison, not a
   looser one. `ops_per_node` counts the unforced formula (callers add 8q with a force). File about 165 s loaded;
   ruling as amendment 1.

5. Step 6 (1b71efe, lbm.models base and LatticeBoltzmannStep, no final model): 185 passed. The base declares
   `row_lattice` and `row_collision` as abstract class variables checked in `__check_init__`, so step 8 adds row
   classes and overrides nothing. Accepted stricter checks: boundary axis out of range and boundary velocity length
   not d are rejected; the stepper rejects a non-LBM model with ValueError (contract wording); dt is checked for
   Python and NumPy scalars (a JAX array dt is not). Symmetry action names: `transpose01` in 2D, permutation tuples in
   3D (contract list). Fast part about 180 s loaded, seven cases 10.0 to 16.8 s marked slow from loaded timings; the
   first-compile cost moves between cases, so the idle re-time decides the marks (ruling as amendment 1).

6. Step 7 (9abe0bf, lbm.analysis): 27 passed; steady state of the D2Q9 TRT magic channel at round-off against the
   exact profile; Prony omega 7.8e-16 (float64); the Prony residual is returned and logged only (review-2 gap 1).
   Contract conflict: section 8's `poiseuille_setup` uses a (1, H) grid, but the section 2.2 table (implemented by the
   step 6 base) rejects any shape entry below 2. Ruling: `poiseuille_setup` and P08-C04 use a (2, H) grid (periodic in
   x); the flow is uniform along x, so the steady state is identical, and the validation rule is not relaxed. Added
   ValueError rules in `steady_state`, `acoustic_frequency` and `fourier_coefficient` are stricter checks; the three
   functions are forward-only NumPy (section 6), so the jit, vmap, check_grads and retrace checklist items do not
   apply.

7. Step 8 (bdb0210, nine LBM rows): one commit; 27 generated cases (loaded sum 15.25 s, largest 2.16 s; step B's
   same-session idle proof is deferred to the final quiet window, gates.md 2026-11-25). Extends amendment 6 to the
   other builders with a size-1 axis: `shear_wave_state` uses (n, 2[, 2]), `kolmogorov_setup` (n, 2), 3D
   `poiseuille_setup` (2, H, 2) (uniform periodic axes; identical solutions; the section 2.2 rule is not relaxed);
   steps 10, 11 and 13 use these grids. Added ValueError rules (smoke_state shape, lbm_objective n_steps >= 1,
   shear_wave boost length d, double_shear_layer D2Q9 only) are stricter checks; `cavity_setup` also accepts 3D rows
   (walls on every axis, lid after the axis-0 and axis-1 walls); the test_cases.py basename is shared under
   importlib mode (precedent). The two Phase 04 fv3d smoke-budget timing failures under load are informational
   (Phase 04 amendment 13).

8. Step 10 (dc5187e, P08-C04): 59 passed; TRT at Lambda = 3/16 exact to 2.5e-13, slip law to 4.2e-13, Lambda = 1/4
   negative control fails, BGK local orders 2.000. The test derives 3/16 in SymPy and also reads
   `reference("ginzburg_trt_magic")` (VERIFIED, derived; listed in P08-C04's reference_keys), so the registry note
   "the test never reads" is stale and is corrected at the next registry edit. Fast part 84.7 s loaded (largest case
   6.0 s): ruling as amendment 1; if the idle re-time keeps it over 60 s, the contract's remedy applies (whole tests
   to slow, test_slip_law first, then test_bgk_order_two).

9. Pre-registered Q6 fallback applied (389aef1): the two KBC rows declare no AD modes. Evidence: in the Phase 11
   registry Taylor sweep (P11-C01) the KBC rows gave p0 0.985, p1 1.346 at the ladder's h0 (gamma's large
   curvature, the reason Q6 pre-registered "no AD modes on KBC" rather than retuning h0). test_lbm_rows.py pins the
   empty mode set and that require_ad_mode refuses every mode. The seven BGK, TRT and MRT rows pass both P11-C01
   sweeps (p1 1.918 to 2.004; dot-product defects at most 1.1e-14).

10. Step S (P08-C08 cavity step counts; D2Q9 TRT row, `magic = 3/16`). Conductor ruling: the Phase 05 S2 budget
   (Re 100 `T = 40`) does not apply to Phase 08. The counts measured here are the ones that apply. Each pinned `T` is
   the measured `T` rounded up to the next multiple of 10, and the pinned count is `N = T_pin n / u_lid`. Residual:
   the section 8 rule `res = max |u^{N+1} - u^N| / u_lid x n / u_lid`, taken at the state after N steps (one extra
   step). The script checked it every `ceil(n / (10 u_lid))` steps, so the measured N is the first check with
   `res <= 0.5 STEADY_TOL = 5e-9`. All 9 runs reached the margin and none diverged. Runs were on the loaded laptop
   (load about 7 on 8 cores), and each wall time includes the first compile.

   | Re | n | u_lid | tau | measured N | measured T | res | wall s | mass drift | pinned T | pinned N |
   |---|---|---|---|---|---|---|---|---|---|---|
   | 100 | 32 | 0.1 | 0.596 | 21728 | 67.9 | 4.90e-9 | 32.6 | 2.1e-9 | 70 | 22400 |
   | 100 | 64 | 0.1 | 0.692 | 38848 | 60.7 | 4.94e-9 | 94.7 (b) | 1.3e-8 | 70 | 44800 |
   | 100 | 128 | 0.1 | 0.884 | 72192 | 56.4 | 4.94e-9 | 1712.4 (c) | 7.4e-8 | 60 | 76800 |
   | 1000 | 64 | 0.1 | 0.5192 | 113088 | 176.7 | 4.98e-9 | 148.3 | 5.0e-8 | 180 | 115200 |
   | 1000 | 128 | 0.1 | 0.5384 | 239232 | 186.9 | 4.95e-9 | 1932.6 (b) | 4.0e-7 | 190 | 243200 |
   | 100 | 64 | 0.05 | 0.596 | 82176 | 64.2 | 4.97e-9 | 185.9 | 3.1e-8 | 70 | 89600 |
   | 100 | 64 | 0.025 | 0.548 | 173312 | 67.7 | 4.95e-9 | 568.5 | 7.2e-8 | 70 | 179200 |
   | 1000 | 64 | 0.05 | 0.5096 | 223616 | 174.7 | 4.99e-9 | 475.0 | 1.0e-7 | 180 | 230400 |
   | 1000 | 64 | 0.025 | 0.5048 | 447232 | 174.7 | 4.94e-9 | 777.2 (b) | 2.0e-7 | 180 | 460800 |

   The `u_lid = 0.1` rows at n = 64 are both C08 levels and the fast lid speed of the Mach-gap test. Re 100 at
   n = 32 needs `T = 67.9`, above the prototype's `T = 60`; with the pinned 22400 steps that level is no longer a
   failure. The residual was not re-measured at the pinned counts. The residual history is not strictly monotone
   (for example Re 100 n = 128: 1.25e-3 at `T = 12`, 2.18e-3 at `T = 13`), but in every log the late decay is
   smooth. Measured cost of the Mach-gap runs (sum of the three lid speeds): Re 100 849 s (14.2 minutes), Re 1000
   1401 s (23.3 minutes), against the section 8 estimates of 8.1 and 20.8 minutes.
   (b) Defect: silent stops and checkpoint resumes. At about 18:16 two runs (Re 100 n = 64 and Re 1000 n = 128)
   stopped at the same time with no traceback and exit status not captured; cause unknown. Both were resumed from
   their checkpoints (Re 100 n = 64 from m = 12544, Re 1000 n = 128 from m = 2688), so their walls include the steps
   that were redone. Re 1000 n = 64 `u_lid = 0.025` was started once by the old queue, stopped by hand to run the
   remaining cases one at a time, and resumed from m = 40960. The checkpoints store f, m and the accumulated wall, so
   N and res are unaffected.
   (c) Re 100 n = 128 has a 1363 s gap between `T = 3` and `T = 4` in its log (the process was not running: a
   suspend or stall, cause unknown). Without that gap its wall is about 349 s. This measured cost is not used.

11. Correction to amendment 9 (2026-12-02, conductor, from the Phase 08 verifier). The Q6 fallback trigger was not
    met: step 15 never ran the KBC rows, and the cited failure (p1 1.346) is the Phase 11 P11-C01 sweep at its own
    h0 = 1e-4. A verifier rerun of step 15's Taylor test at h0 = 1e-5 passes on both KBC rows (D2Q9 p1 2.0047, D3Q27
    p1 2.0292) and fails at h0 = 1e-3 (p1 1.719, 1.626). The KBC rows keep declaring no AD modes, now as a
    conductor ruling: the registry-wide P11-C01 sweep, which every declared reverse-mode row must pass, fails them,
    so declaring the modes would break the sweep. This under-claims; restoring them needs a row-specific h0 in the
    sweep (a Phase 11 change) and is not done here.
