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
