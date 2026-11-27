# Finite-volume decisions (Phase 03)

Decision records for the Phase 03 1D finite-volume schemes. Contract: docs/design/phase-03.md (revision 6,
CONTRACT-OK; sections 1, 6.2, 8, 9, 12, 12.1 and 13, and the build order row 0). Written by build step 0. Later
amendments to this file are made by the conductor only (build step R).

## 2026-11-19 (i) Euler reconstruction in primitive variables

Every Euler row reconstructs the primitive variables `(rho, v, p)` (`FiniteVolume1D.variables = "primitive"`):
the padded cell averages are mapped to primitive variables, reconstructed, and mapped back to conservative
variables at the faces before the numerical flux. Scalar laws use `variables = "conservative"` (primitive equals
conservative there, and `variables = "primitive"` with a scalar law raises ValueError).

Evidence (contract section 12 finding 4, Toro test 2, N = 100 and 400, CFL 0.5): component-wise reconstruction of
the conservative variables produced NaN (negative pressure at a face) for every limited MUSCL and both WENO
variants with every flux. Primitive reconstruction kept `rho, p > 0` for Rusanov, HLL and HLLC with piecewise
constant and all four MUSCL limiters (minimum pressures 2.2e-3 to 8.1e-3), and with WENO except HLL WENO-Z at
N = 400 (NaN at step 3). Positivity is therefore claimed only for rows with piecewise-constant or MUSCL
reconstruction and a Rusanov, HLL or HLLC flux. Characteristic-variable reconstruction is out of scope
(open question Q6, deferred to Phase 04 with the Zhang-Shu limiter).

## 2026-11-19 (ii) Harten entropy fix: constant delta = 0.5, genuinely nonlinear fields only

`Roe(entropy_fix = "harten", delta)` replaces `|lam|` by `(lam^2 + delta^2)/(2 delta)` for `|lam| < delta`
(Harten 1983, doi:10.1016/0021-9991(83)90136-5), with the constant `delta` of the instance and no scaling by the
local state. It acts only on the genuinely nonlinear characteristic fields (`law.genuinely_nonlinear`); linearly
degenerate fields keep `|lam~_k|`. Both Roe rows use `delta = 0.5`.

Evidence (contract section 1 decision 5 and section 12 finding 7):

- Applying the fix to the contact field as well destroyed the stationary contact (error 0.13 to 0.17 after 100
  steps), contrary to P03-C05; restricted to the acoustic fields the contact stays exact (4.4e-16 after 100 steps,
  piecewise constant).
- Euler stationary expansion shock, largest fan jump over N = 200 to 1600: `delta = 0.2` erratic (local 2.12,
  1.55, 1.20, fit 1.615, a sonic-point entropy glitch survives to N = 400); `delta = 0.5` fit 1.040 (local 1.125,
  1.022, 0.980); `delta = 1.0` fit 0.959 (local 0.967, 0.956, 0.955).
- Burgers `-1 | 1`, N = 400 to 3200: `delta = 0.2` fit 1.105 (local 1.185, 1.090, 1.046); `delta = 0.5` fit
  1.026.

Revision 1 of the contract scaled `delta` by the local spectral radius (a Harten-Hyman variant); revision 2 follows
KICKOFF's "Harten entropy fix" with the constant of Harten 1983.

## 2026-11-19 (iii) One final model class per registry row

Each of the 12 registry rows (contract section 9) is its own final class in `src/cfdlab/fv/models.py`, because
`AbstractModel.metadata` is an `AbstractClassVar` and hierarchy rule (c) requires each final model's key in the
registry exactly once. The rows share all behaviour through one abstract intermediate class `AbstractFV1DModel`
whose concrete methods delegate to the injected `FiniteVolume1D`; each final class only fixes `metadata`,
`components` (a `RowComponents` record) and the `scheme` field, adds no method and overrides nothing (hierarchy
rules (a) and (b)). `AbstractFV1DModel.__check_init__` rejects a scheme whose law, reconstruction (and limiter),
flux, entropy-fix setting or variables differ from the row's `components`. No core interface change. The
alternative IC-2 (`metadata` as an instance field) is deferred to the Phase 04 architect (open question Q5).

## 2026-11-19 (iv) Roe rows do not claim positivity

The Roe flux is not positivity preserving (Einfeldt, Munz, Roe and Sjogreen 1991,
doi:10.1016/0021-9991(91)90211-3). Measured (contract section 12 finding 4), Toro test 2, after one step, with or
without the entropy fix: minimum pressure -7.4e-3 (piecewise constant and every MUSCL limiter, N = 100), -9.7e-3
(piecewise constant and MUSCL, N = 400), -3.3e-2 and -3.5e-2 (WENO-Z, N = 100 and 400), -9.2e-2 and -9.6e-2
(WENO5-JS, N = 100 and 400). The two Roe rows (`fv1d.burgers.roe_harten.muscl_superbee.ssprk3`,
`fv1d.euler.roe_harten.muscl_vanleer.ssprk3`) do not claim `positivity`; P03-C07 uses Roe as its negative control.
The rows that claim `positivity` are `fv1d.euler.rusanov.pc.ssprk3`, `fv1d.euler.hll.muscl_minmod.ssprk3` and
`fv1d.euler.hllc.muscl_superbee.ssprk3`.

## 2026-11-19 (v) AD modes per row and require_ad_mode

Rule (contract section 12.1): every row declares `jvp`. Rows whose reconstruction is smooth in the data away from
measure-zero sets reached only through extrema of the solution (piecewise constant, van Leer, WENO5-JS, WENO-Z)
and whose smoke-case Taylor fit passed also declare `vjp_unrolled` and `vjp_checkpointed` (7 rows). Rows with a
piecewise-linear limiter (minmod, superbee, MC: kinks at `r = 1/3, 1/2, 1, 2, 3` inside the smooth region) or ENO
(the stencil choice makes the face value discontinuous in the data) declare `jvp` only (5 rows). The rule, not a
lucky direction, decides: the Burgers superbee row passed the probe (`p1` 2.001) but is not declared.

Evidence (contract section 12.1, smoke case n = 64, 4 x 4 SSPRK3 steps, smooth three-mode direction): Taylor
`p1` 1.997 to 2.000 for the seven reverse rows, with checkpointed versus plain gradients equal to at most 1.2e-15
and `|jvp - grad . d|` at most 2.8e-16; minmod, superbee and MC rows gave `p1` 1.622 to 2.253.

Entry point: `cfdlab.registry.admodes.require_ad_mode(entry, mode)` raises
`ValueError(f"{key}: AD mode {mode!r} not declared; declared: {sorted(modes)}")` unless the mode is declared, and
otherwise returns `entry.smoke_case()`. Every AD test reaches the model only through it.

Known limitation: nothing stops a caller from applying a raw `jax.grad` to a `jvp`-only row. The guard sits on the
documented entry point, because the KICKOFF rule "undeclared modes raise a clear error" can only be enforced where
the mode is requested.

## 2026-11-19 (vi) Table 4.2 bands: band_kind "proposed", one unit in the last printed digit (Q3)

The band of each value of `toro2009_table4_2` (`p_star`, `u_star` of tests 1 to 5) is one unit in its last
printed digit (for example `0.30313 -> 1e-05`), stored per value in the CSV columns `p_star_unit` and
`u_star_unit` (contract section 13 schema). It covers both rounding and truncation of the printed value. The
entry's own `band` stays `nan` and its `band_kind` is `"proposed"` (set by build step P); this record is the
decision entry that a proposed band requires (docs/dev/TESTING_STANDARDS.md, tolerance policy). P03-C01 asserts
`assert_within_band(star.p, ref = s[i, 1], band = s[i, 3], ...)` and the same for `u_star`.

## 2026-11-19 (vii) Conductor ruling: reference-reading tests on possibly UNVERIFIED keys are slow

Every test that calls `reference()` on a key that may stay UNVERIFIED carries `@pytest.mark.slow`: the P03-C01
test `test_star_state_matches_toro_table_4_2` and the three P03-C07 tests that read Table 4.1. The fast tier and
the stop hook stay green while a key is UNVERIFIED; `gate.py --check` runs the whole file without marker filters,
so a reference-blocked criterion shows as "blocked: unverified reference" (contract section 13).

## 2026-11-19 (viii) Reference route for the Toro keys (docs/decisions/gates.md rules 1 to 3)

Keys: `toro2009_table4_1` (initial states of tests 1 to 5) and `toro2009_table4_2` (exact `p_*`, `u_*` of tests 1
to 5), both UNVERIFIED (seed) at contract time.

- Rule 1 (derivable values) does not apply. Table 4.1 holds chosen initial data, which no formula produces. Table
  4.2 holds the root `p_*` of the nonlinear pressure function and the `u_*` that follows from it; it has no closed
  form, and deriving it would mean running the Newton iteration of `exact_star_state`, the code P03-C01 exists to
  validate.
- Rule 2 (inaccessible tabulated values): the provenance auditor (build step P) tries, in this order, and records
  each attempt in `notes`: (1) Toro's own pages and the publisher's companion or benchmark pages for the book;
  (2) arXiv or an open-copy search (an author-posted copy printing the same tables); (3) the Springer chapter
  preview of Toro 2009 (doi:10.1007/b79761) and the Google Books preview of the 3rd edition (archive.org only
  where it offers an open preview); (4) for test 2 only, Einfeldt, Munz, Roe and Sjogreen 1991
  (doi:10.1016/0021-9991(91)90211-3), recorded as a separate key `einfeldt1991_123_problem` (same CSV columns, one
  row, test column 2). Copies of other editions are checked to print the same tests. VERIFIED entries carry
  `method = "tabulated"`, and the same commit updates `VERIFIED_KEYS`, `ADDED_KEYS` or `SPLIT_KEYS` in
  tests/harness/test_provenance.py. Whether P03-C07 reads the substitute key is recorded by the conductor as an
  amendment to this file (build step R, open question Q7).
- Rule 3 (failure branch): if a key stays UNVERIFIED, the conductor writes a BLOCKERS.md entry and runs
  `gate.py --block 03 P03-C01 --kind reference` (and for P03-C07 if it still depends on an UNVERIFIED key). Build
  steps 18 and 23 are written, reviewed and committed anyway (their tests raise `UnverifiedReference` until the
  keys are VERIFIED), and Phase 03 closes as `passed_with_blocks`, which counts as green for Phase 04. Nothing is
  weakened: no Toro table value is ever written into a test or into library code.
