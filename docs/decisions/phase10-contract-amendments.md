# Phase 10 contract amendments

## 1. LimitSpec params override (2026-11-28, conductor, from step L)
Section 7.1 runs the full model with `case.params` and lets a `LimitSpec` change only the initial state, so the
Smagorinsky and WALE limits (`C_s = 0`, `C_w = 0` in `params["coeffs"]`) cannot be expressed. `LimitSpec` gains an
optional `params_override` (a callable `params -> params`, default identity) applied to `case.params` for the
reduced run only. The full-model run is unchanged. Step 14 uses it; step L's existing tests stay as committed
(97d13a8) and a unit test for the override lands with the change.

## 2. SST wall blending needs gradients (2026-11-28, conductor, from step 3)
Menter 1994 `F1 = tanh(arg1^4)` uses `CD_kw = max(2 sigma_w2 (1/omega) grad k . grad omega, 1e-20)`, so `F1` needs
`dq`, which `sources` and `diffusivities` of `AbstractRANSClosure` (section 3.1, merged in step 1) do not take.
Ruling (least invasive): the base signatures are unchanged. `KOmegaSST.sources` and `KOmegaSST.diffusivities` take
an optional keyword-only `dq=None`; `blend="wall"` raises `ValueError` when `dq` is missing; `"inner"` and `"outer"`
ignore it. A public `KOmegaSST.blending(q, dq, d, nu, c) -> (F1, F2)` is added. Step 8 (`SSTChannel1D`) passes `dq`.
The `CD_kw` term is kept in full. The base docstring's `nu + nu_t / sigma` is read as model-specific: SST documents
its multiplicative form `nu + sigma_k nu_t` (`sigma_k1 = 0.85`) in its own docstring.

## 3. SST diffusivities need the strain magnitude (2026-11-28, conductor, from step 3)
SST diffuses with the limited `nu_t = a_1 k / max(a_1 omega, S F2)`, `S = sqrt(grad_u_sq)` (Menter 1994), which
`diffusivities(q, d, nu, c)` cannot form. Same pattern as amendment 2: `KOmegaSST.diffusivities(q, d, nu, c, *,
dq=None, grad_u_sq=None)` raises `ValueError` when `grad_u_sq` is missing (any blend); step 8 passes it. The
unlimited `k / omega` is not substituted. The base signatures stay unchanged.

## 4. Wilcox 2006 switches (2026-11-28, conductor, from step 4, be407c9)
Section 6 lists three model-defining min/max switches; Wilcox 2006 adds two: the stress limiter `omega_hat =
max(omega, C_lim sqrt(S^2 / beta*))` and the `sigma_d` cross-diffusion switch. Neither claims a derivative at its
tie and neither is active in homogeneous decay; the limiter square root is guarded so gradients at `S^2 = 0` are
finite. Constants checked against the archived NASA TMR Wilcox2006 page. `KOmega2006` has no static
configuration, so it carries no ValueError or int-config tests (a test asserts it has no fields).

## 5. WALE step 12 gap fills (2026-11-28, conductor, from 425caf7)
- The `(3, 3)` leading shape of `g` is enforced by the jaxtyping hook (TypeCheckError) before any ValueError, so the
  only ValueError rule is `delta > 0`.
- The step table name `tests/unit/turbulence/les/test_wale.py` is used (section 8's `test_eddy_viscosity.py` is
  read as the C06 grouping, not a file name).
- `WALECoefficients(C_w)` and `WALE.default_coefficients()` (`C_w = 0.5`) are added. The default value is not yet
  verified against Nicoud and Ducros 1999. It is used only by unit tests that are invariant to its value (scaling,
  zero on pure shear, derivative identity). Before step 14 builds the LES rows, the default must be confirmed from
  the paper with a locator (step P auditor or step 14 worker); if it cannot be read openly, the rows take `C_w` from
  the case parameters and the default is documented as a conventional value without a numerical claim.

## 6. Smagorinsky step 11 gap fills (2026-11-28, conductor, from cc9f465)
Accepted: `SmagorinskyCoefficients(c_s)` and `Smagorinsky.default_coefficients()` (`C_s = 0.17`, cited to Pope 2000
eq. 13.128); TypeError for a coefficient set of the wrong class; a double `jnp.where` so the derivative at `|S| = 0`
is zero, not NaN (no derivative claimed there); step-table file name, as amendment 5. As with `C_w` (amendment 5),
the default `C_s` and its locator are confirmed before step 14 builds the LES rows, or the rows take `C_s` from the
case parameters with no numerical claim on the default.

Source check (2026-11-30, provenance auditor, branch `wt/p10cs`). `C_w = 0.5` is confirmed from the open author
version of Nicoud and Ducros 1999 (HAL hal-00910373, found via the HAL API and OpenAlex), section 3.1 "Isotropic
Turbulence", manuscript p. 15: "The best results were obtained with C_w ~ 0.5." and "In the following, the constant
C_w is set to 0.5." The a priori estimate in section 2.2 (table 1, manuscript p. 13) is a range: "a value of C_w in
the range 0.55 <= C_w <= 0.60 is appropriate for C_s = 0.18"; section 3.1 also gives "close to 0.45" on a 48^3 grid.
The default stays 0.5. `C_s = 0.17` is not verified: Pope 2000 has no readable open copy (OpenAlex: closed; the
archive.org copy `turbulentflows0000pope` is lending-restricted, its text returns 401; the author's page at
pope.mae.cornell.edu serves only the preface, contents and corrections, and the corrections do not touch eq. 13.128).
Per amendment 5 the LES rows take `C_s` from the case parameters, and the default 0.17 is documented as a
conventional value with no numerical claim. Note: the open Nicoud and Ducros text (section 1, after eq. 1, manuscript
p. 3) quotes Lilly's estimate as `C_s ~ 0.18` for `C_K ~ 1.4`, not 0.17; the default is unchanged.

## 7. Spalart-Allmaras step 5 gap fills (2026-11-28, conductor, from 41b1fb5)
Accepted: the S-tilde guard constants `c_2 = 0.7`, `c_3 = 0.9` are module constants (the contract lists 7
coefficients); `homogeneous_rates` returns zeros (the d -> inf limit); ValueError for a leading axis other than 1
or a non-`SACoefficients` coefficient set; check_grads differentiates through log nu~ and log d (finite-difference
step at values near 1e-3). Loaded file time 277 s; slow marks decided at the idle re-time.

## 8. SST step 3 (2026-11-28, conductor, from ce204e4)
- Cross-term round-off scale: the term carries `1 - F1`, which cancels near the wall, so its round-off scale is the
  magnitude of the uncancelled product `max |2 sigma_w2 dk . dw / omega|` (tolerance policy: scale is the size of
  the operands, not of a cancelled result). Accepted.
- At the sample state the `CD_kw` floor binds at every point, so `check_grads` does not exercise the positive
  `CD_kw` branch; that branch is covered by the `F1` hand value (`arg1` = 0.064). Recorded, no claim added.
- `blend: str` (beartype would reject a Literal before the ValueError rule); overrides take `c: eqx.Module` and
  raise TypeError unless `SSTCoefficients` (pyright override rule). `test_check_grads[wall]` marked slow (14.7 s).

## 9. Diagnostics step 15 (2026-11-28, conductor, from df0cd0a)
`energy_rate(model, s, params)` needs a grid that the LES wrappers do not expose as `model.grid`; it looks up
`model.grid`, then `model.base.grid`, and raises ValueError otherwise (step 14 keeps one of the two). The gradient
check runs at order 1 (order 2 took 120 s loaded); three tests marked slow on loaded timings, decided at step B.

## 10. Filters step 9 (2026-11-28, conductor, from 4cf1bd8)
- Annotation `"... *spec"` is invalid in jaxtyping (two variadics); `"*spec"` is used, as in spectral/fourier.py.
- A public abstract `symbol(k)` is added with `transfer(grid) = symbol(wavenumbers(grid))`: `FourierGrid` bounds are
  static, so the contract's "jax.grad twice on the transfer function" is taken on `symbol`.

## 11. Dynamic Smagorinsky step 13 (2026-11-30, conductor, from a6d3c68)
`coefficient` returns C_s^2; `lilly_coefficient` returns 0 when <MM> = 0; properties `test_filter`
(`GaussianFilter(2 Delta)`) and `ratio` (2.0); ValueError for non-3D grids and wrong `s` shapes. Section 6's
"smoke data give <LM>/<MM> > 0" does not hold on random-phase fields (random sign, at most about 1e-2) and is a tie
(7.7e-20) on the Taylor-Green initial state; the unit tests fix seeds for both branches (seed 4: +5.0e-3; seed 5:
clipped to 0). Step 14's smoke case measures and records this margin; if it is at a tie, the dynamic row declares
no derivative through the clip and the margin is reported.

## 12. Decay rows step 6 smoke case (2026-11-30, conductor; fixed before the commit run)
The section 4 k-epsilon decay smoke case (dt 0.2, 10 steps) is pre-asymptotic for the generated `dt_independence`
order (4.305 against 4 +/- 0.15; SST and Wilcox 2006 pass). Ruling: keep the final time T = 2 and refine to dt 0.05,
40 steps for all three decay rows (measured k-epsilon order 4.075). The order claim and the slack are unchanged.

## 13. Channel step 7 (2026-11-30; human ruling on the SA reverse modes)
- Human ruling: the `SAChannel1D` row declares `jvp` only. Its P11-C01 Taylor case fails the R1 margin (mu 2.9e-4
  against h0 max|d| 2.53e-2; start ratio 10.9, p1 1.683); fallback (a) cannot reach the margin because the wall
  drives nu~ down within one step. The P11-C01 harness is unchanged. The laminar row keeps its reverse modes.
- Conductor ruling on the zero-size leaf: the laminar channel state carries `q = None` (no closure variable) rather
  than a `(0, m)` array, so the shared invariant harness and the Newton solver need no zero-size handling; the
  `NonEmptyNewton` adapter is dropped.
- Gap fills accepted: Newton `atol` rounded down to a power of 2 (shared compilation); `solve_channel` computes
  `atol` eagerly (not under an outer jit); `limits()` built at the smoke parameters (Re_tau = 180);
  `make_channel(kind, n, beta)` with `channel_params(model, re_tau)`; private abstract `_closure_rhs` for step 8; the
  row tests go to tests/unit/registry/test_turbulence_rows.py once step 6 is on main.
Outcome (2026-11-30, step 6, 8c15309). dt 0.05 with 40 steps failed: the helper floor `100 * roundoff_atol(n_steps
16 ops_per_step, max |s|)` grows with the step count, which left 2 (k-epsilon), 1 (SST) and 1 (Wilcox 2006) levels
above the floor (floors 7.31e-10, 8.90e-9, 9.82e-9). The replacement order was fixed before any run and each
candidate was measured with the actual `_dt_independence` helper. (1) dt 0.1, 20 steps (T = 2): k-epsilon fails
(differences 1.962e-6, 1.022e-7, 5.837e-9, 3.487e-10; floor 3.656e-10; 3 levels; order 4.196, outside the slack),
SST passes (3 levels, 3.988) and Wilcox 2006 fails (2 levels; 3.074e-9 is below the floor 4.909e-9). (2) dt 0.1,
10 steps (T = 1) passes all three. k-epsilon: differences 4.455e-6, 2.540e-7, 1.514e-8, 9.241e-10, floor 2.797e-10,
4 levels, order 4.077. SST: 2.370e-6, 1.502e-7, 9.421e-9, 5.893e-10, floor 3.290e-9, 3 levels, order 3.987. Wilcox
2006: 1.412e-6, 8.917e-8, 5.587e-9, 3.494e-10, floor 3.535e-9, 3 levels, order 3.991; its third level is 1.6x above
the floor. Selected: dt 0.1, 10 steps for all three rows, which supersedes the T = 2 ruling above.

## 14. Spike S-SST outcome: pre-registered fallback (c) (2026-11-30, conductor)
Scratch only (scratchpad sst/). Default guess: NaN at the first pseudo step (178, n 65; omega_wall 4.4e6, guess
residual 2.3e10). Fallback (a), SA-profile guess: NaN. Fallback (b), `PSEUDO_DTS` from 1e-5: converges at (178, 65)
(residual 1.39e-2 < atol 0.25, positive, stress defect 2.76e-13, sublayer slope 2.0005, U_c 17.648630), (587, 65)
(slope 2.238, outside the slack) and (587, 129) (slope 2.008, U_c 20.497404), but is NaN at (178, 129); n 257 not
run. Fallback (c) applies as pre-registered: SST leaves P10-C04 (SA only, amendment) and keeps its row and its C02
and C03 claims. Step 8 builds `SSTChannel1D` and its row with `PSEUDO_DTS` from 1e-5 and a smoke case at Re_tau 178,
n 65 (the converged case); `d_129` and the SST gap are not computed.

## 15. Step 14 LES rows (2026-11-30, conductor, from 81ae3aa)
- Amendment 1 corrected: `LimitSpec.params_override` applies to the full-model run (default: params unchanged);
  C_s = 0 and C_w = 0 can only be expressed there. The reduced run is unchanged. Smagorinsky and WALE limits match
  the base model bitwise.
- The dynamic row's smoke case gives <LM>/<MM> between -1.49e-3 and -1.84e-3 throughout (amendment 11 margin),
  so the clipped coefficient is 0 at every step and the dynamic row reduces to the base model on its smoke case;
  its conservation, sweep and AD claims are exercised on that path only. The test records and asserts the negative
  margin. The contract's smoke case is kept; this is reported at the Phase 10 gate.
- The smoke-case wall-time assertion (< 10 s) is dropped from the unit test; budgets are decided at step B.
  Public additions: `eddy_viscosity`, `linear_part`, `delta` (Delta = L / N).

## 16. SST channel step 8 (2026-11-30; human rulings)
- Human ruling: the SST channel row declares `jvp` only (R1 margin mu 1.103e-3 against h0 max|d| 2.633e-2; the
  dot-product test passes, defect 1.26e-11 against 4.26e-4). The P11-C01 harness is unchanged.
- Human ruling: the SST row claims positivity only; its limits claim is dropped as a measured limitation (Newton's
  dense LU step makes k about -5e-14 and the next Jacobian is NaN).
- Conductor: the `sqrt(k)` guard at k = 0 in `k_omega_sst.py` is accepted (unchanged for k > 0); smoke case Re_tau
  178.12, n 65, beta 3, BE dt 1e-5, 8 steps (the SA dt 1e-2 diverges); `solve_channel(pseudo_dts=None)` uses the
  model's own ladder (`SST_PSEUDO_DTS` for SST). Step 7's missing channel keys in `RANS_KEYS` are added.

## 17. Steps 17, 18, 20 (2026-11-30, conductor)
- Step 18 (5fc30b7): the contract's `test_sst_nu_t_vanishes_at_wall` is not written, because C03 covers SA and
  laminar only (amendment 16); the expected-set test asserts SST claims no limits.
- Step 20 (a66561a; commit message says 35 tests, the file has 32, all pass): the SA and SST channel rows are tested
  in jvp only; the jvp against <grad J, d> comparison needs vjp_implicit, undeclared by amendments 13 and 16. SST
  channel converges at n 33. Decay t0 is n(c) k0 / (-dk/dt(0)); the exponent-derivative check runs inside each
  decay mode test.

## 18. Dynamic LES smoke case with a positive coefficient (2026-12-01; human ruling, pre-registered before any run)
Human ruling (2026-12-01): amendment 15's dynamic smoke case clips C_s^2 to 0 at every step, so the
`les3d.dynamic.etdrk4` row never exercises its dynamic term. Choose a smoke case where the dynamic coefficient is
positive, fixed before running. The smagorinsky and wale smoke cases are unchanged.
- Candidate family: the random-phase field of `tests/unit/turbulence/les/test_germano.py`,
  `R3(seed, k0 = 3, amp = 1.0, mean (0.3, -0.2, 0.1))` (seed 4 gave +5.0e-3 there, at N = 16 with width 2 h).
- Case: N = 16 (two_thirds cutoff K = 5; N = 8 has K = 2 and would truncate k0 = 3), nu = 0.05, two_thirds,
  ETDRK4(16 contour points, radius 1), dt = 0.02, 4 steps, objective kinetic energy, `params = {}`. The model's
  width is Delta = L / N = h (not the 2 h of the unit test), so the seed-4 sign is not inherited; the rule decides.
- Pass rule: Lilly's unclipped ratio <LM>/<MM> > 0 at all 5 states of the smoke run (t = 0, dt, ..., 4 dt),
  measured with the public pieces of `test_models._lilly_ratio`; the minimum margin is recorded.
- Fallback order, fixed now: seed 4, then seed 0, then seed 1; take the first seed that passes. If none passes,
  stop and report; no further tuning (no change of k0, amp, N, nu, dt or steps).
- Budget: under the 10 s generated-case budget where feasible; the measured time is recorded (informational on the
  loaded laptop).
- The old case (R3(7, 2, 2), N = 8) stays recorded by a separate test asserting it clips to 0 (documentation).
- Outcome (2026-12-02, 43444ae): seed 4 fails (<LM>/<MM> -1.542e-3 at t = 0 rising to -2.006e-4 at t = 0.08);
  seed 0 passes and is selected (+1.450e-3, +1.740e-3, +2.022e-3, +2.295e-3, +2.559e-3; min margin +1.450e-3);
  seed 1 was not run. Smoke run 0.49 s after compile (15.2 s with compile, loaded laptop). On the new case the
  dynamic term is active: SGS dissipation 6.818e-4, energy identity defect 6.1e-17 (rate_LES -0.09679,
  rate_base -0.09611). Reruns, as measured: generated `conservation` 1 passed; P11-C01 Taylor vjp_unrolled and
  vjp_checkpointed p0 0.9933, p1 2.0000, start ratio 48.68 (J0 269.05, dJ -0.30368, h0 0.01); dot product
  defects 5.7e-14 and 4.3e-14 against tol 4.27e-7 (scale 1.355e4); `test_turbulence_coeffs.py -k dynamic` selects
  only the undeclared vjp_implicit check (1 passed; the dynamic row has no coefficient to differentiate);
  les/test_models.py 50 passed. Tie check for the Taylor sweep: at x0 +/- h0 d (the sweep's largest step, d from
  key(0)) the ratio stays within 1.4495e-3 to 2.5600e-3 at every step, so no Taylor case is near the clip tie.
  The old seed-7 case stays recorded as clipping to 0 (-1.49e-3 to -1.84e-3) by a separate slow test.
- Stale prose, not changed here: docs/book/turbulence/04_les.ipynb still describes and shows output for the old
  clipped case (SGS dissipation 0); it needs a re-execution.

## 19. Amendment 12 superseded (2026-12-02, conductor, from the Phase 10 verifier)
Amendment 12's "keep T = 2, dt 0.05, 40 steps" was superseded before any commit: dt 0.05 x 40 failed the helper's
floor rule, and the conductor then fixed the order (1) dt 0.1 x 20 (T = 2), (2) dt 0.1 x 10 (T = 1) before those runs;
(1) failed, (2) passed and is the committed smoke case (see the outcome under amendment 13). The order claim and the
slack are unchanged.
