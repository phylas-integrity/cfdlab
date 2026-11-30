# Reduced-order model and machine learning decisions (Phase 12)

Recorded by the conductor at Phase 12 build step 0 (2026-11-28), from docs/design/phase-12.md revision 2 (one
verifier pass, then the build, under the human ruling of 2026-11-26): sections 1 (decisions 4 and 5), 8 (P12-C02,
C05, C06, C08), 9, 12, 16 (Q1, Q2, Q3, Q5) and 17 (rulings of contract review 1). Later amendments go to
docs/decisions/phase12-contract-amendments.md. src/cfdlab/testing/tolerances.py is not changed.

## P12-C05: frozen baseline `PINN_E_BASE` (Q2, section 17)

The "logged baseline" of P12-C05 is a frozen contract value (Q2, ruled in review 1), read in
tests/validation/ml/test_pinn_burgers.py through the named module constant `PINN_E_BASE`; the measured error is
logged.

- Value: `E_base = 2 x 7.74e-5 = 1.55e-4`.
- Factor-2 source: section 1 decision 4. The learned-model criteria (P12-C05, C07, C08) use fixed keys, fixed data,
  fixed step counts and thresholds pre-registered from the prototype; the build must reproduce each measured
  magnitude within a factor of 2. `E_base` is twice the prototype's measured error after BFGS, 7.74e-5.
- Configuration (fixed, section 8 P12-C05): `nu = 0.1 / pi`; `MLP((2, 20, 20, 20, 1), "tanh", key(0))`;
  `burgers_pinn_data(key(1), 2000, 100, 100)`; `train_adam` 10000 steps, `lr = 1e-3`; then `refine_bfgs`
  `max_steps = 2000`, `rtol = atol = 1e-10`. Error: relative L2 on the grid `x = linspace(-1, 1, 256)`, `t =
  linspace(0, 1, 101)` against `burgers_cole_hopf(n_terms = 60)` (exact solution for `u0 = -sin(pi x)`,
  `u(+-1) = 0`). Training in float64, CPU, one compile per loop (`lax.scan`).
- Adam history (prototype, relative L2 error every 1000 steps; not monotone): 9.8e-2, 2.2e-2, 8.9e-3, 4.9e-3,
  5.8e-3, 2.9e-3, 2.7e-3, 2.3e-3, 5.7e-3, 1.9e-3. Initial error 0.882; after Adam 1.90e-3.
- BFGS history (prototype): 2000 steps (cap reached), final error 7.74e-5, loss 2.73e-7. Runtime 240 s (Adam) plus
  64 s (BFGS) loaded. Adam alone stalls near 2e-3 and oscillates; BFGS after Adam is needed to reach 1e-4 (section
  9 finding 6).
- Assertions: `assert_positive([E_base - err], scale = E_base)`; training effect `assert_positive([0.01 err_init -
  err], scale = err_init)`. `err`, `err_adam`, the final loss and the BFGS step count are logged to
  artifacts/test_metrics.jsonl through the helpers.
- A build value above `E_base` is an amendment with the measured Adam and BFGS histories (risk R1), never a
  re-seed or more steps.

## Non-vacuity floors recorded as controls (section 17)

- P12-C02b ratio 0.03: `assert_positive(max_k e_k / bound - 0.03, scale = 1)` for each `r in (4, 8, 12, 16)`, so
  the Galerkin bound is within a factor 35 of the error (prototype `max_k e_k / bound`: 0.112, 0.064, 0.107, 0.152).
  `r = 24` is excluded (its error 2.2e-14 is at the round-off floor).
- P12-C05 factor 0.01: `assert_positive([0.01 err_init - err], scale = err_init)` (training effect).

## P12-C02b: discrete Galerkin bound derivation (section 8 P12-C02, section 9 finding 3)

For a linear step map `M` with `||M||_W <= 1`, the discrete Galerkin ROM `a_{k+1} = V^T W M V a_k`, `a_0 = V^T W
u_0`, `P = V V^T W`, the error splits as `e_k = (I - P) u_k + theta_k` with `theta_{k+1} = P M theta_k + P M (I - P)
u_k`, `theta_0 = 0`, so `||theta_k||_W <= sum_{m<k} ||(I - P) u_m||_W <= sqrt(k) (sum_m ||(I - P) u_m||_W^2)^{1/2}`
and, with the snapshots `u_0..u_K` as POD data, `||e_k||_W <= (1 + sqrt(k)) sqrt(E_r)`, `E_r =
discarded_energy(pod, r)`. It is the bound for the step-map ROM, not for the RK-integrated continuous ROM (`R(dt V^T
W A V) != V^T W R(dt A) V`), hence `GalerkinStepMap`. Preconditions asserted in the test: `||M||_2` from `jax.jacfwd`
of the step (uniform `w`, so the `W`-norm is the 2-norm) by `assert_roundoff(max(0, sigma_max - 1), scale = 1,
n_ops = model.ops_per_step())`, and the derived stability polynomial `|R(c (e^{-i theta_k} - 1))| <= 1` for all 64
`k`. Assertion for `r in (4, 8, 12, 16)` and every `k <= 80`: `assert_positive(bound - e_k, scale = bound)`.

## P12-C06: depth-4 aliasing diagnostic (Q3, section 17)

Invariance is gated at round-off by row 1 (depth 1, `f_128[::2]` vs `f_64`) and row 2 (depth 4, `f_256[::2]` vs
`f_128`). The depth-4 64-to-128 difference (`f_128[::2]` vs `f_64`; prototype 5.8e-10, 1.7e-9 relative) is
aliasing, not round-off: GELU creates harmonics above the 64-point Nyquist that fold onto the retained modes (it
vanishes from `n = 128` on). It is a logged diagnostic only (test_metrics.jsonl), not asserted, with no tolerance.

## P12-C08: energy band and sign-flipped control (Q5, section 17)

- Band computed in the test (factor 1: the emulator's energy is no worse than the uncorrected coarse solver's):
  `assert_within_band(E_corr(t_n), ref = E_ref(t_n), band = abs(E_coarse(t_n) - E_ref(t_n)), band_kind =
  "proposed")` per held-out IC and step `n <= H`, horizon `H = 64` coarse steps (twice the training length).
  `E_ref` from the restricted fine trajectory and `E_coarse` from the uncorrected `SSPRK3` rollout of the same IC.
  This replaces revision 1's 10 % band. A longer horizon needs a new measurement.
- Negative control (must fail the band, asserted with `pytest.raises(AssertionError)`): the sign-flipped closure,
  `CorrectedStepper` with the trained closure's `conv2` weight and bias negated, on the same ICs.
- Build-time check (step 19, before merge, recorded in docs/decisions/phase12-contract-amendments.md): all 8 ICs
  inside the band at every step, including the first steps where `E_coarse - E_ref` is smallest, and the
  sign-flipped control outside it for at least one IC; a failure of either is an amendment with the measurements.

## No optax (Q1, sections 1, 9 and 12)

optax (extra `ml`) is locked but not installed (`importlib.util.find_spec("optax")` is None under `uv run`). The
`ml` extra is not installed; `ml.optim` implements Adam (PyTree maps) and BFGS comes from Optimistix (0.1.0,
installed), which cover every criterion. Equinox, Optimistix and JAX are the only libraries used. Installing the
extra changes init.sh and the CI sync for every agent's environment and is a human decision; an amendment could
then swap the optimizer behind the same `train_adam` signature.
