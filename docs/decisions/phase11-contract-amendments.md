# Phase 11 contract amendments

1. Step 2 (e32898e, adjoint.checkpoint): tests/unit/adjoint/test_checkpoint.py, 54 cases, took about 170 s on the
   loaded laptop (largest case 5.3 s; mostly compilation), over the 60 s fast-file rule. Conductor ruling (Phase 07
   amendments 6 and 9 precedent): committed as measured, re-timed on an idle machine before the Phase 11 gate; if
   the fast part stays over 60 s there, its slowest cases are marked slow by measurement (no size or case count is
   reduced). The added ValueError rule `n_steps < 1` (every policy and `balanced_two_level`) is accepted as a
   stricter check.

2. Step 1 (c7b20fb, adjoint.realview), contract section 3.1 correction: `jax.linear_transpose(unflatten)` equals
   `flatten_real` bitwise only for real trees. JAX transposes with the bilinear pairing `Re sum(c y)` (no
   conjugate), so for complex and mixed trees the transpose of `unflatten` at cotangent `c` is
   `flatten_real(conj(c))` (measured on jax 0.12.0.1: `lax.complex(x[:2], x[2:])` at `c = [1+2j, 3+4j]` transposes to
   `[1, 3, -2, -4]`). The tests assert the real case as `flatten_real(c)` and the complex and mixed cases as
   `flatten_real(conj(c))`, both bitwise, plus `jax.grad` of `Re sum conj(c) unflatten(x)` equals `flatten_real(c)`
   bitwise (the adjoint pair under the Hermitian inner product of the section 3.1 vdot test). No later step is
   affected: every Phase 11 use goes through real vectors. The property test (73 s loaded) is marked slow by
   measurement.

3. Step 6 (d8ff0fd, uq.pce): fast part about 70 s on the loaded laptop and two check_grads cases (11.8 s, 10.5 s)
   marked slow from loaded timings. Same ruling as amendment 1: committed as measured; the idle re-time before the
   gate decides the file rule and both marks. Contract interpretation accepted: the "rule dimension" ValueError is
   enforced in `hermite_basis` (points vs indices), so it fires from `fit_pce` and `PolynomialChaos.__call__`;
   total-degree indices are ordered by degree, then descending lexicographic (first variable leads).

4. Step 4 (da0cffe, adjoint.taylor). (a) Runtime: tests/unit/adjoint/test_taylor_utils.py 87 s on the loaded laptop,
   largest case 5.0 s, nothing marked slow; same ruling as amendment 1. (b) Section 3.2 negative control: JAX refuses
   `jax.jvp` on a `custom_vjp` function, so the wrong-adjoint map is built with `lax.custom_linear_solve` (identity in
   value and tangent, `transpose_solve = 2 id`), giving `J v = A v` and `J^T w = 2 A^T w` through the real `jvp` and
   `vjp` paths; the defect 8.27e-2 against tol 7.93e-13 raises as required. (c) Section 3.2 correction: the
   scaled-derivative ratio tends to 3, not 2 (the ratio divides by the derivative under test, 1.5 dJ, so the limit
   is 1.5 / 0.5; measured 3.216, 3.020, 3.002, 3.000); the assertion (1 < ratio < 10 and `select_h0` raises
   ValueError) is unchanged.

5. Step 8 (e832bd3, adjoint.jacobian_spectrum): file about 206 s on the loaded laptop (largest case 7.1 s, nothing
   marked slow); same ruling as amendment 1. Accepted interpretations: the sketch width is capped at
   `min(k + oversample, m, n)` (the contract does not say what happens when `k + oversample` exceeds the matrix
   size); `f` is traced once more by `jax.eval_shape` for the `k` check, so dense traces `f` twice and randomized
   `power_iters + 3` times, pinned by `test_trace_count_bounded`. Randomized defect 6.66e-16 (contract 4.4e-16,
   inside the factor-2 reproduction rule); negative control (no power iterations) 6.68e-7 fails as required.

6. Step 9 (c1cd176, uq.montecarlo): fast part 50.4 s loaded; two cases (check_grads 26.5 s, shapes/jit/vmap 13.8 s)
   marked slow from loaded timings; same ruling as amendment 1 (marks decided at the idle re-time). Samples are drawn
   in the default float dtype (the signature has no dtype argument) and the estimate keeps the dtype of `f`'s output.

7. Step 7 (2840de7, adjoint.steady_ift): 25 passed (IFT gradient vs dense jacfwd/jacrev to 1.4e-17; pseudo-time
   gradient equals IFT to 2.1e-16 for Unrolled and TwoLevel). About 161 s loaded; four cases 15 to 17 s loaded (9 to
   12 s on a lighter run), unmarked; same ruling as amendment 1 (the idle re-time decides the file rule and any slow
   mark). The Taylor start ratio was checked by hand (604) because step 4 was not on the worker's base; the step 19
   gate test uses `adjoint.taylor.select_h0`.

8. Step 11 (29fedd2, uq.sbc): 16 passed; exact conjugate posterior uniform (worst bin |z| 2.40 at 5 SE),
   overconfident (|z| 18.1) and biased (|z| 46.9) controls raise. Accepted stricter check: ValueError at trace time
   when `prior_sample` does not return a 1-D vector or `posterior_sample` does not return `(n_draws, d)` (otherwise a
   wrong shape broadcasts silently into meaningless ranks).

9. Step 12 (dcffe0c, uq.hmc_bridge): 49 passed; no blackjax or numpyro import; `run_nuts` is a `# PHASE2:` comment
   block outside `__all__`. Accepted: the logit bijection is evaluated two-sided (`upper - (upper - lower)
   sigmoid(-z)` for z >= 0, `lower + (upper - lower) sigmoid(z)` otherwise; same value as the contract formula,
   guaranteed inside [lower, upper] under rounding); added ValueError rules (finite logit bounds, transforms and names
   of equal length, bounds of shape (n,)) are stricter; bounds checks run only on concrete bounds (skipped under jit
   with traced bounds, the repo's TracerArrayConversionError pattern); one check_grads case marked slow from loaded
   timings (ruling as amendment 1).

10. Step 10 (7a07170, uq.laplace): 20 passed; Laplace equals the closed-form linear-Gaussian posterior at round-off
    (Newton and OneStepNewton). File 102 s loaded, largest case 8.5 s; ruling as amendment 1. The Woodbury gain-form
    covariance check uses as scale the summed magnitude of the cancelling terms, |C0| + |K G C0| (4.09), not |C|
    (9.4e-3): the contract section 2.2 round-off scale rule (precedent Phase 09 amendment 3), not a new tolerance.
    Shape-mismatch ValueError rules are asserted on the unwrapped function (`__wrapped__`) because the jaxtyping hook
    raises TypeCheckError first; the hooked call is asserted to raise either error.

11. Step 13 (9ac1aa4, uq.ensembles): 35 passed; vmap ensemble equals a jitted single-member rollout bitwise for all
    three checkpoint policies. File 106 to 157 s loaded, two cases 10.7 and 14.0 s on one loaded run (under 8.6 s on
    the other), unmarked; ruling as amendment 1. Accepted stricter checks: ValueError for integer or boolean leaves in
    `perturbed_states` (section 2.2 inexact-leaf rule), and in `ensemble_rollout` for a batched leaf with no leading
    axis or an empty batch.

12. Step 15 (95868d7, tests/ad/test_dot_product.py, P11-C01): 39 passed (38 dot-product cases, 19 reverse rows in
    both modes, plus the pair-count test). Section 17 build-time check: the Roe row
    `fv1d.euler.roe_harten.muscl_vanleer.ssprk3` defect 1.78e-15 (unrolled) and 4.57e-13 (checkpointed) against tol
    2.33e-7 (scale 224.3, n_ops 936384): passes, no amendment needed. Every defect is within the factor-2
    reproduction rule of the contract prototypes except fv1d Euler pc unrolled (4.4e-15 against 8.9e-16; both about
    1e-8 of tolerance). The registry has 31 rows (26 at contract time plus Phase 04's five jvp-only compressible
    rows); the reverse count is unchanged. Both sides of each identity use `case_rollout(case, flag)` per mode
    (section 6), not the prototype's mixed setup. Rows outside `FAST_KEYS` are slow by default, so a later phase's
    reverse row is slow until measured; the fast part (about 62 s loaded) is decided at the idle re-time.

13. Step 17 (P11-C03) section 17 build-time check: TwoLevel memory below Unrolled holds on `spectral.burgers1d`
    (130.8 against 405.7 states) but not on `dg2d.advection.upwind.p2.ssprk3` (14.74 against 13.72 states; gradients
    equal on both). Hypothesis (step 17 worker): the dg2d upwind step is linear, so the reverse pass of the unrolled
    rollout keeps no state-sized per-step residuals (13.7 states for 16 steps), and checkpointing only adds overhead.
    Conductor ruling, conditional on the mechanism being confirmed first (no post-hoc row swap without it): the
    step 17 worker shows that one step's VJP residuals (`jax.vjp` closure leaves, or the backward jaxpr inputs) hold
    no state-sized array for the dg2d row and at least one for a nonlinear row. If confirmed, the "TwoLevel below
    Unrolled" assertion applies to rows whose reverse pass stores state-sized residuals; the second registry row
    becomes `spectral.ins2d` vorticity (nonlinear, 2D, reverse mode), the residual-count check is asserted alongside,
    and the dg2d measurement is kept as a logged, explained case (linear: no residuals). If not confirmed, the step
    stops for a further ruling.

14. Steps 17 (9fa5721) and 20 (c8b05f0). Step 17, P11-C03: amendment 13 mechanism confirmed (x-dependent, at least
    half-state-sized leaves of one step's `jax.vjp` closure: 0 for dg2d upwind, 8 for spectral.burgers1d, 16 for
    spectral.ins2d.vorticity; asserted as integer counts in `test_step_residuals`); TwoLevel below Unrolled asserted on
    burgers1d (130.8 against 405.7 states) and ins2d.vorticity (97.1 against 324.2); dg2d logged (14.74 against 13.72).
    Step 20, P11-C06: section 17 build-time check passes (MC rate fit with the heat map's actual a: 0.5075, monotone);
    accepted: the p = 1 case asserts that no degree >= 2 index exists (the contract's 0.0 was vacuous), the quadratic
    test uses n_ops = q (b + 9), and `test_mc_rate` (11.6 to 17.5 s loaded) is decided at the idle re-time.

15. Step 16 (P11-C02 `test_heat_kernel_tail`) correction: the contract's `scale = t(T)` contradicts its own section
    2.2 round-off scale rule. The asserted quantity g_j - h G_j cancels terms of size about 0.28, so its round-off
    (4.45e-18 at T = 0.5) exceeds the tolerance built on t(0.5) = 1.7e-6 (9.7e-19). Ruling (precedent Phase 09
    amendment 3, Phase 11 amendment 10): both tail assertions use scale `max_i (|g_i| + |h G_i|)` (0.554 at T = 0.5,
    tol 3.1e-13; 1.618 at T = 0.05, tol 8.3e-13), with n_ops unchanged. The bound stays about seven orders of
    magnitude tighter than the tail itself, and the tail-scaled-by-1.001 control still fails. The tail term count is
    computed by the loop that stops when `e^{-nu k^2 T} < u t` (38 at T = 0.5, 164 at T = 0.05, as amendment
    text of revision 3 states). Section 17 checks pass: Roe (rho, m, E) 1.4e-17 to 1.8e-17 and HLLC WENO-Z 4.7e-16 to
    9.7e-16 against tol 1.62e-11; the ViscousBurgers negative control (7.70e-5) raises. Fast part 71 to 80 s loaded
    (no case above 4.4 s); ruling as amendment 1.

16. `case_rollout` (320e7a2) differentiates only the inexact part of the state: the state is split with a private
    dtype check (`_is_inexact_leaf`; `eqx.is_inexact_array_like` raises on tracers under jit and
    `eqx.is_inexact_array` would drop Python float leaves) and bool or integer leaves are carried unchanged. realview's
    ValueError rule is unchanged. Tests: an SPH state with bool leaves rolls out bitwise equal to `integrate` with a
    finite gradient; the pure-float fv1d rollout is bitwise unchanged. P11-C01 after the later-phase rows: the seven
    non-KBC LBM rows pass both sweeps; the KBC rows (Phase 08 amendment 9) and delta-SPH reverse modes (Phase 09
    amendment 16) are withdrawn claims, not exemptions.
