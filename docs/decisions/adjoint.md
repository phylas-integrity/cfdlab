# Adjoint and UQ decisions (Phase 11)

Recorded by the conductor at Phase 11 build step 0 (2026-11-24), from docs/design/phase-11.md section 1 (contract
revision 3, CONTRACT-OK after verifier review 2). These bind every later phase whose rows enter the Phase 11 sweeps.

1. Generic objective. The registry-wide P11-C01 sweeps (tests/ad/test_taylor.py, appended, and
   tests/ad/test_dot_product.py) use one objective for every row: `J(x) = mean(Phi(x)^2) + <c, Phi(x)>`, with
   `Phi` the real view (`cfdlab.adjoint.realview`) of the final state of `integrate(case.model, case.stepper, ...)`
   from the real view `x` of `case.state0`, and `c` a fixed random vector (key 5, scaled by 1/sqrt(M)). The linear
   term makes the reverse pass carry a non-trivial cotangent and gives the Boussinesq row an admissible Taylor
   step (without it none exists).
2. `h0` ladder. The Taylor step is the first of `(1e-2, 1e-3, 1e-4, 1e-5)` meeting the Phase 06 start condition
   `h0 |dJ| / r1(h0) >= 10` (asserted with `assert_positive`); slopes are then asserted on `hs = h0 2^-k`, `k = 0..4`.
   There is no per-row `h0` table, so rows added by later phases are covered without editing the file. The ladder
   never retries a failed slope at another `h0`.
3. `fv1d` exclusion. The `fv1d.*` rows are excluded from the appended Taylor sweep, because Phase 03's tests in the
   same file Taylor-test them with a smooth direction and a white-noise direction breaks the WENO rows (WENO-Z
   advection p1 2.546 / 1.684 / 2.072 / 1.665 over the ladder; WENO5-JS Burgers p1 1.299 at 1e-2). The appended test ids are
   `<key>-<mode>` and never contain `fv1d`, so P03-C11's `-k fv1d` still selects exactly its own tests; the step-14
   worker checks it with `--collect-only -k fv1d` (the Phase 03 count is unchanged). The dot-product sweep (a linear identity, no step choice) covers every reverse row,
   `fv1d.*` included.
4. `Case.objective` finding. `case.objective` is not uniform across families: it is a rollout objective for the fv,
   spectral and dg rows, but a quantity of the state alone (a snapshot observable) for `fd2d.ins.mac.projection`,
   `fd2d.ins.vorticity.arakawa` and `fd2d.boussinesq.mac.projection`. `Case.objective` keeps its meaning; tests that
   need a uniform differentiable objective use decision 1.
5. Test-local models. Phase 11 adds no registry row and no final `AbstractModel` to `cfdlab`. Test problems that
   need a model (the pseudo-time Bratu model of P11-C05) are test-local finals (the Phase 07 `_OperatorModel`
   precedent), so tests/invariants/test_generated_invariants.py and its 2026-11-23 budget are untouched.
