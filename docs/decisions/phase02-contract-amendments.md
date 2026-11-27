# Phase 02 contract amendments

Deviations from docs/design/phase-02.md accepted by the conductor during the build. The Phase 02 gate verifier
reviews each one.

## 2026-11-18 Step 20 (testing/jaxprs)

1. `backward_jaxpr` returns the jaxpr of `jax.vjp` including the forward pass it linearizes around, so a
   lineax solve appears twice (forward and adjoint). Step 28 (P02-C11) must expect 2 solve primitives per
   implicit solve in this jaxpr, or count on a forward-only jaxpr. Measured on a 6x6 toy: lineax CG 28
   equations for max_steps 100 and 1000 (2 linear_solve, 0 scan); custom_linear_solve around a while_loop
   157 equations for 10 and 100 iterations; unrolled negative control 134 vs 219 equations.
2. In jax 0.12.0.1 `ClosedJaxpr` is `jax.extend.core.Jaxpr`; the helpers are typed with it.

## 2026-11-18 Step 1 (time/tableaus)

3. ARK3(2)4L[2]SA implicit a31: the value recalled from memory failed the row sum by 8.1e-12; the module uses
   2482146537699/9633857693947, which agrees with the SUNDIALS 40-digit table (BSD-3, used as data only) to
   1.7e-26. Resolved 2026-11-18: the auditor read NASA/TM-2001-211038 (Kennedy and Carpenter, July 2001,
   ntrs.nasa.gov 20010075154, PDF p. 51, Appendix D, table ARK3(2)4L[2]SA - ESDIRK; journal Appendix C) from the
   rendered page image (text layer OCR is wrong), and the conductor checked the image: printed a31 =
   2746238789719/10658868560708. The recalled value had a wrong denominator tail (...1042); the SUNDIALS-derived
   rational was a different rational within 9.7e-27. All other explicit and implicit coefficients, b and c match
   the printed table exactly. The module and its test now use the printed a31 (row-sum defect -7.4e-27 exact,
   inside the gamma_s bound); tests/unit/time/test_tableaus.py 87 passed.
4. Thirteen tableaus (WILLIAMSON_LSRK3 counted separately); coupling_conditions returns 8 keys.

## 2026-11-18 Step 16 (linalg/fft_poisson)

5. Section 4.6 lists FFT, DST-II and DCT-II only, but two P02-C09 cases (ND x DD, DN x NN) have Neumann on one
   side of an axis and Dirichlet on the other. Those axes use DCT-IV / DST-IV built from one complex length-2n
   FFT (Makhoul 1980, doi:10.1109/TASSP.1980.1163351), with PoissonProblem.eigenvalues
   (4/h^2) sin^2(pi(2k+1)/(4n)), matching the hand-formula matrices at n = 1, 2, 7, 8. Measured (jax 0.12.0.1):
   jax.scipy.fft provides only DCT types 2 (types 1, 3, 4 raise NotImplementedError) and no DST. Residuals in all
   seven C09 cases are 0.84 to 1.64 u x scale (tolerances 1.2e-12 to 6.7e-12).

## 2026-11-18 Step 6 (nonlinear/jfnk)

6. After replacing literal 1e-6 config tolerances with a named constant (guard finding), the worker reran only the
   11 affected tests; the conductor reran the full file at merge: tests/unit/nonlinear/test_newton.py and
   tests/unit/linalg/test_fft_poisson.py 86 passed.

## 2026-11-18 Step 12 (time/symplectic)

7. Contract section 2.2 says symplectic steppers evaluate both model parts, section 3.6 says implicit_rhs must be
   zero. VelocityVerlet uses explicit_rhs + implicit_rhs as the force; identical when implicit_rhs is zero, and
   test_both_parts_advanced covers the nonzero case. The docstring requires the combined right-hand side to stay
   separable. Measured: time reversal 1.4e-16, symplecticity J^T Omega J - Omega 2.2e-16 (tol 9.5e-13).

## 2026-11-18 Step 19 (testing/problems)

8. API details the contract left open, accepted: fixed constants as static fields with defaults
   (ForcedRiccati(lam=(-1,-3), omega=2), HarmonicOscillator(omega=1.0), HarmonicEnergy(omega=1.0),
   VerletModifiedEnergy(h, omega=1.0), UpwindAdvection1D(n, a=1.0), KuramotoSivashinsky(n));
   helper methods exact_solution, limit_solution, coordinates, initial_state, to_physical; three extra
   ValueError rules (KS n even and >= 4; UpwindAdvection1D a > 0 and n >= 1; HarmonicOscillator omega > 0);
   bratu_residual casts lam to the dtype of u; bratu_residual_scale uses |lam|. Two tests over 10 s are marked
   slow (test_bratu_check_grads 11.0 s, test_bratu_dtype_jit_vmap 10.2 s). 167 passed; worst round-off ratio
   6.6e-17 / 1.3e-16.

## 2026-11-19 Step 27 (P02-C10 gate test)

9. All gate values reproduce (n=16: window k=1..3, fit 1.9836, C_k spread 1.261; n=24 1.9844, n=32 1.9846). Two
   non-gate values differ from the contract prototypes and are recorded in solvers.md (iii): the GMRES
   relative-tolerance stagnation figures, and the DenseLU reference residual (1.37e-13 vs 2.9e-13). n_ops_hint
   for n = 24 and 32 is n^2 (the contract's 256 generalized). Six full-history tests are marked slow (13-15 s).

## 2026-11-19 Step 25 (P02-C05 gate test)

10. KS ETDRK4 fit 3.969 (local 3.91..4.00), floor margin 3.76, reference self-difference 3.27e-11 (contract 3.1e-11).
    Differences from the contract, none changing pass/fail: (a) the 50-digit mpmath phi reference is itself
    off by about 2.1e-15 at z = 1e-12 (120-digit cross-check), 100x below the tolerance 1.8e-13; (b) n_ops = 43 for
    every k, as written in the contract; (c) the contract's z list has 28 points (finding 6 says 31); (d) direct
    phi_2 control error 0.50 (contract 1.0); (e) KS contour settings n_points=32, radius=1 (P02-C01 values).

## 2026-11-19 Step 9 (time/implicit)

11. Stiff-point round-off scale (affects step 22, P02-C02). The contract's stability-function scale
    (sum|p_k||z|^k + |R| sum|q_k||z|^k)/|Q| assumes a direct stage solve. The steppers solve each stage by a
    Newton/linearly implicit step from the mandated guess `base`, which cancels terms of size |base|, so the
    attained round-off is about u |base|, not u |R|. At z = -1e6: BackwardEuler defect 1.6e-16 vs contract-scale
    tolerance 5.3e-20; CrankNicolson 5.8e-11 vs 8.0e-14 (NumPy reproduces 5.8e-11 exactly, so it is the algorithm,
    not a bug). The honest scale is the summed term magnitudes, max(contract scale, 2 max_i |base_i|), used in
    tests/unit/time/test_implicit.py. Step 22 uses the same scale for its large-negative-z set; the gate verifier
    reviews it. All four one-step tableaus have last row = b, so a step returns the last stage value (exact
    identity, avoids an O(|z|) cancellation).
12. jax.checking_leaks reports a leaked tracer for a bare NewtonSolver.root (held by equinox's while-loop cache,
    outside any stepper); the stepper leak test uses OneStepNewton. Recorded as a TESTING_STANDARDS checklist
    limitation for optimistix-based solvers.

## 2026-11-19 Steps 21, 23, 24 (gate tests C01, C03, C04)

13. C01: all 18 methods within 0.15 (e.g. RK4 4.054, ETDRK4 3.968, IMEXARK3 2.959), margins as in the contract
    (tightest ETDRK4 3.26, RK4 4.51), integrate equals the step loop bitwise at the window ends. Implicit and IMEX
    cases use NewtonSolver, as section 10 P02-C01 says.
14. C03: per-step TV increase at CFL <= 1 at most 4.4e-16 (tolerance 1.7e-11); visible violation at CFL 1.1
    (+0.66 SSPRK2, +0.36 SSPRK3, +0.60 ForwardEuler vs threshold 0.15). The contract's "about 9e-12" tolerance
    text is superseded by its own formula, 1.68e-11 to 1.74e-11.
15. C04 (open for the gate verifier): the manifold check follows the contract's wording,
    deviation <= (pi/2 + 1/2) eps + roundoff_atol(80 N, scale=1). For eps <= 1e-10 the rounding allowance is as
    large as the bound (at eps = 1e-12 it is 22.7 eps), so the check is loose there. Measured ratios
    max |y - sin x| / eps stay at 1.526 to 1.875 for all eps and N and converge to pi/2 = 1.5708 (1.569 at N = 256).
    Limit order 2.017 (local 2.038 to 2.004), floor margin 87.3. The test is unchanged.

## 2026-11-19 Step 15 (linalg/multigrid, P02-C08): conductor decision, Option B

16. Contract contradiction found by the worker: section 4.5 specifies reverse-order post-smoothing, which gives a
    V(2,2) red-black factor of about 0.15 (fails the gate), while the section 10 prototype factors (0.071 to 0.088)
    come from forward-order post-smoothing; and the contract claims the cycle is symmetric for CG, which is false
    with averaging restriction and bilinear prolongation in either order (asymmetry 3.3e-5 at n = 8).
    Decision (conductor, following the standing instruction to pick the option most consistent with KICKOFF and
    record it): `solve` and the gate use the forward-order cycle (red then black); `as_preconditioner` uses the
    genuinely symmetric cycle (restriction = P^T / 4, reverse-order post-smoothing, equal sweeps) and is tagged
    symmetric and PSD only for that construction. Measured: gate rho_19 0.0714 to 0.0877, bound <= 0.0894 < 0.15,
    h-independence ratio 1.219 (Dirichlet) and 1.185 (Neumann) <= 1.5, estimate change <= 0.0042 rho_19;
    preconditioner asymmetry <= 1.2e-17 at n = 8; untagged cycles confirmed non-symmetric at n = 16; CG steps
    128 -> 11 (n = 32) and 259 -> 11 (n = 64). The symmetric cycle converges more slowly (0.18 to 0.187), which is
    acceptable for a preconditioner. All gate tests and five unit tests are marked slow (10 to 66 s).

## 2026-11-19 Step 22 (P02-C02 gate test): conductor rulings

17. The amendment-11 summed-term scale max(contract scale, 2 max_i |base_i|) applies to every point set (Z_box,
    Z_imag, Z_neg) for every method that solves a stage from `base` (all implicit methods and the implicit parts of
    IMEX); explicit methods keep the contract scale. Measured before the ruling: the contract scale failed on
    Z_imag for every implicit method at large |y| (e.g. CrankNicolson y = 1e4: 4.4e-13 vs 5.3e-14; ARK3-I y = 1e2:
    3.6e-15 vs 2.6e-15), same base-cancellation mechanism as item 11. After: every point at <= 0.009 of tolerance.
18. z = 1 in Z_box is the pole of BackwardEuler's R(z) = 1/(1 - z); instead of dropping it, the test asserts that an
    eager step there raises eqx.EquinoxRuntimeError ("non-finite"), and that it is the only pole in Z_box.
19. The RK3 imaginary-axis bisection bracket is [1.5, 2.0] (the contract's [2.5, 3.0] does not bracket sqrt(3)).
    ARK3 order check uses the printed-rational bound 1e-24 (measured 4.9e-27 to 8.3e-27). The test is registry-free:
    no reference() call; the RK4 limit is derived exactly in SymPy (|R(iy)|^2 - 1 = y^6 (y^2 - 8)/576, root 2 sqrt(2))
    and bisected on the stepper (-4.4e-16, tol 6.3e-13). The P02-C02 reference route (human decision H) is
    still PENDING.

## 2026-11-19 Step 28 (P02-C11 gate test): conductor rulings

20. Jaxpr structure rule for P02-C11. (a) The top level of the backward jaxpr holds no scan or while beyond those
    of the forward-only jaxpr, and exactly 2 solve primitives (linear_solve or custom_linear_solve), except where
    noted in (d). (b) The recursive equation count is invariant across iteration limits (max_steps, max_cycles).
    (c) Multigrid only: every nested scan or while lies inside a solve primitive's sub-jaxpr (measured 6
    custom_linear_solve, 4 while, 24 scan, none outside; pinned as MULTIGRID_NESTED for jax 0.12.0.1).
    (d) Newton and JFNK: the forward Newton while is compared against the forward-only jaxpr; the adjoint is one
    top-level solve with no loop inside, recursive totals 2 linear_solve and 1 while. FFT: 0 solves, no loops.
    GMRES runs at rtol 0, atol 1e-13.
21. "Top level" looks through pure call wrappers (jit, pjit, closed_call, core_call, custom_jvp_call,
    custom_vjp_call) and never into loops or solve primitives. Read literally, lineax places both solves one level
    down inside a jit call, so a literal reading would count 0 solves for every lineax case. Negative control:
    an unrolled Jacobi solve grows from 1382 to 2802 equations (5 to 10 iterations) and is flagged by check (b).

## 2026-11-19 Review 1 of Phase 02: conductor rulings

22. Literal solver inputs (requested rtol/atol, max_steps, step sizes such as `1e-2 / 2**k` in tests, and library
    defaults such as CG `rtol=1e-6, atol=1e-8`) are configuration, not comparison tolerances. The KICKOFF rule
    "tolerances come only from cfdlab.testing.tolerances" governs the bounds that assertions compare against; those
    already come from cfdlab.testing.tolerances. No change (review 1 linalg finding 5).
23. Review 1 fixes accepted for implementation: `residual_norm` is a non-differentiable diagnostic (whole norm under
    stop_gradient) in every linear and nonlinear solver; JacobiPreconditioner honors the solve dtype;
    FFTPoissonSolver rejects an operator whose structure does not match its problem; backward_jaxpr's ValueError is
    tested. Time package: no correctness issues.
24. Signatures after review 1 (override contract section text that shows them without dtype):
    `JacobiPreconditioner.operator(dtype)` (required, as `SymmetricGaussSeidelPreconditioner.operator(dtype)`),
    `PoissonProblem.diagonal(dtype=None)` and `PoissonProblem.eigenvalues(dtype=None)`. Internal callers that
    compute in default precision and cast afterwards (fft_poisson eigenvalues, smoother diagonals) are unchanged so
    float32 rounding is unchanged. Regression evidence: residual_norm tangents before the fix -1.0 (Newton),
    1.234e-08 (DenseLU), -0.0394 (FFT), all 0.0 after; Krylov and multigrid were already 0.0 and their new tests
    catch a removed stop_gradient (tangents -1.408, 1.135, 0.813, -0.536).
