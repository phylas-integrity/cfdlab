# Solver decisions (Phase 02)

Decision records for the Phase 02 linear and nonlinear solvers. Contract: docs/design/phase-02.md
(sections 4.3, 5.1, 5.2, 9, 11 and the build order row 0). Written by build step 0.

## 2026-11-18 (i) Deviation from Appendix F row 02: lx.linear_solve instead of custom_linear_solve

Appendix F row 02 names `custom_linear_solve` for implicit differentiation. The Krylov wrappers
(`CG`, `GMRES`, `BiCGStab` in `linalg/krylov.py`) call the `lx.linear_solve` primitive directly and
add no `custom_linear_solve` wrapper. `lx.linear_solve` is itself a primitive with its own JVP and
transpose rules, so implicit differentiation is already exact and matrix-free; wrapping it again
would add nothing. Multigrid owns its cycle loop (no lineax primitive), so `MultigridSolver` does
use `custom_linear_solve`.

Evidence (contract section 11, item 9, and P02-C11): lineax CG convergence is componentwise, and
`lx.linear_solve` appears as one `linear_solve` primitive in the backward jaxpr with its iteration
invisible. "No unrolled iteration" is therefore checked by primitive counts and
iteration-independent equation counts: CG backward has 1 `linear_solve`, no `while` or `scan`, 103
equations for both `max_steps` 100 and 1000; a stand-in `custom_linear_solve` with a `while_loop`
Jacobi solver gave 1 `custom_linear_solve` and 301 equations for both limits; the unrolled negative
control gives 249 (5 iterations) versus 544 (10 iterations) equations. P02-C11 counts
`linear_solve` for lineax-based solvers and `custom_linear_solve` for multigrid.

## 2026-11-18 (ii) Newton and Chord always use cauchy_termination=True (#221)

`NewtonSolver` and `JFNK` both call `optx.Newton(rtol, atol, linear_solver=..., cauchy_termination=True)`
through `_newton_root`. The flag is hard-coded and not configurable, as required by
docs/decisions/deps.md (section "Optimistix and issue #221": stiff-problem step-count growth in
optimistix 0.1.0 relative to 0.0.11, 845 versus 238 steps for Kvaerno5 on Robertson, in the
non-Cauchy path). A unit test inspects the built optimistix solver.

## 2026-11-18 (iii) Absolute JFNK inner tolerance (measured stagnation)

lineax GMRES with `rtol = 1e-12, atol = 0` reported "stagnation" in Newton step 4 of Bratu
(`lam = 6.5`, n = 16), because the componentwise criterion `|r_i| <= rtol |b_i|` cannot be met
where the Newton residual is tiny. With `rtol = 0, atol = 1e-12` Newton converged in 6 steps; with
`atol = 1e-13` it stalled in the first step (round-off limit). The `JFNK` docstring states this and
the P02-C10 configuration uses `rtol = 0, atol = 1e-12`. A dense reference solve cannot use
`rtol = atol = 1e-13` on Bratu either (no termination in 60 steps); `1e-11` terminates (residual
2.9e-13 at `lam = 6`, n = 16).

Re-measured in step 27 (tests/verification/nonlinear/test_jfnk.py, 2026-11-19, jax 0.12.0.1): with
`rtol = 1e-12, atol = 0` the GMRES-inner JFNK stops unconverged after 3 Newton steps at residual
5.067e-4 for `lam = 6.0` and after 5 steps at 8.24e-11 for `lam = 6.5` (n = 16), independent of the
GMRES `max_steps` (None, 50, 200) and `throw`. The contract's prototype figures (4 steps at 9.08e-9
for `lam = 6.0`, 3 steps at 1.60e-2 for `lam = 6.5`) do not reproduce; the conclusion does: a
relative componentwise inner tolerance stalls long before the step budget, so the absolute inner
tolerance stands. The DenseLU reference root residual is 1.37e-13 (prototype 2.9e-13), 6 steps,
max|u*| = 0.79852.

## 2026-11-18 (iv) No preconditioning through optimistix 0.1.0

optimistix 0.1.0 `Newton` calls `lx.linear_solve(jac, fx, solver, throw=False)` with no `options`
(newton_chord.py lines 120 and 125), so no preconditioner can be passed to the inner Krylov solve.
`JFNK` is unpreconditioned in Phase 02 (a docstring limitation). Measured with SciPy: Bratu at
n = 16 needs about 31 GMRES iterations per Newton step. Related measured fact: with
`optx.root_find(..., max_steps=k, throw=False)` the value is the k-th Newton iterate, bitwise
(k = 1..6 against a hand-written Newton loop, difference 0.0).

## 2026-11-18 (v) OneStepNewton and the NewtonSolver stiff-stage limitation

On a stiff stage equation the residual `z - base - gamma dt g(z)` carries round-off of about
`u gamma dt / eps` (about 1e-5 at eps = 1e-12), so optimistix's Cauchy test in `f` space with
`atol = 1e-12` can never be met. Measured on the relaxation stage (`eps = 1e-12`,
`gamma dt = (1 - 1/sqrt(2))/64`, `base = (pi/2 - 0.01, 0.99)`, DenseLU, `rtol = atol = 1e-12`,
`max_steps = 20`, `throw = False`): `num_steps = 20 = max_steps`, not converged, residual 9.86e-8,
although the value equals the exact stage solution (bitwise equal to the one-step solve). At
`eps = 1e-2` it converges in 2 steps (residual 5.1e-17). The `NewtonSolver` and `JFNK` docstrings
state the limitation.

`OneStepNewton` (`nonlinear/linearized.py`) exists for such stages: one Newton step
`y = y0 - J^{-1} fn(y0, params)` with an injected `AbstractLinearSolver`. It is exact when `fn` is
affine in `y` (linear stiff parts, P02-C02 stability measurements) and for stage equations whose
nonlinearity acts only on components the stage leaves unchanged (relaxation stage of P02-C04). On a
general nonlinear `fn` it returns the first Newton iterate, not a root; the docstring states this
and a unit test checks it. AD gives the exact derivatives of the one-step map.

## 2026-11-18 (vi) No registry rows in Phase 02

`registry.ALL == ()`: there is no `SolverEntry` in Phase 02. A registry row is a model plus
discretization with a smoke case; Phase 02 ships steppers and solvers, and each property is gated
directly by a P02 criterion. Registering toy models would add rule (c) rows with no physics. The
first rows come with Phase 03 (FV schemes using SSPRK3). `CATALOG` is unchanged and
`HARNESS_ENTRIES` is unchanged (`tests/invariants/test_generated_invariants.py` keeps 4 cases).
See also the entry "Phase 02 stepper properties" in docs/decisions/invariants.md.

## 2026-11-18 (vii) Solver-level AD tests: scope exception for tests/ad/test_implicit_solves.py

`.claude/rules/tests.md` says AD tests parametrize over `registry.select(...)`. The file
`tests/ad/test_implicit_solves.py` (P02-C11) is a scoped exception: it tests solvers (CG, GMRES,
BiCGStab, DenseLU, MultigridSolver, FFTPoissonSolver, JFNK, NewtonSolver, OneStepNewton), not
models, so it parametrizes over solver configurations. With `registry.ALL == ()` there is nothing to
select, and no `SolverEntry` is involved. Precedent: `tests/invariants/test_mimetic.py` (entry of
2026-11-17 in docs/decisions/invariants.md). The exception applies to that one file only.

Scoped exceptions for the invariant tests `tests/invariants/test_ssp.py` and
`tests/invariants/test_symplectic.py` are recorded in docs/decisions/invariants.md (entry "Phase 02
stepper properties").

Prototype evidence recorded in the contract: CG `(s, beta)` Taylor residuals r1 1.12e-10 to
4.38e-13 (slope 2.00); JFNK on Bratu at `lam = 6.5` r1 4.06e-5 to 1.56e-7 (slopes 2.0), gradient
0.31306508534 equal with GMRES and LU adjoints, backward 1 `linear_solve` and 156 equations for
`max_steps` 16 and 256; OneStepNewton affine r1 1.12e-10 to 4.38e-13, nonlinear one-step map r1
1.45e-7 to 5.53e-10.

## P02-C02 reference route

**Status: DECIDED 2026-11-19, branch (b).** The human approved the derivation route and made it standing
rule 1 (docs/decisions/gates.md): `hairer_wanner_rk4_imag_limit` is VERIFIED with method "derived" (HW II Thm 2.2
locator, SymPy derivation as quote, value 2.8284271247461903); the P02-C02 block was lifted with
`gate.py --unblock 02 P02-C02`. Earlier history follows.

(Superseded) Status: PENDING. No decision is recorded here yet.

2026-11-19 gate outcome: no branch was decided by the Phase 02 gate, so per BLOCKERS.md and contract
section 10 P02-C02 was blocked with `gate.py --block 02 P02-C02` (verifier review 1 of gate 02). The branch
choice itself stays with the human; when it is recorded here, the block is resolved and the criterion re-verified.

Human decision H chooses between branches (a) and (b) of docs/design/phase-02.md section 10,
P02-C02, for the reference key `hairer_wanner_rk4_imag_limit` (2 sqrt(2) = 2.8284271247461903).
See BLOCKERS.md "P02-C02 (2026-11-18)". The conductor records the outcome in this section.

- Branch (a): a library copy of Hairer and Wanner section IV.2 confirms the RK4 imaginary-axis
  statement; the provenance-auditor re-runs and sets value 2.8284271247461903, band 0, VERIFIED.
- Branch (b): the Appendix G derivation route is approved; the key stays `status = "UNVERIFIED"`
  with Theorem 2.2 as quote and the derivation in `notes`, and the P02-C02 test computes the limit
  from R(z) without calling `reference()`.
