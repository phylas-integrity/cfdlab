# Phase 02: time integrators and solvers

Contract for criteria P02-C01 to P02-C12 (`phase_gates.json`, phase `02`, depends on `01`) and
KICKOFF_FULL.md Appendix F row 02. Status: revision 3 (closes contract review 2: P02-C10 uses the C01 window rule a priori and an
a-priori choice of `lam` by distance from the fold; all 11 Bratu cases listed in section 11).
Revision 2 closed verifier review 1 ( registry-free P02-C02 with two decision branches,
error-based P02-C10 fit on a re-chosen Bratu case, P02-C08 h-independence over all levels and a
power-iteration convergence check, per-level operator checks in P02-C07, `OneStepNewton` decision
record and tests, P02-C04 floor policy, complete ValueError lists, explicit local models in unit
tests, periodic total variation), awaiting CONTRACT-OK.

## 1. Scope and summary

Phase 02 builds the time integrators and the linear and nonlinear solvers every later phase uses:

- explicit Runge-Kutta: forward Euler, RK2 (explicit midpoint), RK4, Williamson low-storage RK3;
- strong-stability-preserving SSP-RK2 and SSP-RK3 in Shu-Osher form;
- implicit: backward Euler (BDF1), BDF2, Crank-Nicolson, SDIRK2 and SDIRK3 (Alexander);
- IMEX: ARS(2,2,2) and the Kennedy-Carpenter additive RK ARK3(2)4L[2]SA;
- exponential time differencing ETD1, ETDRK2, ETDRK3, ETDRK4 (Cox-Matthews) with
  contour-integral phi functions (Kassam-Trefethen);
- velocity Verlet; a CFL controller;
- linear algebra: a matrix-free cell-centered Poisson/Helmholtz operator on Phase 01 operators,
  dense LU, CG/GMRES/BiCGStab wrappers over lineax, Jacobi and red-black symmetric Gauss-Seidel
  ("ILU-like") preconditioners, geometric multigrid (V/W/F, weighted Jacobi and red-black
  Gauss-Seidel), FFT/DST/DCT Poisson and Helmholtz, BCOO helpers;
- nonlinear: Newton and JFNK on optimistix with `ImplicitAdjoint`, a one-step (linearly implicit)
  Newton, natural and pseudo-arclength continuation.

Decisions that shape everything else:

1. Dependency injection everywhere (section 2.2). Steppers receive the model in `init`/`step`;
   implicit and IMEX steppers hold an injected `AbstractNonlinearSolver`; ETD steppers hold an
   injected diagonal linear operator; Newton holds an injected linear solver; multigrid and FFT
   solvers hold a `PoissonProblem`. No stepper or solver builds a collaborator with a hidden
   default.
2. One final class per method, each with a fixed `order: ClassVar[int]` (the core
   `AbstractClassVar[int]`), sharing code through module-level functions on frozen tableau data.
   No core interface change is needed (section 13).
3. Stage derivatives of implicit stages are recovered from the stage relation,
   `k_i = (z_i - base_i) / (gamma dt)`, never by re-evaluating the stiff right-hand side
   (section 3.3). Measured: re-evaluating `(sin x - y) / eps` amplifies round-off by `1/eps` and
   took ARS(2,2,2) off the equilibrium manifold by 4.7e6 eps at eps = 1e-12; with the stage
   relation the deviation is 1.53 eps to 1.57 eps for every eps from 1e-4 to 1e-12.
4. Krylov wrappers and dense LU delegate to `lineax.linear_solve`, whose primitive carries JVP and
   transpose rules (implicit differentiation, no unrolled iterations). Multigrid owns its iteration
   and is wrapped in `jax.lax.custom_linear_solve`. P02-C11 checks both by counting solve
   primitives in the backward jaxpr (section 10, P02-C11).
5. Newton and JFNK always build `optimistix.Newton(..., cauchy_termination=True)`
   (docs/decisions/deps.md, optimistix issue #221). P02-C10 logs Newton iteration counts.
   Measured finding: lineax's componentwise relative criterion with `atol = 0` made GMRES report
   stagnation in the fourth Newton step on Bratu (the Newton residual has entries far below its
   maximum), so JFNK uses an absolute inner tolerance (section 5.1).
6. No `SolverEntry` is registered in Phase 02; `registry.ALL` stays `()`. Phase 02 delivers
   steppers and solvers, not model-plus-discretization solvers; all test models live in the new
   module `cfdlab.testing.problems` (exempt from hierarchy rule (c)). `HARNESS_ENTRIES` is
   unchanged, so the generated invariant tests keep their 4 cases (section 9).
7. One reference key, `hairer_wanner_rk4_imag_limit` (P02-C02), currently UNVERIFIED (BLOCKERS.md
   "P02-C02 (2026-11-18)"). The gated derivation and measurement are registry-free; the key's use
   depends on a pending human decision with two branches, both specified (section 10, P02-C02).
   Every other expected value is derived analytically, computed in exact or 50-digit arithmetic, or
   follows from the criterion text (section 12).

## 2. Conventions used in every module

### 2.1 Inherited from Phase 01 (docs/design/phase-01.md section 2, all still binding)

- `AbstractVar` is implemented by an `eqx.field(static=True)` of exactly the declared type;
  `AbstractClassVar` by a `ClassVar` of exactly the declared type. For steppers that is
  `order: ClassVar[int] = 4` (the pattern of `cfdlab.testing.fixtures.RK4`).
- No `from __future__ import annotations` in any new module.
- Static float configuration is annotated `float` and the constructor coerces `int` input with
  `float()` where a custom `__init__` exists; tuples of floats are `tuple[float | int, ...]`.
- Objects with a custom `__init__` are updated with `eqx.tree_at`, never `dataclasses.replace`.
- Library code is dtype-generic. Tableau coefficients are Python floats (weakly typed), so float32
  states stay float32; complex intermediates take `jnp.result_type(x, 1j)`.
- `eqx.filter_jit` only at public API boundaries; steppers and solvers are plain modules that
  callers jit.
- Module docstrings state discretization, design order, AD modes, claimed invariants and known
  limitations. Workers never edit package `__init__.py`, NOTICE, docs/api/index.md or PROGRESS.md;
  they return the exports, references (with DOIs) and automodule lines.
- In-library imports and tests use full module paths (`from cfdlab.time.explicit import RK4`),
  never package re-exports.

### 2.2 New in Phase 02

- States are arrays or PyTrees of arrays whose every leaf is a state variable. Steppers combine
  states with `jax.tree.map`; a `Field` over a mesh (array leaves in the domain) is not a valid
  stepper state. Models wrap and unwrap `Field`s internally, as `StretchedAdvection` does.
- A stepper integrates `ds/dt = explicit_rhs(s, t) + implicit_rhs(s, t)` (the `AbstractModel`
  docstring). Explicit, SSP and symplectic steppers evaluate both parts explicitly; implicit
  steppers treat the sum implicitly; IMEX steppers treat `explicit_rhs` explicitly and
  `implicit_rhs` implicitly; ETD steppers treat an injected diagonal operator `L` exactly and
  `explicit_rhs` explicitly, and require `implicit_rhs(s) == L s` (section 3.5).
- Time arguments are `ScalarLike` and may be traced (`dt` is a traced argument in the order-test
  helper of section 10). `init` receives `dt`; stepper state that depends on `dt` (ETD
  coefficients) is valid only for that `dt`. `integrate` uses one fixed `dt`, which satisfies this.
- Everything a residual depends on reaches the nonlinear solver through its `params` argument
  (`root(fn, y0, params)`): steppers pass `(model, base, t_stage, gamma_dt, params)`. Residual
  closures capture only static data. (optimistix 0.1.0 also closure-converts `fn`, measured in its
  `_root_find.py` line 213, but the contract does not rely on that.)
- ValueError policy (Phase 01 lesson 6). Value-range checks on correctly typed input (tolerances
  `>= 0`, counts `>= 1`, shapes divisible by two, `radius > 0`) are `ValueError`s raised in
  `__check_init__` or at trace time, and are tested by direct calls with
  `pytest.raises(ValueError, match=...)`. Type-level constraints (Literal values, array ranks
  fixed by a jaxtyping annotation) get no hand-written branch: under the jaxtyping/beartype hook
  such a branch would be unreachable dead code. No `inspect.unwrap` tests are needed in this phase.
  Each rule below has one case of `test_invalid_config_raises[rule]` in the module's unit-test file,
  which builds the object (or calls the function) with one offending value of the correct type and
  asserts `pytest.raises(ValueError, match=<field or argument name>)`. Complete list (the class
  sections repeat the rules):

  | Object | ValueError rules (each tested) |
  | --- | --- |
  | `ButcherTableau.__post_init__` | `a` not square; `len(b) != s`; `len(c) != s`; a row sum of `a` differs from `c` by more than `roundoff_bound = 2 gamma_s(float64) (sum_j |a_ij| + |c_i|)` with `gamma_s = s u/(1 - s u)` (computed in the module from `numpy.finfo`, not imported from cfdlab.testing; rational tableaus are built from exact `Fraction`s, so their row sums are exact before conversion) |
  | `ETD1`..`ETDRK4.__check_init__` | `n_points < 8` or odd; `radius <= 0` |
  | `phi_functions` | `n_max < 0` or `n_max > 3` (direct formulas exist up to `phi_3`); `n_points < 8` or odd; `radius <= 0` |
  | `CFLController`, `advective_dt`, `diffusive_dt`, `controlled_dt` | `cfl <= 0`; `number <= 0`; `len(spacing) != speed.shape[-1]` (advective) or `!= diffusivity.ndim` (diffusive); `safety` outside `(0, 1]` |
  | `PoissonProblem` | `len(kinds) != grid.ndim`; periodic on one side only; `sigma < 0`; `grid.halo < 1`; `coarsen` with an odd `n_d` |
  | `CG`, `GMRES`, `BiCGStab` | `rtol < 0`; `atol < 0`; `max_steps < 1`; `rtol == atol == 0` with `max_steps is None`; GMRES `restart < 1` or `stagnation_iters < 1`; `CG.solve` on an operator not tagged symmetric and PSD |
  | `red_black_gauss_seidel` | `sweeps < 0` |
  | `weighted_jacobi` | `sweeps < 0`; `weight` outside `(0, 1]` |
  | `SymmetricGaussSeidelPreconditioner.__check_init__` | `sweeps < 1` |
  | `MultigridSolver.__check_init__` | `grid.ndim != 2`; some `n_d` not `coarsest * 2^k` with `k >= 1`; `pre_sweeps < 0`; `post_sweeps < 0`; `pre_sweeps + post_sweeps < 1`; `coarsest < 2`; `rtol < 0`; `atol < 0`; `max_cycles < 1`; `jacobi_weight` outside `(0, 1]`; `solve` on an operator not tagged symmetric |
  | `probe_bcoo` | two columns of one color share a row |
  | `NewtonSolver`, `JFNK` | `rtol < 0`; `atol < 0`; `rtol == atol == 0`; `max_steps < 1` |
  | `NaturalContinuation.trace` | fewer than 2 entries in `lambdas` (a free dimension in the annotation, so a value check) |
  | `PseudoArclength.__check_init__` | `ds <= 0`; `n_steps < 1` |

  `JacobiPreconditioner` has no construction check (`diagonal` may be traced); its docstring
  requires a positive diagonal. Literal fields (`MultigridSolver.cycle` and `smoother`,
  `PoissonProblem.kinds` entries, the `_dirk` `part`) get no hand-written branch, by the rule above.
- Requested solver tolerances in tests are module-level constants in upper case
  (`REQUESTED_RTOL = 1.0e-10`, then `CG(rtol=REQUESTED_RTOL, atol=REQUESTED_ATOL, ...)`). They
  configure a solver, they are not assertion tolerances; every assertion goes through
  `cfdlab.testing.tolerances`. (scripts/guard_tests.py flags `rtol=` or `atol=` followed by a digit
  in test files; the constants keep that rule meaningful for assertions.)
- Runtime convergence failures inside jit: solvers take a static `throw: bool`. `True` raises
  through `eqx.error_if` (lineax/optimistix behavior); tests that need an unconverged iterate
  (Newton residual histories) set `False` and read the returned flags.

## 3. Time steppers (`src/cfdlab/time/`)

### 3.1 Shared data and helpers

`time/tableaus.py` (no cfdlab imports):

```python
@dataclasses.dataclass(frozen=True, slots=True)
class ButcherTableau:  # final; plain frozen data
    a: tuple[tuple[float, ...], ...]  # s x s, lower triangular (explicit) or with diagonal (DIRK)
    b: tuple[float, ...]
    c: tuple[float, ...]
    order: int

    def __post_init__(
        self,
    ) -> (
        None
    ): ...  # ValueError: non-square a, len(b) != s, len(c) != s, row sums != c beyond the gamma_s bound of section 2.2


def order_conditions(t: ButcherTableau, p: int) -> dict[str, float]: ...  # residuals of the conditions up to p <= 4
def coupling_conditions(explicit: ButcherTableau, implicit: ButcherTableau) -> dict[str, float]: ...  # IMEX order 3
def stability_function(t: ButcherTableau, z: complex) -> complex: ...  # 1 + z b^T (I - z A)^{-1} 1 (NumPy)


FORWARD_EULER: ButcherTableau
RK2_MIDPOINT: ButcherTableau
RK4_CLASSICAL: ButcherTableau
WILLIAMSON_LSRK3_A: tuple[float, float, float]  # (0, -5/9, -153/128)
WILLIAMSON_LSRK3_B: tuple[float, float, float]  # (1/3, 15/16, 8/15)
WILLIAMSON_LSRK3: ButcherTableau  # Butcher form derived from (A, B), for tests and stability
SSPRK2_TABLEAU: ButcherTableau
SSPRK3_TABLEAU: ButcherTableau
SDIRK2_ALEXANDER: ButcherTableau  # gamma = 1 - 1/sqrt(2)
SDIRK3_ALEXANDER: ButcherTableau  # gamma = 0.43586652150845899942 (root of x^3 - 3x^2 + 3x/2 - 1/6)
CRANK_NICOLSON: ButcherTableau  # a = ((0, 0), (1/2, 1/2))
ARS222_EXPLICIT: ButcherTableau
ARS222_IMPLICIT: ButcherTableau
ARK3_EXPLICIT: ButcherTableau  # Kennedy and Carpenter 2003, ARK3(2)4L[2]SA
ARK3_IMPLICIT: ButcherTableau
```

Coefficients (each checked by `test_order_conditions` to round-off, which also catches
transcription errors):

- Williamson 1980 2N-storage RK3: `q_i = A_i q_{i-1} + dt f(u_{i-1}, t + c_i dt)`,
  `u_i = u_{i-1} + B_i q_i`, A and B above, c = (0, 1/3, 3/4). Butcher form
  `a = ((0,0,0), (1/3,0,0), (-3/16, 15/16, 0))`, `b = (1/6, 3/10, 8/15)`.
- SSP-RK2 (Heun): `a21 = 1`, `b = (1/2, 1/2)`; SSP-RK3: `a21 = 1`, `a31 = a32 = 1/4`,
  `b = (1/6, 1/6, 2/3)`, `c = (0, 1, 1/2)` (Shu and Osher 1988; Gottlieb, Shu and Tadmor 2001).
- SDIRK2: `a = ((g, 0), (1 - g, g))`, `b = (1 - g, g)`, `c = (g, 1)`, `g = 1 - 1/sqrt(2)`.
- SDIRK3 (Alexander 1977, three stages, L-stable): `c = (g, (1+g)/2, 1)`, `a21 = (1-g)/2`,
  `a31 = b1 = -(6g^2 - 16g + 1)/4`, `a32 = b2 = (6g^2 - 20g + 5)/4`, `a33 = b3 = g`.
- ARS(2,2,2) (Ascher, Ruuth and Spiteri 1997, section 2.6): `g = 1 - 1/sqrt(2)`,
  `d = 1 - 1/(2g)`; explicit `a21 = g`, `a31 = d`, `a32 = 1 - d`, `b_E = (d, 1 - d, 0)`; implicit
  `a22 = g`, `a32 = 1 - g`, `a33 = g`, `b_I = (0, 1 - g, g)`; `c = (0, g, 1)`. Globally stiffly
  accurate: both last rows equal `b`.
- ARK3(2)4L[2]SA: the worker transcribes the rational coefficients from Kennedy and Carpenter
  2003, Appendix C (explicit and ESDIRK tables, `gamma = 1767732205903/4055673282236`,
  `c = (0, 2 gamma, 3/5, 1)`), as exact `fractions.Fraction` constants converted once. The design
  prototype transcribed them and found order-3 residuals of 5.6e-17 (explicit) and 8.3e-17
  (implicit) and coupling residuals of 8.3e-17, so a transcription error is detectable.

`time/_pytree.py` (private): `lincomb(coeffs: tuple[ScalarLike, ...], trees: tuple[PyTree, ...]) -> PyTree`
and `tree_add`, used by every stepper.

`time/_dirk.py` (private, shared by implicit.py and imex.py):

```python
def stage_residual(z: PyTree, args: tuple[Any, ...]) -> PyTree: ...


# args = (model, base, t_stage, gamma_dt, params, part); part in {"full", "implicit"}
# returns z - base - gamma_dt * F(z, t_stage), F = explicit_rhs + implicit_rhs ("full") or implicit_rhs


def solve_stage(
    solver: AbstractNonlinearSolver,
    model: AbstractModel[Any],
    base: PyTree,
    t_stage: ScalarLike,
    gamma_dt: ScalarLike,
    params: Params,
    part: Literal["full", "implicit"],
) -> tuple[PyTree, PyTree]: ...  # (z, k) with k = (z - base) / gamma_dt
```

The initial guess of every stage solve is `base`.

### 3.2 `time/explicit.py` and `time/ssp.py`

```python
class ForwardEuler(AbstractTimeStepper[PyTree, None]):  # final; implements AbstractTimeStepper
    order: ClassVar[int] = 1

    def init(self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params) -> None: ...
    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: None, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, None]: ...


class RK2(AbstractTimeStepper[PyTree, None]): ...  # final; explicit midpoint, order 2


class RK4(AbstractTimeStepper[PyTree, None]): ...  # final; classical, order 4


class LowStorageRK3(AbstractTimeStepper[PyTree, None]): ...  # final; Williamson 2N form, order 3


class SSPRK2(AbstractTimeStepper[PyTree, None]): ...  # final; ssp.py, Shu-Osher form, order 2


class SSPRK3(AbstractTimeStepper[PyTree, None]): ...  # final; ssp.py, Shu-Osher form, order 3
```

All have the same `init`/`step` signatures (shown once), no fields and `SState = None`. RK2, RK4
and the SSP methods are written in their native forms: RK4 with stages at `t, t + dt/2, t + dt/2,
t + dt`; SSP-RK2 `u1 = u + dt L(u, t)`, `u^{n+1} = u/2 + (u1 + dt L(u1, t + dt))/2`; SSP-RK3
`u1 = u + dt L(u, t)`, `u2 = 3u/4 + (u1 + dt L(u1, t + dt))/4`,
`u^{n+1} = u/3 + 2(u2 + dt L(u2, t + dt/2))/3`, with `L = explicit_rhs + implicit_rhs`. The SSP
coefficient of both SSP methods is 1 (forward Euler steps at the full CFL). `LowStorageRK3` uses
the 2N recursion of section 3.1, not the Butcher form. `cfdlab.testing.fixtures.RK4` stays as a
Phase 0 fixture (different module path, unchanged).

### 3.3 `time/implicit.py`

```python
class BackwardEuler(AbstractTimeStepper[PyTree, None]):  # final; BDF1, order 1
    order: ClassVar[int] = 1
    solver: AbstractNonlinearSolver


class CrankNicolson(AbstractTimeStepper[PyTree, None]): ...  # final; order 2, field solver


class SDIRK2(AbstractTimeStepper[PyTree, None]): ...  # final; Alexander, L-stable, order 2, field solver


class SDIRK3(AbstractTimeStepper[PyTree, None]): ...  # final; Alexander, L-stable, order 3, field solver


class BDF2State(eqx.Module):  # final; stepper state of BDF2
    previous: PyTree  # s_{n-1}
    started: Bool[Array, ""]  # False before the first step


class BDF2(AbstractTimeStepper[PyTree, BDF2State]):  # final; order 2
    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver

    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> BDF2State: ...  # previous = s, started = False
    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: BDF2State, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, BDF2State]: ...
```

Every stage solves `z - base - gamma dt F(z, t_i) = 0` with `F = explicit_rhs + implicit_rhs`
through `solve_stage(..., part="full")`, and its stage derivative is `(z - base)/(gamma dt)`.
Crank-Nicolson is the ESDIRK `a = ((0, 0), (1/2, 1/2))`: `k_1 = F(s, t)` is evaluated (the only
explicit evaluation), then one implicit stage at `t + dt`; `SState = None` (no FSAL cache).
BDF2 solves `z - c1 s - c2 s_prev - beta dt F(z, t + dt) = 0` with
`(c1, c2, beta) = (4/3, -1/3, 2/3)` once started and `(1, 0, 1)` (one BDF1 step) on the first
step, selected by `jnp.where(ss.started, ...)` on the scalars, so there is one solve and no
`lax.cond`. The BDF1 start contributes `O(dt^2)` globally (measured: local orders 1.96 to 2.07,
section 10). Fixed `dt` only. References: Hairer and Wanner 1996 (BDF, SDIRK, section IV.6),
Alexander 1977, Crank and Nicolson 1947.

### 3.4 `time/imex.py`

```python
class IMEXARS222(AbstractTimeStepper[PyTree, None]):  # final; ARS(2,2,2), order 2
    order: ClassVar[int] = 2
    solver: AbstractNonlinearSolver


class IMEXARK3(AbstractTimeStepper[PyTree, None]):  # final; Kennedy-Carpenter ARK3(2)4L[2]SA, order 3
    order: ClassVar[int] = 3
    solver: AbstractNonlinearSolver
```

Stage `i`: `base_i = s + dt sum_{j<i} (aE_ij kE_j + aI_ij kI_j)`; if `aI_ii != 0`,
`(z_i, kI_i) = solve_stage(solver, model, base_i, t + c_i dt, aI_ii dt, params, "implicit")`,
otherwise `z_i = base_i` and `kI_i = implicit_rhs(z_i, t + c_i dt)`; then
`kE_i = explicit_rhs(z_i, t + c_i dt)`. The update is `s + dt sum_i (bE_i kE_i + bI_i kI_i)`,
except for ARS(2,2,2), which is globally stiffly accurate and returns the last stage `z_3`
(identical in exact arithmetic, no round-off from the weighted sum). No FSAL reuse of `kI_4` as
the next `kI_1` in ARK3: measured, it reduces the eps -> 0 limit order of ARK3 to 2
(section 11, finding 4). ARK3 is not globally stiffly accurate (its explicit last row is not
`b_E`) and is not claimed asymptotic preserving; its docstring records the measured manifold
deviation (section 11).

### 3.5 `time/exponential.py`

```python
class DiagonalLinearOperator(eqx.Module):  # final
    eigenvalues: Shaped[Array, "*shape"]  # real or complex, broadcastable to every state leaf

    def apply(self, s: PyTree) -> PyTree: ...  # eigenvalues * s, leafwise


def phi_functions(
    z: Shaped[Array, "*shape"], *, n_max: int, n_points: int, radius: float
) -> tuple[Shaped[Array, "*shape"], ...]: ...  # (phi_0, ..., phi_{n_max}) by contour average


class ETDCoefficients(eqx.Module):  # final; stepper state of every ETD method
    values: tuple[Shaped[Array, "*shape"], ...]  # per-method coefficient arrays computed in init for dt


class ETD1(AbstractTimeStepper[PyTree, ETDCoefficients]):  # final; exponential Euler, order 1
    order: ClassVar[int] = 1
    linear: DiagonalLinearOperator
    n_points: int = eqx.field(static=True)  # contour points M, >= 8 and even
    radius: float = eqx.field(static=True)  # contour radius r > 0

    def __check_init__(self) -> None: ...  # ValueError: n_points < 8 or odd; radius <= 0
    def init(
        self, model: AbstractModel[Any], s: PyTree, t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> ETDCoefficients: ...
    def step(
        self, model: AbstractModel[Any], s: PyTree, ss: ETDCoefficients, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> tuple[PyTree, ETDCoefficients]: ...


class ETDRK2(AbstractTimeStepper[PyTree, ETDCoefficients]): ...  # final; order 2, same fields


class ETDRK3(AbstractTimeStepper[PyTree, ETDCoefficients]): ...  # final; order 3, same fields


class ETDRK4(AbstractTimeStepper[PyTree, ETDCoefficients]): ...  # final; order 4, same fields
```

Phi functions (Kassam and Trefethen 2005, section 3): `phi_k(z) = (1/M) sum_j phi_k(z + r w_j)`
with `w_j = exp(2 pi i (j - 1/2)/M)`, `j = 1..M`, and the direct formulas
`phi_k(t) = (e^t - sum_{m<k} t^m/m!)/t^k` at the shifted points (which are at distance `r` from
`z`). `phi_0 = exp(z)` is evaluated directly. Real input returns the real part. The full circle is
required: the half circle of the Kassam-Trefethen code is valid only for real `z` with the real
part taken, and a design prototype that used the half circle for all `z` was wrong by 0.33 at
`z = 0` (section 11, finding 6).

Methods (Cox and Matthews 2002; `z = L dt`, `N(s, t) = explicit_rhs(s, t)`, `N_n = N(s, t)`):

- ETD1: `s_new = e^z s + dt phi_1(z) N_n`.
- ETDRK2 (Cox-Matthews eq. (22)): `a = e^z s + dt phi_1(z) N_n`,
  `s_new = a + dt phi_2(z) (N(a, t + dt) - N_n)`.
- ETDRK3 (eqs. (23)-(25)): `a = e^{z/2} s + (dt/2) phi_1(z/2) N_n`, `N_a = N(a, t + dt/2)`;
  `b = e^z s + dt phi_1(z) (2 N_a - N_n)`, `N_b = N(b, t + dt)`;
  `s_new = e^z s + dt [(phi_1 - 3 phi_2 + 4 phi_3) N_n + (4 phi_2 - 8 phi_3) N_a + (4 phi_3 - phi_2) N_b]`.
- ETDRK4 (eqs. (26)-(29); Kassam-Trefethen eq. (2.5)): stages `a`, `b` at `t + dt/2` from `s`
  with `(dt/2) phi_1(z/2)`, `c = e^{z/2} a + (dt/2) phi_1(z/2)(2 N_b - N_n)` at `t + dt`,
  `s_new = e^z s + dt [f1 N_n + 2 f2 (N_a + N_b) + f3 N_c]` with `f1 = phi_1 - 3 phi_2 + 4 phi_3`,
  `f2 = phi_2 - 2 phi_3`, `f3 = 4 phi_3 - phi_2`.

`init` computes the coefficient arrays once per `dt` from `phi_functions(L dt, n_max=3, ...)` and
`phi_functions(L dt / 2, n_max=1, ...)`. Consistency of the model with `L` is checked by
`check_linear_part(model, linear, s, t, params) -> Float[Array, ""]` (public, returns
`max |implicit_rhs(s) - L s|`), which the ETD tests call on their models; the steppers do not
evaluate `implicit_rhs`. Known limitation (measured, section 11 finding 5): on Kuramoto-Sivashinsky
with N = 128 modes ETDRK4 shows local orders 2.3 to 3.6 for dt between 1/4 and 1/32 (the
intermediate-stiffness order reduction of Cox-Matthews ETDRK4, Hochbruck and Ostermann 2010);
the gate case uses N = 64.

### 3.6 `time/symplectic.py`

```python
class VerletState(eqx.Module):  # final
    acceleration: PyTree  # dp/dt at the current q (first-same-as-last cache)


class VelocityVerlet(AbstractTimeStepper[tuple[PyTree, PyTree], VerletState]):  # final; order 2
    order: ClassVar[int] = 2

    def init(
        self, model: AbstractModel[Any], s: tuple[PyTree, PyTree], t0: ScalarLike, dt: ScalarLike, params: Params
    ) -> VerletState: ...
    def step(
        self,
        model: AbstractModel[Any],
        s: tuple[PyTree, PyTree],
        ss: VerletState,
        t: ScalarLike,
        dt: ScalarLike,
        params: Params,
    ) -> tuple[tuple[PyTree, PyTree], VerletState]: ...
```

The state is `(q, p)`; `explicit_rhs((q, p), t)` returns `(dq/dt, dp/dt)` and the model must be
separable (`dq/dt` depends only on `p`, `dp/dt` only on `q`; a precondition stated in the
docstring and checked for the test model by a unit test). Step (Swope et al. 1982):
`p_half = p + (dt/2) a`, `q_new = q + dt v(p_half)`, `a_new = dp/dt(q_new)`,
`p_new = p_half + (dt/2) a_new`; one force evaluation per step. `implicit_rhs` must be zero.

### 3.7 `time/cfl.py`

```python
def advective_dt(speed: Float[Array, "*pts ndim"], spacing: tuple[float | int, ...], cfl: float) -> Scalar: ...
# cfl / max_pts sum_d |a_d| / h_d (unsplit upwind forward-Euler limit at cfl = 1)
def diffusive_dt(diffusivity: Float[Array, "*pts"], spacing: tuple[float | int, ...], number: float) -> Scalar: ...


# number / (2 max nu sum_d 1 / h_d^2) (forward Euler with the 3-point second difference is stable at number = 1)


class CFLController(eqx.Module):  # final
    cfl: float = eqx.field(static=True)  # > 0
    diffusion_number: float = eqx.field(static=True)  # > 0

    def __check_init__(self) -> None: ...  # ValueError for values <= 0
    def __call__(
        self, speed: Float[Array, "*pts ndim"], diffusivity: Float[Array, "*pts"], spacing: tuple[float | int, ...]
    ) -> Scalar: ...  # min(advective_dt, diffusive_dt)


def controlled_dt(model: AbstractModel[Any], s: PyTree, params: Params, safety: float) -> Scalar: ...


# safety * model.max_stable_dt(s, params); ValueError unless 0 < safety <= 1
```

`advective_dt` and `diffusive_dt` raise `ValueError` for non-positive `cfl` or `number` and for
`len(spacing) != speed.shape[-1]` (a value check: `spacing` is a plain tuple, so the annotation
does not fix its length). `integrate` keeps a fixed `dt`; the controller is evaluated
before `integrate` (adaptive steps inside the scan are out of scope, a docstring limitation).
Reference: Courant, Friedrichs and Lewy 1928.

## 4. Linear algebra (`src/cfdlab/linalg/`)

### 4.1 `linalg/poisson.py` (new module, shared by every solver)

```python
SideKind: TypeAlias = Literal["dirichlet", "neumann", "periodic"]


class PoissonProblem(eqx.Module):  # final
    grid: UniformGrid
    kinds: tuple[tuple[SideKind, SideKind], ...] = eqx.field(static=True)  # (low, high) per axis
    sigma: float = eqx.field(static=True)  # Helmholtz shift >= 0

    def __check_init__(self) -> None: ...
    # ValueError: len(kinds) != grid.ndim; "periodic" on one side only; sigma < 0; grid.halo < 1
    def apply(self, u: Float[Array, "*shape"]) -> Float[Array, "*shape"]: ...  # -Lap_h u + sigma u
    def apply_abs(self, u: Float[Array, "*shape"]) -> Float[Array, "*shape"]: ...  # |weights| applied to |u|
    def diagonal(self) -> Float[Array, "*shape"]: ...
    def eigenvalues(self) -> Float[Array, "*shape"]: ...  # analytic, section 4.6
    def operator(self, dtype: Any) -> lx.FunctionLinearOperator: ...  # tags symmetric_tag, positive_semidefinite_tag
    def coarsen(self) -> "PoissonProblem": ...  # grid.shape // 2 per axis; ValueError if any n_d is odd
```

`apply` is the negated sum over axes of
`Derivative(CentralDifference(order=2, axis=d, derivative=2), GhostBC(rules, order=2))` from
Phase 01, with homogeneous `Dirichlet`, `Neumann` or `Periodic` side rules, on `"cell"` data of
shape `grid.shape` (a trailing component axis of size 1 is added and removed internally). The
order-2 ghost closures are `u_g = -u_0` (Dirichlet) and `u_g = u_0` (Neumann), so the operator is
symmetric positive semi-definite for every combination (the Phase 01 MAC Laplacian test measured
the same spectra). Inhomogeneous boundary data are lifted into the right-hand side by the caller.
`apply_abs` gives the summed term magnitudes used as round-off scales.

### 4.2 `linalg/dense.py`

```python
class DenseLU(AbstractLinearSolver):  # final; implements AbstractLinearSolver
    throw: bool = eqx.field(static=True)

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...
    def as_lineax(self) -> lx.AbstractLinearSolver: ...  # lx.LU()
```

`lx.linear_solve(op, b, lx.LU(), throw=self.throw)`; for small systems (materializes `op`).
`x0` is ignored. `num_steps = 0`.

### 4.3 `linalg/krylov.py`

```python
class CG(AbstractLinearSolver):  # final; implements AbstractLinearSolver
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int | None = eqx.field(static=True)
    preconditioner: lx.AbstractLinearOperator | None
    throw: bool = eqx.field(static=True)

    def __check_init__(self) -> None: ...  # ValueError: rtol < 0, atol < 0, max_steps < 1, all three unset
    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...
    def as_lineax(self) -> lx.AbstractLinearSolver: ...  # lx.CG(rtol, atol, max_steps=...)


class GMRES(AbstractLinearSolver):  # final; fields of CG plus:
    restart: int = eqx.field(static=True)  # >= 1
    stagnation_iters: int = eqx.field(static=True)  # >= 1


class BiCGStab(AbstractLinearSolver): ...  # final; fields of CG
```

(GMRES and BiCGStab repeat the CG fields, methods and checks; shown once.) `solve` calls
`lx.linear_solve(op, b, self.as_lineax(), options={"y0": x0, "preconditioner": P}, throw=self.throw)`
(options omitted when `None`) and returns `LinearSolution(value, num_steps, residual_norm,
converged)` with `num_steps = stats["num_steps"]` as lineax reports it,
`residual_norm = max |b - op.mv(x)|` evaluated on `jax.lax.stop_gradient(x)`, and
`converged = result == lx.RESULTS.successful`. Convergence semantics are lineax's: componentwise
`|r_i| <= atol + rtol |b_i|` in the max norm, together with a step-size test in `x` (lineax CG
source, read in this session). CG raises `ValueError` at trace time unless
`lx.is_symmetric(op)` and `lx.is_positive_semidefinite(op)` (lineax itself raises later with a
less specific message). No `custom_linear_solve` wrapper is added: `lx.linear_solve` is a
primitive with its own JVP and transpose rules, so implicit differentiation is already exact and
matrix-free; wrapping it again would add nothing (decision record, step 0). What lineax's
`num_steps` counts for GMRES (Arnoldi steps or restart cycles) is confirmed by the worker from the
lineax 0.1.1 source and stated in the docstring; the prototype saw 6 and 10 at restart 50.

### 4.4 `linalg/precond.py`

```python
def red_black_gauss_seidel(
    problem: PoissonProblem, u: Float[Array, "*shape"], f: Float[Array, "*shape"], sweeps: int, reverse: bool
) -> Float[Array, "*shape"]: ...  # red then black (black then red if reverse); ValueError if sweeps < 0


def weighted_jacobi(
    problem: PoissonProblem, u: Float[Array, "*shape"], f: Float[Array, "*shape"], sweeps: int, weight: float
) -> Float[Array, "*shape"]: ...


class JacobiPreconditioner(eqx.Module):  # final
    diagonal: Float[Array, "*shape"]

    def operator(self) -> lx.FunctionLinearOperator: ...  # v -> v / diagonal; symmetric + PSD tags


class SymmetricGaussSeidelPreconditioner(eqx.Module):  # final; matrix-free "ILU-like"
    problem: PoissonProblem
    sweeps: int = eqx.field(static=True)  # >= 1

    def operator(self, dtype: Any) -> lx.FunctionLinearOperator: ...  # forward RB sweeps then reverse sweeps from 0
```

The red-black symmetric Gauss-Seidel application `M^{-1} v` (forward red-black, then reverse
black-red, from a zero start) is the SSOR(1) preconditioner `M = (D + L) D^{-1} (D + U)` in
red-black ordering, the matrix-free analogue of ILU(0) for a 5-point stencil (Saad 2003,
section 10.2); it is symmetric positive definite when `A` is. Red/black masks are
`(sum of cell indices) mod 2`. Point updates `u += (f - A u)/D` on the masked color use
`problem.apply` and `problem.diagonal`.

### 4.5 `linalg/multigrid.py`

```python
class MultigridSolver(AbstractLinearSolver):  # final; implements AbstractLinearSolver
    problem: PoissonProblem
    cycle: Literal["V", "W", "F"] = eqx.field(static=True)
    smoother: Literal["rbgs", "jacobi"] = eqx.field(static=True)
    pre_sweeps: int = eqx.field(static=True)
    post_sweeps: int = eqx.field(static=True)
    jacobi_weight: float = eqx.field(static=True)  # used when smoother == "jacobi"; 4/5 in 2D
    coarsest: int = eqx.field(static=True)  # coarsest cells per axis, >= 2
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_cycles: int = eqx.field(static=True)
    throw: bool = eqx.field(static=True)

    def __check_init__(self) -> None: ...
    # ValueError: grid.ndim != 2; some n_d not coarsest * 2^k with k >= 1; pre_sweeps + post_sweeps < 1;
    # coarsest < 2; rtol < 0; atol < 0; max_cycles < 1; 0 < jacobi_weight <= 1 violated
    def cycle_once(self, u: Float[Array, "*shape"], f: Float[Array, "*shape"]) -> Float[Array, "*shape"]: ...
    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...
    def as_preconditioner(self, dtype: Any) -> lx.FunctionLinearOperator: ...  # one cycle from zero
```

Cell-centered geometric multigrid on the 2D `PoissonProblem` hierarchy `problem.coarsen()`
(rediscretization), restriction by the average of the four children, prolongation bilinear with
weights 9/16, 3/16, 3/16, 1/16 using the same ghost rule as the operator, coarsest-level solve by
dense LU of the materialized coarsest operator (for a singular problem, `A + 1 1^T / n`, which
gives the zero-mean solution of a compatible system). Pure Neumann or periodic problems with
`sigma == 0` project the right-hand side and the iterate to zero mean on every level. The
post-smoother sweeps colors in reverse order, so V(nu, nu) with RB-GS is a symmetric operator
(`as_preconditioner` tags symmetric and PSD only when `smoother == "rbgs"` and
`pre_sweeps == post_sweeps`, or `smoother == "jacobi"`). `cycle` W recurses twice, F recurses
once with F and then once with V (Trottenberg, Oosterlee and Schuller 2001, section 2.4).
`solve`: defect correction `x <- x + cycle_once(0, b - op.mv(x))` in a `lax.while_loop` until
`max |b - op x| <= atol + rtol max |b|` (normwise, not componentwise: see decision 5), wrapped in
`jax.lax.custom_linear_solve(op.mv, b, solve=..., symmetric=True)`; `solve` raises `ValueError`
if `op` is not tagged symmetric. Dimension is limited to 2D in Phase 02 (a docstring limitation;
the Phase 05 projection methods are 2D). References: Brandt 1977; Briggs, Henson and McCormick
2000; Trottenberg, Oosterlee and Schuller 2001.

### 4.6 `linalg/fft_poisson.py`

```python
def fft_poisson_solve(
    problem: PoissonProblem, b: Float[Array, "*shape"]
) -> tuple[Float[Array, "*shape"], Float[Array, ""]]: ...  # (u, mean of b removed; 0 unless singular)


class FFTPoissonSolver(AbstractLinearSolver):  # final; implements AbstractLinearSolver
    problem: PoissonProblem

    def solve(self, op: lx.AbstractLinearOperator, b: PyTree, *, x0: PyTree | None = None) -> LinearSolution: ...
```

Per axis the transform diagonalizes the order-2 operator of section 4.1 exactly (Schumann and
Sweet 1988): periodic, FFT, `lambda_k = (4/h^2) sin^2(pi k / n)`, `k = 0..n-1`; Dirichlet with
`u_g = -u_0`, DST-II, `lambda_k = (4/h^2) sin^2(pi (k+1) / (2n))`; Neumann with `u_g = u_0`,
DCT-II, `lambda_k = (4/h^2) sin^2(pi k / (2n))`. Eigenvalues add over axes, plus `sigma`.
`jax.scipy.fft` has `dct` and `idct` (type 2) only; DST-II is `flip(dct((-1)^j x))` and its
inverse `(-1)^j idct(flip(X))`, both with `norm="ortho"` (measured: residuals at 0.8 to 1.9 u times
the summed-term scale for 7 BC combinations, section 11). Mixed periodic/non-periodic axes are
allowed. A zero eigenvalue occurs only without Dirichlet sides and with `sigma == 0` (it is exactly
`0.0` from `sin(0)`); then `b` is projected to zero mean, the zero mode of `u` is set to zero, and
the removed mean is returned. `LinearSolution.residual_norm = max |b - op.mv(u)|` therefore equals
`|mean b|` for an incompatible pure-Neumann right-hand side; `converged` is `True`; `num_steps` is 0.

### 4.7 `linalg/sparse.py`

```python
def to_bcoo(op: lx.AbstractLinearOperator) -> jsparse.BCOO: ...  # materialize then BCOO.fromdense; outside jit
def bcoo_operator(m: jsparse.BCOO, tags: frozenset[object]) -> lx.FunctionLinearOperator: ...
def probe_bcoo(
    op: lx.AbstractLinearOperator, colors: Int[Array, " n"], pattern: Int[Array, "nse 2"]
) -> jsparse.BCOO: ...  # compressed column probing with one matvec per color
```

Export helpers for small problems and for Phase 07 consumers; no criterion. `probe_bcoo` raises
`ValueError` if two columns of one color share a row in `pattern` (checked outside jit with NumPy).

## 5. Nonlinear solvers (`src/cfdlab/nonlinear/`)

### 5.1 `nonlinear/jfnk.py`

```python
class RootSolution(eqx.Module):  # final
    value: PyTree
    num_steps: Int[Array, ""]
    residual_norm: Float[Array, ""]  # max |fn(value)|, on stop_gradient(value)
    converged: Bool[Array, ""]


class NewtonSolver(AbstractNonlinearSolver):  # final; implements AbstractNonlinearSolver
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    linear_solver: DenseLU | GMRES | BiCGStab  # no CG: optimistix's Jacobian operator carries no PSD tag
    adjoint_solver: DenseLU | GMRES | BiCGStab
    throw: bool = eqx.field(static=True)

    def __check_init__(self) -> None: ...  # ValueError: rtol < 0, atol < 0, both zero, max_steps < 1
    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree: ...
    def root_with_stats(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> RootSolution: ...


class JFNK(AbstractNonlinearSolver):  # final; Jacobian-free Newton-Krylov
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    krylov: GMRES | BiCGStab
    adjoint_krylov: GMRES | BiCGStab
    throw: bool = eqx.field(static=True)
    # root and root_with_stats as NewtonSolver
```

Both call the module function `_newton_root(...)`:
`optx.root_find(fn, optx.Newton(rtol, atol, linear_solver=ls.as_lineax(), cauchy_termination=True),
y0, args=params, max_steps=max_steps, adjoint=optx.ImplicitAdjoint(linear_solver=adj.as_lineax()),
throw=throw)`. `cauchy_termination=True` is hard-coded and not configurable (obligation from
docs/decisions/deps.md; a unit test inspects the built optimistix solver). `num_steps` is
`sol.stats["num_steps"]`. Newton steps are matrix-free in JFNK: optimistix hands lineax the
linearized operator and lineax GMRES only applies it (Jacobian-vector products by forward-mode AD,
Knoll and Keyes 2004). Measured facts that fix the API:

- optimistix 0.1.0 `Newton` calls `lx.linear_solve(jac, fx, solver, throw=False)` with no
  `options` (newton_chord.py lines 120 and 125), so no preconditioner can be passed to the inner
  Krylov solve. JFNK is unpreconditioned in Phase 02 (a docstring limitation; Bratu at n = 16 needs
  about 31 GMRES iterations per Newton step, measured with SciPy).
- With `optx.root_find(..., max_steps=k, throw=False)` the value is the k-th Newton iterate,
  bitwise (measured for k = 1..6 against a hand-written Newton loop, difference 0.0).
- lineax GMRES with `rtol = 1e-12, atol = 0` reported "stagnation" in Newton step 4 of Bratu
  (lambda = 6.5, n = 16), because the componentwise criterion `|r_i| <= rtol |b_i|` cannot be met
  where the Newton residual is tiny. With `rtol = 0, atol = 1e-12` Newton converged in 6 steps;
  `atol = 1e-13` stalled in the first step (round-off limit). The JFNK docstring states this and
  the P02-C10 configuration uses `rtol = 0, atol = 1e-12`.
- Limitation stated in the `NewtonSolver` and `JFNK` docstrings: on a stiff stage equation the
  Cauchy test in `f` space cannot be met, because the residual carries round-off of about
  `u gamma dt / eps`. Measured on the relaxation stage (`eps = 1e-12`, `gamma dt = (1 - 1/sqrt(2))/64`,
  `base = (pi/2 - 0.01, 0.99)`, DenseLU, `rtol = atol = 1e-12`, `max_steps = 20`, `throw = False`):
  `num_steps = 20 = max_steps`, not converged, residual 9.86e-8, although the value equals the exact
  stage solution (bitwise equal to the one-step solve); at `eps = 1e-2` it converges in 2 steps
  (residual 5.1e-17). Use `OneStepNewton` for such stages (section 5.2). A dense reference solve
  also cannot use `rtol = atol = 1e-13` on Bratu (measured: no termination in 60 steps); `1e-11`
  terminates (residual 2.9e-13 at `lam = 6`, n = 16).

### 5.2 `nonlinear/linearized.py`

```python
class OneStepNewton(AbstractNonlinearSolver):  # final; linearly implicit stage solve
    linear_solver: AbstractLinearSolver
    tags: frozenset[object] = eqx.field(static=True)  # lineax tags of the Jacobian, e.g. symmetric + PSD

    def root(self, fn: Callable[[PyTree, Params], PyTree], y0: PyTree, params: Params) -> PyTree: ...
```

One Newton step from `y0`: `y = y0 - J^{-1} fn(y0, params)` with `J = lx.JacobianLinearOperator(fn, y0,
params, tags=tags)` solved by the injected `AbstractLinearSolver` (any, including `MultigridSolver`
and `FFTPoissonSolver`). Exact when `fn` is affine in `y` (linear stiff parts, the stability
measurements of P02-C02) and for stage equations whose nonlinearity acts only on components the
stage leaves unchanged (the relaxation stage of P02-C04: the implicit part changes `y` only and is
affine in `y` given `x`). It is the linearly implicit stage of Rosenbrock-type and semi-implicit
IMEX methods. Why it is needed: for a stiff stage the residual `z - base - gamma dt g(z)` carries
round-off of size `u gamma dt / eps` (about 1e-5 at eps = 1e-12), so optimistix's Cauchy test in
`f` space with `atol = 1e-12` can never be met and Newton ends at `max_steps` (measured, section 5.1).
AD: derivatives flow through the linear solve (implicit) and the JVP of `fn`; they are the exact
derivatives of the one-step map, and of the root when `fn` is affine. On a general nonlinear `fn`
`root` does not return a root (it returns the first Newton iterate), which the docstring states and a
unit test checks. Decision record: docs/decisions/solvers.md (step 0).

### 5.3 `nonlinear/continuation.py`

```python
class NaturalContinuation(eqx.Module):  # final
    solver: AbstractNonlinearSolver

    def trace(
        self,
        fn: Callable[[PyTree, Float[Array, ""], Params], PyTree],
        y0: PyTree,
        lambdas: Float[Array, " n"],
        params: Params,
    ) -> PyTree: ...  # lax.scan over lambdas, warm-started roots, leaves stacked along a new axis 0


class PseudoArclength(eqx.Module):  # final
    solver: AbstractNonlinearSolver
    ds: float = eqx.field(static=True)  # > 0
    n_steps: int = eqx.field(static=True)  # >= 1

    def trace(
        self,
        fn: Callable[[Float[Array, " n"], Float[Array, ""], Params], Float[Array, " n"]],
        y0: Float[Array, " n"],
        lam0: Float[Array, ""],
        params: Params,
    ) -> tuple[Float[Array, "m n"], Float[Array, " m"]]: ...  # m = n_steps + 1
```

Keller's pseudo-arclength method (Allgower and Georg 1990, chapter 2): tangent predictor of length
`ds`, corrector by the injected solver on the augmented system `(F(y, lam), t . (z - z_k) - ds)`,
new tangent from the bordered Jacobian with the orientation of the previous tangent. Forward-only
(no AD claimed). Vector states only.

## 6. Test support (`src/cfdlab/testing/`)

### 6.1 `testing/problems.py` (new; models are fixtures, exempt from hierarchy rule (c))

Every model is a final `AbstractModel` with `metadata: ClassVar[SolverMetadata]` (`family="toy"`,
`invariants=frozenset()`, `ad_modes={"jvp", "vjp_unrolled", "vjp_checkpointed"}`), not in
`HARNESS_ENTRIES`, with `conserved_totals` empty and the stated `ops_per_step`.

| Model | State | `explicit_rhs` | `implicit_rhs` | Exact or limit solution |
| --- | --- | --- | --- | --- |
| `ForcedRiccati` | `(2,)` | `y^2 + g(t)` | `lam y`, `lam = (-1, -3)` | `phi(t) = 1/2 + (1/4) sin(omega t + (0, 1))`, `omega = 2`, `g = phi' - lam phi - phi^2` |
| `LinearTest(part)` | `(2,)` real form of complex `y` | `M y` if `part == "explicit"` else 0 | `M y` if `part == "implicit"` else 0 | `M = [[x, -y], [y, x]]` from `params["z"] = (x, y)` |
| `StiffRelaxation` | `(2,)`, `(x, y)` | `(-y, x)` | `(0, (sin x - y)/eps)`, `eps = params["eps"]` | limit `x' = -sin x`: `x = 2 arctan(tan(x0/2) e^{-t})` |
| `HarmonicOscillator` | `((1,), (1,))`, `(q, p)` | `(p, -omega^2 q)` | 0 | `q = cos(omega t)`, `p = -omega sin(omega t)` for `(1, 0)` |
| `KuramotoSivashinsky` | complex `(N/2 + 1,)` rfft coefficients | `-(i k/2) rfft(irfft(v)^2)` | `(k^2 - k^4) v` | reference run |
| `UpwindAdvection1D` | `(n,)` | `-a UpwindDifference(1, 0, +1).apply_periodic(u, grid)` | 0 | translation |

`KuramotoSivashinsky` follows Kassam and Trefethen 2005, section 6 (`u_t = -u u_x - u_xx - u_xxxx`
on `[0, 32 pi)`, `u0 = cos(x/16)(1 + sin(x/16))`, `k = (0, 1, ..., N/2 - 1, 0)/16` for both the
derivative and the linear part, no dealiasing) and has `linear_part() -> DiagonalLinearOperator`.
`UpwindAdvection1D` holds a `UniformGrid` with `n` cells on `[0, 1]` and `halo = 1`. Also:

```python
def bratu_residual(
    u: Float[Array, "*shape"], lam: Float[Array, ""] | float, problem: PoissonProblem
) -> Float[Array, "*shape"]: ...
# problem.apply(u) - lam exp(u)
def bratu_residual_scale(u: Float[Array, "*shape"], lam: float, problem: PoissonProblem) -> float: ...


# max(problem.apply_abs(u) + lam exp(u)), the summed term magnitudes


class HarmonicEnergy(AbstractObservable): ...  # final; (p^2 + omega^2 q^2)/2


class VerletModifiedEnergy(AbstractObservable): ...  # final; p^2/2 + (1 - omega^2 h^2/4) omega^2 q^2 / 2, field h
```

`ops_per_step`: `ForcedRiccati` 16 (one right-hand-side evaluation including `sin` and `cos`,
rounded up; the order tests multiply by the evaluations per step), `LinearTest` 8,
`StiffRelaxation` 16, `HarmonicOscillator` 8, `KuramotoSivashinsky` `4 log2(N) + 10` (one
evaluation: forward and inverse FFT chains of `2 log2 N`, product and combination),
`UpwindAdvection1D` 4. The module has no `from __future__ import annotations`.

### 6.2 `testing/jaxprs.py` (new)

```python
def primitive_counts(jaxpr: jax.extend.core.ClosedJaxpr | jax.extend.core.Jaxpr) -> collections.Counter[str]: ...
# recursive over eqn params holding Jaxpr, ClosedJaxpr or lists/tuples of them
def eqn_count(jaxpr: jax.extend.core.ClosedJaxpr | jax.extend.core.Jaxpr) -> int: ...  # recursive total
def backward_jaxpr(fn: Callable[[Any], Scalar], x: Any) -> jax.extend.core.ClosedJaxpr: ...


# jax.make_jaxpr of the vjp function of fn at x, applied to a unit cotangent
```

The worker uses the public `jax.extend.core` types if they exist in jax 0.12.0.1 and otherwise the
types the prototype walked (`.jaxpr`/`.consts` and `.eqns` duck typing), recording which in the
docstring.

## 7. Import graph and package exports

Direct cfdlab imports of each new module (everything else is jax, equinox, lineax, optimistix,
NumPy):

| Module | Imports |
| --- | --- |
| time/tableaus.py, time/_pytree.py | none |
| time/explicit.py, time/ssp.py | core.interfaces, time.tableaus, time._pytree |
| time/_dirk.py | core.interfaces, time._pytree |
| time/implicit.py, time/imex.py | core.interfaces, time.tableaus, time._pytree, time._dirk |
| time/exponential.py, time/symplectic.py | core.interfaces, time._pytree |
| time/cfl.py | core.interfaces |
| linalg/poisson.py | core.interfaces, grids.uniform, bc.ghost, fd.central, fd.derivative |
| linalg/dense.py, linalg/krylov.py, linalg/sparse.py | core.interfaces |
| linalg/precond.py | linalg.poisson |
| linalg/multigrid.py | core.interfaces, linalg.poisson, linalg.precond |
| linalg/fft_poisson.py | core.interfaces, linalg.poisson |
| nonlinear/jfnk.py | core.interfaces, linalg.dense, linalg.krylov |
| nonlinear/linearized.py, nonlinear/continuation.py | core.interfaces |
| testing/problems.py | core.interfaces, grids.uniform, fd.upwind, linalg.poisson, time.exponential |
| testing/jaxprs.py | none |

Rules: `cfdlab.time.*` never imports `cfdlab.linalg` or `cfdlab.nonlinear` (solvers arrive by
injection, typed by the core abstract classes); `cfdlab.linalg` never imports `cfdlab.time`,
`cfdlab.nonlinear` or `cfdlab.testing`; nothing outside `cfdlab.testing` imports it. No Phase 01
module imports a Phase 02 module, so `linalg.poisson -> bc.ghost / fd.derivative` adds no cycle
(both are importable first, guarded by tests/unit/test_import_order.py). Conductor exports at merge:
`cfdlab.time` re-exports `integrate`, every stepper, `DiagonalLinearOperator`, `phi_functions`,
`check_linear_part` and the cfl functions; `cfdlab.linalg` re-exports every public name of section
4; `cfdlab.nonlinear` those of section 5. All of these modules import only core and sibling
submodules by full path, so the package inits cannot close a cycle (each package init imports its
own submodules; none of those submodules imports a package init of the same package by name).
`cfdlab.testing/__init__` does not re-export `problems` or `jaxprs` (it re-exports nothing today).
tests/unit/test_import_order.py needs no edit; it walks every module, new ones included.

## 8. AD modes

| Component | jvp | reverse | Mechanism |
| --- | --- | --- | --- |
| explicit, SSP, ETD, Verlet steppers | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure jnp; ETD coefficients differentiate through the contour average |
| implicit, IMEX steppers | yes | same, with each stage solve differentiated by the injected solver | `NewtonSolver`: optimistix `ImplicitAdjoint`; `OneStepNewton`: through the linear solve |
| `DenseLU`, `CG`, `GMRES`, `BiCGStab` | yes | `vjp_implicit` | lineax `linear_solve` primitive (JVP and transpose rules); w.r.t. `b` and operator parameters |
| `MultigridSolver` | yes | `vjp_implicit` | `jax.lax.custom_linear_solve(symmetric=True)`; transpose solve is the same multigrid |
| `FFTPoissonSolver` | yes | exact | linear map of FFTs, no loop |
| `NewtonSolver`, `JFNK` | yes | `vjp_implicit` | optimistix `ImplicitAdjoint` with the injected adjoint solver |
| `OneStepNewton` | yes | through the linear solve | exact derivative of the one-step map |
| continuation, preconditioners, `cfl` | not claimed | not claimed | forward-only use |

No registered metadata declares modes in Phase 02. Unit tests apply
`jax.test_util.check_grads(order=1, modes=["fwd", "rev"])` to one step of every stepper (with
respect to the state and to `params`), to every solver with respect to `b`, and to `NewtonSolver`
and `JFNK` with respect to `params`; P02-C11 adds Taylor tests and backward-jaxpr checks.

## 9. Invariants and registry

Claimed in docstrings (properties, not CATALOG names): SSP total-variation diminishing under the
forward-Euler CFL (SSPRK2, SSPRK3); symplecticity and time reversibility (VelocityVerlet);
A- and L-stability (BackwardEuler, BDF2, SDIRK2, SDIRK3, implicit parts of the IMEX methods);
A-stability without L-stability (CrankNicolson); asymptotic preservation (IMEXARS222);
symmetry and positive semi-definiteness (PoissonProblem, the RB-SGS preconditioner, symmetric
multigrid cycles). CATALOG is unchanged: no new name, and no deferred name becomes implemented.

Registry: no `SolverEntry` in Phase 02, `registry.ALL == ()`. Reason: a registry row is a model
plus discretization with a smoke case; Phase 02 ships steppers and solvers, and each of its
properties is gated directly by a P02 criterion. Registering toy models would add rule (c) rows
with no physics. The first rows come with Phase 03 (FV schemes using SSPRK3). `HARNESS_ENTRIES`
is unchanged, so tests/invariants/test_generated_invariants.py keeps 4 cases and needs no edit.

Scoped exceptions (decision records, build step 0): docs/decisions/invariants.md gets one entry
"Phase 02 stepper properties": tests/invariants/test_ssp.py and tests/invariants/test_symplectic.py
test stepper properties and parametrize over stepper and step-size configurations;
docs/decisions/solvers.md gets the entry "Solver-level AD tests": tests/ad/test_implicit_solves.py
tests solvers and parametrizes over solver configurations. None involves a `SolverEntry`. `.claude/rules/tests.md` ("invariant and AD
tests parametrize over `registry.select`") keeps applying to every other file in those
directories, as for tests/invariants/test_mimetic.py in Phase 01.

## 10. Tests per criterion

All tests run in float64 with exactly one tier marker. Float assertions go through
`cfdlab.testing.tolerances`. Each docstring names the law and the reference key (only P02-C02 has
one). Round-off assertions use `scale` = magnitude of the summed terms and `n_ops` = longest
dependent chain, both stated per test.

Order-test policy (Phase 01 lesson 1, the stepper analogue of the Phase 01 operator policy):

- `reference_abs = max over t and components of |exact solution|`, and
  `n_ops_hint = N_finest * e * c`, where `e = (explicit right-hand-side evaluations per step) +
  3 x (implicit stage solves per step)` (an IMEX stage that evaluates both parts counts once; the
  3 stands for the Newton iterations; values in the table below) and `c` is the model's
  `ops_per_step` (per evaluation for the test models of section 6.1). The helper floor is then
  `PLATEAU_FACTOR * C_ROUNDOFF * gamma(n_ops_hint) * reference_abs = 1000 gamma(N_finest e c) max |y|`,
  the stepper analogue of `1000 r(n_finest)`. Every planned level sits above it (column "margin" =
  finest error / floor).
- Levels were chosen from prototype local orders: every local order of a planned window is within
  0.1 of the design order and the fit within 0.06.
- Helper for every stepper test (test-local): `_final_state(stepper, model, y0, params, dt, n)`
  jitted once per stepper with `dt` and `n` traced, running `lax.fori_loop(0, n, ...)` over
  `stepper.step` after `stepper.init` (forward-only `while`, allowed since no AD is taken), with
  time advanced as `t + dt` per step exactly as `integrate` does. One compile per stepper instead of
  one per level. `test_integrate_matches_loop[stepper][level]` checks `integrate` against the
  helper at the coarsest and at the finest level of each stepper's window (`assert_array_roundoff`,
  `n_ops = N e c`; two compiles of `integrate` per stepper).

Fast-tier budget (Phase 01 lesson 7): each new test file is planned under about 60 s. Marked `slow`
from the start: the implicit and IMEX parametrizations of P02-C01 (7 cases; optimistix Newton
compiles inside a loop) and `test_cycle_variants_factor` of P02-C08 (5 configurations x 4 levels
of compiles). The gate runs without marker filters, so slow tests still gate. Any other test the
worker measures above 10 s gets `slow` with the time in the PROGRESS entry.

### P02-C01 tests/verification/time/test_orders.py (verification)

`test_temporal_order[stepper]` on `ForcedRiccati` (section 6.1), `T = 2`, `dt = T/N`, error
`max_j |y_j(T) - phi_j(T)|`, `reference_abs = 0.75`, `c = 16`, `assert_convergence_order(expected =
order)`. Implicit and IMEX steppers get `NewtonSolver(rtol=NEWTON_RTOL, atol=NEWTON_ATOL,
max_steps=20, linear_solver=DenseLU(throw=True), adjoint_solver=DenseLU(throw=True), throw=True)`
with `NEWTON_RTOL = NEWTON_ATOL = 1.0e-12`; ETD steppers get
`DiagonalLinearOperator(lam)` with `n_points=32, radius=1.0`. Prototype (NumPy, same algorithms,
section 11):

| Stepper | Levels N | e | Errors | Fit (local) | Floor | Margin |
| --- | --- | --- | --- | --- | --- | --- |
| ForwardEuler | 16, 32, 64, 128, 256 | 1 | 7.10e-02 .. 4.03e-03 | 1.034 (1.01 .. 1.07) | 3.4e-10 | 1e7 |
| RK2 | 16, 32, 64, 128, 256 | 2 | 1.37e-03 .. 4.79e-06 | 2.037 (2.01 .. 2.08) | 6.8e-10 | 7029 |
| RK4 | 16, 32, 64, 128 | 4 | 1.41e-05 .. 3.08e-09 | 4.054 (4.02 .. 4.09) | 6.8e-10 | 5 |
| SSPRK2 | 32, 64, 128, 256, 512 | 2 | 8.40e-04 .. 3.06e-06 | 2.024 (2.01 .. 2.05) | 1.4e-09 | 2246 |
| SSPRK3 | 16, 32, 64, 128, 256 | 3 | 3.84e-04 .. 8.24e-08 | 3.045 (3.01 .. 3.10) | 1.0e-09 | 81 |
| LowStorageRK3 | 4, 8, 16, 32, 64 | 3 | 5.56e-03 .. 1.28e-06 | 3.029 (2.94 .. 3.07) | 2.6e-10 | 4994 |
| BackwardEuler (slow) | 16, 32, 64, 128, 256 | 3 | 5.71e-02 .. 3.97e-03 | 0.963 (0.92 .. 0.99) | 1.0e-09 | 4e6 |
| CrankNicolson (slow) | 8, 16, 32, 64, 128 | 4 | 1.43e-03 .. 5.37e-06 | 2.013 (2.00 .. 2.05) | 6.8e-10 | 7874 |
| SDIRK2 (slow) | 8, 16, 32, 64, 128 | 6 | 1.10e-03 .. 4.60e-06 | 1.975 (1.94 .. 1.99) | 1.0e-09 | 4492 |
| SDIRK3 (slow) | 8, 16, 32, 64, 128 | 9 | 6.57e-04 .. 1.79e-07 | 2.963 (2.92 .. 2.99) | 1.5e-09 | 116 |
| BDF2 (slow) | 64, 128, 256, 512, 1024 | 3 | 8.19e-05 .. 3.06e-07 | 2.015 (1.96 .. 2.07) | 4.1e-09 | 75 |
| IMEXARS222 (slow) | 4, 8, 16, 32, 64 | 9 | 3.80e-02 .. 1.54e-04 | 1.978 (1.93 .. 2.10) | 7.7e-10 | 2e5 |
| IMEXARK3 (slow) | 32, 64, 128, 256 | 13 | 9.07e-06 .. 1.93e-08 | 2.959 (2.93 .. 2.98) | 4.4e-09 | 4.4 |
| ETD1 | 8, 16, 32, 64, 128 | 1 | 1.35e-01 .. 8.50e-03 | 0.998 (0.98 .. 1.00) | 1.7e-10 | 5e7 |
| ETDRK2 | 16, 32, 64, 128, 256 | 2 | 4.33e-03 .. 1.93e-05 | 1.954 (1.90 .. 1.99) | 6.8e-10 | 28314 |
| ETDRK3 | 8, 16, 32, 64, 128 | 3 | 1.52e-03 .. 4.08e-07 | 2.968 (2.91 .. 3.00) | 5.1e-10 | 797 |
| ETDRK4 | 16, 32, 64, 128 | 4 | 8.49e-06 .. 2.22e-09 | 3.968 (3.94 .. 3.99) | 6.8e-10 | 3 |

Windows were selected by the scan with provisional evaluation counts; the floors and margins in
the table are recomputed with the rule above, and every finest level stays above its floor.
The problem was chosen by a scan over `(T, omega)` in {(2, 4), (1, 4), (2, 2), (3, 3)}: only
`(2, 2)` gave a clean window for every stepper (at `(2, 4)` LowStorageRK3 has no window: its error
changes sign near N = 16 and local orders run 0.69 to 2.98). With the earlier
`n_ops_hint = 64 N` (an RK4-step count for every stepper) the RK4 window failed (fit 4.19 over
8..64), which is why `e` is per stepper.

`test_verlet_order`: `VelocityVerlet` on `HarmonicOscillator` (`omega = 1`, `(q, p)(0) = (1, 0)`),
`T = 2 pi`, N = 32, 64, 128, 256, 512, error `max(|q - cos T|, |p + sin T|)`: 1.01e-2, 2.52e-3,
6.31e-4, 1.58e-4, 3.94e-5 (local 2.00), `reference_abs = 1`, `n_ops_hint = 8 N_finest` (floor
4.5e-10).

`test_integrate_matches_loop[stepper][level]` (17 steppers plus Verlet, coarsest and finest
level; the implicit and IMEX cases are `slow` like their order cases). The ETD cases also
assert `check_linear_part(...)` at round-off (`scale = max |lam| max |y|`, `n_ops = 2`).

### P02-C02 tests/unit/time/test_stability.py (unit)

Measured stability functions use `LinearTest` with `dt = 1`, `y0 = (1, 0)`: one step returns
`(Re R(z), Im R(z))`. Implicit and IMEX parts use `OneStepNewton(DenseLU(throw=True), tags=frozenset())`
(exact for linear stages; `NewtonSolver` cannot terminate on stiff stages such as `|z| = 1e6`, section 5.1). Point sets:
`Z_box` = 11 x 17 grid on `Re z in [-4, 1]`, `Im z in [-4, 4]`; `Z_imag` = `i y` for
`y in logspace(-2, 4, 13)`; `Z_neg` = `-x` for `x in (1e2, 1e3, 1e4, 1e5, 1e6)`.

- `test_stability_function_matches_closed_form[method]` on `Z_box` (and `Z_imag`, `Z_neg` for the
  implicit ones). Closed forms written in the test from the literature: `1 + z` (ForwardEuler),
  `1 + z + z^2/2` (RK2, SSPRK2, ARS222 explicit), `sum_{k<=3} z^k/k!` (SSPRK3, LowStorageRK3),
  `sum_{k<=4} z^k/k!` (RK4), `1/(1 - z)` (BackwardEuler), `(1 + z/2)/(1 - z/2)` (CrankNicolson),
  `(1 + (1 - 2g) z)/(1 - g z)^2` (SDIRK2 and the ARS222 implicit part),
  `(1 + (1 - 3g) z + (1/2 - 3g + 3g^2) z^2)/(1 - g z)^3` (SDIRK3; verified symbolically in the
  prototype against the tableau, difference 0 at the cubic root `g`). ARK3 explicit and implicit
  parts are compared with `stability_function` of the tableau, whose coefficients are checked by
  `test_order_conditions` (tests/unit/time/test_tableaus.py). Round-off: `scale = (sum_k |p_k||z|^k
  + |R(z)| sum_k |q_k||z|^k)/|Q(z)|` for `R = P/Q`, `n_ops = 8 s + 8` (`s` stages).
- `test_tableau_stability_is_order_p[method]`: SymPy series of `R(z) - exp(z)` from the tableau
  (exact rationals, `g` as the algebraic number) vanishes through `z^p` and has a nonzero `z^{p+1}`
  coefficient, for every Runge-Kutta tableau of section 3.1.
- `test_rk4_imaginary_axis_limit` (registry-free, the KICKOFF Appendix G derivation route). Source
  of the polynomial: Hairer and Wanner II, section IV.2, Theorem 2.2, p. 16 (read by the auditor,
  quoted in the registry entry): an explicit method with `s = p = 4` has exactly this `R(z)`.
  Derivation the test computes with SymPy: `R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`,
  `|R(iy)|^2 = (1 - y^2/2 + y^4/24)^2 + (y - y^3/6)^2 = 1 - y^6/72 + y^8/576`, so `|R(iy)| = 1` for
  `y > 0` iff `y^2 = 8`, `y* = 2 sqrt(2)`; the test asserts the SymPy positive root is exactly
  `2*sqrt(2)`. Measurement: bisection on `[2.5, 3.0]` for 200 iterations on the measured `|R(iy)|`
  of the `RK4` stepper, `assert_roundoff(y_meas - 2 sqrt(2), scale = sum_k y*^k / k! = 14.3,
  n_ops = 40)`; prototype `y_meas - 2 sqrt(2) = -4.4e-16` (tolerance 6.3e-13); `|R(iy)|` has slope
  2.5 at `y*`, so the root is well conditioned. The auditor's SymPy check agrees,
  `|R(iy)|^2 - 1 = y^6 (y^2 - 8)/576`. This test makes no `reference()` call in either branch below.
- `test_rk3_imaginary_axis_limit[SSPRK3, LowStorageRK3]`: derived `|R(iy)|^2 = 1 - y^4/12 + y^6/36`,
  limit `sqrt(3)` (SymPy exact), bisection as above with `scale = sum_{k<=3} 3^{k/2}/k!`; no registry
  key (derived, Appendix G rule).
- `test_explicit_unstable_on_imaginary_axis[ForwardEuler, RK2]`: `|R(iy)| > 1` for every `y` in
  `Z_imag` (derived: `1 + y^2` and `1 + y^4/4`).
- `test_a_stability[method]` for BackwardEuler, CrankNicolson, SDIRK2, SDIRK3, ARS222 implicit,
  ARK3 implicit: `max(|R(z)| - 1, 0)` at round-off on `Z_imag` and on `Re z < 0` points of `Z_box`
  (`scale` as above). Prototype: `max |R(iy)|` for `y in [0, 100]` is 1.000000000000000 for SDIRK2,
  SDIRK3, ARS222-I, ARK3-I.
- `test_l_stability[method]` for BackwardEuler, SDIRK2, SDIRK3, ARS222 implicit, ARK3 implicit:
  `assert_convergence_order(hs = 1/x, errs = |R(-x)|, expected = 1, reference_abs = 1)` on `Z_neg`
  (prototype `x |R(-x)|`: ARK3-I 2.65 at 1e2 to 2.87 at 1e6, ARS222-I 4.41 to 4.83; `x = 1e8` is
  excluded because the prototype's NumPy evaluation lost 12 percent there to round-off).
- `test_crank_nicolson_not_l_stable` (negative control for the L-stability test):
  `|R(-x)| = |x/2 - 1|/(1 + x/2)` at round-off for `x` in `Z_neg`, and `|R(-1e6)| > 0.9999`.
- `test_bdf2_roots`: the step map of `BDF2` (started) on `(y_n, y_{n-1})` is linear; its 4 x 4
  real matrix from `jax.jacfwd` has eigenvalues equal to the roots of
  `(3/2 - z) r^2 - 2 r + 1/2 = 0` for `z` and `conj z` (sorted moduli at round-off, `scale = 1 + |z|`,
  `n_ops = 20`), with `max |r| <= 1` on `Z_imag` (A-stability; prototype 0.933, 0.301, 0.023 at
  `y = 1, 10, 1000`) and `max |r|` decaying with `expected = 0.5` in `1/x` on `Z_neg`. For
  `x > 1/2` the two roots are complex with equal moduli and product `1/(2(3/2 + x))`, so
  `max |r| = (2(3/2 + x))^{-1/2}` exactly, 7.02e-2 at `x = 1e2` to 7.07e-4 at `x = 1e6`; the test
  checks this closed form at round-off on `Z_neg` and fits the slope there.

Use of the key `hairer_wanner_rk4_imag_limit` (status UNVERIFIED: the auditor read Theorem 2.2,
but not the page stating the RK4 imaginary-axis interval). A human decision between two branches is
pending (BLOCKERS.md "P02-C02 (2026-11-18)"); step 22 waits for it (section 14).

- Branch (a), library read: the auditor reads HW II section IV.2 (or HNW I section IV.2) in a
  library copy, records locator and verbatim quote, and sets `value = 2.8284271247461903`,
  `band = 0`, `status = "VERIFIED"`. Step 22 then also writes
  `test_rk4_imaginary_axis_limit_matches_registry`: `ref = reference("hairer_wanner_rk4_imag_limit")`,
  `assert_roundoff(y_meas - ref.value, scale = 14.3, n_ops = 40, dtype = "float64", label = ref.key)`
  (the scale and count of the derivation check). No proposed band and no docs/decisions entry for a
  band.
- Branch (b), Appendix G derivation route: the registry keeps Theorem 2.2 (read) plus the
  derivation in `notes`; no test calls `reference()` for this key; the conductor records the
  decision in docs/decisions and closes the BLOCKERS entry. Step 22 ships the registry-free tests
  only.

In both branches the gated test computes the limit analytically and by measurement. If neither
branch is decided by the Phase 02 gate, the conductor blocks P02-C02 with `gate.py --block`, as the
BLOCKERS entry states. No other Phase 02 value needs the registry.

### P02-C03 tests/invariants/test_ssp.py (invariants)

`UpwindAdvection1D` with `n = 100`, `a = 1`, `u0 = 1` on `(0.25, 0.5)`, `0.5` on `(0.6, 0.8)`,
0 elsewhere (`TV(u0) = 3.0`), periodic, `dt = cfl h / a`, 50 steps, and the periodic total
variation `TV(u) = sum_{i=0}^{n-1} |u_{(i+1) mod n} - u_i|` (`jnp.sum(jnp.abs(jnp.roll(u, -1) - u))`,
as in the prototype). The wrap matters: after 50 steps at `cfl = 1` the pulses have moved by 0.5 and
the second one crosses `x = 1`.

- `test_tv_nonincreasing[SSPRK2, SSPRK3][cfl]`, `cfl in (0.25, 0.5, 0.9, 1.0)`: at every step `k`,
  `assert_roundoff(max(TV(u^{k+1}) - TV(u^k), 0), scale = sum_i (|u^{k+1}_{(i+1) mod n}| +
  |u^{k+1}_i|) + sum_i (|u^k_{(i+1) mod n}| + |u^k_i|), n_ops = 4 s + n)` with `s` stages. Prototype increments 0 to
  4.4e-16 against a tolerance of about 9e-12.
- `test_tv_violated_above_cfl_one[SSPRK2, SSPRK3]`, `cfl = 1.1`: after the first step
  `TV(u^1) - TV(u^0) >= VISIBLE_TV_INCREASE * TV(u^0)` with `VISIBLE_TV_INCREASE = 0.05`, a named
  threshold that defines "visibly" (not a tolerance). Prototype: +0.363 (SSPRK3, 12 percent) and
  +0.660 (SSPRK2, 22 percent); at `cfl = 1.05`, +0.165 and +0.315; SSPRK2 then grows to 4.7e4 in
  50 steps. Why it must fail: for upwind advection the SSPRK3 update is `sum_j c_j u_{i-j}` with
  `c_2 = nu^2 (1 - nu)/2 < 0` for `nu > 1`, so the scheme loses positivity of its coefficients
  (Harten 1983) exactly above the SSP coefficient 1.
- `test_tv_bound_uses_forward_euler_cfl`: forward Euler with the same model satisfies the
  non-increase at `cfl = 1.0` and violates it at `cfl = 1.1` (the forward-Euler property that SSP
  inherits; same scales).

### P02-C04 tests/verification/time/test_imex_ap.py (verification)

`StiffRelaxation`, `x0 = pi/2`, `y0 = sin x0` (well prepared), `T = 1`, `IMEXARS222` with
`OneStepNewton(DenseLU(throw=True), tags=frozenset())`.

- `test_relaxation_to_manifold[eps][N]`, `eps in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)`,
  `N in (8, 16, 32, 64, 128, 256)` (36 cases, every step checked): `r = max_n |y_n - sin x_n| / eps`
  satisfies `r <= pi/2 + 1/2`. Derivation: the slow manifold is
  `y = sin x + eps (x + sin x cos x) + O(eps^2)` (substitute `y = sin x + eps h(x)` and `x' = -y`),
  and `0 < x <= pi/2` on the trajectory, where `x + sin x cos x <= pi/2`; the added `1/2` covers the
  initial layer of the well-prepared start. Prototype `r`: 1.85 to 1.88 at `eps = 1e-2`, 1.53 to
  1.72 at `1e-4`, 1.53 to 1.57 for `eps <= 1e-6`, identical for `eps = 1e-8 .. 1e-12` (uniform in
  `eps`). The comparison is a plain inequality on a derived bound plus
  `roundoff_atol(n_ops = 80 N, scale = 1)` (`N e c` with `e = 5`, `c = 16` as below; the deviation
  is computed from states of size 1).
- `test_limit_order[eps]`, `eps in (1e-10, 1e-12)`: error `|x_N - x_lim(1)|` against the limit
  solution, N = 16, 32, 64, 128, 256: 8.38e-5, 2.04e-5, 5.04e-6, 1.25e-6, 3.12e-7 (local 2.04 ..
  2.00), `expected = 2`, `reference_abs = pi/2`, `n_ops_hint = N_finest e c = 256 * 5 * 16` by the
  section 10 rule with `e = 3` explicit evaluations plus 2 implicit stages that each cost one
  linear solve with `OneStepNewton` (1 per stage instead of the Newton 3), and `c = 16`
  (`StiffRelaxation.ops_per_step`). Floor `1000 gamma(20480) pi/2 = 3.6e-9`, finest margin 87. The full-system solution differs from the limit by `O(eps) <= 1e-10`, below 3.12e-7 by 3000x.
- `test_explicit_scheme_fails_stiff_limit` (negative control): `RK2` at `eps = 1e-6`, `N = 64`
  (`dt = 1.6e4 eps`) returns a non-finite state (prototype: NaN), asserted with `jnp.isfinite`.

Not gated: IMEXARK3 is not globally stiffly accurate. Prototype at `eps = 1e-8`, `N = 64`: manifold
deviation 6.9e3 eps; its eps -> 0 limit order is about 3 but the finest usable level (2.95e-11 at
N = 512) is below the floor (5.6e-9). Its docstring records this.

### P02-C05 tests/verification/time/test_etd.py (verification)

- `test_phi_contour_accurate[k]`, `k = 1, 2, 3`, at `z` in {0, +-1e-12, -1e-11, +-1e-10, -1e-9,
  +-1e-8, -1e-7, +-1e-6, -1e-5, +-1e-4, -1e-3, +-1e-2, -0.1, +-1, -1 + 0.02i, 1e-8 i, 1e-5 i,
  0.01 i, 10 i, -10, -100}, `n_points = 32`, `radius = 1`, against `mpmath` with 50 digits
  (`(e^z - sum_{m<k} z^m/m!)/z^k`, `1/k!` at 0): `assert_roundoff(|phi - phi_ref|, scale = S_k(z),
  n_ops = M + k + 8 = 43)` with `S_k(z) = (1/M) sum_j (|e^{t_j}| + sum_{m<k} |t_j|^m/m!)/|t_j|^k`,
  `t_j = z + r w_j` (the summed term magnitudes of the contour average). Prototype: worst error
  9.9e-15 (`phi_3` at `z = 1`, tolerance 6.6e-12); below 2.2e-16 for `|z| <= 0.1`, where the
  tolerance is 1.0e-13 to 1.7e-13.
- `test_direct_formula_fails_near_zero` (negative control showing the scale discriminates): at
  `z = -1e-8` the direct formulas have errors 1.0e-8, 1.0, 1.0e8 for `phi_1..phi_3`, each above
  `1000 roundoff_atol(43, S_k)` (1.0e-10, 1.5e-10, 1.7e-10).
- `test_phi_dtype`: float32 input gives float32 output, complex64 gives complex64.
- `test_ks_etdrk4_order`: `KuramotoSivashinsky` with `N = 64`, `T = 40`, `dt = 1/2, 1/4, 1/8,
  1/16, 1/32`; reference: ETDRK4 at `dt = 40/2^15` (32768 steps; self-difference against
  `40/2^14` measured 3.1e-11); error max over the physical grid of `irfft(v)`: 8.44e-3, 5.63e-4,
  3.59e-5, 2.26e-6, 1.42e-7 (local 3.91, 3.97, 3.99, 4.00, fit 3.969). `reference_abs = max |u_ref|
  = 1.948`, `n_ops_hint = 1280 * 4 * 34` (floor 3.8e-8, finest margin 3.8). `check_linear_part` at
  round-off.

### P02-C06 tests/invariants/test_symplectic.py (invariants)

`HarmonicOscillator`, `omega = 1`, `(q, p)(0) = (1, 0)`, `integrate` with
`SnapshotRecorder((HarmonicEnergy(), VerletModifiedEnergy(h)), every=1)` and `10^6` snapshots, so
both energies are checked after every one of the `10^6` steps (`checkpoint_inner=False`;
2 x 10^6 float64 values, 16 MB), `h in (0.1, 0.05)`.

- `test_energy_error_bounded[h]`: with `Ht = p^2/2 + (1 - h^2/4) q^2/2` exactly conserved by
  velocity Verlet on this problem, `E_n - E_0 = (h^2/8)(q_n^2 - q_0^2)` and
  `q_n^2 <= 2 Ht_0/(1 - h^2/4)`, so `max_n |E_n - E_0| <= (h^2/8) max(q_0^2, 2Ht_0/(1 - h^2/4) - q_0^2)`
  `= h^2/8` here. Asserted as `max_n |E_n - E_0| - h^2/8 <= roundoff_atol(8 * 10^6, scale = E_0)`
  over all `10^6` steps (prototype with the energy returned every step: 1.250000e-3 at `h = 0.1` and
  3.125000e-4 at `h = 0.05`, equal to the bound to 7 digits, no drift), and the bound is
  attained: `max_n |E_n - E_0| >= h^2/16` (the error is truncation, not round-off).
- `test_modified_energy_conserved[h]`: `assert_roundoff(max_n |Ht_n - Ht_0|, scale = E_0,
  n_ops = 8 * 10^6)`; prototype 2.3e-13 (`h = 0.1`) and 1.3e-13 (`h = 0.05`) against 4.4e-9.
- `test_time_reversible[h][n_steps]`, `n_steps in (1000, 10^6)`: run forward, negate `p`, run
  again, negate `p`; `assert_roundoff(max(|q - q_0|, |p - p_0|), scale = 1, n_ops = 16 n_steps)`;
  prototype 4.4e-16 and 4.3e-13 (tolerances 1.8e-11 and 1.8e-8).

Timing: 10^6 jitted steps took 0.24 s with 1000 snapshots and 0.05 s with the energy returned
every step (prototype `lax.scan`, CPU), so the file is fast tier.

### P02-C07 tests/unit/linalg/test_krylov.py (unit)

Poisson: `PoissonProblem` on `UniformGrid` `(n, n)` cells on `[0, 1]^2`, Dirichlet on all sides,
`sigma = 0`. Nonsymmetric: `nu problem.apply(u) + sum_d a_d Derivative(UpwindDifference(1, d, +1),
GhostBC(Dirichlet rules, order=2))(u)`, `nu = 0.05`, `a = (1, 0.5)`. Right-hand side
`jax.random.normal(jax.random.key(0), (n, n))`. Requested tolerances `REQUESTED_RTOL = 1.0e-10`,
`REQUESTED_ATOL = 0.0`.

- `test_poisson_is_spd`: at `n = 16`, `A = jax.jacfwd(problem.apply)` (256 x 256): `max |A - A^T|` at
  round-off (`scale = max |A|`, `n_ops = 1`; prototype 0.0); `numpy.linalg.eigvalsh` equals the
  sorted analytic set `(4/h^2)(sin^2(pi j/(2n)) + sin^2(pi k/(2n)))`, `j, k = 1..n`, at round-off
  (`scale = lambda_max = 2048`, `n_ops = 256`; prototype `lambda_min` 19.675872867093496 against
  19.67587286709202); `lambda_min > 0`; `problem.operator(float64)` carries the symmetric and PSD
  tags.
- `test_operator_passed_to_cg_is_spd[n]`, `n in (32, 64)` (the solve levels, where no dense matrix is
  formed): the operator handed to `CG.solve` satisfies `lx.is_symmetric` and
  `lx.is_positive_semidefinite`; with `x, y` from `jax.random.normal` on `jax.random.split(key(3))`,
  `assert_roundoff(<A x, y> - <x, A y>, scale = sum(apply_abs(x) |y|) + sum(|x| apply_abs(y)),
  n_ops = n^2 + 6)`, and `<A x, x> > 0`. Prototype defects 2.2e-10 (n = 32) and 4.7e-10 (n = 64),
  scales 1.02e7 and 1.65e8, tolerances 1.2e-5 and 7.5e-4 (defect / scale 2.1e-17 and 2.8e-18).
- `test_cg_rejects_untagged_operator`: `CG.solve` on an operator without the tags raises `ValueError`.
- `test_requested_residual_reached[solver][n]`, solvers `CG` (Poisson), `GMRES(restart=50,
  stagnation_iters=50)` and `BiCGStab` (nonsymmetric), `n in (32, 64)`: with `x = solution.value`,
  true residual `r = b - A x`, defect `max_i max(|r_i| - (atol + rtol |b_i|), 0)`,
  `assert_roundoff(defect, scale = max_i ((|A||x|)_i + |b_i|), n_ops = 6)` (the round-off of
  evaluating `r`; `|A||x|` from `apply_abs`), and `solution.converged`, and
  `solution.residual_norm == max |r|` at round-off. Prototype (lineax directly): CG 134 and 263
  steps, `max_i |r_i|/(rtol |b_i|)` 0.029 and 0.683; GMRES 6 and 10 (lineax count), 0.001 and
  0.012; BiCGStab 82 and 177, 0.079 and 0.266.
- Unit checklist (no criterion, same file): hand value on a 2 x 2 SPD system, `x0` honored,
  float32 preserved, jit/eager agree, no retrace, `check_grads` w.r.t. `b`, invalid config raises
  (each `__check_init__` rule), `as_lineax` round trip, a preconditioner passed through
  `options` is used (a diagonal system with `JacobiPreconditioner`-equivalent operator built in the
  test converges in one step). The comparisons with the Phase 02 preconditioners live in
  tests/unit/linalg/test_precond.py and test_multigrid_unit.py, so test_krylov.py has one writer.

### P02-C08 tests/verification/linalg/test_multigrid.py (verification)

2D `PoissonProblem` on `(n, n)` cells, `n in (32, 64, 128, 256)` (4 levels), coarsest 2 x 2.
Asymptotic factor by power iteration: `e_0 = jax.random.normal(key(0), (n, n))` (zero mean for
Neumann), `e_{k+1} = cycle_once(e_k, 0) / max |cycle_once(e_k, 0)|`, `rho = max |cycle_once(e_19, 0)|`
after 20 normalized cycles (normalization avoids the round-off contamination the first prototype
hit: unnormalized residual ratios after 15 cycles reached the plateau at n = 128).

- `test_vcycle_factor[bc]`, `bc in ("dirichlet", "neumann")`, V(2,2) with red-black Gauss-Seidel;
  `rho_k` is the growth of the normalized iterate in cycle `k` (`rho_19` the estimate):
  - convergence of the estimate at every level: `|rho_19 - rho_18| <= RHO_CONVERGED * rho_19`,
    `RHO_CONVERGED = 0.02` (named; prototype at most 0.004);
  - the bound at every level, made conservative by the remaining uncertainty:
    `rho_19 (1 + RHO_CONVERGED) < VCYCLE_BOUND = 0.15` (criterion text);
  - h-independence over all four levels: `max_n rho_19 / min_n rho_19 <= H_INDEPENDENCE_RATIO = 1.5`
    (named). Rationale: two-grid analysis bounds the factor independently of `h`, so over an 8x
    range of `h` the spread is small and saturating (prototype increments 0.006, 0.003, 0.002 per
    refinement, Dirichlet). 1.5 rejects the doubling an h-dependent cycle shows over three
    refinements and leaves room for seed-to-seed variation of the power iteration (two prototype
    seeds gave 0.070 and 0.078 at n = 32).
  The raw `rho_17, rho_18, rho_19` of every level are logged through `assert_roundoff` on
  `max(rho_19 (1 + RHO_CONVERGED) - VCYCLE_BOUND, 0)` (`scale = 1`, `n_ops = 1`) with the values in
  the label (`f"mg.{bc}.n{n}:rho17={r17:.4f},rho18={r18:.4f},rho19={r19:.4f}"`), and the spread
  with `f"mg.{bc}:spread={spread:.3f}"`. Prototype (NumPy, seed 0), `rho_17 rho_18 rho_19`:
  Dirichlet 0.0791 0.0786 0.0783 (n = 32), 0.0843 0.0845 0.0847 (64), 0.0870 0.0870 0.0870 (128),
  0.0896 0.0895 0.0893 (256), spread 1.141; Neumann 0.0737 0.0739 0.0740, 0.0826 0.0827 0.0827,
  0.0860 0.0861 0.0861, 0.0876 0.0877 0.0879, spread 1.187; `|rho_19 - rho_18|/rho_19` at most
  0.004; the largest conservative factor `0.0893 x 1.02 = 0.091`.
- `test_cycle_variants_factor[config]` (slow): W(1,1) RBGS 0.099 .. 0.108; F(1,1) RBGS 0.107;
  F(2,2) RBGS 0.056 .. 0.060; V(3,3) weighted Jacobi (`4/5`) 0.128 .. 0.132; all `< 0.15` at the
  four levels, Dirichlet and Neumann. Excluded (measured above the bound): V(1,1) RBGS 0.164 and
  V(2,2) weighted Jacobi 0.180 at n = 128.
- `test_mg_solver_reaches_tolerance[bc]`: `MultigridSolver.solve` at n = 128 with
  `REQUESTED_RTOL = 1.0e-10` meets `max |b - A x| <= atol + rtol max |b|` (same defect form as
  P02-C07, `scale = max(|A||x| + |b|)`, `n_ops = 6`) in at most `ceil(log(1e-10)/log(0.15)) + 2 = 15`
  cycles (the bound follows from the gated factor).

### P02-C09 tests/unit/linalg/test_fft_poisson.py (unit)

Random `f = jax.random.normal(key(1), shape)` (zero mean for singular cases).

- `test_fft_solve_to_roundoff[case]`, cases (kinds per axis as low/high pairs, sigma): DD x DD
  (32, 24); ND x DD (32, 24); PP x NN (32, 24); NN x NN (32, 24); PP x PP (16, 16); DN x NN with
  `sigma = 3` (32, 24); NN x NN x DD (8, 6, 10). Residual `max |problem.apply(u) - f|` with
  `assert_roundoff(scale = max(problem.apply_abs(u) + |f|), n_ops = 4 sum_d log2 n_d + 20)`.
  Prototype (JAX, the transforms of section 4.6): residuals 1.6e-15 to 1.3e-14, 0.8 to 1.9 `u`
  times the scale, every case.
- `test_pure_neumann_zero_mean[case]` (NN x NN, PP x NN, PP x PP): `|mean(u)|` at round-off with
  `scale = mean |u|`, `n_ops = n_cells`; prototype `mean(u)` 7.2e-20, 3.6e-20, 0.0.
- `test_pure_neumann_incompatible_rhs`: `f + 0.3` returns removed mean 0.3 (round-off,
  `scale = max |f| + 0.3`, `n_ops = n_cells`), and `LinearSolution.residual_norm` equals 0.3 at
  round-off (the residual is the constant mean).
- `test_dst_dct_roundtrip`, `test_eigenvalues_match_operator` (apply to each eigenvector at n = 8,
  round-off), unit checklist items (float32, jit, vmap over right-hand sides, `check_grads` w.r.t.
  `f`).

### P02-C10 tests/verification/nonlinear/test_jfnk.py (verification)

Bratu `-Delta u = lam e^u` on `[0, 1]^2`, homogeneous Dirichlet, `PoissonProblem` with `(16, 16)`
cells, `lam = 6.0`, `u0 = 0`. `JFNK(rtol=NEWTON_RTOL, atol=NEWTON_ATOL, max_steps=50,
krylov=GMRES(rtol=KRYLOV_RTOL, atol=KRYLOV_ATOL, restart=20, stagnation_iters=20, ...),
adjoint_krylov=GMRES(rtol=ADJOINT_RTOL, atol=ADJOINT_ATOL, restart=20, stagnation_iters=20, ...))`
with `NEWTON_RTOL = NEWTON_ATOL = 1.0e-10`, `KRYLOV_RTOL = 0.0`, `KRYLOV_ATOL = 1.0e-12`,
`ADJOINT_RTOL = 1.0e-10`, `ADJOINT_ATOL = 1.0e-14`. Reference root `u*`: `NewtonSolver` with
`DenseLU`, `rtol = atol = 1.0e-11` (named `REFERENCE_TOL`), residual 2.9e-13, `max |u*| = 0.7985`.
Iterates `u_k` come from `root_with_stats` with `max_steps = k`, `throw = False`, `k = 0..8`
(`u_0 = 0`); errors `e_k = max |u_k - u*|`, residuals `r_k = max |F(u_k)|`.

Case choice, by a rule that does not look at the fit. `lam` is the largest value on the grid of
quarters with relative distance `(lam_c - lam)/lam_c >= 0.10` from the fold, using the continuous
value `lam_c ~ 6.81` as a design guide (not asserted, so no registry key). Rationale: at the fold
the Jacobian `-Delta - lam e^u` becomes singular and its smallest singular value vanishes like
`sqrt(lam_c - lam)`, so the Kantorovich radius of quadratic convergence shrinks and the
pre-asymptotic phase from `u0 = 0` lengthens as `lam -> lam_c`; a 10 percent margin keeps that phase
short. Among the values that satisfy the margin, the largest is taken because it needs the most
Newton steps from `u0 = 0`, so the most pairs sit above the round-off floor before it is reached.
Result: `lam = 6.0` (distance 0.119; 6.25 has 0.082). n = 16 is the cheapest grid (n = 24 and 32
behave identically, section 11 finding 12).

| k | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| `e_k` | 7.99e-01 | 1.46e-01 | 8.78e-03 | 3.69e-05 | 6.54e-10 | 1.11e-15 |
| `r_k` | 6.00e+00 | 1.61e+00 | 1.14e-01 | 5.07e-04 | 9.08e-09 | 1.39e-13 |
| `r_{k+1}/r_k^2` | 0.0446 | 0.0442 | 0.0390 | 0.0354 | (floor) | |

- `test_jfnk_quadratic_convergence`: the C01 window rule of this section, applied to the pairs
  `(e_k, e_{k+1})` a priori. The local order between consecutive pairs is
  `q_k = log(e_{k+1}/e_k) / log(e_k/e_{k-1})`. The test first keeps the pairs whose `e_{k+1}` is
  above the floor `1000 gamma(256) max |u*| = 2.3e-11` (the Phase 01 solve policy:
  `reference_abs = max |u*|`, `n_ops_hint` = 256 unknowns), then takes the longest run of kept pairs
  ending at the last one in which every `q_k` is within `ORDER_WINDOW = 0.1` of 2 (named; the C01
  value), requires at least `MIN_LEVELS = 3` pairs, and calls
  `assert_convergence_order(hs = e_k, errs = e_{k+1}, expected = 2, reference_abs = max |u*|,
  n_ops_hint = 256, label = f"jfnk.bratu.n16.lam6:newton_steps={num_steps}:q={q}")` on that run
  (the helper's own 0.15 band then applies; the C01 rule also asks for a fit within 0.06, asserted
  as well). Measured: kept pairs `k = 0..3` with `q = 1.66, 1.95, 2.00`; the window drops `k = 0`
  (`q_1 = 1.66`) and keeps `k = 1, 2, 3` (`q = 1.95, 2.00`), fit 1.984, finest kept error 6.54e-10
  (29x above the floor). The label carries the Newton iteration count and the local orders into
  artifacts/test_metrics.jsonl (deps.md obligation).
- `test_jfnk_quadratic_constant_bounded`: on every pair whose `r_{k+1}` is above the residual floor
  `1000 gamma(8) S = 1.45e-9` (`S = bratu_residual_scale(u*, lam) = 1.635e3`, the summed term
  magnitudes at the root; 4 pairs, k = 0..3), `C_k = r_{k+1}/r_k^2` satisfies
  `max_k C_k / min_k C_k <= QUAD_CONSTANT_SPREAD = 2` (named). Measured 0.0354 .. 0.0446, spread 1.26.
  Rationale: for linear convergence with factor `rho`, `C_k = rho / r_k` grows by the per-step
  reduction `r_k / r_{k+1}`, here at least 3.7 per step, so three steps of a linear method would
  spread `C_k` by at least 50; a quadratic method keeps it within the variation of the Newton
  constant. The values are logged through `assert_roundoff` on `max(spread - 2, 0)` with the
  `C_k` in the label.
- `test_jfnk_converges_and_logs_steps`: the Cauchy-terminated solve (`max_steps = 50`,
  `throw = True`) has `converged`, `num_steps` (prototype 6) such that the `max_steps = num_steps`
  iterate equals the solution bitwise (measured True), and `assert_roundoff(residual_norm, scale = S,
  n_ops = 8, label = f"jfnk.bratu:final:num_steps={num_steps}")` (prototype 1.53e-13 against a
  tolerance of 1.45e-11).
- `test_newton_built_with_cauchy_termination`: the optimistix solver that `JFNK` and `NewtonSolver`
  build has `cauchy_termination is True`.
- `test_gmres_relative_inner_tolerance_stagnates` (documents the section 5.1 finding): with
  `KRYLOV_RTOL_REL = 1.0e-12`, `KRYLOV_ATOL_ZERO = 0.0`, `max_steps = 50`, `throw = False`, the solve
  is not converged; prototype at `lam = 6.0`: stopped after 4 steps at residual 9.08e-9 (= `r_4`);
  at `lam = 6.5`: 3 steps, 1.60e-2.

Reproduction tolerance (tighter than the section 11 default): the JAX implementation calls the same
lineax and optimistix code with the same configuration, so it must reproduce every `e_k` and `r_k`
for `k <= 4` within 1 percent and the window fit within 0.01; otherwise the build stops and the
difference is investigated. Sensitivity of the window fit (computed on the table): halving or
doubling `e_1` gives 2.130 and 1.843, `e_2` 1.921 and 2.000, `e_3` 1.801 and 2.191, `e_4` 2.073 and
1.894. A factor-2 change in one level can leave the band, so reproduction is pinned to 1 percent,
and neither `lam` nor the window depends on a run.

### P02-C11 tests/ad/test_implicit_solves.py (ad)

Each case defines a scalar loss `J(theta)` through one solve. Two checks per case:

1. Taylor test (`assert_taylor_slopes`, `hs = 1e-2/2^k`, `k = 0..4`, direction from
   `jax.random.key(2)`, `scale = |J(theta)|`): finite differences match the implicit gradient.
2. Backward jaxpr (`cfdlab.testing.jaxprs.backward_jaxpr`): `primitive_counts` has no `scan`; the
   number of solve primitives equals the number of solves in the forward pass (`linear_solve` for
   lineax-based solvers, `custom_linear_solve` for multigrid); and `eqn_count` is identical for two
   iteration limits (CG `max_steps` 100 and 1000, multigrid `max_cycles` 10 and 100, Newton
   `max_steps` 16 and 256), so the backward pass does not grow with the iteration count.

Cases (n = 16 unless stated; solver tolerances are named constants, 1e-13 for linear solves):

| Case | theta | Prototype |
| --- | --- | --- |
| CG on `apply(u) + s u`, `s = 3`, rhs `(1 + beta) b` | `(s, beta)` | r1 1.12e-10 .. 4.38e-13 (slope 2.00); backward: 1 `linear_solve`, no `while` or `scan` anywhere (lineax hides its loop inside the primitive), 103 eqns for both limits |
| GMRES and BiCGStab on the advection-diffusion operator, wind scale `w` and rhs scale | `(w, beta)` | measured by the build step (same h range) |
| DenseLU on the Helmholtz operator | `(s, beta)` | measured by the build step |
| MultigridSolver (V(2,2) RBGS) | rhs scale `beta` and a source shape parameter | measured by the build step; the stand-in `custom_linear_solve` with a `while_loop` Jacobi solver gave 1 `custom_linear_solve` (2 `while` inside its sub-jaxprs), 301 eqns for both limits |
| FFTPoissonSolver | rhs parameters | no solve primitive and no `while` (direct) |
| JFNK on Bratu, `lam = 6.5` | `lam` | r1 4.06e-5 .. 1.56e-7 (slopes 2.0); gradient 0.31306508534 equal with GMRES and LU adjoints; backward: 1 `linear_solve`, 156 eqns for `max_steps` 16 and 256 |
| NewtonSolver (DenseLU) on Bratu n = 8 | `lam` | measured by the build step |
| OneStepNewton (DenseLU), affine: `apply(u) + s u - (1 + beta) b`, from `u = 0` | `(s, beta)` | J0 1.431e-5; r1 1.12e-10 .. 4.38e-13 (slope 2.00); backward: 1 `linear_solve` |
| OneStepNewton (DenseLU), nonlinear one-step map: Bratu residual with `lam (1 + beta)`, from `u = 0` | `(lam, beta)`, `lam = 6` | J0 1.280e-1; r1 1.45e-7 .. 5.53e-10 (slope 2.00); backward: 1 `linear_solve` (the derivative of the one-step map, not of the root) |

- `test_unrolled_iteration_detected` (negative control for check 2): a Python-unrolled damped
  Jacobi solve of the same Helmholtz system has `eqn_count` 249 for 5 iterations and 544 for 10 and
  no solve primitive; the test asserts the count grows and that check 2 fails for it.

### P02-C12 tests/unit/time/test_cfl.py (unit)

- `test_advective_dt_scales_as_h`: 2D grids `n in (16, 32, 64, 128, 256)` on `[0, 1]^2`, speed
  `(1 + 0.5 sin(2 pi x), 0.5)` at cell centers, `cfl = 0.8`: `dt` equals
  `cfl / max(sum_d |a_d|/h_d)` at round-off (`scale = dt`, `n_ops = 4`), and
  `assert_convergence_order(hs, dts, expected = 1, reference_abs = dt_coarsest)`.
- `test_diffusive_dt_scales_as_h2`: same grids, `nu = 0.01`, `number = 1`: closed form
  `h^2/(4 nu)` in 2D (`1/(2 nu (2/h^2))`) at round-off, `expected = 2`.
- `test_controller_switches_regime`: 1D, `a = 1`, `nu = 1e-3`, `cfl = number = 1`; crossover at
  `h* = 2 nu cfl/(number a) = 2e-3`. Levels `n in (16, 32, 64)` give `expected = 1` and
  `n in (4096, 8192, 16384)` give `expected = 2`; each `dt` equals the active closed form.
- `test_controlled_dt_is_stable`: forward Euler with `UpwindDifference(1)` at the controller `dt`
  (`cfl = 1`) has `max_theta |1 - nu (1 - e^{-i theta})| <= 1` at round-off on 513 samples of
  `(0, pi]` (`nu = a dt/h`, symbol from `cfdlab.fd.symbols.analytic_symbol`); at `cfl = 1.05` the
  maximum is `|1 - 2 nu| = 1.1 > 1` (negative control). Diffusion: `1 - 4 r sin^2(theta/2)` with
  `r = nu dt/h^2 = 1/2` at `number = 1` gives `|G| <= 1`; `number = 1.05` gives 1.1.
- `test_controlled_dt_uses_model_bound`: `controlled_dt(model, s, params, safety)` equals
  `safety * model.max_stable_dt(s, params)` for `UpwindAdvection1D`; `safety` outside `(0, 1]`
  raises `ValueError`. Invalid `cfl`, `number` raise `ValueError` (each rule).

### Unit tests without a gate criterion (fast tier, coverage, hierarchy)

tests/unit/time/{test_tableaus.py, test_explicit.py, test_ssp_steppers.py, test_implicit.py,
test_imex.py, test_exponential.py, test_symplectic_stepper.py}, tests/unit/linalg/{test_poisson.py,
test_dense.py, test_precond.py, test_multigrid_unit.py, test_sparse.py},
tests/unit/nonlinear/{test_newton.py, test_linearized.py, test_continuation.py},
tests/unit/testing/{test_problems.py, test_jaxprs.py}. Each follows the D4 checklist (hand value,
shapes and dtypes, jit/eager, float32 preserved, vmap over initial states, invalid config raises,
`check_grads`, no retrace via `eqx.debug.assert_max_traces`). Float32 tests of implicit steppers use
`OneStepNewton` or `NewtonSolver` with float32-reachable tolerances (`1e-5`), because `1e-12` cannot
be met in float32. Highlights: `test_order_conditions` (every tableau to its order, and the next
order fails, prototype residuals at least 1.7e-2), `test_ark3_coupling_conditions`,
`test_williamson_2n_equals_butcher` (one step of the 2N recursion equals the Butcher form at
round-off), `test_one_step_equals_closed_form` (one step on `y' = lambda y` equals `R(lambda dt) y0`),
`test_bdf2_first_step_is_backward_euler`, `test_stage_relation_derivative` (implicit `k_i` from the
stage relation equals `F(z_i)` at round-off for a non-stiff model), `test_ars222_returns_last_stage`,
`test_verlet_separability_of_test_model`, `test_check_linear_part`, `test_poisson_matches_derivative`
(PoissonProblem.apply equals the Phase 01 `Derivative` sum bitwise), `test_rbsgs_symmetric_pd`
(materialized `M^{-1}` at n = 8: symmetric at round-off, eigenvalues > 0),
`test_mg_preconditioner_symmetric`, `test_newton_matches_one_step_on_affine` and
`test_newton_matches_one_step_on_relaxation_stage` (at `eps = 1e-2`, where Newton terminates in 2
steps, values equal bitwise in the prototype), in tests/unit/nonlinear/test_linearized.py also
`test_newton_does_not_terminate_on_stiff_stage` (the section 5.1 case at `eps = 1e-12`,
`throw = False`: `num_steps == max_steps == 20`, `converged` false, and the value equals the
`OneStepNewton` value; prototype difference 0.0, residual 9.86e-8),
`test_one_step_residual_nonzero_on_nonlinear_fn` (Bratu n = 16, `lam = 6`, from 0: `max |F(root)|`
is 1.606 (prototype), equal at round-off to the residual of the first `NewtonSolver` iterate with the
same `DenseLU` (`max_steps = 1`), and above `1000 roundoff_atol(8, S)`), and
`test_one_step_taylor[affine, nonlinear]` (`assert_taylor_slopes` on the two P02-C11 OneStepNewton
cases),
`test_newton_history_matches_manual_loop` (k = 1..6 bitwise), `test_pseudo_arclength_passes_fold`
(`F(y, lam) = lam - y e^{-y}`, fold at `(1, 1/e)`, from `y = 0.1`, `ds in (0.2, 0.1, 0.05)`,
`n_steps = round(3/ds)`: every point has `|F|` at round-off (prototype 5.6e-17), `d lam` changes sign
exactly once, `y` reaches 3.03, and the quadratic-fit fold estimate errors 1.6e-4, 3.8e-5, 3.6e-6
decrease monotonically), `test_natural_continuation_warm_start`, `test_primitive_counts_recurses`.
Coverage targets: time and linalg at least 95 percent branch coverage (TESTING_STANDARDS).

## 11. Prototype measurements (design evidence)

NumPy and JAX prototypes in the session scratchpad (not in the repo) implemented every stepper
(NumPy, the formulas of section 3), the Krylov, Newton and implicit-adjoint cases (JAX with lineax
0.1.1 and optimistix 0.1.0, the pinned versions), the FFT solver (JAX), multigrid (NumPy) and the
phi functions (NumPy with mpmath 1.3.0 references). Findings that fixed the design:

1. Tableaus: every order condition holds to at most 2.2e-16, and the next order fails by at least
   1.7e-2, for all twelve tableaus, including the transcribed ARK3(2)4L[2]SA (coupling 8.3e-17).
2. Order windows exist for every stepper only at `(T, omega) = (2, 2)` among four scanned settings,
   and only with a per-stepper evaluation count in `n_ops_hint` (section 10, P02-C01).
3. Stiff stages (P02-C04): re-evaluating `(sin x - y)/eps` in the stage derivatives or the final
   weighted sum amplified round-off by `1/eps`: ARS(2,2,2) manifold deviation 4.7e6 eps at
   eps = 1e-12, N = 8. With `k_i = (z_i - base_i)/(gamma dt)` the deviation is 1.53 to 1.57 eps for
   every eps from 1e-6 to 1e-12 and the limit order is 2.00.
4. IMEX ARK3 with FSAL reuse of the last implicit stage derivative has eps -> 0 limit order 2
   (local 1.91 .. 2.00); without it, about 3. Neither is globally stiffly accurate: manifold
   deviation 6.9e3 eps at eps = 1e-8, N = 64. ARK3 is not claimed AP.
5. Kuramoto-Sivashinsky, ETDRK4: N = 128 shows order reduction for dt in [1/32, 1/4] (local 2.25
   to 3.56 at T = 20); N = 64 is clean (T = 40: local 3.91 to 4.00). A first reference at
   `T/2^9` was only 1.6x finer than the finest level and produced false order dips; the reference
   now uses `T/2^15` with a measured self-difference of 3.1e-11.
6. Contour phi functions need the full circle for complex `z`; the half-circle form gave
   `phi_1(0) = 1 + 0.327i`. Full circle, M = 32, r = 1: worst error 9.9e-15 over 31 points.
7. Velocity Verlet on the harmonic oscillator conserves `p^2/2 + (1 - h^2/4) q^2/2` to 2.3e-13 over
   10^6 steps; the energy error equals `h^2/8` (1.250e-3 at h = 0.1). 10^6 jitted steps: 0.24 s.
8. Multigrid: V(1,1) RBGS (0.164) and V(2,2) weighted Jacobi (0.180) exceed 0.15 at n = 128; V(2,2)
   RBGS is 0.078 to 0.089 over n = 32..256. Unnormalized residual ratios after 15 cycles hit
   round-off at n = 128 (ratios 0.12 to 0.17 that were not asymptotic), hence power iteration.
9. lineax CG convergence is componentwise and lineax `linear_solve` appears as one `linear_solve`
   primitive in the backward jaxpr (its iteration is not visible), so "no unrolled iteration" is
   checked by primitive counts and iteration-independent equation counts, with an unrolled
   negative control (249 vs 544 equations).
10. Newton-GMRES with a componentwise relative inner tolerance stagnates on Bratu (section 5.1);
    `max_steps = k` returns the k-th Newton iterate bitwise. A NewtonSolver on a stiff stage ends at
    `max_steps` (20 of 20, residual 9.86e-8), which is why `OneStepNewton` exists.
12. Bratu (P02-C10), all 11 measured cases (JAX, the P02-C10 configuration; errors against a DenseLU
    root; local orders `q_k` of the pairs above the floor; window by the C01 rule; spread of
    `r_{k+1}/r_k^2` over pairs above the residual floor; distance `(6.81 - lam)/6.81`):

    | n | lam | distance | local orders | window pairs, fit | `C_k` spread |
    | --- | --- | --- | --- | --- | --- |
    | 16 | 6.7 | 0.016 | 1.18, 1.49, 1.81, 1.98 | k = 3, 4 (2 pairs), 1.978 | 6.70 |
    | 32 | 6.7 | 0.016 | 1.22, 1.54, 1.86, 1.99 | k = 3, 4 (2 pairs), 1.987 | 5.13 |
    | 16 | 6.5 | 0.045 | 1.40, 1.77, 1.97 | k = 2, 3 (2 pairs), 1.971 | 2.01 |
    | 32 | 6.5 | 0.045 | 1.42, 1.79, 1.97 | k = 2, 3 (2 pairs), 1.975 | 1.82 |
    | 16 | 6.0 | 0.119 | 1.66, 1.95, 2.00 | k = 1..3 (3 pairs), 1.984 | 1.26 |
    | 24 | 6.0 | 0.119 | 1.66, 1.95, 2.00 | k = 1..3 (3 pairs), 1.984 | 1.31 |
    | 32 | 6.0 | 0.119 | 1.66, 1.95, 2.00 | k = 1..3 (3 pairs), 1.985 | 1.33 |
    | 16 | 5.75 | 0.155 | 1.73, 1.97, 2.00 | k = 1..3 (3 pairs), 1.992 | 1.43 |
    | 16 | 5.5 | 0.192 | 1.79, 1.99 | k = 1, 2 (2 pairs), 1.986 | 1.69 |
    | 32 | 5.5 | 0.192 | 1.79, 1.99 | k = 1, 2 (2 pairs), 1.987 | 1.76 |
    | 16 | 5.0 | 0.266 | 1.86, 2.00 | k = 1, 2 (2 pairs), 1.999 | 2.14 |

    Reading: Newton is quadratic in every case; the last local order is 1.97 to 2.00 everywhere. Near
    the fold (`lam = 6.5`, 6.7) the early steps are pre-asymptotic (local orders rise 1.2 -> 1.5 ->
    1.8 -> 2.0, and `C_k` grows by 5x to 7x before settling), so too few in-window pairs remain
    before round-off. Far from the fold (`lam <= 5.5`) Newton converges in so few steps that only 2
    pairs lie above the floor. Revision 2's fit over all pairs from `k = 0` (1.941 at `lam = 6.0`,
    1.82 at 6.5) mixed pre-asymptotic pairs into the fit; revision 3 removes them by the window
    rule, and the `lam` rule above selects 6.0 without reference to a fit.
11. AP bound: the derived slow-manifold bound without the initial-layer term,
    `eps (|x_n| + 1/2)` per step, was attained to 0.998 and exceeded (1.013) at eps = 1e-2; the
    contract uses the trajectory bound `pi/2 + 1/2` (measured maximum 1.88).

Unless a test states a tighter one (P02-C10: 1 percent), the JAX implementations must reproduce
these magnitudes within a factor of 2; a larger deviation is
a finding to investigate before any test is changed. Changing a planned level, manufactured
solution or model parameter needs a recorded measurement in
docs/decisions/phase02-contract-amendments.md (created by the conductor at the first amendment).

## 12. Reference keys

One: `hairer_wanner_rk4_imag_limit` (P02-C02), UNVERIFIED; the gated tests are registry-free and
its use depends on the human decision between branches (a) and (b) of section 10, P02-C02. Derived
without the
registry (Appendix G rule: the test computes the value): the RK3 imaginary limit `sqrt(3)`, every
stability closed form, the BDF2 roots, the Verlet modified energy and energy bound, the slow
manifold of the relaxation problem and its limit solution, the scalar fold `(1, 1/e)`, the Poisson
eigenvalues, the multigrid bound 0.15 (criterion text), the phi functions (mpmath), the KS reference
(self-convergence) and the CFL closed forms.

Algorithm references (NOTICE entries the workers return): Kutta 1901 and Hairer, Norsett and Wanner
1993, doi:10.1007/978-3-540-78862-1 (explicit RK); Hairer and Wanner, Solving ODEs II, 2nd ed.,
1996, doi:10.1007/978-3-642-05221-7 (stability functions, BDF, SDIRK); Williamson 1980,
doi:10.1016/0021-9991(80)90033-9; Shu and Osher 1988, doi:10.1016/0021-9991(88)90177-5; Gottlieb,
Shu and Tadmor 2001, doi:10.1137/S003614450036757X; Alexander 1977, doi:10.1137/0714068; Crank and
Nicolson 1947 (Proc. Cambridge Philos. Soc. 43, 50-67; DOI to be confirmed by the worker); Ascher,
Ruuth and Spiteri 1997, doi:10.1016/S0168-9274(97)00056-1; Kennedy and Carpenter 2003,
doi:10.1016/S0168-9274(02)00138-1; Pareschi and Russo 2005, doi:10.1007/s10915-004-4636-4 (IMEX
and AP); Cox and Matthews 2002, doi:10.1006/jcph.2002.6995; Kassam and Trefethen 2005,
doi:10.1137/S1064827502410633; Hochbruck and Ostermann 2010, doi:10.1017/S0962492910000048; Verlet
1967, doi:10.1103/PhysRev.159.98; Swope, Andersen, Berens and Wilson 1982, doi:10.1063/1.442716;
Hairer, Lubich and Wanner 2006, doi:10.1007/3-540-30666-8 (modified energy, reversibility); Courant,
Friedrichs and Lewy 1928, doi:10.1007/BF01448839; Harten 1983, doi:10.1016/0021-9991(83)90136-5;
Hestenes and Stiefel 1952, doi:10.6028/jres.049.044; Saad and Schultz 1986, doi:10.1137/0907058;
van der Vorst 1992, doi:10.1137/0913035; Saad 2003, doi:10.1137/1.9780898718003 (SSOR/ILU-like
preconditioning); Brandt 1977, doi:10.1090/S0025-5718-1977-0431719-X; Briggs, Henson and McCormick
2000, doi:10.1137/1.9780898719505; Trottenberg, Oosterlee and Schuller, Multigrid, Academic Press
2001 (no DOI); Schumann and Sweet 1988, doi:10.1016/0021-9991(88)90102-7 (confirmed via Crossref 2026-11-18; previously to be confirmed by
the worker); Knoll and Keyes 2004, doi:10.1016/j.jcp.2003.08.010; Allgower and Georg 1990,
doi:10.1007/978-3-642-61257-2. DOIs marked "to be confirmed" (step 9 confirms Crank and Nicolson 1947 and step 16 confirms
Schumann and Sweet 1988, each against the publisher record, stating the result in its return) are
checked by the worker before they
enter NOTICE; a DOI that cannot be confirmed is replaced by the full bibliographic entry.

## 13. Interface proposals

None. Phase 02 fits the core interfaces as they are:

- `AbstractTimeStepper.order: AbstractClassVar[int]` suits one final class per method (each method
  has one order). ETD1..ETDRK4 and SDIRK2/3 are separate classes for that reason.
- Solver statistics beyond the root (`num_steps`, needed by P02-C10) come from the final-class
  method `root_with_stats`; `AbstractNonlinearSolver.root` keeps returning a PyTree.
- The ETD linear part is injected (`DiagonalLinearOperator`) rather than added to `AbstractModel`;
  `check_linear_part` keeps model and stepper consistent.
- Considered and rejected: a `linear_part()` method on `AbstractModel` (would force every model to
  implement it), and a stats field in `LinearSolution` for the pure-Neumann removed mean (the
  residual norm already exposes it; `fft_poisson_solve` returns it).

## 14. Build order

One module (plus its tests) per worker call; each step ends with ruff, ruff format, pyright, its
tests and the fast tier, then a commit `02/<module>: ...`. Steps run in parallel git worktrees
branched from main, at most 3 at a time (Phase 01: six workers saturated the laptop). A step starts
when every step in "Depends on" is merged; the column lists direct edges for every import of the
module and of its tests (audited against section 7). Workers never edit `src/cfdlab/*/__init__.py`,
NOTICE, docs/api/index.md or PROGRESS.md; they return exports, references and automodule lines.

Local test models (no hidden edge to step 19): the unit tests of steps 6, 8, 9, 10 and 18 define
their own small models in the test file, as Phase 01 step 6 did with synthetic domains: step 6 a
Bratu residual built from `PoissonProblem` (hence the edge to 7) and a scalar `y^2 - a`; step 8 the
relaxation stage residual of section 5.1 and the Bratu residual (edge to 7); steps 9 and 10 a
non-stiff linear and a scalar nonlinear model, plus the relaxation model for step 10; step 18 the
scalar fold `lam - y e^{-y}`. Only the tier tests (steps 13 and 21 to 28) use
`cfdlab.testing.problems`.

Files with more than one writer: none among workers. docs/decisions/invariants.md and
docs/decisions/solvers.md are written only by step 0; src/cfdlab/references/registry.toml only by
step P (branch (a) only); tests/unit/linalg/test_krylov.py only by step 5 (the
preconditioner and multigrid preconditioner comparisons live in their own steps' files). Package
inits, NOTICE, docs/api/index.md, PROGRESS.md and docs/decisions/phase02-contract-amendments.md:
conductor only.

| Step | Module | Tests | Depends on |
| --- | --- | --- | --- |
| 0 | decision records: invariants.md entry "Phase 02 stepper properties" (section 9); new docs/decisions/solvers.md with entries (i) deviation from Appendix F row 02: Krylov wrappers use the `lx.linear_solve` primitive instead of `custom_linear_solve` (its JVP and transpose rules already give implicit differentiation; multigrid, which owns its loop, uses `custom_linear_solve`), (ii) Newton/Chord always with `cauchy_termination=True` (#221), (iii) absolute JFNK inner tolerance (measured stagnation), (iv) no preconditioning through optimistix 0.1.0, (v) `OneStepNewton` and the NewtonSolver stiff-stage limitation with the section 5.1 measurements, (vi) no registry rows in Phase 02, (vii) "Solver-level AD tests" scope exception for tests/ad/test_implicit_solves.py | none | contract OK |
| P | provenance-auditor (already run on 2026-11-18: key UNVERIFIED, BLOCKERS.md "P02-C02"); re-run only under branch (a), then sets value `2.8284271247461903`, band 0, VERIFIED | `uv run python scripts/guard_tests.py` | human decision H |
| H | human decision between branches (a) and (b) of section 10, P02-C02; the conductor records it in docs/decisions/solvers.md (entry "P02-C02 reference route"). Registry status under (a): VERIFIED (value 2.8284271247461903, band 0). Under (b): the key stays `status = "UNVERIFIED"` with Theorem 2.2 as quote and the derivation in `notes`; phase_gates.json still lists `hairer_wanner_rk4_imag_limit` in P02-C02 `reference_keys`, so the gate verifier checks the key and the recorded decision (gate review item 4 requires VERIFIED references; under (b) the verifier must accept the recorded Appendix G route or the criterion is blocked) | none | none (pending) |
| 1 | time/tableaus.py, time/_pytree.py | tests/unit/time/test_tableaus.py | none |
| 2 | time/explicit.py | tests/unit/time/test_explicit.py | 1 |
| 3 | time/ssp.py | tests/unit/time/test_ssp_steppers.py | 1 |
| 4 | linalg/dense.py | tests/unit/linalg/test_dense.py | none |
| 7 | linalg/poisson.py | tests/unit/linalg/test_poisson.py | none (Phase 01 only) |
| 5 | linalg/krylov.py | tests/unit/linalg/test_krylov.py (P02-C07) | 7 |
| 6 | nonlinear/jfnk.py (NewtonSolver, JFNK, RootSolution) | tests/unit/nonlinear/test_newton.py | 4, 5, 7 |
| 8 | nonlinear/linearized.py | tests/unit/nonlinear/test_linearized.py | 4, 6, 7 |
| 9 | time/_dirk.py, time/implicit.py | tests/unit/time/test_implicit.py | 1, 4, 6, 8 |
| 10 | time/imex.py | tests/unit/time/test_imex.py | 1, 4, 6, 8, 9 |
| 11 | time/exponential.py | tests/unit/time/test_exponential.py | 1 |
| 12 | time/symplectic.py | tests/unit/time/test_symplectic_stepper.py | 1 |
| 13 | time/cfl.py | tests/unit/time/test_cfl.py (P02-C12) | 19 |
| 14 | linalg/precond.py | tests/unit/linalg/test_precond.py | 5, 7 |
| 15 | linalg/multigrid.py | tests/unit/linalg/test_multigrid_unit.py, tests/verification/linalg/test_multigrid.py (P02-C08) | 5, 7, 14 |
| 16 | linalg/fft_poisson.py | tests/unit/linalg/test_fft_poisson.py (P02-C09) | 7 |
| 17 | linalg/sparse.py | tests/unit/linalg/test_sparse.py | 4 |
| 18 | nonlinear/continuation.py | tests/unit/nonlinear/test_continuation.py | 4, 6 |
| 19 | testing/problems.py | tests/unit/testing/test_problems.py | 7, 11 |
| 20 | testing/jaxprs.py | tests/unit/testing/test_jaxprs.py | none |
| 21 | (tests only) | tests/verification/time/test_orders.py (P02-C01) | 2, 3, 4, 6, 9, 10, 11, 12, 19 |
| 22 | (tests only) | tests/unit/time/test_stability.py (P02-C02) | 1, 2, 3, 4, 8, 9, 10, 19, H (and P under branch (a)) |
| 23 | (tests only) | tests/invariants/test_ssp.py (P02-C03) | 0, 2, 3, 19 |
| 24 | (tests only) | tests/verification/time/test_imex_ap.py (P02-C04) | 2, 4, 8, 10, 19 |
| 25 | (tests only) | tests/verification/time/test_etd.py (P02-C05) | 11, 19 |
| 26 | (tests only) | tests/invariants/test_symplectic.py (P02-C06) | 0, 12, 19 |
| 27 | (tests only) | tests/verification/nonlinear/test_jfnk.py (P02-C10) | 5, 6, 7, 19 |
| 28 | (tests only) | tests/ad/test_implicit_solves.py (P02-C11) | 0, 4, 5, 6, 7, 15, 16, 19, 20 |

Parallel waves (dependencies satisfied at the start of each wave; at most 3 workers at a time, in
the listed order): A = {0, 1, 4, 7, 20}; B = {2, 3, 5, 11, 12, 16, 17}; C = {6, 14, 19};
D = {8, 15, 18, 13, 23, 25, 26, 27}; E = {9}; F = {10}; G = {21, 24, 28}; step 22 runs after
wave F once H is decided (and P, under branch (a)); H and P are outside the worker waves. No cycles: every edge
points to a lower wave. After all steps merge: the reviewer pass, `gate.py --check 02`, the verifier.

## 15. Risks

1. Thin floor margins in the order tests: RK4 (5), ETDRK4 (3 on the Riccati problem, 3.8 on KS)
   and IMEXARK3 (4.4) have their finest level only a few times above the plateau floor, and the
   P02-C10 window has exactly `MIN_LEVELS = 3` pairs (fit 1.984) and leaves the band if one level
   changes by a factor 2. Mitigation: the C10 history is pinned to 1 percent reproduction and checked
   a second way (bounded `r_{k+1}/r_k^2`, spread 1.26 against 2); levels, problems
   and the evaluation counts are fixed here from prototypes of the same algorithms; truncation
   errors do not depend on the implementation language, so the JAX build must reproduce them; any
   change is a recorded amendment, never a retry.
2. Solver-library semantics: lineax's componentwise criterion (GMRES stagnation inside Newton),
   optimistix passing no options (no preconditioned JFNK), Cauchy termination that cannot terminate
   on stiff stages (hence `OneStepNewton` for P02-C02 and P02-C04), lineax GMRES step counting, and
   jaxpr internals (the `jax.extend.core` types) are all version-specific to the pins. Mitigation:
   each is measured and stated, with a unit test that fails if the behavior changes on an upgrade.
3. Provenance: `hairer_wanner_rk4_imag_limit` is UNVERIFIED and a human decision (branch (a) or
   (b)) is pending; without one by the gate, P02-C02 is blocked, not weakened. The gated tests are
   registry-free and the value is derived and measured to 4.4e-16, so only the provenance step is at
   risk.

Minor: IMEXARK3 is shipped without an AP claim (measured, section 11 finding 4); multigrid is 2D
only; JFNK is unpreconditioned; ETDRK4 order reduction at N = 128 on KS is a documented limitation;
the fast tier grows by an estimated 3 to 5 minutes (slow-marked cases excluded).
