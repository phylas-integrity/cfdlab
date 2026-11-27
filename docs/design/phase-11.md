# Phase 11: adjoints and uncertainty quantification

Contract for criteria P11-C01 to P11-C08 (`phase_gates.json`, phase `11`, depends on `02`) and KICKOFF_FULL.md
Appendix F row 11. Status: revision 3, CONTRACT-OK after verifier review 2 (one n_ops line fixed); revision 2 closed review 1 (4 gaps; rulings in section 17). Every criterion has `env = "cpu"` and no reference
key; there is no gpu or openfoam criterion in this phase.

## 1. Scope and summary

Phase 11 adds the differentiation and uncertainty tooling that later phases (12 ROM and ML, 13 benchmarks) build on,
and gates it with registry-wide adjoint tests. It builds on, and does not re-implement:

- Phase 00 `cfdlab.time.integrate` (nested `lax.scan`, two-level checkpointing, measured memory
  `n_snapshots + every + 2` states, docs/decisions/integrate.md);
- Phase 02 implicit differentiation (`NewtonSolver`, `JFNK`, `OneStepNewton`, lineax solvers, `ImplicitAdjoint`;
  P02-C11 already shows the backward pass has no unrolled iteration);
- Phase 03 `cfdlab.registry.admodes.require_ad_mode` (every AD test obtains its case there) and the Taylor-test
  conventions of tests/ad/ (`assert_taylor_slopes`, `hs = h0 2^-k`, `k = 0..4`, start condition
  `h0 |dJ| / r1(h0) >= 10` asserted with `assert_positive`, Phase 06 amendment 9);
- the registry rows of Phases 03, 05, 06 and 07 and their family AD files (tests/ad/test_spectral_ad.py,
  test_incompressible_ad.py, test_fem_ad.py, the Phase 03 part of test_taylor.py), which stay unchanged.

New library code (`src/cfdlab/adjoint/`, `src/cfdlab/uq/`, module names of KICKOFF_FULL.md Appendix B plus three
small additions):

- `adjoint.realview`: the real view of a state PyTree (complex leaves split into real and imaginary parts), so
  that every Taylor, dot-product and spectrum test works on one real vector whatever the row's state;
- `adjoint.taylor`: Taylor remainders, the pre-registered `h0` ladder, the dot-product (adjoint) defect;
- `adjoint.checkpoint`: checkpoint policies `Unrolled`, `TwoLevel` (both are `integrate`), `Recursive`
  (multi-level nested `lax.scan` with `jax.checkpoint`, new), the memory model of each and the compiled-memory
  probe `reverse_temp_bytes`;
- `adjoint.continuous_burgers`: the continuous adjoint of inviscid Burgers by characteristics (exact before the
  shock time) for linear functionals of the final state;
- `adjoint.steady_ift`: steady states of an `AbstractModel` by an injected Phase 02 nonlinear solver (implicit
  function theorem gradients) and the pseudo-time route through a checkpoint policy;
- `adjoint.jacobian_spectrum`: singular values of a map's Jacobian, dense (float64 NumPy SVD of `jax.jacfwd`) and
  randomized (Halko, Martinsson and Tropp, through `jvp` and `vjp` only);
- `uq.sparse_grids`: Gauss-Hermite rules (Golub-Welsch) and Smolyak sparse grids built from them;
- `uq.pce`: Hermite polynomial chaos on total-degree multi-indices, coefficients by sparse-grid projection,
  mean and covariance from the coefficients;
- `uq.montecarlo`: plain Monte Carlo estimates with standard errors;
- `uq.laplace`: Laplace approximation (MAP by an injected Phase 02 root solver on the gradient, covariance from
  `jax.hessian`) and the closed-form linear-Gaussian posterior;
- `uq.sbc`: simulation-based calibration ranks (Talts et al. 2018);
- `uq.hmc_bridge`: the bijections of `ParameterSpec` with log-Jacobians and log-density adapters in the blackjax
  and numpyro conventions (running a sampler is open question Q3);
- `uq.ensembles`: `vmap` ensembles of `integrate` over initial states or parameters.

Decisions that shape everything else:

1. P11-C01 is registry-wide by construction. The gate files are tests/ad/test_taylor.py (Phase 03 owns its
   current content; Phase 11 appends) and the new tests/ad/test_dot_product.py. Phase 11 uses one generic
   objective for every row, `J(x) = mean(Phi(x)^2) + <c, Phi(x)>` with `Phi` the real view of the final state of
   `integrate(case.model, case.stepper, ...)` from the real view `x` of `case.state0` and `c` a fixed random vector
   (section 6, Q4). `case.objective` is not
   generic: it is a rollout objective for the fv, spectral and dg rows but a quantity of the state alone for
   `fd2d.ins.mac.projection`, `fd2d.ins.vorticity.arakawa` and `fd2d.boussinesq.mac.projection` (used there as a
   snapshot observable, measured by reading the smoke cases), so it cannot be differentiated uniformly.
2. The Taylor step `h0` is chosen by a pre-registered ladder, not per row: `h0` is the first of `(1e-2, 1e-3,
   1e-4, 1e-5)` with `h0 |dJ| / r1(h0) >= 10`; then the slopes are asserted on `hs = h0 2^-k`. The start condition
   is the Phase 06 rule; the ladder only removes the per-row table, so rows added by later phases are covered
   without editing the file (open question Q1). Measured: every swept row meets the rule on the ladder and its
   slopes pass at the selected `h0` (section 8 P11-C01).
3. The `fv1d.*` rows are excluded from the appended Taylor sweep, because Phase 03's tests in the same gate file
   already Taylor-test them with a smooth direction; a white-noise direction breaks the WENO rows (measured: WENO-Z
   advection `p1 = 2.546, 1.684, 2.072, 1.665` over the ladder, WENO5-JS Burgers `p1 = 1.299` at `1e-2`, both with
   `J = mean(Phi^2)`), which is
   the Phase 03 finding that fixed its smooth direction. The dot-product test (a linear identity, no step choice)
   covers every reverse row including `fv1d.*`.
4. No registry row and no final `AbstractModel` subclass is added to `cfdlab` (the class-hierarchy rule (c) needs a
   row for every final model). Test problems that need a model (the pseudo-time Bratu model of P11-C05) are
   test-local finals, the Phase 07 `_OperatorModel` precedent; tests/invariants/test_generated_invariants.py is
   unchanged, so the 2026-11-23 generated-invariants budget is not touched. Every other new test file keeps the
   60 s per-file rule for its fast part (docs/decisions/invariants.md, same entry), and every case measured above
   10 s is `slow`.
5. Closed forms are derived in the tests (human standing rule 1 needs no registry entry because no value is
   read): cell volumes and DG quadrature measures from the meshes, the periodic heat kernel by the method of
   images, the inviscid Burgers adjoint by characteristics, Gaussian moments, the linear-Gaussian posterior.
   No reference key is needed in this phase.
6. No dependency changes. numpyro 0.22.0 and blackjax 1.7.1 are locked in the `uq` extra but not installed in
   the default environment (measured: `import blackjax` and `import numpyro` raise ModuleNotFoundError under
   `uv run`), so no gate test imports them (Q3).
7. Measured scope limits, stated as limitations rather than gated: the discrete adjoint of the WENO5-JS Burgers row
   converges to the characteristic adjoint at order 2.0 only (cell-averaged comparison, n = 128 to 512: 2.572e-4,
   3.049e-5, 7.572e-6, local 3.08 then 2.01), below its design order, while the first-order Rusanov row converges
   cleanly at 0.973 (section 8 P11-C04); the gate uses the Rusanov row (Q5). The blackjax and numpyro samplers
   are not run (decision 6).

## 2. Conventions

### 2.1 Inherited (docs/design/phase-02.md, phase-04.md and phase-07.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as a `ClassVar`; no
`from __future__ import annotations` in modules that implement abstract classes; static float configuration
annotated `float | int` and coerced with `float()` (`eqx.field(static=True, converter=float)`), with one
`test_int_config_accepted` case per unit file; dtype-generic library code, verification in float64; `eqx.filter_jit`
only at public API boundaries; module docstrings state discretization, design order, AD modes, claimed invariants
and limitations; in-library imports use full module paths; workers never edit package `__init__.py`, NOTICE,
docs/api/index.md or PROGRESS.md and return exports instead. ValueError policy: value-range checks only, one
`test_invalid_config_raises[rule]` case per rule with `pytest.raises(ValueError, match=<field>)`; `Literal` options
are rejected by the beartype hook first (Phase 03 amendment 8). Divide before multiply where a product of small
factors can become subnormal (Phase 03 amendment 15, Phase 04 amendments 6 and 9); no `jnp.clip`,
`jnp.minimum` or `jnp.maximum` at a point where a derivative is claimed (ties split gradients, Phase 05 amendment
15). Forward-only eigen and singular-value decompositions run in float64 NumPy (Phase 07 section 2.1). Lineax
Krylov criteria are pointwise, so any Krylov solve injected by a Phase 11 test uses an absolute tolerance
(`rtol = 0`, docs/decisions/solvers.md (iii)). The beartype hook rejects an `int` for a `float` annotation and a
NumPy array for a jax `Array` annotation: public signatures take `jaxtyping` jax arrays and `float | int` scalars,
and tests pass `jnp.asarray` values.

### 2.2 New in Phase 11

- Real view. For a state PyTree `s` with inexact leaves, `flatten_real(s) = (x, unflatten)` concatenates, leaf by
  leaf in `jax.tree.leaves` order, `ravel(a)` for a real leaf and `ravel(real(a))` then `ravel(imag(a))` for a
  complex leaf; `unflatten(x)` rebuilds the leaves with their shapes and dtypes (`unflatten(flatten_real(s)[0])`
  equals `s` bitwise). Integer or boolean leaves raise ValueError. Every derivative in this phase is the derivative
  of a map between real vectors, so `jnp.vdot` never meets a complex conjugation convention.
- Generic rollout of a registry case. `rollout(case, flag)(x) = flatten_real(integrate(case.model, case.stepper,
  unflatten(x), t0 = 0.0, dt = case.dt, n_snapshots = g, recorder = SnapshotRecorder((), case.n_steps // g),
  params = case.params, checkpoint_inner = flag)[0])[0]` with `g = gcd(case.n_steps, 4)` (the Phase 05 schedule)
  and `flag = True` for `vjp_checkpointed`, `False` for `vjp_unrolled`, `False` for `vjp_implicit` (the implicit
  adjoint sits inside the row's solves). It is defined once in `adjoint.taylor.case_rollout` and used by
  P11-C01, P11-C02 and P11-C08.
- Directions. White-noise directions on the real view, `jax.random.normal(jax.random.key(k), x.shape, x.dtype)`:
  `key(0)` the Taylor direction `d`, `key(1)` the tangent `v` and `key(2)` the cotangent `w` of the dot-product
  test. Never chosen per row (Phase 06 amendment 9).
- Round-off assertions (scale rule of every contract since Phase 03): the scale is the summed magnitude of the
  terms that cancel and `n_ops` is stated per assertion. For the dot-product defect `<w, J v> - <J^T w, v>` the
  scale is `sum_i |w_i (J v)_i| + sum_i |(J^T w)_i v_i|` and `n_ops = case.n_steps * case.model.ops_per_step() + 2
  N` (each component of `J v` and `J^T w` is the result of the rollout's operations, and each inner product adds
  `N` terms, `N` the real-view length; the families count `ops_per_step` differently, 19500 for the 64-cell fv rows
  and 34 for the 64-node spectral rows with `N = 66`, so the `2 N` term is stated explicitly). Gradient comparisons use `assert_array_roundoff(a, b,
  n_ops)` with the scale `max |b|` built into the helper.
- Statistics. Fixed keys only; every statistical assertion is `assert_statistical` (5 SE) or an order fit; sample
  counts are pre-registered here, never increased after a failure.

## 3. Modules and typed public signatures

Array annotations are jaxtyping (`Float[Array, ...]`, `Int[Array, ...]`, `Scalar`); `PyTree`, `Params`, `Case`,
`AbstractModel`, `AbstractTimeStepper`, `AbstractNonlinearSolver`, `ParameterSpec` and `SnapshotRecorder` come from
`cfdlab.core.interfaces`. "Final" classes are `eqx.Module`s that are never subclassed; the only new abstract
class is `AbstractCheckpointPolicy`.

### 3.1 `adjoint/realview.py`

```python
def flatten_real(tree: PyTree) -> tuple[Float[Array, " n"], Callable[[Float[Array, " n"]], PyTree]]: ...
```

Section 2.2 layout. ValueError for a leaf that is not inexact (integer, boolean) and for an empty tree. The
returned `unflatten` is pure and traceable (slices and `lax.complex`), so `jax.jvp`, `jax.vjp` and `jax.grad`
through it are exact (linear maps). Unit tests: round trip bitwise for real, complex and mixed trees (the
`MACState`-like 5-leaf tree and the `(32, 17)` complex spectral state); `vdot(flatten_real(a), flatten_real(b))`
equals `Re sum conj(a) b` at round-off; `jax.linear_transpose` of `unflatten` equals `flatten_real` (adjoint pair,
bitwise); ValueError cases.

### 3.2 `adjoint/taylor.py`

```python
H0_LADDER: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5)
MIN_STEP_RATIO: float = 10.0  # start condition h0 |dJ| / r1(h0) >= 10 (Phase 06 amendment 9)


class TaylorRecord(eqx.Module):  # final
    hs: tuple[float, ...]  # static
    j0: float  # static
    dj: float  # static
    r0: tuple[float, ...]  # static
    r1: tuple[float, ...]  # static
    start_ratio: float  # static, h0 |dJ| / r1(h0) (inf if r1(h0) == 0)


class DotProductRecord(eqx.Module):  # final
    lhs: float  # <w, J v>
    rhs: float  # <J^T w, v>
    scale: float  # sum |w_i (J v)_i| + sum |(J^T w)_i v_i|


def step_sequence(h0: float | int, n: int = 5) -> tuple[float, ...]: ...
def taylor_remainders(
    j: Callable[[Float[Array, " n"]], Scalar],
    x0: Float[Array, " n"],
    d: Float[Array, " n"],
    dj: float | int,
    hs: tuple[float, ...],
) -> TaylorRecord: ...
def select_h0(
    j: Callable[[Float[Array, " n"]], Scalar],
    x0: Float[Array, " n"],
    d: Float[Array, " n"],
    dj: float | int,
    ladder: tuple[float, ...] = H0_LADDER,
    min_ratio: float | int = MIN_STEP_RATIO,
) -> float: ...
def dot_product_defect(
    f: Callable[[Float[Array, " n"]], Float[Array, " m"]],
    x0: Float[Array, " n"],
    v: Float[Array, " n"],
    w: Float[Array, " m"],
) -> DotProductRecord: ...
def case_rollout(
    case: Case, checkpoint_inner: bool
) -> tuple[Callable[[Float[Array, " n"]], Float[Array, " m"]], Float[Array, " n"]]: ...
```

`taylor_remainders` evaluates `J(x0)` once and `J(x0 + h d)` per `h` and returns `r0 = |J_h - J_0|`,
`r1 = |J_h - J_0 - h dj|` as Python floats (it is a test utility, called outside `jit` on a jitted `j`).
`select_h0` returns the first ladder entry whose `start_ratio >= min_ratio` and raises ValueError naming the
measured ratios if none does (a failing row then fails its test with that message). `dot_product_defect` computes
`J v` by `jax.jvp(f, (x0,), (v,))` and `J^T w` by `jax.vjp(f, x0)[1](w)`, each under `jax.jit`. `case_rollout`
returns `(rollout(case, checkpoint_inner), flatten_real(case.state0)[0])` (section 2.2); it calls `integrate` and
nothing else. ValueError: `step_sequence` with `h0 <= 0` or `n < 3` (`MIN_LEVELS`), `taylor_remainders` with an
empty `hs`, `select_h0` with an empty ladder or `min_ratio <= 0`, `case_rollout` with `case.n_steps < 1`. The
assertions stay in the tests (`assert_taylor_slopes`, `assert_positive`, `assert_roundoff`); the module never
imports `cfdlab.testing` or `cfdlab.registry`.

Unit tests (tests/unit/adjoint/test_taylor_utils.py): `J(x) = sum sin(x) x^2` with its analytic gradient gives
`p0 = 1`, `p1 = 2` and the ladder picks `1e-2` (the worker records the measured ratio); a directional derivative scaled by 1.5 gives `r1`
slope 1 and every ladder ratio near `|dJ| / (0.5 |dJ|) = 2`, below 10 (the ValueError path); `dot_product_defect`
of a dense random `A x` (`n = 7`, `m = 5`, `jax.random.key(3)`) has equal sides at round-off (its scale, `n_ops =
2 n m`), and a map whose custom VJP returns `2 A^T w` fails the same `assert_roundoff` (the negative control,
`pytest.raises(ToleranceError)`); `case_rollout` of the `fv1d.advection.rusanov.pc.ssprk3` smoke case equals
`integrate` called directly, bitwise, for both flags.

### 3.3 `adjoint/checkpoint.py`

```python
class AbstractCheckpointPolicy(eqx.Module):
    @abc.abstractmethod
    def rollout(
        self,
        model: AbstractModel[Any],
        stepper: AbstractTimeStepper[Any, Any],
        state0: PyTree,
        *,
        t0: ScalarLike,
        dt: ScalarLike,
        n_steps: int,
        params: Params,
    ) -> PyTree: ...
    @abc.abstractmethod
    def stored_states(self, n_steps: int) -> int: ...  # memory model: carries kept by reverse mode


class Unrolled(AbstractCheckpointPolicy): ...  # final


class TwoLevel(AbstractCheckpointPolicy):  # final
    every: int  # static


class Recursive(AbstractCheckpointPolicy):  # final
    branching: tuple[int, ...]  # static, product == n_steps


def balanced_two_level(n_steps: int) -> TwoLevel: ...
def reverse_temp_bytes(fn: Callable[[PyTree], Scalar], x: PyTree) -> int: ...
```

- `Unrolled.rollout` is `integrate(..., n_snapshots = 1, recorder = SnapshotRecorder((), n_steps),
  checkpoint_inner = False)[0]`; `stored_states(n) = n` (a lower bound: every step's carry is a residual).
- `TwoLevel.rollout` is `integrate(..., n_snapshots = n_steps // every, recorder = SnapshotRecorder((), every),
  checkpoint_inner = True)[0]`; `stored_states(n) = n // every + every + 2` (the Phase 00 measurement, exact in
  every configuration of docs/decisions/integrate.md). ValueError if `every < 1` or `n_steps % every != 0`.
- `Recursive.rollout` nests `len(branching) = L >= 2` levels: level `L` is one stepper step; level `l` is
  `lax.scan(jax.checkpoint(level_{l+1}), carry, None, length = branching[l])`, with the model, stepper and
  parameters closed over (so `jax.checkpoint` never sees non-array leaves, docs/decisions/integrate.md);
  `stored_states(n) = sum(branching) + 2`. ValueError if `L < 2`, an entry is `< 1`, or the product is not
  `n_steps`. `TwoLevel(every)` and `Recursive((n // every, every))` are the same algorithm; only `TwoLevel` goes
  through `integrate` and is the one the registry uses.
- `balanced_two_level(n)` returns `TwoLevel(every)` with `every` the largest divisor of `n` not above `sqrt(n)`.
- `reverse_temp_bytes(fn, x)` is `jax.jit(jax.grad(fn)).lower(x).compile().memory_analysis().temp_size_in_bytes`
  (the Phase 00 probe); it raises RuntimeError naming the backend when `memory_analysis()` returns `None`.

AD modes: `vjp_unrolled` (`Unrolled`), `vjp_checkpointed` (`TwoLevel`, `Recursive`) and `jvp` for all three; the
forward values and gradients of the three policies agree at round-off (measured gradients equal, 0.0, section 8
P11-C03).
Unit tests (tests/unit/adjoint/test_checkpoint.py): `stored_states` formulas, ValueError cases, forward equality of
the three policies on `CubicDecay` (fixtures, 2000 unknowns, RK4, 64 steps) by `assert_array_roundoff(n_ops = 64 *
32)` (bitwise recorded, not asserted: separately compiled programs, Phase 04 R7), `balanced_two_level(64)
== TwoLevel(8)`, `balanced_two_level(72) == TwoLevel(8)`, and `TwoLevel` equal to `integrate` bitwise.

### 3.4 `adjoint/continuous_burgers.py`

```python
def burgers_shock_time(du0_dx: Float[Array, " m"]) -> float: ...
def characteristic_adjoint(
    u0: Callable[[Float[Array, "*x"]], Float[Array, "*x"]],
    w: Callable[[Float[Array, "*x"]], Float[Array, "*x"]],
    x: Float[Array, "*x"],
    t_final: float | int,
) -> Float[Array, "*x"]: ...
def characteristic_adjoint_cell_averages(
    u0: Callable[..., Any],
    w: Callable[..., Any],
    *,
    n: int,
    lower: float | int,
    upper: float | int,
    t_final: float | int,
    n_gauss: int = 6,
) -> Float[Array, " n"]: ...
```

Continuous problem: `u_t + (u^2/2)_x = 0`, periodic on `[lower, upper)`, smooth `u0`, quantity of interest
`J(u0) = int w(x) u(x, T) dx`. The continuous adjoint is `lambda_t + u lambda_x = 0`, `lambda(x, T) = w(x)` (from the
Lagrangian `int lambda (u_t + u u_x)` integrated by parts, Giles and Pierce 2000), and `dJ/du0 = lambda(., 0)`.
Before the shock time `T_s = 1 / max(-u0')` the characteristics `X(x0, t) = x0 + u0(x0) t` do not cross and
`lambda` is constant along them, so `lambda(x0, 0) = w(x0 + u0(x0) T)` (Whitham 1974, section 2.8 for the
characteristic solution). The functions return exactly that (`characteristic_adjoint`) and its Gauss-Legendre
cell averages (`n_gauss` points per cell, Golub-Welsch nodes from NumPy `leggauss`). `burgers_shock_time` returns
`1 / max(-du0_dx)` (inf if `du0_dx >= 0` everywhere). ValueError: `t_final < 0`; `n < 2`; `upper <= lower`;
`n_gauss < 1`. The caller checks `t_final < T_s` (the formula is wrong after the shock); the module docstring
states it as a limitation, and the C04 test asserts `T < T_s` with the measured margin.

Unit test of the formula itself (tests/unit/adjoint/test_continuous_burgers.py, derivation in the test, rule 1):
by the change of variables `x = X(x0, T)`, `J(u0) = int w(x0 + u0 T) u0 (1 + u0' T) dx0` for `T < T_s`; its
first variation along a smooth periodic `delta` is `int lambda delta` after one integration by parts. The test
evaluates the change-of-variables integral with 4096-point periodic trapezoid quadrature (spectrally accurate for
periodic integrands), differentiates it with `jax.jvp` along `delta(x) = cos(2 pi x + 0.5)`, and compares with the
same quadrature of `characteristic_adjoint(...) * delta`: equal at round-off (scale: the summed term magnitudes
`sum_q |lambda_q delta_q| h`, `n_ops = 4096 * 20`). Data: `u0` and `w` of section 8 P11-C04. Not prototyped: the
identity is exact for the trapezoid sums of smooth periodic integrands up to aliasing below round-off at 4096
points; the worker records the defect, and a defect above the tolerance is a contract question, not a retry.

### 3.5 `adjoint/steady_ift.py`

```python
def model_residual(model: AbstractModel[Any], t: float | int = 0.0) -> Callable[[PyTree, Params], PyTree]: ...
def steady_state(
    model: AbstractModel[Any],
    s_guess: PyTree,
    params: Params,
    solver: AbstractNonlinearSolver,
    t: float | int = 0.0,
) -> PyTree: ...
def pseudo_time_state(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    s0: PyTree,
    params: Params,
    *,
    dt: float | int,
    n_steps: int,
    policy: AbstractCheckpointPolicy,
) -> PyTree: ...
```

`model_residual(model)(s, p) = explicit_rhs(s, t, p) + implicit_rhs(s, t, p)` (leafwise sum); `steady_state` is
`solver.root(model_residual(model, t), s_guess, params)`, so its gradient with respect to `params` is the implicit
function theorem `ds*/dp = -F_s^{-1} F_p` through optimistix `ImplicitAdjoint` (Phase 02 `NewtonSolver` or
`JFNK`): AD mode `vjp_implicit` and `jvp`. `pseudo_time_state` is `policy.rollout(model, stepper, s0, t0 = 0,
dt, n_steps, params)`: the long-time state of `ds/dtau = F(s)`, differentiated by unrolling (`Unrolled`) or with
checkpoints (`TwoLevel`, `Recursive`). Law used by P11-C05 (Christianson 1994; Gilbert 1992): for an explicit
Runge-Kutta map `Phi(s, p)` with stability function `R`, a fixed point satisfies `F(s*, p) = 0` and its
linearization `delta_{k+1} = R(dt F_s) delta_k + (R(dt F_s) - I) F_s^{-1} F_p dp`; the derivative of the iterate
converges to `-F_s^{-1} F_p` geometrically with the factor `rho(R(dt F_s)) < 1`, so the unrolled gradient tends
to the implicit one. ValueError: `n_steps < 1`. No new solver: the module only composes Phase 00 and Phase 02 code.

### 3.6 `adjoint/jacobian_spectrum.py`

```python
def jacobian_singular_values(
    f: Callable[[Float[Array, " n"]], Float[Array, " m"]],
    x0: Float[Array, " n"],
    *,
    k: int | None = None,
    method: Literal["dense", "randomized"] = "dense",
    key: PRNGKeyArray | None = None,
    oversample: int = 10,
    power_iters: int = 2,
) -> Float[np.ndarray, " k"]: ...
```

`dense`: `J = jax.jacfwd(f)(x0)` and `numpy.linalg.svd(np.asarray(J, float64), compute_uv=False)` (forward-only
decomposition in float64 NumPy, section 2.1); the first `k` (all if `None`). `randomized` (Halko, Martinsson and
Tropp 2011, Algorithms 4.4 and 5.1): `Y = J Omega` with `Omega` Gaussian `(n, k + oversample)` by `vmap` of
`jax.jvp`, `power_iters` subspace iterations with QR re-orthonormalization (`J^T` by `vmap` of the `jax.vjp`
closure), `B = Q^T J` by `vjp`, singular values of `B` in NumPy. The Jacobian is never formed. Not differentiable
(a diagnostic; AD modes none). ValueError: `k < 1` or `k > min(n, m)`; `oversample < 0`; `power_iters < 0`;
`method == "randomized"` without `key`. Unit tests (tests/unit/adjoint/test_jacobian_spectrum.py), closed form
derived in the test: the `spectral.burgers1d` factory with `b = 0` (`n = 32`, `nu = 0.05`, ETDRK4 with 16 contour
points, radius 1) and one step of `dt` from the real view of the 17 coefficients (`N = 34` reals) is the exact heat
propagator, because ETDRK4 reduces to `exp(L dt)` when the nonlinear term vanishes: the coefficient map multiplies
mode `k` by `exp(-nu k^2 dt)`, real and imaginary parts alike (the model evolves the coefficients, it never
projects the imaginary parts of modes 0 and 16 away), so the real-view singular values are `exp(-nu k^2 dt)`,
`k = 0..16`, each twice. Measured (`dt = 0.1` and `dt = 2.0`): the Jacobian is diagonal (off-diagonal entries
0.0), diagonal against `exp(-nu k^2 dt)` 1.1e-16, sorted singular values against the closed form 1.1e-16. Tests:
`test_dense_heat_propagator[dt]` for both steps, `assert_array_roundoff(sv, closed form, n_ops = 34^2)`;
`test_randomized_matches_dense` at `dt = 2.0` (spectrum `1, 0.905, 0.670, ...`, `sigma_9 = 0.2019`,
`sigma_19 = 3.04e-4`), `k = 8`, `oversample = 10`, `power_iters = 2`, `jax.random.key(4)`: measured
`max |sigma_rand - sigma_dense| = 4.4e-16`, asserted with `assert_array_roundoff(n_ops = 34 * 18 * 6)` (six passes of
`J` or `J^T` over 18 columns); with `power_iters = 0` the defect is 6.7e-7 and with `oversample = 5, power_iters = 1`
it is 3.1e-8, recorded as the reason for the defaults. At `dt = 0.1` (slow decay, `sigma_19 / sigma_9 = 0.72`) the
randomized error is 1.2e-2: the slow-decay limitation of the module docstring.

### 3.7 `uq/sparse_grids.py`

```python
class QuadratureRule(eqx.Module):  # final
    points: Float[Array, "q d"]
    weights: Float[Array, " q"]


def gauss_hermite(m: int) -> QuadratureRule: ...  # d = 1
def smolyak_gauss_hermite(d: int, ell: int) -> QuadratureRule: ...
```

`gauss_hermite(m)`: probabilists' rule for `N(0, 1)` (weights sum to 1) by Golub-Welsch: eigenvalues of the
symmetric tridiagonal Jacobi matrix with off-diagonal `sqrt(k)`, `k = 1..m-1`, weights the squared first
eigenvector components (NumPy `eigh` in float64 at setup time, cast to the default float). Exact for polynomials of
degree `2m - 1`. `smolyak_gauss_hermite(d, ell)`: Smolyak combination (Gerstner and Griebel 1998; Barthelmann, Novak
and Ritter 2000) with level `q = d + ell` and 1D rules of `m(i) = i` points, `Q = sum over q - d + 1 <= |i| <= q of
(-1)^(q - |i|) binom(d - 1, q - |i|) (Q_{i_1} x ... x Q_{i_d})`; coincident nodes (equal to 14 decimals) are merged
with summed weights, so negative weights occur and `sum |w|` is reported. Exactness, measured in NumPy for `d = 3`
over every monomial of total degree up to 10 against the Gaussian moments `prod (a_j - 1)!!`: `ell = 0` 1 point,
exact to degree 1; `ell = 1` 7 points (`sum |w| = 5`), degree 3; `ell = 2` 25 points (`sum |w| = 13`), degree 5
(defects at most 2.1e-14; the first inexact degree misses by 2.0 and 6.0); in general degree `2 ell + 1`, the
Novak-Ritter exactness of Smolyak rules built from Gauss rules. ValueError: `m < 1`, `d < 1`, `ell < 0`. AD modes
none (setup data). Unit tests (tests/unit/uq/test_sparse_grids.py): the measured exactness table (degree
`2 ell + 1` exact at round-off with scale `sum |w| |monomial|`, degree `2 ell + 2` inexact), 1D rule against
`numpy.polynomial.hermite_e.hermegauss` with weights divided by `sqrt(2 pi)`.

### 3.8 `uq/pce.py`

```python
def total_degree_indices(d: int, p: int) -> tuple[tuple[int, ...], ...]: ...
def hermite_basis(xi: Float[Array, "q d"], indices: tuple[tuple[int, ...], ...]) -> Float[Array, "q b"]: ...


class PolynomialChaos(eqx.Module):  # final
    indices: tuple[tuple[int, ...], ...]  # static, graded order, (0, ..., 0) first
    coefficients: Float[Array, "b m"]

    def __call__(self, xi: Float[Array, "q d"]) -> Float[Array, "q m"]: ...
    def mean(self) -> Float[Array, " m"]: ...
    def covariance(self) -> Float[Array, "m m"]: ...


def fit_pce(f: Callable[[Float[Array, " d"]], Float[Array, " m"]], rule: QuadratureRule, p: int) -> PolynomialChaos: ...
```

Orthonormal probabilists' Hermite polynomials `He_n / sqrt(n!)` by the recurrence `He_{n+1} = x He_n - n He_{n-1}`
(Xiu and Karniadakis 2002, the Gaussian member of the Wiener-Askey scheme); tensor products over the total-degree
set `|a| <= p` in graded lexicographic order. `fit_pce` evaluates `f` by `jax.vmap` at the rule's points and
projects, `c_a = sum_q w_q Psi_a(xi_q) f(xi_q)`; `mean() = c_0`, `covariance() = sum over a != 0 of c_a c_a^T`
(orthonormality). The projection is exact when every `f Psi_a` is a polynomial within the rule's exactness: for a
model of degree `r`, `2 ell + 1 >= r + p`; the docstring states this rule. AD modes: `jvp` and reverse through
`fit_pce` (linear in the `f` values), not claimed separately. ValueError: `d < 1`, `p < 0`, rule dimension
different from the index dimension.

### 3.9 `uq/montecarlo.py`

```python
class MCEstimate(eqx.Module):  # final
    mean: Float[Array, " m"]
    standard_error: Float[Array, " m"]
    n: int  # static


def mc_estimate(
    f: Callable[[Float[Array, " d"]], Float[Array, " m"]], key: PRNGKeyArray, n: int, d: int
) -> MCEstimate: ...
```

`xi ~ N(0, I_d)` from `jax.random.normal(key, (n, d))`, `f` by `jax.vmap`, `standard_error = std(ddof = 1) /
sqrt(n)`. ValueError: `n < 2`, `d < 1`. Reference for the `sigma / sqrt(n)` law: Caflisch 1998.

### 3.10 `uq/laplace.py`

```python
class GaussianPosterior(eqx.Module):  # final
    mean: Float[Array, " d"]
    covariance: Float[Array, "d d"]


def laplace_approximation(
    neg_log_post: Callable[[Float[Array, " d"], PyTree], Scalar],
    theta0: Float[Array, " d"],
    data: PyTree,
    solver: AbstractNonlinearSolver,
) -> GaussianPosterior: ...
def linear_gaussian_posterior(
    g: Float[Array, "k d"],
    y: Float[Array, " k"],
    m0: Float[Array, " d"],
    c0: Float[Array, "d d"],
    gamma: Float[Array, "k k"],
) -> GaussianPosterior: ...
```

Laplace (Tierney and Kadane 1986): `theta_MAP = solver.root(grad_theta neg_log_post, theta0, data)` (a root of the
gradient through the injected Phase 02 solver, differentiable in `data` by implicit differentiation), covariance
`inv(jax.hessian(neg_log_post)(theta_MAP, data))` (dense; `d` is small). Linear-Gaussian closed form (Stuart 2010,
section 6.4): `C = (G^T Gamma^{-1} G + C0^{-1})^{-1}`, `m = C (G^T Gamma^{-1} y + C0^{-1} m0)`, by Cholesky solves.
For a quadratic `neg_log_post` the Laplace approximation is the exact posterior (the identity P11-C07 checks).
ValueError: shape mismatches. The docstring records the Phase 02 limitation measured here: `NewtonSolver` with
`rtol = atol = 1e-12` meets the optimistix Cauchy test for the single data set of P11-C07 but reaches `max_steps =
20` for some data sets of the vmapped SBC loop (the gradient has entries of size `1 / sigma^2 = 400`, so an
absolute `1e-12` is below its round-off); for quadratic objectives the tests inject `OneStepNewton` (exact in one
linear solve, docs/decisions/solvers.md (v)).

### 3.11 `uq/sbc.py`

```python
def sbc_ranks(
    key: PRNGKeyArray,
    prior_sample: Callable[[PRNGKeyArray], Float[Array, " d"]],
    simulate: Callable[[PRNGKeyArray, Float[Array, " d"]], PyTree],
    posterior_sample: Callable[[PRNGKeyArray, PyTree, int], Float[Array, "L d"]],
    *,
    n_sims: int,
    n_draws: int,
) -> Int[Array, "n_sims d"]: ...
```

Talts et al. 2018, Algorithm 1: per simulation `theta_true ~ prior`, `y ~ p(y | theta_true)`, `L` posterior draws,
rank `#{l : theta_l < theta_true}` per component, in `0..L`; `jax.vmap` over `jax.random.split(key, n_sims)`, each
key split in three (prior, data, posterior). If the posterior sampler is exact, every rank is uniform on `{0, ...,
L}`. ValueError: `n_sims < 1`, `n_draws < 1`.

### 3.12 `uq/hmc_bridge.py`

```python
def to_unconstrained(spec: ParameterSpec, theta: Float[Array, " n"]) -> Float[Array, " n"]: ...
def from_unconstrained(spec: ParameterSpec, z: Float[Array, " n"]) -> Float[Array, " n"]: ...
def log_abs_det_jacobian(spec: ParameterSpec, z: Float[Array, " n"]) -> Scalar: ...
def logdensity_fn(
    spec: ParameterSpec, log_post: Callable[[Float[Array, " n"]], Scalar]
) -> Callable[[Float[Array, " n"]], Scalar]: ...
def potential_fn(
    spec: ParameterSpec, log_post: Callable[[Float[Array, " n"]], Scalar]
) -> Callable[[Float[Array, " n"]], Scalar]: ...
```

The `ParameterSpec` bijections (`identity`; `log`: `theta = exp z`; `logit`: `theta = lower + (upper - lower)
sigmoid(z)`, `sigmoid(z) = exp(-softplus(-z))` so it stays finite) and their log-Jacobians (`0`; `z`; `log(upper -
lower) - softplus(-z) - softplus(z)`). `logdensity_fn(spec, lp)(z) = lp(from_unconstrained(z)) +
log_abs_det_jacobian(z)` is the blackjax `logdensity_fn` convention (one flat position); `potential_fn` is its
negative, the numpyro `potential_fn` convention (Neal 2011; Hoffman and Gelman 2014 for the samplers that consume
them). The module imports neither library; running NUTS is open question Q3, tagged `# PHASE2:` where a
`run_nuts` would go. ValueError: a logit entry with `lower >= upper`, `theta` shape different from `spec.names`.
Unit tests (tests/unit/uq/test_hmc_bridge.py): round trip at round-off; `log_abs_det_jacobian` equals
`log |det jax.jacfwd(from_unconstrained)|` at round-off; a Gaussian `lp` with identity transforms gives
`logdensity_fn = lp` bitwise; logit at `|z| = 800` stays finite and inside `[lower, upper]`.

### 3.13 `uq/ensembles.py`

```python
def perturbed_states(key: PRNGKeyArray, state0: PyTree, n_members: int, scale: float | int) -> PyTree: ...
def ensemble_rollout(
    policy: AbstractCheckpointPolicy,
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    states0: PyTree,
    params: Params,
    *,
    dt: float | int,
    n_steps: int,
    batch_params: bool = False,
) -> PyTree: ...
```

`perturbed_states` returns `state0 * (1 + scale xi)` leafwise with real `xi ~ N(0, 1)` of shape `(n_members,
*leaf.shape)` (`jax.random.split(key, n_leaves)`), so no member equals the unperturbed state. `ensemble_rollout` is
`eqx.filter_vmap(member, in_axes = (0, 0 if batch_params else None))(states0, params)` with `member(s, p) =
policy.rollout(model, stepper, s, t0 = 0, dt = dt, n_steps = n_steps, params = p)`: one compiled program, members
independent. AD modes: those of the policy (`vmap` commutes with `jvp` and `vjp`). ValueError: `n_members < 1`;
batched leaves with different leading lengths.

## 4. Registry rows

None. Phase 11 registers no solver: its library code is generic tooling, and the models its tests need are either
registered rows obtained through `require_ad_mode` (and their factories) or test-local finals (the pseudo-time
Bratu model of P11-C05, section 8). `src/cfdlab/registry/entries.py`, tests/unit/registry/ and
tests/invariants/test_generated_invariants.py are unchanged, so the generated-invariants runtime ruling is not
engaged. Rows that later phases add enter the P11-C01 sweeps automatically (section 6, Q1, Q2).

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| adjoint/realview.py | none |
| adjoint/taylor.py | core.interfaces, adjoint.realview, time.integrate |
| adjoint/checkpoint.py | core.interfaces, time.integrate |
| adjoint/continuous_burgers.py | none |
| adjoint/steady_ift.py | core.interfaces, adjoint.checkpoint |
| adjoint/jacobian_spectrum.py | none |
| uq/sparse_grids.py, uq/pce.py, uq/montecarlo.py, uq/sbc.py | uq.sparse_grids (pce only) |
| uq/laplace.py | core.interfaces |
| uq/hmc_bridge.py | core.interfaces (`ParameterSpec`) |
| uq/ensembles.py | core.interfaces, adjoint.checkpoint |

No Phase 11 library module imports `cfdlab.registry`, `cfdlab.testing` or a solver package; the tests import
`cfdlab.registry`, `cfdlab.registry.admodes`, `cfdlab.testing.tolerances`, `cfdlab.testing.fixtures`
(`CubicDecay`, `RK4`), `cfdlab.testing.problems` (`bratu_residual`), the Phase 02 solvers and the Phase 03, 05, 06
and 07 row modules. Conductor exports at merge: `cfdlab.adjoint` (every public name of sections 3.1 to 3.6) and
`cfdlab.uq` (sections 3.7 to 3.13).

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| `flatten_real` / `unflatten` | yes | yes | slices, `lax.complex` (linear) | unit (adjoint pair bitwise) |
| `case_rollout`, `Unrolled`, `TwoLevel` | yes | `vjp_unrolled`, `vjp_checkpointed` | `integrate` | P11-C01, P11-C03 |
| `Recursive` | yes | `vjp_checkpointed` | nested `lax.scan` + `jax.checkpoint` | P11-C03 |
| `steady_state` | yes | `vjp_implicit` | Phase 02 solver with `ImplicitAdjoint` | P11-C05 |
| `pseudo_time_state` | yes | as the policy | policy rollout | P11-C05 |
| `laplace_approximation` | yes | `vjp_implicit` in `data` | Phase 02 solver, `jax.hessian` | P11-C07 (values only) |
| `fit_pce`, `PolynomialChaos`, `mc_estimate`, `ensemble_rollout` | yes | yes | linear maps, `vmap` | P11-C06, P11-C08 (values) |
| `characteristic_adjoint`, `jacobian_singular_values`, sparse grids, `sbc_ranks`, `hmc_bridge` | not claimed | not claimed | closed forms, NumPy setup, samplers | values only |

The registry sweeps (P11-C01) request every mode through `require_ad_mode(entry, mode)` before differentiating,
and reach the model only through the returned case:

- `test_taylor_registry[key-mode]` (appended to tests/ad/test_taylor.py) for every pair `(entry, mode)` with
  `mode in entry.metadata.ad_modes`, `mode` in `("vjp_unrolled", "vjp_checkpointed", "vjp_implicit")`, and
  `entry.metadata.key` not starting with `fv1d.` (those are the Phase 03 tests of the same file). `(Phi, x0) =
  case_rollout(case, flag)` (section 2.2), `J(x) = mean(Phi(x)^2) + <c, Phi(x)>` with `c =
  jax.random.normal(jax.random.key(5), Phi(x0).shape) / sqrt(M)`, `M` the real-view length of the final state (the
  linear term keeps `|dJ|` of order one at steady or nearly steady smoke states, section 9), direction `d` from
  `key(0)`, `dJ = vdot(jax.grad(J)(x0), d)`; `h0 = select_h0(...)`; `assert_positive([start_ratio - 10],
  scale = 10)`; `assert_taylor_slopes(hs, r0, r1, scale = |J(x0)|)`.
- `test_dot_product_registry[key-mode]` (tests/ad/test_dot_product.py) for every pair with a reverse mode,
  `fv1d.*` included: `case = require_ad_mode(entry, mode)` and `require_ad_mode(entry, "jvp")` (the tangent side
  of the identity is a declared mode; a row with a reverse mode and no `jvp` fails here by design, Q2);
  `dot_product_defect(Phi, x0, v, w)` with `v` from `key(1)` and `w` from `key(2)`; `assert_roundoff(lhs - rhs,
  scale, n_ops = n_steps ops_per_step + 2 N)`.
- `test_reverse_rows_declare_consistently` (test_dot_product.py): for every registry row without a reverse mode,
  `require_ad_mode` raises ValueError for each reverse mode (matching the key and "not declared"); the swept pair
  count is printed and asserted to equal the count computed from metadata (no silent drop).

Undeclared modes of the new library code: none apply (it is not a registry row); the family files keep their own
undeclared-mode tests.

## 7. Invariants

No CATALOG change, no claim, no deferred name touched (Phase 11 has no row). Properties gated directly: the
adjoint identity `<w, J v> = <J^T w, v>`; conservation of the mass functional by the adjoint of a conservative
scheme (P11-C02); equality of policies' gradients; exactness of sparse-grid moments; exactness of Laplace on
quadratic log posteriors; uniform SBC ranks for an exact posterior sampler.

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker (the gate file paths fix the tier: tests/ad/ is `ad`,
tests/verification/uq/ is `verification`, tests/unit/uq/ is `unit`); float assertions go through
`cfdlab.testing.tolerances`; docstrings name the law or theorem. Implementations must reproduce every measured
magnitude within a factor of 2 and every fit within 0.02 (Phase 02 and 03 rule); a change of level, problem,
key or sample count is an amendment with measurements, never a retry. The prototypes ran in the worktree's
`.scratch/` (deleted before this commit) with the pinned stack (jax 0.12.0.1, x64) on a loaded laptop (other
agents' processes running; runtimes are order-of-magnitude evidence only, risk R3).

### P11-C01 tests/ad/test_taylor.py and tests/ad/test_dot_product.py (ad)

Laws: Taylor's theorem (for the true directional derivative `dJ`, `r0(h) = O(h)`, `r1(h) = O(h^2)`; Farrell et al.
2013) and the adjoint identity `<w, J v> = <J^T w, v>` of the tangent and adjoint models (the dot-product test,
Griewank and Walther 2008, chapter 3). Section 6 defines both sweeps. "Every registered vjp solver" is every row
declaring `vjp_unrolled`, `vjp_checkpointed` or `vjp_implicit`; at this contract 19 of the 26 rows (7 `fv1d`, 1
`fv2d`, 5 spectral, 3 `fd2d`, 3 `dg`; no row declares `vjp_implicit`). The Taylor sweep covers the 12 non-`fv1d`
rows (24 cases: both declared reverse modes each), the Phase 03 tests of the same file cover the 7 `fv1d` reverse
rows (Taylor on the checkpointed gradient with the smooth direction, checkpointed equal to unrolled, forward equal
to reverse); the dot-product sweep covers all 19 rows (38 cases). Both files add a pair-count test
(`len(pairs) == ` the count from metadata, printed) so a row cannot drop out silently, and the Taylor file asserts
that its pair set and the Phase 03 `REVERSE` set partition the reverse rows.

Taylor sweep, measured (prototype `p1d`: the section 6 objective, gradient through `case_rollout(case, True)`,
direction `key(0)`, `c` from `key(5)`; the unrolled gradient equals the checkpointed one to at most 4.4e-16 on
every row, so the `vjp_unrolled` cases select the same rung):

| Row | `J0` | `dJ` | selected `h0` (ratio) | ratio at `1e-2` | `p0` | `p1` | `r1(h0) .. r1(h0/16)` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fv2d.ins.collocated.rhiechow` | 0.19233 | -9.689e-2 | 1e-2 (13.0) | 13.0 | 0.9740 | 1.9999 | 7.47e-5 .. 2.92e-7 |
| `spectral.burgers1d` | 35.249 | 0.99784 | 1e-2 (312) | 312 | 1.0010 | 1.9999 | 3.20e-5 .. 1.25e-7 |
| `spectral.ks1d` | 21.223 | 1.2971e-2 | 1e-3 (45.4) | 4.54 | 1.0071 | 2.0000 | 2.86e-7 .. 1.12e-9 |
| `spectral.ins2d.vorticity` | 3237.9 | 1.7029 | 1e-2 (839) | 839 | 1.0004 | 2.0000 | 2.03e-5 .. 7.93e-8 |
| `spectral.ins2d.kolmogorov` | 24220 | -1.8115 | 1e-2 (1210) | 1210 | 1.0003 | 2.0034 | 1.50e-5 .. 5.78e-8 |
| `spectral.ins3d.rotational` | 547.65 | -0.46674 | 1e-2 (977) | 977 | 0.9997 | 2.0000 | 4.78e-6 .. 1.87e-8 |
| `fd2d.ins.mac.projection` | 0.38822 | -0.32690 | 1e-2 (52.0) | 52.0 | 0.9937 | 1.9984 | 6.29e-5 .. 2.47e-7 |
| `fd2d.ins.vorticity.arakawa` | -6.2541e-2 | -0.32374 | 1e-2 (66.4) | 66.4 | 0.9951 | 2.0000 | 4.88e-5 .. 1.90e-7 |
| `fd2d.boussinesq.mac.projection` | 0.42164 | 11.868 | 1e-2 (22.4) | 22.4 | 1.0142 | 2.0000 | 5.30e-3 .. 2.07e-5 |
| `dg1d.advection.upwind.p3.ssprk3` | -1.7620 | -0.12200 | 1e-2 (27.6) | 27.6 | 0.9880 | 2.0000 | 4.43e-5 .. 1.73e-7 |
| `dg1d.advection.central.p3.ssprk3` | -0.69067 | -0.62483 | 1e-2 (51.3) | 51.3 | 0.9936 | 2.0000 | 1.22e-4 .. 4.76e-7 |
| `dg2d.advection.upwind.p2.ssprk3` | 0.44518 | -0.86983 | 1e-2 (91.8) | 91.8 | 0.9964 | 2.0000 | 9.47e-5 .. 3.70e-7 |

Every `p0` and `p1` is within 0.03 of 1 and 2 (slack 0.15); the smallest selected ratio is 13.0 (collocated,
margin 1.3 over the rule) and `spectral.ks1d` is the only row that needs the second rung. Every `r1(h0/16)` is above the floor `100 C gamma_1 |J0| = 1000 u |J0|` of
`assert_taylor_slopes` (the largest floor, kolmogorov, is 2.7e-9 against its `r1(h0/16) = 5.78e-8`; at `1e-3` only
three of its five remainders clear it, which is why the ladder takes the first admissible rung, not the smallest).
Without the linear term of the objective (prototype `p1b/p1c`, `J =
mean(Phi^2)`), the Boussinesq row has ratios 2.1e-4, 2.1e-3, 2.1e-2 on the ladder and no admissible rung, and the
collocated row needs `1e-4` (Q4).

Dot-product sweep, measured (prototypes `p1`, `p1b`, `p1c`, `p1e`; `J v` through the unrolled rollout, `J^T w`
through the checkpointed one; defect, scale, tolerance with `n_ops = n_steps ops_per_step`): fv1d advection PC 0.0
(25.9, 9.0e-9); advection WENO-Z 9.1e-14 (49.7, 1.7e-8); Burgers PC 8.9e-16 (29.3, 1.0e-8); Burgers WENO5-JS 3.3e-13
(52.6, 1.8e-8); Euler PC 8.9e-16 (118.8, 1.2e-7); Euler HLLC WENO-Z 4.6e-12 (283.4, 3.0e-7); collocated 2.1e-14
(1418, 2.0e-9); spectral Burgers 1.1e-15 (29.5, 4.5e-11); KS 2.7e-15 (22.6, 3.4e-11); 2D vorticity 3.6e-15 (543.5,
6.8e-10); Kolmogorov 1.1e-14 (672, 5.2e-9); 3D rotational 7.1e-15 (2762, 1.7e-8); MAC 2.1e-14 (2163, 6.8e-9);
Arakawa 2.1e-14 (851, 2.7e-9); Boussinesq 3.6e-14 (5151, 1.1e-7); DG 1D upwind 8.9e-16 (18.8, 2.3e-9); central 6.2e-15
(39.2, 4.8e-9); 2D upwind 7.1e-15 (201, 9.1e-8). Largest defect over tolerance 1.1e-5 (collocated). The contract's
`+ 2 N` term only enlarges these tolerances. The `fv1d.euler.roe_harten.muscl_vanleer.ssprk3` pair was still
compiling when this contract was committed (its `jvp` compile is the slowest measured, Euler HLLC WENO-Z 113 s);
it is `slow`, and the step-15 worker records its defect.

Runtime (loaded machine, per row: forward compile, one reverse compile, the Taylor evaluations): dg rows 4.3 to
10.9 s for both modes; spectral 1D rows 18 to 20 s; every other row 32 to 273 s (Boussinesq: reverse compile
197 s). Pre-registered marks: the three `dg` rows' Taylor cases are fast and every other Taylor case is `slow`;
in test_dot_product.py the `dg` and spectral 1D rows are fast and the rest `slow`. Step 14 and 15 re-time idle; a
fast case above 10 s becomes `slow` by amendment (measurement recorded), and the fast parts must stay under 60 s
together with the existing Phase 03 fast part of test_taylor.py (30.11 s idle, Phase 03 amendment 18).

### P11-C02 tests/ad/test_closed_form.py (ad)

Two closed-form adjoints, each derived in the test.

Mass sensitivity (law: a conservative scheme preserves `M(s) = <m, s>`, so `M(Phi_T(s0)) = M(s0)` for every `s0`
and the adjoint maps `m` to itself: `grad_{s0} M(Phi_T(s0)) = m`; for a finite-volume scheme `m` is the vector of
cell volumes, for nodal DG the quadrature measure of each node). Rows: every `fv1d.*` and `dg*` row with
`conservation` and `vjp_checkpointed` (Q6), selected by key prefix and counted (7 fv1d and 3 dg rows; for Euler each
of the 3 components). `case = require_ad_mode(entry, "vjp_checkpointed")`; `g_c = jax.grad(s0 ->
case.model.conserved_totals(rollout_state(s0))[c])(case.state0)` through `integrate` (`checkpoint_inner = True`,
Phase 05 schedule); expected: component `c` of `g` equal to `grid.measure("cell")` (fv1d,
`case.model.scheme.grid`) or `case.model.operator.mesh.measure("dof")` (dg), every other component zero.
`assert_array_roundoff(g_c, expected, n_ops = case.n_steps * ops_per_step)`. Measured (prototype, these formulas):
fv1d advection PC 3.5e-18, advection WENO-Z 6.6e-17, Burgers PC 5.2e-18, Burgers WENO5-JS 5.4e-17, Euler PC 6.9e-18,
6.9e-18, 5.2e-18 (components rho, m, E), Euler HLLC WENO-Z (rho) 4.7e-16, all against `h = 1.5625e-2` with
tolerances 5.4e-12 to 1.6e-11; dg upwind 1D 1.3e-16, central 1D 9.7e-17 (measures 1.04e-2 to 5.21e-2, the
non-uniform GLL weights of p = 3), 2D upwind 1.6e-17 (P2 triangle measures 0 at the vertices to 1.04e-2), tolerances
6.4e-12, 6.4e-12, 4.7e-12. The Euler rows are `slow` (reverse compile 35 to 72 s per component measured; the
Euler Roe row was not measured and is slow by the same rule). Negative control `test_mass_sensitivity_detects_
nonconservative`: `fixtures.ViscousBurgers1D` (non-conservative upwind form, `n = 64`, `nu = 0.05`, RK4, 16 steps
of `dt = 1e-3` from `1 + 0.5 sin x`): the same gradient of `h sum u_T` differs from `h` by more than the tolerance
(`pytest.raises(ToleranceError)`; the worker records the defect).

Heat-kernel adjoint (law: for `u_t = nu u_xx` periodic on `[0, 2 pi)`, `J(u0) = u(x_j, T)` has gradient `h
G(x_i - x_j, T)`, `G` the periodic heat kernel, Evans 2010 section 2.3 plus periodization). Row
`spectral.burgers1d` gated by `require_ad_mode(entry, "vjp_checkpointed")` and `(entry, "vjp_unrolled")`; model
`entry.factory(n = 64, nu = 0.02, b = 0.0)`, ETDRK4 (16 points, radius 1), `rollout_objective(..., to_state =
rfft, qoi = s -> irfft(s)[j], checkpoint_inner = flag)` (Phase 06 `cfdlab.spectral.ad`), `j = 21`, `x_i = 2 pi i /
64`, `u0 = 1 + sin x`. Two closed forms:

- `test_heat_kernel_fourier[T]`, exact for the discretization: `g_i = (1 + 2 sum_{k=1}^{31} e^{-nu k^2 T}
  cos(k r_i) + e^{-nu 32^2 T} cos(32 r_i)) / 64`, `r_i = x_i - x_j`, for `(T, steps) = (2.0, 40), (0.5, 10),
  (0.05, 5)`, both flags; `assert_array_roundoff(g, closed form, n_ops = steps * ops_per_step + 2 * 64)` (rfft and irfft add `64` terms each). Measured: 1.1e-16,
  4.2e-16, 2.4e-15 (`max |g| = 0.1385, 0.2769, 0.7422`).
- `test_heat_kernel_images`, the continuous kernel: at `T = 2` (tail `e^{-nu 32^2 T} = 1.6e-18`, below round-off)
  the gradient equals `h sum_{m=-3}^{3} (4 pi nu T)^{-1/2} exp(-(r_i - 2 pi m)^2 / (4 nu T))` (method of images,
  Poisson summation of the Fourier series), `assert_array_roundoff` with the same `n_ops`. Measured 1.1e-16 for
  both flags (`max |h G| = 0.1385`); `sum_i g_i = 1.000000000000000` (mass of the kernel). At `T = 0.5` the image
  form differs by the aliasing tail, which the test derives: the discrete kernel keeps modes `|k| <= 32` (mode 32
  once, the Nyquist cosine) while the periodic kernel has every `k`, so `g - h G = -(e^{-nu 32^2 T} cos(32 r) + 2
  sum_{k > 32} e^{-nu k^2 T} cos(k r)) / 64` and at every node `|g_i - h G_i| <= t(T) = (e^{-nu 32^2 T} + 2 sum_{k>32}
  e^{-nu k^2 T}) / 64`, with equality at `r = 0` (node `j`), where every cosine is 1. `test_heat_kernel_tail[T]`
  for `T = 0.5, 0.05`: `t(T)` summed in the test until the terms fall below `u t`; the bound `max_i |g_i - h G_i| <=
  t(T)` is asserted as `assert_roundoff(max(0, max_i |g_i - h G_i| - t(T)), scale = t(T), n_ops)` (the bound may
  be exceeded only by round-off) and the equality at node `j` as `assert_roundoff(|g_j - h G_j| - t(T), scale = t(T), n_ops)`, both with the `n_ops`
  of `test_heat_kernel_fourier` plus the number of tail terms the loop actually sums (38 at `T = 0.5`, 164 at
  `T = 0.05`; never hard-coded). Values (verifier review 1, equal to the measured maximum
  defect, which sits at `r = 0`): `t(0.5) = 1.7279866964e-6` (measured 1.728e-6), `t(0.05) = 0.13353421784`
  (measured 0.1335). This states exactly when, and by how much, the discrete and continuous adjoints differ.


### P11-C03 tests/ad/test_checkpoint_memory.py (ad)

Law: rematerialization changes memory, not values (Griewank and Walther 2000). Problem: the Phase 00 probe,
`CubicDecay` (`du/dt = -k u^3`, `k = 1`, fixtures), `RK4` (fixtures), 2000 float64 unknowns (`state = 16000`
bytes), `u0 = 1 + 0.5 sin(linspace(0, 6, 2000))`, `dt = 1e-3`, `J(u0) = sum(u_T^2)`; memory is
`reverse_temp_bytes(J, u0) / 16000` states.

- `test_memory_scaling[policy-n]`: `Unrolled` at `n = 64, 256, 1024`; `balanced_two_level(n)` at `n = 64, 256,
  1024, 4096` (8 x 8, 16 x 16, 32 x 32, 64 x 64); `Recursive((4, 4, 4))` and `Recursive((2,) * 6)` at `n = 64`,
  `Recursive((4,) * 4)` at `n = 256`, `Recursive((16,) * 3)`, `((8,) * 4)` and `((4,) * 6)` at `n = 4096`.
  Assertions (integer arithmetic on bytes, no tolerance): `TwoLevel` and `Recursive` satisfy `stored_states(n) <=
  states <= stored_states(n) + 1`, which pins their scaling (`n / every + every + 2`, `2 sqrt(n) + 2` for the
  balanced split, and `sum b + 2`); `Unrolled` satisfies `states >= stored_states(n) = n` and, for the linear growth,
  `states(4n) - states(n) >= stored_states(4n) - stored_states(n) = 3n` (both sides from the memory model, no
  literal ratio). Measured differences 768 and 3072 states against `3n = 192` and 768.
  Measured (prototype, the formulas above): Unrolled 257.0, 1025.0, 4097.0 (`4 n + 1`: four RK4 stage residuals
  per step); TwoLevel 18.0, 34.0, 66.0, 130.0, equal to `n / every + every + 2`; Recursive `(4, 4, 4)` 14.1 and
  `(2,) * 6` 14.1 (`sum b + 2 = 14`), `(4,) * 4` 18.1 (16 + 2), at
  `n = 4096` `(16,) * 3` 50.1, `(8,) * 4` 34.1, `(4,) * 6` 26.1, each `sum b + 2` plus 0.1 state (1600 bytes of
  scalars). Every measurement is appended as one JSON line `{"policy", "n_steps", "states", "stored_states",
  "bytes", "backend", "jax"}` to `artifacts/checkpoint_memory.jsonl` (gitignored) and printed, which is the
  "logged" part of the criterion. Prototype runtimes per case 1.9 to 7.5 s (loaded machine); any case above 10 s
  in the build is marked `slow` and recorded in the amendments file.
- `test_policies_equal_gradient[policy]`: the gradients of `J` under `TwoLevel` and `Recursive` equal `Unrolled`'s
  by `assert_array_roundoff(n_ops = n_steps * 32 * 2)` (`ops_per_step = 32`, forward plus reverse). Measured
  `max |g - g_unrolled| = 0.0` for every policy and `n` (`max |g| = 1.808, 0.908, 0.437`).
- `test_checkpointed_equals_plain_registry[key]`: for `spectral.burgers1d` and `dg2d.advection.upwind.p2.ssprk3`
  (one complex and one real state, chosen because their reverse compiles are under 2 s), `case =
  require_ad_mode(entry, "vjp_checkpointed")` and `require_ad_mode(entry, "vjp_unrolled")`; the gradient of the
  P11-C01 objective with `case_rollout(case, True)` equals the one with `False` by `assert_array_roundoff(n_ops =
  case.n_steps * ops_per_step * 2)`, and `TwoLevel` memory of that program is below `Unrolled`'s (asserted; the
  memory of these two programs was not prototyped, the worker records it in the JSON log). Measured in the
  sweep prototype (section 9): checkpointed minus unrolled 1.4e-17 (`max |g| = 0.970`) and 0.0 (`0.0671`).

### P11-C04 tests/ad/test_continuous_adjoint.py (ad)

Law: discretize-then-differentiate and differentiate-then-discretize converge to the same continuous gradient;
the discrete adjoint of a consistent scheme of order `p` converges to the continuous adjoint at order `p` on
smooth solutions (Giles and Pierce 2000, section 5). Row `fv1d.burgers.rusanov.pc.ssprk3` (design `space_order
= 1`): `require_ad_mode(entry, "vjp_checkpointed")` gates the test; levels built with Phase 03 `make_model(cls,
n = n, boundary = "periodic")` for `n = 128, 256, 512, 1024`, `SSPRK3`, `T = 0.2`, `n_steps = ceil(T / (0.5 h /
0.70))` (CFL 0.5 against `max |u0| <= 0.70`), `dt = T / n_steps` (36, 72, 144, 287 steps). Data `u0(x) = 0.5 +
0.16 sin(2 pi x + 0.3) + 0.04 cos(6 pi x + 1.1)` (the Phase 03 Burgers smoke data), shock time `T_s = 0.6212`
(`burgers_shock_time` on 20001 points; the test asserts `T <= T_s / 3`), weight `w(x) = 1 + 0.5 sin(2 pi x) + 0.2
cos(4 pi x + 0.4)`. Discrete: cell averages `u0_i` and `w_i` (6-point Gauss), `J_h(u0) = h sum_i w_i u_i(T)`
through `integrate` (one snapshot of `n_steps`, `checkpoint_inner = True`), `g_i = (dJ_h / du0_i) / h`. Continuous:
`characteristic_adjoint_cell_averages(u0, w, n = n, lower = 0, upper = 1, t_final = T)`. Assertion:
`assert_convergence_order(hs, max_i |g_i - lambda_i|, expected = 1, reference_abs = max |lambda| = 1.432,
n_ops_hint = 1)` and the same for the L1 norm `h sum |g - lambda|`. Measured (prototype, these formulas): max
1.4538e-2, 7.4821e-3, 3.8064e-3, 1.9216e-3 (local 0.958, 0.975, 0.986, fit 0.973); L1 8.817e-3, 4.474e-3, 2.253e-3,
1.1305e-3 (local 0.979, 0.990, 0.995, fit 0.988); floor `100 C gamma_1 |lambda| = 1.6e-13`, all levels kept; per
level 2.0 to 3.5 s on the loaded machine. The coarser levels 32 and 64 (5.52e-2, 2.83e-2) are already asymptotic
(local 0.96) and are not used. Second test `test_characteristic_adjoint_formula` is the unit derivation of section
3.4 run on the same data (`assert_roundoff`), so the continuous side is verified independently of the scheme.

Not gated, recorded: the WENO5-JS row with the same comparison converges at 2.0, not at its design order
(`n = 128, 256, 512`: 2.572e-4, 3.049e-5, 7.572e-6; point-value comparison 2.0 as well), Q5.


### P11-C05 tests/ad/test_steady_ift.py (ad)

Law: the derivative of a convergent fixed-point iteration converges to the implicit-function-theorem derivative of
the fixed point, geometrically with the iteration's contraction factor (Christianson 1994; Gilbert 1992; section
3.5). Problem: Bratu with a source, `F(u; lam, f) = A u - lam e^u - f`, `A = -Lap_h` (Phase 02 `PoissonProblem`,
cell-centered, homogeneous Dirichlet) on `8 x 8` cells of `[0, 1]^2`, through `cfdlab.testing.problems.bratu_residual`
minus `f`; `lam = 1`, `f0(x, y) = sin(pi x) (1 + y)`; parameters `p = (lam, f)` (65 reals);
`J(u) = mean(u^2) + mean(u x)`. Model: a test-local final `_BratuPseudoTime(AbstractModel)` with `explicit_rhs(s, t,
p) = -F(s; p)`, `implicit_rhs = 0`, metadata of an unregistered key (the Phase 07 `_OperatorModel` precedent; the
hierarchy test walks only `cfdlab` modules). Its Jacobian at the root has eigenvalues `18.3402` to `510.91`
(NumPy float64 `eigvals` of `jax.jacfwd`, all real and positive: `-F_u` is stable).

- Implicit: `steady_state(model, zeros, p, NewtonSolver(rtol = atol = 1e-11, max_steps = 50, DenseLU, DenseLU))`
  (the Phase 02 P02-C11 configuration); residual at the root `3.9e-15`; `g_ift = jax.grad(J o steady_state)(p)`:
  `dJ/dlam = 3.186220773938e-2`, `max |dJ/df| = 9.591e-4`.
- Unrolled: `pseudo_time_state(model, RK4 (fixtures), zeros, p, dt = T / n_steps, n_steps, policy = TwoLevel(16))`
  with `n_steps = 16 ceil(T / (16 dt0))`, `dt0 = 2.5 / mu_max = 4.893e-3` (so `dt mu_max <= 2.5`, inside the RK4
  real stability interval 2.785), `g_T = jax.grad(J o pseudo_time_state)(p)`.
- `test_unrolled_converges_to_ift`: `T = 0.25, 0.5, 0.75, 1.0, 1.25, 1.5` (`n_steps = 64, 112, 160, 208, 256, 320`); errors `e_k = max |b_T -
  b_ift|` with `b = jax.flatten_util.ravel_pytree(g)[0]` (the gradient is the ragged pytree `(dlam, df)`, a scalar
  and an 8 x 8 array, so both are raveled to one 65-vector before any comparison); `assert_exponential_convergence(ns = np.asarray(T_levels), errs, reference_abs = 3.19e-2)`
  (log-linear decay in `T`, `R^2 >= 0.95`; a NumPy array passes the `IntSeq` alias) and the fitted rate is printed. Measured (prototype, this
  schedule): 5.848e-4,
  7.842e-6, 9.900e-8, 1.204e-9, 1.426e-11, 1.657e-13; local rates 17.25, 17.49, 17.64, 17.74 per unit time against
  `mu_min = 18.34` (the `T e^{-mu T}` prefactor of a resonant sensitivity explains the shortfall), fit `R^2 =
  0.99997`.
- `test_long_pseudo_time_equals_ift`: `T = 2.0`, `n_steps = 416`: `assert_array_roundoff(b_T, b_ift, n_ops =
  n_steps * 64 * 64)` on the raveled 65-vectors (scale `max |b_ift| = 3.19e-2`, built into the helper) (RK4: 4 stages of a 5-point stencil, an exponential and the update, 16 operations per cell
  per stage, 64 cells). Measured: 4.86e-17 against the
  tolerance 6.0e-11 (`scale = 3.19e-2`), and 1.39e-17 at `T = 3` (624 steps); the
  geometric bound `e^{-mu_min T} = 1.2e-16` is below the round-off floor.
- `test_implicit_backward_has_no_unrolled_loop`: reuses the Phase 02 check (`cfdlab.testing.jaxprs.backward_jaxpr`,
  P02-C11 rule) on `J o steady_state`: no top-level `scan`, one top-level `while` (the forward Newton loop), as P02-C11
  measured for `NewtonSolver` on Bratu; not prototyped through `steady_state`, the worker records the counts. This
  shows the two gradients come from different mechanisms (one linear solve against a 416-step unrolled scan).
- Runtime: about 25 s per gradient level on the loaded machine (compile dominated); the six-level test is `slow`
  if it exceeds 10 s in the build.

### P11-C06 tests/verification/uq/test_pce_mc.py (verification)

Linear-Gaussian problem (derived moments, rule 1): `theta = mu + L xi`, `xi ~ N(0, I_3)`, `mu = (0.3, -1.0, 2.0)`,
`L = [[1, 0, 0], [0.5, 0.8, 0], [-0.2, 0.3, 0.6]]`; forward map `y(theta)`: the heat equation through the
registered spectral row, gated by `require_ad_mode(get("spectral.burgers1d"), "jvp")`, factory `n = 32`, `nu = 0.05`,
`b = 0`, ETDRK4 (16 points, radius 1), `T = 1` in 10 steps from `u0 = theta_0 + theta_1 sin x + theta_2 cos(2x +
0.3)`, observed at nodes `(0, 5, 11, 17, 23, 29)`: linear in `theta`. Exact moments: `E y = y(mu)`, `Cov y = A L
L^T A^T` with `A = jax.jacfwd(y)(mu)` (exact for a linear map).

- `test_pce_linear_gaussian_moments[p]`: `p = 1` with `smolyak_gauss_hermite(3, 1)` (7 points) and `p = 2` with
  `ell = 2` (25 points); `assert_array_roundoff(mean, E y)` and `(covariance, Cov y)` with `n_ops = q (b + 10
  steps x 34 x 17)`, and the degree `>= 2` coefficients `assert_roundoff(max |c_a|, scale = sum |w| max |y|)`.
  Measured: mean 1.33e-15 and 2.66e-15 (`max |E y| = 1.874`), covariance 1.33e-15 and 1.82e-14 (`max |Cov| =
  2.575`), degree `>= 2` coefficients 0.0 and 3.7e-15, `sum |w| = 5` and 13.
- `test_pce_quadratic_moments`: `y = xi^T Q xi`, `Q = [[1, 0.3, 0], [0.3, 2, -0.5], [0, -0.5, 0.5]]`, `p = 2`,
  `ell = 2`: mean `tr Q = 3.5` and variance `2 tr Q^2 = 11.86` at round-off (measured 1.15e-14 and 1.26e-13); with
  `ell = 1` the degree-4 products are not integrated and the variance is wrong (8.75): the negative control.
- `test_mc_rate`: `f(xi) = a . xi + c` with `a` the first row of `A` and `c = y(mu)_0` (so `sigma = |a|`); `R = 256`
  replicate means per level from `jax.random.split(jax.random.key(3), R)`, `N = 2^6, 2^8, 2^10, 2^12, 2^14`;
  `RMSE_N = sqrt(mean (mean_r - c)^2)`; `assert_convergence_order(hs = 1/N, RMSE, expected = 0.5, reference_abs =
  sigma)`; and per level `assert_statistical` of the `R` replicate means against `c`. Measured with an equivalent
  linear `f` (`sigma = 0.666`, prototype key 3): RMSE ratios to `sigma / sqrt(N)` 0.982, 0.953, 1.001, 0.966, 0.982
  (fit about 0.505); 12.3 s for all levels. With the heat map's `a` the normalized RMSE has the same distribution
  (it depends on `a` only through `sigma`); not re-run with that `a`, the worker records the fit.

### P11-C07 tests/verification/uq/test_laplace_sbc.py (verification)

Linear-Gaussian inverse problem on the same heat map: `G = A` (the 6 x 3 Jacobian above), prior `N(m0, C0)`, `m0 =
(0.1, -0.2, 0.3)`, `C0 = diag(1, 2, 0.5)`, noise `sigma = 0.05`, data `y = G theta_true + sigma eta`,
`theta_true = (0.5, 0.2, -0.4)`, `eta` from `key(11)`; `neg_log_post(theta, y) = |y - y(theta)|^2 / (2 sigma^2) +
(theta - m0)^T C0^{-1} (theta - m0) / 2` with the heat forward map itself (not `G`).

- `test_laplace_equals_linear_gaussian_posterior[solver]`: `laplace_approximation` with `OneStepNewton(DenseLU)`
  and with `NewtonSolver(rtol = atol = 1e-12, max_steps = 20, DenseLU)` against `linear_gaussian_posterior`:
  `assert_array_roundoff` on mean and covariance, `n_ops = 10 x 34 + 27 + 36` (the heat rollout's steps times
  `ops_per_step`, a 3 x 3 solve and the 6 x 3 normal equations). Measured: mean
  5.55e-17 (`|m| = 0.538`) and 2.8e-16 with `OneStepNewton`, covariance 2.2e-19 (`|C| = 1.15e-3`), `cond(H) =
  2.85`.
- `test_sbc_ranks_uniform`: `sbc_ranks` with the Laplace posterior (`OneStepNewton`, then `L = 99` Gaussian draws
  from `N(theta_MAP, H^{-1})`), `n_sims = 2000`, `jax.random.key(5)`; ranks in 10 bins of 10; for each component
  and bin `assert_statistical(indicator(bin), target = 0.1)` (30 assertions, 5 SE each) and per component
  `assert_statistical(rank / 99, target = 0.5)`. Measured worst bin `|z|` per component 1.86, 1.94, 3.06 (mean
  ranks 0.486, 0.500, 0.509); other configurations measured: `S = 1000` keys 5 and 6 worst 4.43 and 2.00, `S =
  2000` key 7 worst 2.46, `S = 4000` key 5 worst 3.48; 23 to 27 s per run including compile (fast tier limit: the
  test is `slow` if it exceeds 10 s in the build).
- `test_sbc_detects_overconfident_posterior`: the same loop with the posterior covariance divided by 4; the bin
  assertion of component 0 fails (`pytest.raises(ToleranceError)`); measured worst `|z| = 24.1` (exact-posterior
  prototype, `S = 2000`).

### P11-C08 tests/unit/uq/test_ensembles.py (unit)

Law: `vmap` is a program transformation that does not change the mathematical result; members are independent.
Rows (one per family with a reverse mode, Q7): `fv1d.burgers.rusanov.pc.ssprk3`, `spectral.burgers1d`,
`fd2d.ins.vorticity.arakawa`, `dg1d.advection.upwind.p3.ssprk3`, `fd2d.ins.mac.projection`; `case =
require_ad_mode(entry, "jvp")` (the forward program; no derivative is taken); `M = 4` members from
`perturbed_states(jax.random.key(7), case.state0, 4, 0.01)`; `ensemble_rollout(TwoLevel(case.n_steps // g), ...)`
with `g = gcd(n_steps, 4)` against a Python loop of one jitted single-member rollout (the same function object for
every member, so it compiles once). Assertion per member and leaf: `assert_array_roundoff(vmap, loop, n_ops =
case.n_steps * ops_per_step)`; bitwise equality is recorded, not asserted (risk R4). Measured: fv1d Burgers and
dg1d bitwise (0.0); spectral Burgers 3.7e-15 (`scale = 32.3`, tolerance 4.9e-11); vorticity 1.1e-16 (0.956,
3.0e-12); MAC 1.3e-15 (2.34, 7.3e-12). Parameter ensemble `test_parameter_ensemble[key]` for the two rows with
`params["nu"]` (vorticity, MAC): `nu * (0.8, 0.9, 1.1, 1.2)`, `batch_params = True`: vorticity 1.1e-16, MAC
1.8e-15. Unit checks in the same file: `perturbed_states` shapes and that member 0 differs from `state0`; `M = 1`
equals the single rollout; a mismatched batch raises ValueError. Runtime: 7.8 to 11.7 s for the 1D rows, 76 s
(vorticity) and 98 s (MAC) in the prototype, whose parameter loop recompiled per member; with one compiled loop
function the build measures again and marks the 2D rows `slow` if above 10 s.

## 9. Prototype findings that fixed the design

1. `case.objective` is not uniform across families (decision 1), so the sweeps build their own objective from
   `integrate`; the real view removes complex-gradient conventions for the five spectral rows.
2. A white-noise Taylor direction breaks the WENO `fv1d` rows (decision 3); Phase 03's smooth-direction tests
   already cover them in the same gate file.
3. `J = mean(Phi^2)` alone leaves the Boussinesq smoke state (conduction, nearly steady over 50 steps of `1e-5`)
   with `|dJ| = 1.1e-4` and no admissible step; the linear term `<c, Phi>` gives `|dJ| = 11.9` and ratio 22.4 at
   `1e-2` (Q4).
4. The dot-product identity holds on all 18 measured reverse rows with defects at most 1.1e-5 of the tolerance.
5. Mass sensitivity is exact (at most 4.7e-16 against `h = 1.6e-2`) for fv1d and DG rows; it fails for the MAC row
   (1.5e-2) because the projection makes the rollout's momentum depend on the non-solenoidal part of the initial
   state (Q6).
6. The spectral heat propagator gives exact closed forms for the heat-kernel adjoint (1.1e-16 to 2.4e-15) and for
   the Jacobian spectrum (diagonal Jacobian, 1.1e-16); randomized SVD needs fast singular-value decay (4.4e-16 at
   `dt = 2`, 1.2e-2 at `dt = 0.1`).
7. Two-level memory is exactly `n / every + every + 2` states and recursive memory `sum b + 2` (plus 0.1 state),
   unrolled memory `4 n + 1` with RK4; gradients equal bitwise (0.0) across policies on the cubic toy.
8. The Rusanov Burgers adjoint converges at order 0.973 (max) and 0.988 (L1); WENO5-JS at 2.0 only (Q5).
9. Unrolled pseudo-time gradients converge to the IFT gradient at rate 17.5 per unit time (`mu_min = 18.34`),
   reaching 4.9e-17 at `T = 2`.
10. Smolyak Gauss-Hermite exactness is `2 ell + 1`; PCE moments of the linear heat map are exact at round-off with
    `ell = p`; `NewtonSolver` with absolute `1e-12` fails under `vmap` for some data sets (gradient entries of size
    400), so the SBC loop uses `OneStepNewton`; SBC worst bin `|z|` 3.06 at the contract configuration, 24.1 for an
    overconfident posterior.
11. `vmap` ensembles match loops at round-off (at most 3.7e-15) and bitwise for the fv1d and dg1d rows.

## 10. Reference keys

None. No criterion of Phase 11 lists a key and no test reads the registry: every expected value is derived inside
its test (human standing rule 1 without a stored number): cell volumes and DG quadrature measures from the
meshes, the periodic heat kernel (image sum and truncated Fourier sum), the characteristic Burgers adjoint and its
change-of-variables derivation, Gaussian moments `prod (a_j - 1)!!`, `tr Q` and `2 tr Q^2`, the linear-Gaussian
posterior, the heat-propagator singular values `exp(-nu k^2 dt)`, the uniform rank law. No step P is needed,
`tests/harness/test_provenance.py` is unchanged, and no criterion can be reference-blocked.

## 11. Algorithm references (DOIs checked 2026-11-23)

Each DOI returned `responseCode 1` from `https://doi.org/api/handles/<doi>`, and its Crossref record (DataCite for
the arXiv DOIs) shows the cited title and first author:

- Griewank and Walther 2000, Algorithm 799: Revolve, ACM TOMS 26: doi:10.1145/347837.347846; Griewank and Walther
  2008, Evaluating Derivatives, 2nd ed., SIAM: doi:10.1137/1.9780898717761 (dot-product test, checkpointing).
- Farrell, Ham, Funke and Rognes 2013, Automated derivation of the adjoint of high-level transient finite element
  programs, SIAM J. Sci. Comput.: doi:10.1137/120873558 (Taylor remainder test).
- Giles and Pierce 2000, An introduction to the adjoint approach to design, Flow Turbul. Combust. 65:
  doi:10.1023/A:1011430410075; Jameson 1988, Aerodynamic design via control theory, J. Sci. Comput. 3:
  doi:10.1007/BF01061285 (continuous adjoints).
- Whitham 1974 (Wiley reissue 1999), Linear and Nonlinear Waves: doi:10.1002/9781118032954 (characteristics of
  Burgers' equation); Evans 2010, Partial Differential Equations, AMS GSM 19: doi:10.1090/gsm/019 (heat kernel).
- Christianson 1994, Reverse accumulation and attractive fixed points, Optim. Methods Softw.:
  doi:10.1080/10556789408805572; Gilbert 1992, Automatic differentiation and iterative processes:
  doi:10.1080/10556789208805503 (derivatives of fixed-point iterations); Kelley 2003:
  doi:10.1137/1.9780898718898.
- Halko, Martinsson and Tropp 2011, Finding structure with randomness, SIAM Rev. 53: doi:10.1137/090771806.
- Golub and Welsch 1969, Calculation of Gauss quadrature rules: doi:10.1090/S0025-5718-69-99647-1; Gerstner and
  Griebel 1998, Numerical integration using sparse grids, Numer. Algorithms 18: doi:10.1023/A:1019129717644;
  Barthelmann, Novak and Ritter 2000, High dimensional polynomial interpolation on sparse grids, Adv. Comput.
  Math. 12: doi:10.1023/A:1018977404843.
- Xiu and Karniadakis 2002, The Wiener-Askey polynomial chaos for stochastic differential equations, SIAM J. Sci.
  Comput. 24: doi:10.1137/S1064827501387826.
- Caflisch 1998, Monte Carlo and quasi-Monte Carlo methods, Acta Numer. 7: doi:10.1017/S0962492900002804; Robert
  and Casella 2004, Monte Carlo Statistical Methods: doi:10.1007/978-1-4757-4145-2.
- Tierney and Kadane 1986, Accurate approximations for posterior moments and marginal densities, JASA 81:
  doi:10.1080/01621459.1986.10478240; Stuart 2010, Inverse problems: a Bayesian perspective, Acta Numer. 19:
  doi:10.1017/S0962492910000061.
- Talts et al. 2018, Validating Bayesian inference algorithms with
  simulation-based calibration: doi:10.48550/arXiv.1804.06788.
- Neal 2011, MCMC using Hamiltonian dynamics, Handbook of MCMC: doi:10.1201/b10905-6; Hoffman and Gelman 2014, The
  No-U-Turn sampler: doi:10.48550/arXiv.1111.4246.
- Shu and Osher 1988 (SSPRK3 of the Burgers row): doi:10.1016/0021-9991(88)90177-5; Higham 2002 (round-off):
  doi:10.1137/1.9780898718027.

GPL: no code from dolfin-adjoint (LGPL), pyadjoint, Chaospy or any other GPL/LGPL project is read or copied; the
methods are implemented from the papers above. blackjax (Apache-2.0) and numpyro (Apache-2.0) are not imported.

## 12. Interface proposals and dependencies

Core interfaces: none changed. `AbstractCheckpointPolicy` is a new abstract class in `cfdlab.adjoint.checkpoint`
(its three subclasses are final; the hierarchy test covers them, and they are not models, so rule (c) does not
apply). `ParameterSpec` (core, final, fields only) gains no methods: the bijections are free functions in
`uq.hmc_bridge`. `Case.objective` keeps its meaning; the finding of decision 1 (it is a rollout objective for some
families and a state functional for others) is recorded in the new decision record docs/decisions/adjoint.md (step
0) with the recommendation that later phases document which one their rows use; no row is changed. Dependencies:
none added or installed.

## 13. Merge coordination

| Shared file | Phase 11 change | Rule |
| --- | --- | --- |
| tests/ad/test_taylor.py | step 14 appends `test_taylor_registry`, its parametrization helper and a row-count test below the Phase 03 tests; imports into the top block | Phase 03 owns the existing tests (unchanged); Phase 7F appends `-k fsi` tests. The appended test ids are `<key>-<mode>` and never start with or contain `fv1d` (excluded rows), so P03-C11's `-k fv1d` selects exactly its own tests (checked by the step-14 worker with `--collect-only -k fv1d`: the Phase 03 count is unchanged). A future row whose key contains `fsi` enters both P11-C01 and `-k fsi` (P7F-C10), which is intended. Merged serially by the conductor |
| tests/ad/test_dot_product.py | created by step 15 | single writer (Phase 11) |
| src/cfdlab/registry/entries.py, tests/unit/registry/*, tests/invariants/test_generated_invariants.py | none | no row |
| src/cfdlab/testing/* (tolerances, invariants, fixtures, problems) | none (imported read-only) | tolerances.py is never edited |
| src/cfdlab/time/integrate.py, src/cfdlab/nonlinear/*, src/cfdlab/spectral/*, src/cfdlab/fv/*, src/cfdlab/dg/* | none (imported read-only) | Phases 00, 02, 03, 06, 07 own them |
| docs/decisions/index.md | `adjoint` and `phase11-contract-amendments` appended to the toctree (step 0) | append-only |
| docs/decisions/adjoint.md (new), docs/decisions/phase11-contract-amendments.md (new) | step 0 | conductor |
| NOTICE, docs/api/index.md, package `__init__` files (`cfdlab/adjoint`, `cfdlab/uq`), PROGRESS.md | references and exports returned by workers | conductor only |
| pyproject.toml, uv.lock, scripts/vast/queue.txt | none | no dependency, no gpu criterion |

## 14. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `11/<module>: ... | tests: <n> passed | evidence: <magnitudes>`. Steps run
in parallel worktrees from main, at most 3 at a time; within a wave no two steps edit the same file; a step starts
when every step it depends on is merged. Workers never edit package `__init__` files, NOTICE, docs/api/index.md,
PROGRESS.md, phase_gates*.json, tolerances.py, goldens or the amendments file. Every new test file states its
measured runtime in the commit message; a fast part above 60 s or a case above 10 s stops the step for a
conductor ruling (mark slow by measurement, never shrink a level or a sample count on the worker's own initiative).

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: new docs/decisions/adjoint.md (decisions 1 to 5 of section 1: the generic objective with its linear term, the `h0` ladder, the `fv1d` exclusion and its `-k` check, the `Case.objective` finding, test-local models), stub docs/decisions/phase11-contract-amendments.md (title only), both appended to the docs/decisions/index.md toctree; check `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| 1 | adjoint/realview.py, tests/unit/adjoint/test_realview.py | none |
| 2 | adjoint/checkpoint.py, tests/unit/adjoint/test_checkpoint.py | none |
| 3 | uq/sparse_grids.py, tests/unit/uq/test_sparse_grids.py | none |
| 4 | adjoint/taylor.py, tests/unit/adjoint/test_taylor_utils.py | 1 |
| 5 | adjoint/continuous_burgers.py, tests/unit/adjoint/test_continuous_burgers.py | none |
| 6 | uq/pce.py, tests/unit/uq/test_pce.py | 3 |
| 7 | adjoint/steady_ift.py, tests/unit/adjoint/test_steady_ift_unit.py (Bratu one-step and IFT gradient against `jax.jacfwd` of the dense solve, 4 x 4 cells) | 2 |
| 8 | adjoint/jacobian_spectrum.py, tests/unit/adjoint/test_jacobian_spectrum.py | none |
| 9 | uq/montecarlo.py, tests/unit/uq/test_montecarlo.py | none |
| 10 | uq/laplace.py, tests/unit/uq/test_laplace.py | none |
| 11 | uq/sbc.py, tests/unit/uq/test_sbc.py | none |
| 12 | uq/hmc_bridge.py, tests/unit/uq/test_hmc_bridge.py | none |
| 13 | uq/ensembles.py, tests/unit/uq/test_ensembles_unit.py | 2 |
| 14 | (tests only) appended P11-C01 Taylor sweep in tests/ad/test_taylor.py | 4 |
| 15 | (tests only) tests/ad/test_dot_product.py (P11-C01) | 4 |
| 16 | (tests only) tests/ad/test_closed_form.py (P11-C02) | 4 |
| 17 | (tests only) tests/ad/test_checkpoint_memory.py (P11-C03) | 2, 4 |
| 18 | (tests only) tests/ad/test_continuous_adjoint.py (P11-C04) | 5 |
| 19 | (tests only) tests/ad/test_steady_ift.py (P11-C05) | 2, 7 |
| 20 | (tests only) tests/verification/uq/test_pce_mc.py (P11-C06) | 6, 9 |
| 21 | (tests only) tests/verification/uq/test_laplace_sbc.py (P11-C07) | 10, 11 |
| 22 | (tests only) tests/unit/uq/test_ensembles.py (P11-C08) | 13 |

Waves (at most 3 workers, every dependency in an earlier wave): A = {1, 2, 3}; B = {4, 5, 6}; C = {7, 8, 9};
D = {10, 11, 12}; E = {13, 14, 15}; F = {16, 17, 18}; G = {19, 20, 21}; H = {22}. Step 0 precedes wave A. No file has
two writers inside Phase 11 (step 13's unit file is test_ensembles_unit.py, so the gate file of step 22 has one
writer). Steps 14 and 15 are the most expensive gate tests (section 9 runtimes); they run in the same wave on
different files. Then the reviewer pass, `gate.py --check 11`, the verifier and `gate.py --mark 11`.

Commit-level invariant: after every merged commit the fast tier is green, because no row or final model is added
(nothing enters the generated invariants or the hierarchy rule (c)), and every gate test lands after the module it
imports.

## 15. How the phase closes

- `gate.py --check 11` must show P11-C01 to P11-C08 passing on CPU; `gate.py --check` applies no marker filter, so
  the `slow` cases (the expensive sweep rows, the SBC loop if over 10 s) run in the gate.
- No criterion lists a reference key, so none can be reference-blocked, and `gate.py --mark 11` sets `passed` (not
  `passed_with_blocks`) after the verifier's PASS. No block of kind `other` is planned.
- No gpu, openfoam or pending criterion; nothing is queued in scripts/vast/queue.txt.
- Phase 12 depends on 11; Phase 13 depends on 11 among others. The registry sweeps of P11-C01 keep running for
  rows added later, so a later phase whose reverse row fails the sweep turns P11-C01 red on main; Q1 and Q2 give
  the rule for that case.

## 16. Risks and open questions (recommended rulings)

Risks:

1. R1, compile time of the sweeps. Reverse compiles dominate (section 9: up to 75 s for the Boussinesq row on the
   loaded machine). Mitigation: every case measured above 10 s is `slow`; the fast parts of test_taylor.py and
   test_dot_product.py are re-timed idle before the gate against the 60 s rule (Phase 03 amendment 18 precedent:
   test_taylor.py's fast part was 30.11 s idle). If Phase 04 later declares reverse modes (its Q9), its 2D Euler
   reverse compile (1334 s measured there) enters both sweeps; that amendment must then mark those cases slow and
   measure them, or keep `jvp` only.
2. R2, rows added after Phase 11 enter the sweeps unreviewed. A row whose Taylor sequence fails the start
   condition on the whole ladder, or that declares a reverse mode without `jvp`, turns P11-C01 red on main. This is
   the intended guard (KICKOFF: declared modes are tested), but the fix belongs to the adding phase (Q1, Q2).
3. R3, machine load and sleep. One prototype measurement (the vorticity row's dot product) took 57645 s because the
   laptop slept mid-run; the gradients of that row compiled in 26 to 35 s. Timings in this contract are loaded-
   machine magnitudes; the slow marks are fixed by idle re-timing in the build, recorded in the amendments file.
4. R4, rounding between separately compiled programs (Phase 04 R7): the ensemble test compares a `vmap` program
   with a loop of single-member programs; it asserts round-off with `n_ops`, never bitwise, unless section 8
   P11-C08 measured bitwise equality for that row, which is then recorded but still asserted as round-off.
5. R5, thin statistical margins: the SBC worst bin `|z|` reached 4.43 in one of five measured configurations
   (`S = 1000`, key 5) against the 5 SE rule; the contract fixes `S = 2000`, key 5 (worst 3.06) before the build,
   and a failure is investigated (hypotheses recorded), never re-seeded.

Open questions (recommended ruling first):

- Q1. Step choice for rows not tuned by hand. Recommended: the pre-registered ladder `(1e-2, 1e-3, 1e-4, 1e-5)`
  with the Phase 06 start condition as the selection rule (section 1 decision 2). The ladder never retries a
  failed slope fit: the slopes are asserted once, at the first rung meeting the start condition, and a row with
  no admissible rung fails with the measured ratios. Alternative: a per-key `h0` table in test_taylor.py that
  every later phase appends to (more edits of a shared file, same evidence).
- Q2. Obligations of later phases. Recommended: a phase that adds a row with a reverse mode runs
  tests/ad/test_taylor.py and tests/ad/test_dot_product.py in its row step and declares `jvp` with every reverse
  mode; if the generic objective cannot pass for its row, that phase proposes an amendment here with measurements
  (for example a base-point offset, the Phase 05 amendment 19(a) remedy), it never edits the Phase 11 tests alone.
- Q3. Running NUTS. numpyro and blackjax are locked in the `uq` extra but not installed (`uv run` uses the default
  groups; both imports fail). Recommended: Phase 11 ships the adapters only and tags `run_nuts` `# PHASE2:`;
  installing the extra (a change to init.sh and the CI sync command, shared by every agent's environment) is a
  human decision, after which an amendment adds a sampler test (SBC with NUTS on the linear-Gaussian problem). No
  criterion depends on it.
- Q4. The generic objective `mean(Phi^2) + <c, Phi>`. Recommended: accept. Without the linear term the Boussinesq
  row (conduction smoke state, nearly steady) has `h0 |dJ| / r1(h0) = 2.1e-4, 2.1e-3, 2.1e-2` on the ladder and no
  admissible rung (section 9); the linear term makes `|dJ|` of order one at any state. `case.objective` is not
  used (decision 1).
- Q5. P11-C04 row. Recommended: the first-order Rusanov row gates (fit 0.973 max norm, 0.988 L1, design order 1).
  The WENO5-JS row's discrete adjoint converges at 2.0 against the characteristic adjoint (below design order 5
  and the SSPRK3 order 3); this is recorded in the module docstring and docs/decisions/adjoint.md as a measured
  limitation, not gated, because "agree to discretization order" would be false for it.
- Q6. Scope of "mass sensitivity equals cell volumes". Recommended: every reverse row whose conserved total is a
  quadrature of the state against a mesh measure, i.e. the `fv1d.*` rows claiming `conservation` (cell volumes
  `h`) and the `dg*` reverse rows (`mesh.measure("dof")`, non-uniform GLL and triangle weights). Excluded with
  measurements: `fv2d.ins.collocated.rhiechow` is outside the selection (it claims no `conservation`);
  `fd2d.ins.mac.projection` (its rollout projects the initial state, so the gradient of the final
  momentum differs from that of the initial one by 1.5e-2 for a non-solenoidal perturbation; the identity holds
  only on the divergence-free subspace), and the spectral rows (complex coefficient states; their totals are
  the zero coefficient, not a measure).
- Q7. P11-C08 scope. Recommended: one reverse row per family plus a parameter ensemble (section 8), not the whole
  registry: `vmap` commutes with the program for every row, and a registry-wide version would duplicate the
  sweeps' compile cost.

## 17. Rulings of contract review 1 (verifier and conductor, 2026-11-24)

Review 1 found 4 gaps, closed in revision 2: (1) the reverse-row count is 19, not 20, and the dot-product sweep is
38 cases (section 8 P11-C01); (2) the heat-kernel image test asserts the derived aliasing tail `t(T)` instead of
the underived factor 64, with equality at the node `r = 0` (section 8 P11-C02); (3) the P11-C05 gradients are
raveled with `jax.flatten_util.ravel_pytree` before `e_k` and before `assert_array_roundoff`, and the convergence
test has six levels (section 8 P11-C05); (4) the literal ratios 3.9 and 2.1 of `test_memory_scaling` are replaced
by the memory-model band and `states(4n) - states(n) >= 3n` (section 8 P11-C03).

Rulings on section 16:

- Q1, Q2, Q4, Q5, Q7: accepted as recommended.
- Q3: accepted. No criterion needs a sampler; Phase 11 ships the `hmc_bridge` adapters only, with `run_nuts`
  tagged `# PHASE2:`. Installing the `uq` extra (KICKOFF Appendix F row 11, "HMC/NUTS bridge to numpyro or
  blackjax") is a human decision, reported at the gate; it does not block the phase.
- Q6: accepted, with `fv2d.ins.collocated.rhiechow` named as outside the selection (no `conservation` claim).
- Unmeasured Roe reverse row: acceptable. The step-15 worker measures the dot product of
  `fv1d.euler.roe_harten.muscl_vanleer.ssprk3` (both reverse modes) and the step-16 worker its mass sensitivity
  (all three components) and the HLLC WENO-Z row's `m` and `E` components, before merge. A defect above tolerance
  becomes an amendment with the measurement, never a retry.

Build-time checks (claims not prototyped, measured by the named step before merge, recorded in
docs/decisions/phase11-contract-amendments.md; a failure is an amendment, not a retry):

| Claim | Step |
| --- | --- |
| Roe row dot product, both modes (P11-C01) | 15 |
| Roe row mass sensitivity (rho, m, E) and HLLC WENO-Z `m`, `E` (P11-C02) | 16 |
| `ViscousBurgers1D` negative control defect (P11-C02) | 16 |
| `TwoLevel` memory below `Unrolled` on `spectral.burgers1d` and `dg2d.advection.upwind.p2.ssprk3` (P11-C03) | 17 |
| characteristic-adjoint change-of-variables identity at 4096 points (section 3.4) | 5 |
| top-level jaxpr counts of `J o steady_state` (P11-C05) | 19 |
| MC rate fit with the heat map's actual `a` (P11-C06) | 20 |
| idle runtimes and `slow` marks of every new test file | each gate step |

