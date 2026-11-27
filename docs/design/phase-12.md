# Phase 12: reduced-order models and scientific machine learning

Contract for criteria P12-C01 to P12-C08 (`phase_gates.json`, phase `12`, depends on `11`) and KICKOFF_FULL.md
Appendix F row 12. Status: revision 2 (lean contract under the human ruling of 2026-11-26: one verifier pass, then the
build); closes the 3 gaps of that pass (section 17). Every criterion has `env = "cpu"` and no reference key; there is no gpu or openfoam criterion.

## 1. Scope and summary

Phase 12 adds projection ROMs, data-driven operator models and small neural models, and gates them on problems whose
answers are derived in the test. It builds on, and does not re-implement:

- Phase 00 `cfdlab.time.integrate` and the Phase 02 steppers (`SSPRK3`, `RK4`): every ROM and every corrected solver
  is advanced by them;
- the Phase 03 rows `fv1d.advection.rusanov.pc.ssprk3` (linear upwind, the contraction FOM of P12-C02 and the linear
  system of P12-C03), `fv1d.burgers.rusanov.pc.ssprk3` (nonlinear FOM of P12-C02, coarse solver of P12-C07/C08) and
  `fv1d.burgers.hll.weno5js.ssprk3` (fine solver of P12-C07/C08), through `cfdlab.fv.cases.make_model`;
- the Phase 05 row `fd2d.ins.vorticity.arakawa` (`make_vorticity`, `arakawa_jacobian`, `streamfunction`): the FOM of
  the registered Galerkin ROM, of P12-C01, P12-C03 (OpInf) and P12-C04;
- Phase 11 `cfdlab.adjoint.checkpoint` (`Unrolled`, `TwoLevel`) for every training gradient through a solver,
  `cfdlab.adjoint.taylor` (`case_rollout`, `select_h0`) for the new row's Taylor test, and the P11-C01 sweeps, which
  pick up the new reverse row automatically (Phase 11 Q2 obligation, section 6);
- `cfdlab.registry.admodes.require_ad_mode`, `cfdlab.testing.tolerances` (read-only).

New library code (`src/cfdlab/rom/`, `src/cfdlab/ml/`):

- `rom.pod`: POD by SVD and by the method of snapshots, with a quadrature weight (`W`-inner product), projection,
  reconstruction, energy and discarded energy;
- `rom.galerkin`: `GalerkinROM`, the final `AbstractModel` that Galerkin-projects any real-state model onto a
  `W`-orthonormal basis (one registry row), `reduced_quadratic` (the reduced convective tensor of a bilinear
  operator) and `GalerkinStepMap` (Galerkin projection of a full-order step map, the discrete-time ROM of the
  P12-C02 bound);
- `rom.dmd`: exact DMD (Tu et al. 2014) and optimized DMD (Askham and Kutz 2018, variable projection with
  Optimistix Levenberg-Marquardt);
- `rom.opinf`: operator inference with linear and compact quadratic terms (Peherstorfer and Willcox 2016);
- `rom.autoencoder`: convolutional autoencoder ROM (periodic 1D convolutions, dense bottleneck; Lee and Carlberg
  2020), unit-tested only;
- `ml.optim`: Adam as pure functions over PyTrees and a `lax.scan` training loop; BFGS refinement through
  `optimistix.minimise` (no optax, section 12);
- `ml.layers`: `MLP`, `PeriodicConv1d`, `SpectralConv1d`;
- `ml.fno`: `FNO1d` (Li et al. 2021);
- `ml.deeponet`: `DeepONet` (Lu et al. 2021), unit-tested only;
- `ml.meshgraphnet`: `MeshGraphNet` encode-process-decode on a fixed graph (Pfaff et al. 2021), unit-tested and in
  the P12-C06 equivariance test on a periodic ring graph;
- `ml.pinn`: the Burgers PINN residual, collocation sets and loss (Raissi et al. 2019), and `burgers_cole_hopf`, the
  exact solution for `u0 = -sin(pi x)` by the Cole-Hopf series;
- `ml.closures`: `FluxClosure` (a learned conservative closure: a periodic CNN outputs face fluxes, so the correction
  has zero sum), `CorrectedStepper` (an `AbstractTimeStepper` wrapping a base stepper and a closure), the
  solver-in-the-loop loss and `train_solver_in_loop` (Um et al. 2020).

Decisions that shape everything else:

1. One registry row: `rom.galerkin.vorticity2d` (`GalerkinROM` of the 16 x 16 vorticity model, POD basis of rank 8,
   RK4). `GalerkinROM` is a final `AbstractModel`, so hierarchy rule (c) needs the row; class and row land in one
   commit (step 6). It claims no CATALOG invariant (`frozenset()`): its only conserved total, the mean vorticity, is
   identically zero for zero-mean POD modes (vacuous), and skew-symmetry is gated directly by P12-C04. The generated
   invariants file and its budget are untouched. Its reverse modes enter the P11-C01 sweeps (section 6).
2. Every other new class is a final `eqx.Module` that implements no `cfdlab.core` interface, except
   `CorrectedStepper` (final `AbstractTimeStepper`; steppers need no row). No new abstract class.
3. Expected values are derived in the tests (rule 1 without a stored number): full-basis identities, the derived
   discrete Galerkin error bound (section 8 P12-C02), the circulant eigenvalues `R(c (e^{-i theta_k} - 1))` of the
   upwind SSPRK3 map, the intrusive reduced operators, the Arakawa skew identity, the Cole-Hopf series, shift
   identities. No reference key is needed; no criterion can be reference-blocked.
4. Learned-model criteria (P12-C05, C07, C08) use fixed keys, fixed data, fixed step counts and pre-registered
   thresholds stated here from the prototype (the "logged baseline"); the build must reproduce each measured
   magnitude within a factor of 2. Training is in float64, CPU, under one compile per loop (`lax.scan`). These tests
   are `slow` (prototype runtimes 100 to 300 s loaded).
5. No dependency change: optax (extra `ml`) is locked but not installed (`importlib.util.find_spec("optax")` is
   None under `uv run`), so `ml.optim` implements Adam (eight lines of PyTree maps) and BFGS comes from Optimistix
   0.1.0 (installed). Installing the `ml` extra is open question Q1.

## 2. Conventions

### 2.1 Inherited (phase-11.md section 2.1, binding)

All of Phase 11 section 2.1 applies: AbstractVar and ClassVar rules, no `from __future__ import annotations` in
modules implementing abstract classes, `float | int` static floats coerced with `float()`, dtype-generic library
code with float64 verification, `eqx.filter_jit` only at API boundaries, module docstrings (discretization, design
order, AD modes, invariants, limitations), full-path imports, workers never edit package `__init__` files, NOTICE,
docs/api/index.md or PROGRESS.md; ValueError value-range rules with one `test_invalid_config_raises[rule]` case each;
divide before multiply; no `jnp.clip`/`minimum`/`maximum` where a derivative is claimed; forward-only eigen and
singular-value decompositions in float64 NumPy; Krylov solves with absolute tolerances; beartype rejects `int` for
`float` and NumPy for jax `Array`, so tests pass `jnp.asarray` values.

### 2.2 New in Phase 12

- Weighted inner product. `<x, y>_W = sum_i w_i x_i y_i` with `w` the FOM cell measure (`h` for fv1d, `h^2` for the
  16 x 16 vorticity grid), raveled state order. A basis `V` (shape `(n, r)`) is `W`-orthonormal: `V^T W V = I`.
  `project(V, w, u) = V^T (w * ravel(u))`, `reconstruct(V, a) = V a` reshaped to the state shape.
- Decompositions. `pod_svd` takes the SVD of `diag(sqrt w) X` in float64 NumPy (`full_matrices=False`) and returns
  `V = U / sqrt(w)`; `pod_snapshots` takes `eigh` of `K = X^T W X` and returns `V = X Psi Lambda^{-1/2}` for the
  eigenvalues above `rank_tol * lambda_max` (`rank_tol = 1e-10`, static; section 8 P12-C01). Both return jax
  float64 arrays; neither is differentiable (forward-only, section 6). DMD and OpInf least squares also run in NumPy float64.
- Round-off assertions (scale rule since Phase 03): the scale is the summed magnitude of the terms that cancel,
  computed in the test; `n_ops` is stated per assertion in section 8. `assert_array_roundoff` uses `max |b|`.
- Shapes of learned models: features first (`(channels, n)`), no batch axis in the library; batches by `jax.vmap`.
- Training determinism: keys `jax.random.key(k)` with `k` fixed in section 8; Adam `(lr, b1, b2, eps) = (1e-3, 0.9,
  0.999, 1e-8)`, bias-corrected (Kingma and Ba 2015); no learning-rate schedule; step counts fixed here.
- Energy of a 1D periodic fv state: `E(u) = h sum_i (u_i - mean(u))^2` (fluctuation energy; the mean is conserved
  exactly by every flux-form scheme here, so it carries no information).

## 3. Modules and typed public signatures

Array annotations are jaxtyping; `PyTree`, `Params`, `Case`, `AbstractModel`, `AbstractTimeStepper`, `SolverMetadata`
and `SolverEntry` come from `cfdlab.core.interfaces`. "Final" means an `eqx.Module` never subclassed. Each module
stays under about 400 lines.

### 3.1 `rom/pod.py`

```python
class POD(eqx.Module):  # final record
    modes: Float[Array, "n r"]          # W-orthonormal columns
    singular_values: Float[Array, " r"] # sigma_k >= 0, descending; sigma_k^2 = energy of mode k
    weights: Float[Array, " n"]
def pod_svd(snapshots: Float[Array, "n m"], weights: Float[Array, " n"], rank: int | None = None) -> POD
def pod_snapshots(snapshots: Float[Array, "n m"], weights: Float[Array, " n"], rank: int | None = None) -> POD
def project(pod: POD, u: Float[Array, "*shape"], r: int | None = None) -> Float[Array, " r"]
def reconstruct(pod: POD, a: Float[Array, " r"], shape: tuple[int, ...]) -> Float[Array, "*shape"]
def discarded_energy(pod: POD, r: int) -> Scalar                  # sum_{k > r} sigma_k^2
def energy_fraction(pod: POD) -> Float[Array, " r"]               # cumulative sum sigma^2 / total
```

ValueError: weights not positive; snapshot rows not equal to `len(weights)`; `rank` outside `1..min(n, m)` (for
`pod_snapshots`, above the numerical rank); `r` outside `0..rank`. `pod_snapshots` keeps the numerical rank
(section 2.2 `rank_tol`), `pod_svd` keeps `min(n, m)` columns unless `rank` is given.

### 3.2 `rom/galerkin.py`

```python
class GalerkinROM(AbstractModel[Float[Array, " r"]]):  # final
    model: AbstractModel[Any]; basis: Float[Array, "n r"]; weights: Float[Array, " n"]
    shape: tuple[int, ...] = eqx.field(static=True)          # FOM state shape
    metadata: ClassVar[SolverMetadata]                         # rom.galerkin.vorticity2d
    # explicit_rhs(a) = V^T (w * ravel(model.explicit_rhs(V a)));  implicit_rhs likewise
    # max_stable_dt(a) = model.max_stable_dt(V a); conserved_totals(a) = empty (shape (0,))
    # ops_per_step() = model.ops_per_step() + 4 n r
    def lift(self, a: Float[Array, " r"]) -> PyTree           # V a reshaped
def reduced_quadratic(bilinear: Callable[[Array, Array], Array], basis: Float[Array, "n r"],
                      weights: Float[Array, " n"], shape: tuple[int, ...]) -> Float[Array, "r r r"]
    # H[i, j, k] = <phi_i, B(phi_j, phi_k)>_W, built with vmap over (j, k)
def reduced_linear(linear: Callable[[Array], Array], basis, weights, shape) -> Float[Array, "r r"]
class GalerkinStepMap(eqx.Module):  # final: a_{n+1} = V^T W F(V a_n) for a FOM step map F
    step: Callable[[PyTree], PyTree]; basis: Float[Array, "n r"]; weights: Float[Array, " n"]
    shape: tuple[int, ...] = eqx.field(static=True)
    def __call__(self, a: Float[Array, " r"]) -> Float[Array, " r"]
def galerkin_row() -> SolverEntry                              # ROM_ROW, section 4
```

The FOM state must be a single real array (ValueError for a complex or multi-leaf state at construction, from
`jax.eval_shape` of the FOM right-hand side); basis rows must equal `prod(shape)`. A `W`-orthonormality defect above
`1e-10` raises ValueError at construction (concrete basis only).

### 3.3 `rom/dmd.py`

```python
class DMDResult(eqx.Module):  # final
    eigenvalues: Complex[Array, " r"]; modes: Complex[Array, "n r"]; amplitudes: Complex[Array, " r"]
def exact_dmd(x: Float[Array, "n m"], y: Float[Array, "n m"], rank: int | None = None) -> DMDResult
def optimized_dmd(snapshots: Float[Array, "n m"], times: Float[Array, " m"], rank: int,
                  init: Complex[Array, " r"] | None = None, max_steps: int = 200) -> DMDResult
def dmd_continuous_eigenvalues(result: DMDResult, dt: float | int) -> Complex[Array, " r"]  # log(lambda) / dt
```

`exact_dmd` (Tu et al. 2014, Algorithm 2): `X = U S V*` truncated to `rank`, `A~ = U* Y V S^{-1}`, eigenpairs of
`A~`, modes `Y V S^{-1} w / lambda`. `x` and `y` are paired columns (several trajectories allowed). `optimized_dmd`
minimizes `||X^T - Phi(alpha) B||_F` over continuous eigenvalues `alpha` by variable projection with
`optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10)` on the real view of `alpha` (initialized from exact DMD of the
consecutive pairs when `init` is None). Forward only (NumPy SVD and eig, section 6).

### 3.4 `rom/opinf.py`

```python
class QuadraticOperators(eqx.Module):  # final: da/dt = c + A a + H_c (a (x) a)_compact
    c: Float[Array, " r"]; a: Float[Array, "r r"]; h: Float[Array, "r s"]   # s = r (r + 1) / 2
    def __call__(self, a: Float[Array, " r"]) -> Float[Array, " r"]
    def full_tensor(self) -> Float[Array, "r r r"]   # symmetric H with H(a, a) equal
def compact_square(a: Float[Array, " r"]) -> Float[Array, " s"]       # a_i a_j, i <= j, row-major triu order
def operator_inference(states: Float[Array, "K r"], derivatives: Float[Array, "K r"], *,
                       constant: bool = True, regularization: float | int = 0.0) -> QuadraticOperators
def compact_from_tensor(h: Float[Array, "r r r"]) -> Float[Array, "r s"]  # H_ij + H_ji off-diagonal
```

Least squares in NumPy float64 (`lstsq`, or the Tikhonov normal equations when `regularization > 0`). ValueError
when `K` is below the column count `1 + r + s` or the data matrix is rank deficient (numerical rank from its SVD).

### 3.5 `rom/autoencoder.py`

`ConvAutoencoder(eqx.Module)` (final): encoder `PeriodicConv1d` stack (channels `(1, 8, 8)`, kernel 5, tanh,
stride-2 average pooling) then a dense map to latent dim `p`; decoder the mirror (dense, nearest upsampling,
convolutions). `encode(u: Float[Array, " n"]) -> Float[Array, " p"]`, `decode(z) -> Float[Array, " n"]`,
`__call__ = decode o encode`. Constructor `(n, latent, key)`; ValueError when `n` is not divisible by 4 or
`latent < 1`. Unit tests only (shapes, jit/vmap, check_grads, training on 32 shifted bumps reduces the loss by a
factor at least 10 in 300 Adam steps, measured at build). No gate test: no criterion names it.

### 3.6 `ml/optim.py`

```python
class AdamState(eqx.Module):  # final
    m: PyTree; v: PyTree; count: Int[Array, ""]
def adam_init(params: PyTree) -> AdamState
def adam_update(grads: PyTree, state: AdamState, params: PyTree, *, lr: float | int = 1e-3, b1: float | int = 0.9,
                b2: float | int = 0.999, eps: float | int = 1e-8) -> tuple[PyTree, AdamState]
def train_adam(loss: Callable[[PyTree], Scalar], params: PyTree, n_steps: int, *,
               lr: float | int = 1e-3) -> tuple[PyTree, Float[Array, " n_steps"]]   # one lax.scan, one compile
def refine_bfgs(loss: Callable[[PyTree], Scalar], params: PyTree, *, max_steps: int,
                rtol: float | int = 1e-10, atol: float | int = 1e-10) -> tuple[PyTree, int]
```

Update (Kingma and Ba 2015, Algorithm 1): `m <- b1 m + (1 - b1) g`, `v <- b2 v + (1 - b2) g^2`, `p <- p - lr
(m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)`, `t` the step count from 1. Parameters are partitioned with
`eqx.is_inexact_array` (static parts of a Module pass through). `refine_bfgs` ravels with
`jax.flatten_util.ravel_pytree` and calls `optx.minimise(..., optx.BFGS(rtol, atol), max_steps=max_steps,
throw=False)`, returning the parameters and the step count. ValueError: `lr <= 0`, `b1` or `b2` outside `[0, 1)`,
`n_steps < 1`, `max_steps < 1`.

### 3.7 `ml/layers.py`

```python
class MLP(eqx.Module):            # final; Glorot-normal weights, zero biases, tanh or gelu hidden activation
    def __init__(self, sizes: tuple[int, ...], activation: Literal["tanh", "gelu"], *, key: PRNGKeyArray)
    def __call__(self, x: Float[Array, " d_in"]) -> Float[Array, " d_out"]
class PeriodicConv1d(eqx.Module): # final; weight (c_out, c_in, k), bias (c_out,), k odd, circular padding
    def __init__(self, c_in: int, c_out: int, kernel: int, *, key: PRNGKeyArray, scale: float | int = 1.0)
    def __call__(self, x: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]
class SpectralConv1d(eqx.Module): # final; weights (modes, c_out, c_in) complex
    def __init__(self, c_in: int, c_out: int, modes: int, *, key: PRNGKeyArray)
    def __call__(self, x: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]
```

`MLP` weights `N(0, 1) sqrt(2 / (fan_in + fan_out))`, one key split per layer. `PeriodicConv1d`: `y[o, i] = b_o +
sum_{c, j} W[o, c, j] x[c, (i + j - k // 2) mod n]` (stacked `jnp.roll`, then einsum), weights `scale N(0, 1) /
sqrt(c_in k)`. `SpectralConv1d`: `y = irfft(n * Rhat (.) (rfft(x) / n)[:, :modes], n)`, so the coefficients of a
band-limited input do not depend on `n` (section 9 finding 4); weights `(N(0, 1) + i N(0, 1)) / c_in`. ValueError
if `modes > n // 2` (static shape, at call), any size below 1, or an even kernel.

### 3.8 `ml/fno.py`

`FNO1d(eqx.Module)` (final): `(c_in, width, modes, depth, c_out, *, key, positional=False)`. Lifting `P` (pointwise
dense `c_in (+1) -> width`, weights `N(0, 1) / sqrt(fan_in)`), `depth` Fourier layers `v <- gelu(W_l v + K_l v)`
(`W_l` pointwise dense, `K_l` a `SpectralConv1d`), projection `Q` (pointwise `width -> c_out`). `positional=True`
appends the channel `sin(2 pi i / n)` (the Li et al. grid feature); it breaks translation equivariance and is the
P12-C06 negative control. `__call__(u: Float[Array, "c_in n"]) -> Float[Array, "c_out n"]` for even `n >= 2 modes`.

### 3.9 `ml/deeponet.py` and `ml/meshgraphnet.py`

- `DeepONet(eqx.Module)` (final): branch `MLP(m -> p)`, trunk `MLP(d_y -> p)`, bias `b0`; `__call__(u: Float[Array,
  " m"], y: Float[Array, "q d_y"]) -> Float[Array, " q"]`, `G(u)(y) = sum_k b_k(u) t_k(y) + b0`. Unit tests only:
  linearity in the branch output for a fixed trunk (round-off), shapes, vmap over `y`, training on the
  antiderivative operator of 64 random Fourier inputs reduces the loss by a factor at least 10 in 500 Adam steps
  (measured at build).
- `MeshGraphNet(eqx.Module)` (final): node and edge encoders (`MLP`), `n_message` processor blocks with residual
  edge and node updates (sum aggregation by `jax.ops.segment_sum`), node decoder. `__call__(nodes: Float[Array, "v
  f"], senders: Int[Array, " e"], receivers: Int[Array, " e"], edges: Float[Array, "e g"]) -> Float[Array, "v
  out"]`. Edge features are supplied by the caller (relative coordinates, never absolute positions), so the model
  is equivariant under any node relabelling that maps the edge set onto itself (P12-C06). Unit tests: shapes,
  segment-sum aggregation against a dense loop.

### 3.10 `ml/pinn.py`

```python
def burgers_cole_hopf(x: Float[Array, "*p"], t: Float[Array, "*p"], nu: float | int, n_terms: int) -> Float[Array, "*p"]
def burgers_residual(net: Callable[[Float[Array, " 2"]], Scalar], x: Scalar, t: Scalar, nu: float | int) -> Scalar
class BurgersPINNData(eqx.Module):  # final: collocation, initial and boundary points
    xf: Float[Array, " nf"]; tf: Float[Array, " nf"]; xi: Float[Array, " ni"]; tb: Float[Array, " nb"]
def burgers_pinn_data(key: PRNGKeyArray, n_f: int, n_i: int, n_b: int) -> BurgersPINNData
def burgers_pinn_loss(net: MLP, data: BurgersPINNData, nu: float | int) -> Scalar
```

Problem: `u_t + u u_x = nu u_xx` on `[-1, 1] x [0, 1]`, `u(x, 0) = -sin(pi x)`, `u(+-1, t) = 0`. Cole-Hopf (Hopf
1950, Cole 1951): `a = 1 / (2 pi nu)`, `phi = I_0(a) + 2 sum_{n=1}^{N} (-1)^n I_n(a) exp(-nu n^2 pi^2 t) cos(n pi
x)`, `u = -2 nu phi_x / phi` (`phi_0 = exp(-a cos(pi x))` by the generating function of `I_n`). Coefficients are
`scipy.special.ive(n, a)` in NumPy float64 (the factor `e^a` cancels); the `x, t` dependence is `jnp`, so `u` is
differentiable. Data: `k1, k2, k3 = jax.random.split(key, 3)`; `xf = uniform(k1, (n_f,), -1, 1)`, `tf = uniform(k2,
(n_f,))`, `xi = linspace(-1, 1, n_i)`, `tb = uniform(k3, (n_b,))`. Loss: `mean(r^2) + mean((u(xi, 0) + sin(pi
xi))^2) + mean(concat(u(-1, tb), u(1, tb))^2)`, `r = u_t + u u_x - nu u_xx` by nested `jax.grad` of the scalar
network `(x, t) -> u`.

### 3.11 `ml/closures.py`

```python
class FluxClosure(eqx.Module):  # final: learned conservative closure
    conv1: PeriodicConv1d; conv2: PeriodicConv1d; h: float = eqx.field(static=True, converter=float)
    def __init__(self, n_channels: int, kernel: int, h: float | int, *, key: PRNGKeyArray, out_scale: float | int = 0.01)
    def flux(self, u: Float[Array, " n"]) -> Float[Array, " n"]                      # F_{i+1/2}
    def correction(self, u: Float[Array, " n"], dt: ScalarLike) -> Float[Array, " n"] # -(dt/h)(F_{i+1/2} - F_{i-1/2})
class CorrectedStepper(AbstractTimeStepper[Float[Array, "n 1"], Any]):  # final
    base: AbstractTimeStepper[Any, Any]; closure: FluxClosure
    order: ClassVar[int] = 1      # a learned correction has no design order; 1 is the base-consistency bound
    # init = base.init; step: (s1, ss1) = base.step(...); s1 + closure.correction(s1[:, 0], dt)[:, None]
def smooth_periodic_ic(key: PRNGKeyArray, n: int) -> Float[Array, "n 1"]
def coarse_trajectories(fine: AbstractModel[Any], keys: Sequence[PRNGKeyArray], *, n_coarse: int, ratio: int,
                        dt_coarse: float | int, n_steps: int) -> Float[Array, "b n_steps+1 n_coarse"]
def solver_in_loop_loss(stepper: CorrectedStepper, model: AbstractModel[Any], data: Float[Array, "b T n"], *,
                        dt: float | int, unroll: int, stride: int) -> Scalar
def train_solver_in_loop(model: AbstractModel[Any], base: AbstractTimeStepper[Any, Any], closure: FluxClosure,
                         data: Float[Array, "b T n"], *, dt: float | int, unroll: int, stride: int,
                         n_steps: int) -> tuple[FluxClosure, Float[Array, " n_steps"]]
def fluctuation_energy(u: Float[Array, "n 1"], h: float | int) -> Scalar          # section 2.2
```

`FluxClosure`: `F = conv2(tanh(conv1(u[None])))[0]`, `conv1: 1 -> n_channels` (scale 1), `conv2: n_channels -> 1`
(scale `out_scale`, so the initial correction is small); `sum(correction) = 0` up to summation round-off (a learned
closure with a conservation constraint, Kochkov et al. 2021). `smooth_periodic_ic`: exact cell averages on `[0, 1)`
of `0.5 + sum_{k=1}^{3} a_k sin(2 pi k x + phi_k)`, `a = 0.1 normal(key, (3,))`, `phi = 2 pi uniform(fold_in(key,
1), (3,))`, by differences of the antiderivative (no quadrature). `coarse_trajectories`: the fine row on `n_coarse
ratio` cells with `SSPRK3`, `dt_coarse / ratio`, restricted every `ratio` fine steps by the mean of `ratio`
consecutive cells (exact cell-average restriction), `n_steps + 1` snapshots including the initial one.
`solver_in_loop_loss`: for each trajectory `b` and start `s0 in range(0, T - unroll, stride)` (`T = data.shape[1]`
counts snapshots, so the last start is `T - unroll - 1`), roll the corrected stepper `unroll` steps from
`data[b, s0]` and sum `sum_j ||u_j - data[b, s0 + j]||^2`; mean over `(b, s0)`, divided by `n`. Rollouts use
`cfdlab.adjoint.checkpoint.Unrolled` (reverse through `integrate` with `checkpoint_inner=False`); gradients by
`eqx.filter_value_and_grad` with respect to the closure's inexact arrays. `train_solver_in_loop` is `train_adam` on
that loss with the closure as parameters. ValueError: `unroll < 1`, `stride < 1`, `T <= unroll`, a state that is
not `(n, 1)`.

## 4. Registry rows

One row, `rom.galerkin.vorticity2d`, appended to `src/cfdlab/registry/entries.py` as one line (`ROM_ROW`), its import
at the sorted position:

| Field | Value |
| --- | --- |
| key, family, equations | `rom.galerkin.vorticity2d`, `rom`, `ins2d` |
| ad_modes | `{"jvp", "vjp_unrolled", "vjp_checkpointed"}` (through `integrate`, as the vorticity row) |
| space_order, time_order | None, None (a ROM has no design order in `h`) |
| invariants | `frozenset()` (decision 1) |
| dtypes_verified | `{"float64"}` |
| references | Sirovich 1987, Holmes et al. 2012, Kunisch and Volkwein 2001, Arakawa 1966 DOIs (section 11) |
| factory | `make_galerkin_vorticity(*, shape=(16, 16), rank=8, n_snapshots=32, dt=0.02, nu=0.05)` |
| smoke_case | FOM `make_vorticity(shape=(16, 16))`, `nu = 0.05`; snapshots: 32 RK4 steps of `dt = 0.02` from the vorticity row's `_smoke_state` construction on 16 x 16 (key 3, filter `exp(-k^2/16)`, zero mean, max 1) collected by a `lax.scan` of `RK4().step` (33 snapshots); `pod_svd` rank 8; `a0 = project(V, w, omega0)`; RK4, `dt = 0.02`, 8 steps, `params = {"nu": 0.05}`, objective `sum(a^2)` of the state |

The smoke case builds the basis from a FOM trajectory (one FOM compile, measured by step 6; above 10 s it is
recorded in the amendments file, section 16 R2). `tests/unit/rom/test_galerkin.py` checks the row (key once,
family-scoped count `select(family="rom") == 1`, `require_ad_mode` raises for `vjp_implicit`).

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| rom/pod.py, rom/dmd.py, rom/opinf.py | none |
| rom/galerkin.py | core.interfaces, rom.pod, time.integrate, time.explicit, incompressible.vorticity (row factory only) |
| rom/autoencoder.py | ml.layers |
| ml/optim.py, ml/layers.py | none |
| ml/fno.py, ml/deeponet.py, ml/meshgraphnet.py | ml.layers |
| ml/pinn.py | ml.layers |
| ml/closures.py | core.interfaces, ml.layers, ml.optim, adjoint.checkpoint, time.ssp |

No Phase 12 library module imports `cfdlab.registry` or `cfdlab.testing`. Tests import the fv1d row classes and
`cfdlab.fv.cases.make_model`, the vorticity module, `cfdlab.registry`, `cfdlab.registry.admodes`,
`cfdlab.testing.tolerances`, `cfdlab.adjoint.taylor`. Conductor exports at merge: `cfdlab.rom` (sections 3.1 to
3.5) and `cfdlab.ml` (sections 3.6 to 3.11).

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| `GalerkinROM` (row) | yes | `vjp_unrolled`, `vjp_checkpointed` | `integrate` over the projected FOM rhs | P11-C01 sweeps (automatic), unit Taylor through `require_ad_mode` |
| `project`, `reconstruct`, `GalerkinStepMap`, `QuadraticOperators` | yes | yes | linear maps, FOM step | unit `check_grads` order 1 |
| `pod_svd`, `pod_snapshots`, `exact_dmd`, `optimized_dmd`, `operator_inference` | not claimed | not claimed | NumPy float64 setup | values only |
| `MLP`, `PeriodicConv1d`, `SpectralConv1d`, `FNO1d`, `DeepONet`, `MeshGraphNet`, `ConvAutoencoder`, `FluxClosure` | yes | yes | `jnp` | unit `check_grads` order 1 (float64) |
| `burgers_cole_hopf`, `burgers_residual`, `burgers_pinn_loss` | yes | yes (in `x, t` and network) | `jnp`, nested `jax.grad` | unit residual of the exact solution; P12-C05 training |
| `CorrectedStepper` rollouts, `solver_in_loop_loss` | yes | `vjp_unrolled` | `Unrolled` policy over `integrate` | unit Taylor test of the loss in the closure parameters; P12-C07 training |

The row's AD tests (step 6) obtain the case only through `require_ad_mode(entry, mode)` for each declared mode,
check `vjp_implicit` raises, and run tests/ad/test_taylor.py and tests/ad/test_dot_product.py with
`-k rom.galerkin` (Phase 11 Q2 obligation); jvp is checked with `jax.jvp` against reverse on the same direction.
Taylor sequences use `adjoint.taylor.select_h0` (start ratio `h0 |dJ| / r1 >= 10`). The unit Taylor test of
`solver_in_loop_loss` (step 13) uses the same ladder on a 16-cell problem with `unroll = 2`.

## 7. Invariants

No CATALOG change, no claim, no deferred name touched (decision 1). Properties gated directly: POD orthonormality
and energy identity (C01); full-basis Galerkin equals the FOM (C02); skew-symmetry `H[i, j, k] = -H[k, j, i]` of the
reduced Arakawa tensor and its negative control (C04); exact mass conservation of the flux-form closure over the
rollout (C08); shift equivariance of periodic layers (C06).

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker fixed by the gate path; float assertions go through
`cfdlab.testing.tolerances` (`C = 10`, `tol = 10 gamma(n_ops) scale`); docstrings name the law. Implementations
reproduce every measured magnitude within a factor of 2 (Phase 02 and 03 rule); a change of problem, level, key,
step count or threshold is an amendment with measurements, never a retry. The prototypes ran in `.scratch/` (deleted
before this commit) with the pinned stack (jax 0.12.0.1, x64) on a loaded laptop; runtimes are order-of-magnitude
evidence (R4). Shared trajectory T1 (P12-C01, C03 OpInf, C04): `make_vorticity(shape=(16, 16))`, `nu = 0.05`,
`omega0 = real(ifft2(fft2(normal(key(3), (16, 16))) * 0.3)) + 0.2` (nonzero mean), 63 RK4 steps of `dt = 0.02`,
64 snapshots `X` (`n = 256`, `m = 64`), `w = h^2 = (2 pi / 16)^2`.

### P12-C01 tests/unit/rom/test_pod.py (unit)

Laws: the SVD of `W^{1/2} X` gives `W`-orthonormal POD modes, `sum_k sigma_k^2 = ||X||_W^2` (Frobenius identity),
and `V V^T W x = x` for every column when `V` spans the column space (Sirovich 1987; Holmes et al. 2012 ch. 3).
On T1:

| Assertion | Defect measured | scale | n_ops | tol |
| --- | --- | --- | --- | --- |
| `pod_svd` orthonormality `max abs(V^T W V - I)` (64 columns) | 1.6e-15 | 1 (Cauchy-Schwarz bound of `sum w |v_i v_j|`) | `n m` = 16384 | 1.8e-11 |
| energy `abs(sum sigma^2 - ||X||_W^2)` | 2.8e-14 | `||X||_W^2` = 194.0 | 16384 | 3.5e-9 |
| full-basis reconstruction `max abs(V (V^T W X) - X)` | 8.3e-16 | computed `max_i sum_k |V_ik| |c_k|` (about `max |X|` = 1.16) | 16384 | about 2e-11 |
| `pod_snapshots` vs `pod_svd` `max abs(lambda_k - sigma_k^2)` over the numerical rank | 1.5e-16 relative | `sigma_1^2` | 16384 | 1.8e-11 relative |
| `pod_snapshots` orthonormality, its numerical rank `r_s` | build-time check | `lambda_1 / lambda_{r_s}` (round-off amplification of `Lambda^{-1/2}`) | 16384 | derived in test |

The numerical rank of T1 at `rank_tol = 1e-13` is 11 (smooth-in-time trajectory: exponential singular-value decay).
Because `pod_snapshots` divides by `sqrt(lambda_k)`, its default `rank_tol` is `1e-10` (so `lambda_1 / lambda_r <=
1e10`), and the orthonormality assertion uses the derived amplified scale; `pod_svd` has no such loss. Unit
checklist in the same file: hand case (2 x 2 snapshots with weights `(1, 4)`), shapes and dtypes, jit/eager equality
of `project` and `reconstruct`, vmap of `project`, float32 stays float32, `test_invalid_config_raises[rule]` per
section 3.1 rule, `test_int_config_accepted`, `check_grads` of `project`/`reconstruct` order 1, no retrace, and
`discarded_energy(pod, r) == sum sigma_{r+1:}^2` exactly in index arithmetic.

### P12-C02 tests/verification/rom/test_pod_galerkin.py (verification)

(a) Full basis reproduces full order. Law: if `V` is square and `W`-orthonormal, `V V^T W = I`, so `V a(t)` and
`u(t)` satisfy the same discrete recursion. Problem: `fv1d.burgers.rusanov.pc.ssprk3` built with `make_model(n=32,
periodic)`, `u0 = 0.5 + 0.3 sin(2 pi x_i) + 0.1 cos(6 pi x_i + 1)` at cell centres, `dt = 0.5 max_stable_dt(u0)`, 50
SSPRK3 steps; `V` from `pod_svd(normal(key(4), (32, 96)), w = h)` (32 modes). FOM and `GalerkinROM` both through
`integrate` (one snapshot per step). Assertion per step `k`: `assert_array_roundoff(V a_k, u_k, n_ops = k
(model.ops_per_step() + 4 n^2))`; measured max 1.0e-15 over 50 steps (scale 0.70; `ops_per_step` 9900, `n_ops` at
`k = 50` 7.0e5, tol 5.4e-10).

(b) Truncation error bounded by discarded energy. Derivation (in the docstring and test): for a linear step map `M`
with `||M||_W <= 1`, the discrete Galerkin ROM `a_{k+1} = V^T W M V a_k`, `a_0 = V^T W u_0`, `P = V V^T W`, the
error splits as `e_k = (I - P) u_k + theta_k` with `theta_{k+1} = P M theta_k + P M (I - P) u_k`, `theta_0 = 0`, so
`||theta_k||_W <= sum_{m<k} ||(I - P) u_m||_W <= sqrt(k) (sum_m ||(I - P) u_m||_W^2)^{1/2}` and, with the snapshots
`u_0..u_K` as POD data, `||e_k||_W <= (1 + sqrt(k)) sqrt(E_r)`, `E_r = discarded_energy(pod, r)`. Problem: the
linear upwind row `fv1d.advection.rusanov.pc.ssprk3`, `n = 64`, `a = 1`, `u0 = 1 + exp(-100 (x - 0.5)^2)`, `dt = 0.5
max_stable_dt(u0)` (Courant 0.5), `K = 80` steps, POD of the 81 snapshots (`w = h`), `GalerkinStepMap` with the
SSPRK3 step. Preconditions asserted: `||M||_2` from `jax.jacfwd` of the step (uniform `w`, so the `W`-norm is the
2-norm) satisfies `assert_roundoff(max(0, sigma_max - 1), scale = 1, n_ops = model.ops_per_step())`, measured
`sigma_max = 1 - 1.1e-16`; and the derived stability polynomial `|R(c (e^{-i theta_k} - 1))| <= 1` for all 64 `k`
(equality at `k = 0`). Assertions for `r in (4, 8, 12, 16)` and every `k <= 80`: `assert_positive(bound - e_k, scale
= bound)`. Measured `max_k e_k / bound`: 0.112, 0.064, 0.107, 0.152 (`E_r` = 0.191, 2.85e-4, 4.37e-8, 4.72e-13).
Non-vacuity: `assert_positive(max_k e_k / bound - 0.03, scale = 1)` for each `r` (the bound is within a factor 35 of
the error). `r = 24` is excluded (its error 2.2e-14 is at the round-off floor).

### P12-C03 tests/verification/rom/test_dmd_opinf.py (verification)

(a) DMD. Law: for `Y = M X` with `rank X = n`, exact DMD returns the eigenvalues of `M` (Tu et al. 2014, Theorem
1); the upwind SSPRK3 map is circulant with eigenvalues `lambda_k = R(c (e^{-i theta_k} - 1))`, `theta_k = 2 pi k /
n`, `R(z) = 1 + z + z^2 / 2 + z^3 / 6`, derived in the test. Problem: `fv1d.advection.rusanov.pc.ssprk3`, `n = 16`,
`a = 1`, `dt = 0.5 max_stable_dt(ones)` (`c = 0.5`); `X = normal(key(2), (16, 48))`, `Y` its columns stepped once
(vmap). Assertion: `assert_roundoff(d, scale = kappa_2(X) max |lambda|, n_ops = n m)` with `d` the two-sided
nearest-neighbour distance between the computed and the derived sets; measured `d = 1.16e-15`, `kappa_2(X) = 3.98`,
`max |lambda| = 1`, `n m = 768`, tol 3.4e-12. `dmd_continuous_eigenvalues` checked against `log(lambda_k) / dt` on
the same data (same assertion).

(b) OpInf recovers known operators. Law: data generated by a quadratic right-hand side with exact derivatives and a
full-rank data matrix `D = [a, a (x) a compact]` determine the operators uniquely (Peherstorfer and Willcox 2016,
section 3). Known operators: the intrusive Galerkin operators of T1 with `pod_svd` rank 8: `A_int = reduced_linear`
of `nu L` and `H_int = compact_from_tensor(reduced_quadratic(B))`, `B(a, b) = arakawa_jacobian(model.streamfunction(a),
b, h)` (`streamfunction` is a method of the vorticity model). Data: `K = 200` states `normal(key(1), (200, 8))`, derivatives `GalerkinROM.explicit_rhs + implicit_rhs`;
`operator_inference(..., constant=False)`. Assertion: `assert_roundoff(max abs(O - O_int), scale = kappa_2(D) max
abs(O_int), n_ops = K (r + s))`; measured `A` 1.95e-15 (`max |A_int| = 1.53`), `H` 1.40e-15 (`max |H_int| =
7.7e-3`), `kappa_2(D) = 7.55`, `n_ops = 8800`, tol 1.1e-10 (scale 11.5).

### P12-C04 tests/invariants/test_rom_structure.py (invariants)

Law: the Arakawa Jacobian satisfies `sum_l omega_l J_l(psi, omega) = 0` for all `psi, omega` (Arakawa 1966) and is
linear in `omega`, so `<b', J(psi, b)>_W = -<b, J(psi, b')>_W`; with a `W`-orthonormal basis the reduced tensor
obeys `H[i, j, k] = -H[k, j, i]` (and `a^T H(a, a) = 0`, energy-neutral convection). On T1, `pod_svd` rank 8,
`reduced_quadratic(B)`: assertion `assert_roundoff(max abs(H + H.transpose(2, 1, 0)), scale = S, n_ops = n + 40 +
(4 ceil(log2 n) + 8))` with `S = max_{ijk} (sum_l w |phi_il| |B(phi_j, phi_k)_l| + sum_l w |phi_kl| |B(phi_j,
phi_i)_l|)` computed in the test; measured defect 2.7e-18, `S` about 0.069 (one-sided 0.0347), `n_ops = 336`, tol
2.6e-14. Negative control (raises): the plain central Jacobian `J++` (`d_x psi d_y omega - d_y psi d_x omega` with
centred differences) gives 6.7e-3. Second assertion: `a^T H(a, a)` for `a = normal(key(6), (8,))` at round-off with
scale `sum |a_i H_ijk a_j a_k|`, `n_ops = r^3 + 336`. Third: a `GalerkinROM` on the same basis, `explicit_rhs` at
`nu = 0` equals `H(a, a)` from the tensor (round-off, `n_ops = 336 + 4 n r`).

### P12-C05 tests/validation/ml/test_pinn_burgers.py (validation, slow)

Law: the Cole-Hopf transform maps viscous Burgers to the heat equation; the series of section 3.10 is the exact
solution for `u0 = -sin(pi x)` with `u(+-1) = 0` (rule 1, derived in the code under test and checked in the unit
file: initial error 7.7e-13 against `-sin(pi x)` at 256 points with 60 terms, and the PDE residual of the series by
`jax.grad`, both with derived scales). Configuration (fixed): `nu = 0.1 / pi`; `MLP((2, 20, 20, 20, 1), "tanh",
key(0))`; `burgers_pinn_data(key(1), 2000, 100, 100)`; `train_adam` 10000 steps, `lr = 1e-3`; then `refine_bfgs`
`max_steps = 2000`, `rtol = atol = 1e-10`. Error: relative L2 on the grid `x = linspace(-1, 1, 256)`, `t =
linspace(0, 1, 101)` against `burgers_cole_hopf(n_terms = 60)`. Measured: initial 0.882; after Adam 1.90e-3 (the Adam
history is not monotone: 9.8e-2, 2.2e-2, 8.9e-3, 4.9e-3, 5.8e-3, 2.9e-3, 2.7e-3, 2.3e-3, 5.7e-3, 1.9e-3 every 1000
steps); after BFGS (2000 steps, cap reached) 7.74e-5, loss 2.73e-7. Runtime 240 s (Adam) plus 64 s (BFGS) loaded.

The "logged baseline" is a frozen contract value: `E_base = 1.55e-4` (twice the measured 7.74e-5, the factor-2
reproduction rule), recorded at step 0 in docs/decisions/ml.md with the configuration above, the Adam and BFGS
histories and the factor-2 source, and read in the test through the named module constant `PINN_E_BASE`. Assertions: `assert_positive([E_base - err], scale = E_base)`; training effect
`assert_positive([0.01 err_init - err], scale = err_init)` (non-vacuity floor 0.01, recorded in ml.md as a control); `err`, `err_adam`, the final loss and the BFGS step count
are logged to artifacts/test_metrics.jsonl through the helpers. A build value above `E_base` is an amendment with
the measured Adam and BFGS histories (R1), never a re-seed.

### P12-C06 tests/unit/ml/test_equivariance.py (unit)

Laws: sampling commutes with pointwise maps, and a spectral convolution of an input band-limited below `modes <= n /
2` is exact on any grid with `n >= 2 modes` (one Fourier layer is discretization invariant at round-off); FFT,
pointwise maps and circular convolutions commute with cyclic shifts. Network: `FNO1d(1, 16, 8, depth, 1, key(0))`;
input `u(x) = sin(2 pi x) + 0.5 cos(6 pi x + 0.3) + 0.2 sin(14 pi x)` (band 7). `n_ops(n) = W (W + 5 log2 n + 8)`
per layer (`W = 16`; 944 at `n = 128`).

| Assertion | Measured | scale | tol |
| --- | --- | --- | --- |
| depth 1: `f_128[::2]` vs `f_64`, `assert_array_roundoff`, `n_ops(128)` | 8.7e-17 | 0.46 | 4.8e-13 |
| depth 4: `f_256[::2]` vs `f_128`, `n_ops = 4 n_ops(256)` | 2.2e-16 (128 vs 512: 1.4e-16) | 0.34 | 1.6e-12 |
| diagnostic only (not asserted): depth 4, `f_128[::2]` vs `f_64`, logged to test_metrics.jsonl | 5.8e-10 (1.7e-9 relative) | 0.34 | none |
| depth 4, shifts `s in (1, 5, 17)` at `n = 64`: `f(roll(u, s))` vs `roll(f(u), s)`, `n_ops = 4 n_ops(64)` | 5.6e-17, 2.5e-16, 5.6e-17 | 0.34 | 1.4e-12 |
| negative control `positional=True`, shift 5 (raises) | 7.8e-2 | | |
| `FluxClosure.correction` and a `PeriodicConv1d` stack: shift equivariance, `n = 32`, `s in (1, 7)` | build-time check (expected bitwise) | max abs | round-off |
| `MeshGraphNet` (2 message steps, width 16, key 0) on the 32-node ring (edges `i -> i +- 1`, edge features periodic `x_j - x_i`), relabelling `i -> i + s mod 32` | build-time check | max abs | round-off, `n_ops` 2 x MLP ops + degree |

The 64-to-128 difference at depth 4 is aliasing, not round-off: GELU creates harmonics above the 64-point Nyquist
that fold onto the retained modes (it vanishes from `n = 128` on, row 2). It is therefore logged as a diagnostic, not
gated; invariance is gated at round-off by rows 1 (depth 1, 64 to 128) and 2 (depth 4, 128 to 256), Q3.

### P12-C07 tests/validation/ml/test_solver_in_loop.py (validation, slow)

Law (empirical, pre-registered): a closure trained through the differentiable coarse solver reduces the coarse
solver's trajectory error on unseen initial conditions (Um et al. 2020). Configuration (fixed): coarse
`fv1d.burgers.rusanov.pc.ssprk3` at `n = 32`, fine `fv1d.burgers.hll.weno5js.ssprk3` at `n = 128` (ratio 4), `dt_c =
0.25 / 32` (Courant at most 0.22 for `max |u| = 0.86`), `dt_f = dt_c / 4`, both SSPRK3; training ICs
`smooth_periodic_ic(key(10 + i), 128)` for `i = 0..15`, `coarse_trajectories(..., n_steps = 32)` (33 snapshots);
`FluxClosure(16, 5, h = 1 / 32, key(0), out_scale = 0.01)`; `train_solver_in_loop(unroll = 4, stride = 2, n_steps =
2000)` (15 windows per trajectory). Held out: keys `100..107`, 32 coarse steps. Error per IC: `e = ||U - U_ref||_F /
||U_ref - mean(U_ref)||_F` over steps 1..32. Measured: corrected 0.0076 to 0.0167, coarse 0.165 to 0.321, ratio mean
0.050, max 0.087 (horizon 64: mean 0.094, max 0.166). Runtime: data 26 s, training 220 s loaded.

Assertion: per held-out IC `assert_positive([e_base - e_corr], scale = e_base)`. The mean ratio `mean(e_corr /
e_base)` (0.050 measured) and the final training loss (4.4e-6 measured) are logged as metrics, not asserted.

### P12-C08 tests/invariants/test_rollout_stability.py (invariants, slow)

Emulator: the P12-C07 trained `CorrectedStepper` (same configuration, trained in this file by the same call), rolled
out by `integrate` for the fixed horizon `H = 64` coarse steps (`t = 0.5`, twice the training trajectories' length,
16 times the unroll) from the 8 held-out ICs. Assertions per IC and step `n <= H`: (i) every entry finite
(`jnp.isfinite`, exact); (ii) energy band computed in the test, `assert_within_band(E_corr(t_n), ref =
E_ref(t_n), band = abs(E_coarse(t_n) - E_ref(t_n)), band_kind = "proposed")` (factor 1: the emulator's energy is no
worse than the uncorrected coarse solver's), with `E` the fluctuation energy (section 2.2), `E_ref` from the
restricted fine trajectory and `E_coarse` from the uncorrected `SSPRK3` rollout of the same IC; (iii) mass `assert_roundoff(max_n abs(mean(u_n) - mean(u_0)), scale = max abs(u_0), n_ops = H
(ops_per_step + 2 C k + 4) n)` with `C = 16`, `k = 5`. Measured on key 100: `E_corr` 9.069e-3, 9.080e-3, 9.092e-3,
9.046e-3, 8.839e-3 against `E_ref` 9.068e-3, 9.062e-3, 9.037e-3, 8.995e-3, 8.642e-3 at steps 1, 16, 32, 48, 64 (max
deviation 2.2 % of `E_ref(0)`); mass drift 1.4e-15. `E_coarse` was not recorded by the prototype. Negative control
(must fail the band, asserted with `pytest.raises(AssertionError)`): the sign-flipped closure (`CorrectedStepper` with
the trained closure's `conv2` weight and bias negated, so the learned correction is applied with the wrong sign) on
the same ICs. Build-time checks (step 19, before merge): all 8 ICs inside the band at every step, including the
first steps where `E_coarse - E_ref` is smallest, and the sign-flipped control outside it for at least one IC; a
failure of either is an amendment with the measurements (Q5).

## 9. Prototype findings that fixed the design

1. POD of T1 has numerical rank 11 of 64 (exponential singular-value decay of a smooth-in-time trajectory); the
   method of snapshots divides by `sqrt(lambda)`, hence its larger default `rank_tol` and amplified scale (C01).
2. A random square `W`-orthonormal basis reproduces the nonlinear fv1d Burgers FOM to 1.0e-15 over 50 steps (C02a).
3. The discrete Galerkin bound `(1 + sqrt(k)) sqrt(E_r)` holds with ratios 0.06 to 0.15 for the upwind map, whose
   2-norm is exactly 1 (Courant 0.5); it is the bound for the step-map ROM, not for the RK-integrated continuous ROM
   (`R(dt V^T W A V) != V^T W R(dt A) V`), hence `GalerkinStepMap` (C02b).
4. One Fourier layer is exactly resolution independent; four layers alias at `n = 64` (5.8e-10) but not from 128 on;
   a positional grid feature breaks shift equivariance by 7.8e-2 (C06).
5. The reduced Arakawa tensor is skew to 2.7e-18; the plain central Jacobian is not (6.7e-3) (C04). OpInf on exact
   projected derivatives recovers the intrusive operators to 2e-15 (C03).
6. The PINN needs BFGS after Adam to reach 1e-4 (Adam alone stalls near 2e-3 and oscillates) (C05).
7. The flux-form closure conserves mass to 1.4e-15 over 64 steps and cuts the coarse error by a factor 20 (C07, C08).
8. optax is not installed; Adam in eight lines and Optimistix BFGS suffice (decision 5).

## 10. Reference keys

None. No criterion lists a key and no test reads the registry: every expected value is derived in the test (rule 1
without a stored number): full-basis identities, the discrete Galerkin bound, the SSPRK3 circulant eigenvalues, the
intrusive reduced operators, the Arakawa identity, the Cole-Hopf series, shift identities. The learned-model
thresholds are the frozen C05 constant `PINN_E_BASE`, the C07 comparison with the coarse solver and the C08 band
computed in the test (docs/decisions/ml.md), not reference values. No step P; `tests/harness/test_provenance.py` is unchanged; no criterion can be reference-blocked.

## 11. Algorithm references (DOIs checked 2026-11-26)

Each DOI returned `responseCode 1` from `https://doi.org/api/handles/<doi>`, and its Crossref record (DataCite for
arXiv DOIs) shows the cited title and first author:

- Sirovich 1987, Turbulence and the dynamics of coherent structures I, Q. Appl. Math. 45: doi:10.1090/qam/910462;
  Holmes, Lumley, Berkooz and Rowley 2012, Turbulence, Coherent Structures, Dynamical Systems and Symmetry, 2nd ed.:
  doi:10.1017/CBO9780511919701 (POD, method of snapshots).
- Kunisch and Volkwein 2001, Galerkin proper orthogonal decomposition methods for parabolic problems, Numer. Math.
  90: doi:10.1007/s002110100282 (POD-Galerkin error by discarded energy).
- Schmid 2010, Dynamic mode decomposition of numerical and experimental data, J. Fluid Mech. 656:
  doi:10.1017/S0022112010001217; Tu, Rowley, Luchtenburg, Brunton and Kutz 2014, On dynamic mode decomposition:
  theory and applications, J. Comput. Dyn. 1: doi:10.3934/jcd.2014.1.391 (exact DMD); Askham and Kutz 2018,
  Variable projection methods for an optimized dynamic mode decomposition, SIAM J. Appl. Dyn. Syst. 17:
  doi:10.1137/M1124176.
- Peherstorfer and Willcox 2016, Data-driven operator inference for nonintrusive projection-based model reduction,
  Comput. Methods Appl. Mech. Eng. 306: doi:10.1016/j.cma.2016.03.025.
- Arakawa 1966, Computational design for long-term numerical integration of the equations of fluid motion, J.
  Comput. Phys. 1: doi:10.1016/0021-9991(66)90015-5.
- Lee and Carlberg 2020, Model reduction of dynamical systems on nonlinear manifolds using deep convolutional
  autoencoders, J. Comput. Phys. 404: doi:10.1016/j.jcp.2019.108973.
- Raissi, Perdikaris and Karniadakis 2019, Physics-informed neural networks, J. Comput. Phys. 378:
  doi:10.1016/j.jcp.2018.10.045; Hopf 1950, Commun. Pure Appl. Math. 3: doi:10.1002/cpa.3160030302; Cole 1951, Q.
  Appl. Math. 9: doi:10.1090/qam/42889.
- Li et al. 2020, Fourier neural operator for parametric partial differential equations:
  doi:10.48550/arXiv.2010.08895; Hendrycks and Gimpel 2016, GELUs: doi:10.48550/arXiv.1606.08415.
- Lu, Jin, Pang, Zhang and Karniadakis 2021, Learning nonlinear operators via DeepONet, Nat. Mach. Intell. 3:
  doi:10.1038/s42256-021-00302-5.
- Pfaff, Fortunato, Sanchez-Gonzalez and Battaglia 2020, Learning mesh-based simulation with graph networks:
  doi:10.48550/arXiv.2010.03409.
- Um, Brand, Fei, Holl and Thuerey 2020, Solver-in-the-loop: doi:10.48550/arXiv.2007.00016; Kochkov et al. 2021,
  Machine learning-accelerated computational fluid dynamics, PNAS 118: doi:10.1073/pnas.2101784118 (learned flux
  closures).
- Kingma and Ba 2014, Adam: doi:10.48550/arXiv.1412.6980. Inherited: Shu and Osher 1988 (SSPRK3):
  doi:10.1016/0021-9991(88)90177-5; Higham 2002: doi:10.1137/1.9780898718027.

GPL: no code from PyDMD (MIT, not read either), neuraloperator, DeepXDE (LGPL), PhiFlow or any GPL/LGPL project is
read or copied; every method is implemented from the papers above. Equinox, Optimistix and JAX are the only
libraries used.

## 12. Interface proposals and dependencies

Core interfaces: none changed. New finals only (section 1 decision 2); `CorrectedStepper` implements
`AbstractTimeStepper` (no row needed; the hierarchy test covers it); `GalerkinROM` implements `AbstractModel` with
its row (step 6). Dependencies: none added or installed. optax is in the locked `ml` extra but not installed; Adam is
implemented in `ml.optim` and BFGS comes from Optimistix (Q1). New decision record docs/decisions/ml.md (step 0):
the frozen C05 baseline `PINN_E_BASE` (configuration, Adam and BFGS histories, factor-2 source), the C08 band
`abs(E_coarse - E_ref)` and its sign-flipped control, the non-vacuity floors recorded as controls (C02b ratio 0.03,
C05 factor 0.01), the C06 depth-4 aliasing diagnostic, the discrete Galerkin bound derivation, and the
no-optax ruling.

## 13. Merge coordination

| Shared file | Phase 12 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | step 6 appends one line `ROM_ROW,` and its import at the sorted position | append-only, conductor merges serially, fast tier after the merge |
| tests/ad/test_taylor.py, tests/ad/test_dot_product.py | none (the row enters the sweeps; outside `FAST_KEYS` it is slow by default, Phase 11 amendment 12) | step 6 runs both with `-k rom.galerkin` before merge |
| tests/invariants/test_generated_invariants.py, tests/unit/registry/* | none (the row claims no invariant; family-scoped counts unaffected) | |
| src/cfdlab/testing/*, time/*, fv/*, incompressible/*, adjoint/* | none (imported read-only) | owners: Phases 00, 02, 03, 05, 11 |
| docs/decisions/index.md | `ml` and `phase12-contract-amendments` appended to the toctree (step 0) | append-only |
| docs/decisions/ml.md (new), docs/decisions/phase12-contract-amendments.md (new) | step 0 | conductor |
| NOTICE, docs/api/index.md, `cfdlab/rom/__init__.py`, `cfdlab/ml/__init__.py`, PROGRESS.md | references and exports returned by workers | conductor only |
| pyproject.toml, uv.lock, scripts/vast/queue.txt | none | no dependency, no gpu criterion |

## 14. Build order

One module (plus its unit tests) or one gate test per worker step; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `12/<module>: ... | tests: <n> passed | evidence: <magnitudes>`; workers
never edit package `__init__` files, NOTICE, docs/api/index.md, PROGRESS.md, phase_gates*.json, tolerances.py,
goldens or the amendments file. Every new test file states its measured runtime; a fast part above 60 s or a case
above 10 s is marked slow by measurement (Phase 11 amendment 1 ruling), never shrunk.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: docs/decisions/ml.md, stub phase12-contract-amendments.md, both in the index toctree; `pytest tests/harness/test_docs_build.py -q` | contract OK |
| 1 | rom/pod.py with tests/unit/rom/test_pod.py (the P12-C01 gate file: checklist plus section 8 C01) | 0 |
| 2 | ml/optim.py, tests/unit/ml/test_optim.py (Adam against a hand-computed two-step update; Rosenbrock BFGS) | 0 |
| 3 | rom/dmd.py, tests/unit/rom/test_dmd.py (optimized DMD on noise-free data equals exact DMD's continuous eigenvalues to the LM tolerance: build-time check) | 0 |
| 4 | rom/opinf.py, tests/unit/rom/test_opinf.py | 0 |
| 5 | ml/layers.py, tests/unit/ml/test_layers.py | 0 |
| 6 | rom/galerkin.py, `ROM_ROW` line in registry/entries.py, tests/unit/rom/test_galerkin.py; runs the P11-C01 files with `-k rom.galerkin` | 1 |
| 7 | ml/fno.py, tests/unit/ml/test_fno.py | 5 |
| 8 | ml/pinn.py, tests/unit/ml/test_pinn.py (Cole-Hopf initial error and PDE residual) | 2, 5 |
| 9 | ml/closures.py, tests/unit/ml/test_closures.py (zero-sum correction, Taylor test of the loss, 16 cells) | 2, 5 |
| 10 | ml/deeponet.py, tests/unit/ml/test_deeponet.py | 2, 5 |
| 11 | ml/meshgraphnet.py, tests/unit/ml/test_meshgraphnet.py | 5 |
| 12 | rom/autoencoder.py, tests/unit/rom/test_autoencoder.py | 2, 5 |
| 13 | (tests only) tests/verification/rom/test_pod_galerkin.py (P12-C02) | 6 |
| 14 | (tests only) tests/verification/rom/test_dmd_opinf.py (P12-C03) | 3, 4, 6 |
| 15 | (tests only) tests/invariants/test_rom_structure.py (P12-C04) | 6 |
| 16 | (tests only) tests/validation/ml/test_pinn_burgers.py (P12-C05) | 8 |
| 17 | (tests only) tests/unit/ml/test_equivariance.py (P12-C06) | 7, 9, 11 |
| 18 | (tests only) tests/validation/ml/test_solver_in_loop.py (P12-C07) | 9 |
| 19 | (tests only) tests/invariants/test_rollout_stability.py (P12-C08) | 9 |

Waves (at most 3 workers, no shared file inside a wave, every dependency in an earlier wave): A = {1, 2, 3}; B =
{4, 5, 6}; C = {7, 8, 9}; D = {10, 11, 12}; E = {13, 14, 16}; F = {15, 17, 18}; G = {19}. The three training
tests (16, 18, 19) are in different waves, so at most one long training runs at a time on the loaded laptop. Step 6
is the only writer of entries.py in this phase. Commit-level invariant: the fast tier stays green after every merge
(the row lands with its class; gate tests land after the modules they import). Then the reviewer pass, `gate.py
--check 12`, the verifier and `gate.py --mark 12`.

## 15. How the phase closes

- `gate.py --check 12` must show P12-C01 to P12-C08 passing on CPU; `--check` applies no marker filter, so the slow
  training tests (C05, C07, C08) run in the gate (about 5 minutes each, loaded).
- No reference key, so nothing can be reference-blocked; `gate.py --mark 12` sets `passed` after the verifier's PASS.
  No block of kind `other` is planned.
- No gpu, openfoam or pending criterion; nothing is queued.
- The new reverse row stays in the P11-C01 sweeps for every later phase.

## 16. Risks and open questions (recommended rulings)

Risks:

1. R1, reproducibility of training. C05, C07 and C08 thresholds come from one prototype run; the build trains with
   `lax.scan` loops (prototype: Python loops of a jitted step), so rounding differs and a nonconvex optimizer can
   land elsewhere. Mitigation: factor-2 thresholds, fixed keys and step counts; a miss is an amendment with the
   measured histories (loss and error every 1000 steps), never a re-seed or more steps.
2. R2, the row's smoke case builds a POD basis from a FOM run (one extra compile). If above 10 s it is recorded in the
   amendments file; the P11-C01 sweeps already treat unknown rows as slow.
3. R3, the new reverse row in the P11-C01 sweeps: the generic objective may miss the start condition on the ladder
   (Phase 11 Q2). Step 6 runs both sweeps; a failure is a Phase 11 amendment proposal with measurements.
4. R4, machine load: every runtime here is a loaded-laptop magnitude; slow marks are decided at the idle re-time.
5. R5, `pod_snapshots` accuracy is limited by `lambda_1 / lambda_r`; the default `rank_tol = 1e-10` and the
   amplified scale keep the assertion derived (section 8 C01).

Open questions (recommended ruling first):

- Q1. optax. Recommended: do not install the `ml` extra; `ml.optim` (Adam) plus Optimistix BFGS cover every
  criterion. Installing it changes init.sh and the CI sync for every agent's environment, a human decision; an
  amendment could then swap the optimizer behind the same `train_adam` signature.
- Q2. Meaning of "logged baseline" (C05). Ruled (review 1): a frozen value `E_base = 2 x 7.74e-5 = 1.55e-4`,
  recorded at step 0 in docs/decisions/ml.md (configuration, histories, factor-2 source) and read through the
  constant `PINN_E_BASE`; the measured error is logged.
- Q3. "FNO discretization invariance 64 to 128". Ruled (review 1): round-off equality for one layer at 64 to 128
  and for four layers from 128 to 256 gate the criterion; the four-layer 64-to-128 difference (GELU aliasing, 1.7e-9
  relative) is a logged diagnostic only.
- Q4. Inventory without criteria (optimized DMD, DeepONet, MeshGraphNet, convolutional autoencoder). Recommended:
  implement with unit tests only (steps 3, 10, 11, 12; MeshGraphNet also in C06). Alternative: tag `# PHASE2:`.
- Q5. C08 horizon and band. Ruled (review 1): `H = 64` (twice the training length); band computed in the test,
  `abs(E_coarse(t_n) - E_ref(t_n))` (factor 1); the sign-flipped closure as the negative control that must fail it. A
  longer horizon needs a new measurement.
- Q6. One row with `invariants = frozenset()`. Recommended: accept (decision 1); claiming `conservation` would be
  vacuous (identically zero mean vorticity of zero-mean modes) and `energy_budget` would need a reduced budget
  definition that no CATALOG check supports.

Build-time checks (claims not prototyped, measured by the named step before merge, recorded in
docs/decisions/phase12-contract-amendments.md; a failure is an amendment, not a retry):

| Claim | Step |
| --- | --- |
| `pod_snapshots` orthonormality within its amplified scale on T1 (C01) | 1 |
| optimized DMD equals exact DMD's continuous eigenvalues on noise-free data | 3 |
| row smoke-case runtime; P11-C01 Taylor and dot-product cases of `rom.galerkin.vorticity2d` | 6 |
| `FluxClosure` and `MeshGraphNet` shift equivariance at round-off (C06) | 17 |
| all 8 held-out ICs inside the C08 band `abs(E_coarse - E_ref)` at every step; sign-flipped closure leaves it | 19 |
| idle runtimes and slow marks of every new test file | each step |

## 17. Rulings of contract review 1 (verifier and conductor, 2026-11-26)

The single verifier pass (on 53fe2f6) found 3 gaps, closed in revision 2; under the faster-path ruling no further
review follows and the build starts.

1. P12-C07: the post-measurement threshold 0.10 on the mean error ratio is dropped; the per-IC assertion `e_corr <
   e_base` stays and the mean ratio (0.050 measured) is a logged metric.
2. P12-C08: the 10 % band is replaced by the band computed in the test, `abs(E_coarse(t_n) - E_ref(t_n))` (factor 1:
   no worse than the uncorrected solver); the negative control is the sign-flipped closure, which must fail it.
3. P12-C06: the four-layer 64-to-128 row is a logged diagnostic; rows 1 and 2 gate invariance at round-off.

Accepted: the C05 baseline `E_base = 2 x 7.74e-5` as a frozen value recorded at step 0 in docs/decisions/ml.md
(configuration, histories, factor-2 source) and read through the named constant `PINN_E_BASE`; the non-vacuity floors
(C02b ratio 0.03, C05 factor 0.01) recorded in ml.md as controls. Minor: `streamfunction` is the vorticity model's
method (`model.streamfunction`).
