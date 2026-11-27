# Phase 06: spectral and spectral element methods

Contract for criteria P06-C01 to P06-C09 (`phase_gates.json`, phase `06`, depends on `02`) and
KICKOFF_FULL.md Appendix F row 06. Status: revision 3, awaiting CONTRACT-OK. Revision 3 closes contract review 2 (2 gaps: the step 7
rollout test runs on a test-local toy model, so step 7 has no Phase 03 dependency; the entries.py splat
precondition, sorted import line and per-family row counts of section 14). P06-C09 has `env = "gpu"`
and stays pending (queued for Vast.ai); every other criterion is CPU.

Revision 2 closes contract review 1 (10 gaps), after merging main (the seed-test sets `VERIFIED_KEYS`,
`ADDED_KEYS` and `SPLIT_KEYS`, the gate.py split-key rule, the accepted Phase 03 and Phase 05 contracts):
(1) the five final models, cases, entries.py rows and their unit tests are one step (step 10, section
15); (2) AD modes go through Phase 03's `cfdlab.registry.admodes.require_ad_mode(entry, mode) -> Case`
(sections 3.9, 6) and `cfdlab.spectral.ad` keeps only the rollout objective; (3) the shared
test_steady_state.py gets the Phase 06 function `test_steady_state_spectral[entry]` (section 8 P06-C05);
(4) step P bookkeeping and the `hiocfd_tgv1600` split (section 11); (5) a deps.md entry for exponax
with measured lockfile and sync impact (section 13); (6) the amendments stub and toctree (step 0);
(7) measured runtime of the generated invariant cases and the stop-and-amend rule (section 4);
(8) the merge table (section 14); (9) scale and `n_ops` for every remaining round-off assertion (section
9); (10) integer pile-up bands (section 8 P06-C03).

## 1. Scope and summary

Phase 06 builds Fourier pseudo-spectral solvers in 1D, 2D and 3D with 2/3 and 3/2 dealiasing,
Chebyshev collocation and Shen-Galerkin solvers, a Fourier-Chebyshev channel with an Orr-Sommerfeld
eigen solver, and a Gauss-Lobatto-Legendre (GLL) spectral element method in 1D and 2D:

- `cfdlab.spectral.fourier`: periodic `FourierGrid`, wavenumbers, spectral derivatives, Parseval
  weights, Fourier Helmholtz solve, a Field-level `FourierDerivative` operator;
- `cfdlab.spectral.dealias`: `Dealiasing` (rules `none`, `two_thirds`, `three_halves`);
- `cfdlab.spectral.chebyshev`: Chebyshev differentiation matrices on the Phase 01 `ChebyshevGrid`,
  DCT-I value/coefficient transforms, a Dirichlet collocation problem, `ChebyshevDerivative`;
- `cfdlab.spectral.shen`: Shen's Chebyshev-Galerkin Dirichlet basis `phi_k = T_k - T_{k+2}`;
- `cfdlab.spectral.models1d`: `Burgers1D`, `KuramotoSivashinsky1D` (conservative form);
- `cfdlab.spectral.ns2d`: `VorticityNS2D`, `KolmogorovFlow2D` and their energy and enstrophy
  observables;
- `cfdlab.spectral.ns3d`: `RotationalNS3D` (rotational form, Leray projection), energy, helicity
  and dissipation observables, Taylor-Green initial state;
- `cfdlab.spectral.channel`: `FourierChebyshevGrid`, `PoiseuilleChannel`;
- `cfdlab.spectral.orr_sommerfeld`: Orr-Sommerfeld operator, eigenvalues, critical point search;
- `cfdlab.spectral.ad`: the rollout objective used by the AD tests (the mode check is Phase 03's
  `cfdlab.registry.admodes.require_ad_mode`);
- `cfdlab.spectral.cases`: smoke cases and the five Phase 06 `SolverEntry` rows;
- `cfdlab.sem.gll`, `cfdlab.sem.mesh`, `cfdlab.sem.poisson`: GLL rule, `SEMMesh`, `SEMPoisson`.

Decisions that shape everything else:

1. Spectral model states are unnormalized `jnp.fft.rfftn` coefficients (complex), not physical
   values, so the Phase 02 ETD steppers apply: `implicit_rhs(s) = L s` with a diagonal `L`
   (`DiagonalLinearOperator`, Phase 02) in that basis. Consequence (section 7): the CATALOG checks
   `translation` and `free_stream` act on state arrays by `jnp.roll` and by component means, which
   are not physical shifts or uniform states of a coefficient array, so no Phase 06 row claims them.
2. Every dealiased product is computed as an exact Galerkin truncation: the 2/3 rule zeroes
   `|k_d| > K_d` on inputs and output, and the 3/2 rule pads to `M_d = 3 N_d / 2`. Measured: both
   equal the exact truncated convolution to at most 0.0051 of the round-off tolerance on integer
   spectra whose direct convolution is exact in float64 (section 10, item 3).
3. Conservation "to time-integrator error" (P06-C04) is tested two ways: the semi-discrete rates
   `dE/dt`, `dZ/dt` (2D) and `dE/dt`, `dH/dt` (3D) are round-off, and the fully discrete drift of
   SSPRK3 (Phase 02) converges at the stepper order 3. RK4 is not used for the drift fit: its
   quadratic-invariant drift is superconvergent (measured order 5 for enstrophy) and the 2D energy
   drift falls below the round-off floor within two levels (section 10, item 4).
4. P06-C06 runs the same algorithm as the oracle (ETDRK4, contour of 16 points of radius 1, 2/3 rule
   with the same cutoff) so the agreement is a round-off assertion. Measured: KS and Burgers over
   100 steps agree to 2.4e-14 and 1.9e-14 (0.0008 of tolerance), while an ETDRK2 oracle differs by
   3.7e-4 and 2.0e-5 (8e5 to 1.3e7 tolerances). Exponax 0.2.1 is MIT licensed (read from its
   `LICENSE.txt`), so it is imported in-process as a test oracle; it is not a GPL code, so
   `gpl_oracles` stays empty.
5. Reference keys: `orszag1971_re_c` (P06-C07) and `hiocfd_tgv1600` (P06-C09) are tabulated
   values, route human standing rule 2. Every other expected value is derived in the test (exact
   polynomial or band-limited data, closed-form MMS, `sum_i w_i P_N(x_i)^2 = 2/N`, the Kolmogorov
   laminar state, the Poiseuille parabola) and needs no registry key.
6. Five `SolverEntry` rows are registered (section 4); each claims at least one non-vacuous CATALOG
   invariant, measured on its smoke case. Chebyshev, Shen, channel, Orr-Sommerfeld and SEM components
   are solvers without a time-dependent model and get no registry row, as in Phase 02.
7. No core interface change. One dependency change for the conductor (step 0, ruled Q1):
   `exponax==0.2.1` (already in `uv.lock` through the `oracle` extra) joins the `dev` dependency group
   so that `uv sync --frozen` and `gate.py --check 06` see it; measured lockfile and sync impact in
   section 13.

## 2. Conventions

### 2.1 Inherited (docs/design/phase-01.md and phase-02.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as a `ClassVar`;
no `from __future__ import annotations` in modules that implement abstract classes; static floats
coerced with `float()`; `eqx.tree_at` for updates; dtype-generic library code; `eqx.filter_jit` only at
public API boundaries; module docstrings state discretization, design order, AD modes, invariants and
limitations; in-library imports use full module paths; workers never edit package `__init__.py`,
NOTICE, docs/api/index.md or PROGRESS.md. States are PyTrees of arrays (Phase 02 section 2.2).
ValueError policy (Phase 02 section 2.2): value-range checks only, one `test_invalid_config_raises`
case per rule, `pytest.raises(ValueError, match=<field>)`.

### 2.2 New in Phase 06

- Spectral layout. Physical arrays of shape `(N_0, ..., N_{d-1})` (vector fields add a leading
  component axis of length `d`). Axes `0..d-2` use `fftfreq` order, the last axis `rfftfreq` order;
  `k_j = 2 pi n_j / L_j`. Coefficients are `jnp.fft.rfftn` with the default (unnormalized) norm,
  matching Exponax. The domain mean of a scalar is `s[0, ..., 0].real / prod(N)`.
- Nyquist rule (Trefethen 2000, ch. 3): odd derivative orders zero the Nyquist entry of their axis;
  even orders keep it. Linear symbols of the models (`-nu k^2`, `psi1 k^2 - psi2 k^4`) keep it.
- Half-spectrum weights `w = 2` on the last axis except `w = 1` at index 0 and at the Nyquist index
  (`N` even). Parseval: `mean(u^2) = sum(w |u_hat|^2) / prod(N)^2`.
- Every physical grid in `cfdlab.spectral` has even `N_d >= 4`; `three_halves` needs `N_d % 4 == 0`.
- Domain-averaged observables (units `"1"`): `E = 0.5 mean(|u|^2)`, `Z = 0.5 mean(omega^2)`,
  `H = mean(u . omega)`, `eps = nu mean(|omega|^2)`.
- Setup-time NumPy. Differentiation matrices, GLL nodes and weights and Shen matrices are computed in
  float64 NumPy from static configuration and cast to the default float with `jnp.asarray`, as
  `ChebyshevGrid` does in Phase 01. Smoke-case random initial fields use an explicit
  `numpy.random.default_rng(seed)` at construction (no global RNG, nothing traced).
- ValueError rules (each one case of `test_invalid_config_raises` in the module's unit file):

  | Object | ValueError rules |
  | --- | --- |
  | `FourierGrid` | `ndim` not in 1..3; length of `lower`/`upper` differs from `ndim`; any `N_d` odd or `< 4`; `upper_d <= lower_d`; non-finite bound |
  | `FourierDerivative`, `fourier_derivative` | `axis >= ndim`; any derivative order `< 0`; `len(orders) != ndim` |
  | `Dealiasing` | `kmax` given with a rule other than `two_thirds`; `kmax < 1`; `rule == "three_halves"` on a grid with `N_d % 4 != 0` (raised by `mask`/`product`); `two_thirds` with `3 kmax + 1 > N_d` on some axis (aliasing would reach kept modes) |
  | `chebyshev_differentiation_matrix` | `order` not in 1..4; `axis >= grid.ndim` |
  | `ChebyshevDirichletProblem` | `grid.ndim != 1`; `sigma < 0` |
  | `ShenDirichletBasis` | `n < 4` |
  | `Burgers1D`, `KuramotoSivashinsky1D` | `grid.ndim != 1`; `nu < 0` (Burgers) |
  | `VorticityNS2D`, `KolmogorovFlow2D` | `grid.ndim != 2`; `nu < 0`; Kolmogorov `nu <= 0`, `kf < 1`, `kf > kmax` of the dealiasing mask |
  | `RotationalNS3D` | `grid.ndim != 3`; `nu < 0` |
  | `FourierChebyshevGrid` | `nx` odd or `< 4`; `ny < 2`; `length_x <= 0` |
  | `PoiseuilleChannel` | `nu <= 0` |
  | `orr_sommerfeld_operator` | `n < 8`; `alpha <= 0`; `re <= 0` |
  | `critical_point` | bracket or bounds not increasing; no sign change of the growth rate over `re_bracket` |
  | `gll_nodes_weights`, `gll_differentiation_matrix` | `p < 1` |
  | `SEMMesh` | `ndim` not in 1..2; any element count `< 1`; `order < 1`; `upper_d <= lower_d` |
  | `SEMPoisson` | `sigma < 0` |

## 3. Modules and typed public signatures

Python blocks are signatures only (`...` bodies). Every final class is marked with the abstract class
it implements; classes marked "plain" implement none.

### 3.1 `spectral/fourier.py`

```python
class FourierGrid(AbstractGrid):  # final
    shape: tuple[int, ...] = eqx.field(static=True)  # N_d, even, >= 4
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)  # period L_d = upper_d - lower_d
    halo: int = eqx.field(static=True)  # always 0
    ndim: int = eqx.field(static=True)

    def __init__(
        self, shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]
    ) -> None: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "node" only: lower + j L / N, j < N
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # "node" only: prod_d L_d / N_d
    def lengths(self) -> tuple[float, ...]: ...
    def spectral_shape(self) -> tuple[int, ...]: ...  # (N_0, ..., N_{d-1} // 2 + 1)


def wavenumbers(grid: FourierGrid, dtype: Any = None) -> tuple[Float[Array, "..."], ...]: ...  # broadcastable k_d
def nyquist_free_mask(grid: FourierGrid) -> Bool[Array, "..."]: ...  # |n_d| <= N_d / 2 - 1 on every axis
def half_spectrum_weights(grid: FourierGrid, dtype: Any = None) -> Float[Array, "..."]: ...  # w of section 2.2
def to_spectral(u: Float[Array, "*shape"], grid: FourierGrid) -> Complex[Array, "*spec"]: ...  # rfftn
def to_physical(s: Complex[Array, "*spec"], grid: FourierGrid) -> Float[Array, "*shape"]: ...  # irfftn(s, s=shape)
def fourier_derivative(
    s: Complex[Array, "*spec"], grid: FourierGrid, orders: tuple[int, ...]
) -> Complex[Array, "*spec"]: ...
def parseval_mean_square(
    s: Complex[Array, "*spec"], grid: FourierGrid
) -> Float[Array, ""]: ...  # sum(w |s|^2) / prod(N)^2
def helmholtz_solve(
    f: Float[Array, "*shape"], grid: FourierGrid, sigma: float
) -> Float[Array, "*shape"]: ...  # -Lap u + sigma u = f, sigma > 0


class FourierDerivative(AbstractOperator):  # final; d^m/dx_axis^m of every component of a "node" Field on a FourierGrid
    grid: FourierGrid
    axis: int = eqx.field(static=True)
    derivative_order: int = eqx.field(static=True)
    order: int | None = eqx.field(static=True, init=False, default=None)  # spectral: no algebraic order
    stencil_width: int | None = eqx.field(static=True, init=False, default=None)  # global stencil

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field: ...
```

`fourier_derivative` multiplies by `prod_d (i k_d)^{m_d}` and zeroes the Nyquist entry of every axis
with odd `m_d`. `helmholtz_solve` divides by `|k|^2 + sigma` (Canuto et al. 2006, section 2.1).

### 3.2 `spectral/dealias.py`

```python
class Dealiasing(eqx.Module):  # final, plain
    rule: Literal["none", "two_thirds", "three_halves"] = eqx.field(static=True)
    kmax: int | None = eqx.field(static=True, default=None)  # two_thirds cutoff K; default floor((N_d - 1) / 3)

    def mask(self, grid: FourierGrid) -> Bool[Array, "*spec"]: ...  # kept modes of inputs and output
    def cutoff(self, grid: FourierGrid) -> tuple[int, ...]: ...  # K_d per axis (N_d/2 - 1 for none and three_halves)
    def product(
        self, a: Complex[Array, "*spec"], b: Complex[Array, "*spec"], grid: FourierGrid
    ) -> Complex[Array, "*spec"]: ...
    def to_physical_pair(
        self, a: Complex[Array, "*spec"], grid: FourierGrid
    ) -> Float[Array, "*phys"]: ...  # masked inverse on N (none, two_thirds) or M = 3N/2 (three_halves) points
    def from_physical_product(self, c: Float[Array, "*phys"], grid: FourierGrid) -> Complex[Array, "*spec"]: ...
```

Rules (Orszag 1971 J. Atmos. Sci.; Patterson and Orszag 1971; Canuto et al. 2006, section 3.4):

- `none`: inputs masked to `nyquist_free_mask`, product on `N` points, output masked the same way.
- `two_thirds`: inputs and output masked to `|n_d| <= K_d`; product on `N` points. With
  `3 K_d + 1 <= N_d` aliases of the products of kept modes land only on discarded modes.
- `three_halves`: Nyquist-free inputs zero-padded to `M_d = 3 N_d / 2` and scaled by `prod(M)/prod(N)`,
  product on `M` points, `rfftn`, truncated to `|n_d| <= N_d/2 - 1`, scaled by `prod(N)/prod(M)`.

`to_physical_pair` and `from_physical_product` expose the two halves so models can form several
products (for example `u * w_x + v * w_y`) with one forward transform.

### 3.3 `spectral/chebyshev.py`

```python
def chebyshev_differentiation_matrix(grid: ChebyshevGrid, axis: int = 0, order: int = 1) -> Float[Array, "n1 n1"]: ...
def chebyshev_coefficients(
    values: Float[Array, " n1"],
) -> Float[Array, " n1"]: ...  # values at ascending GL nodes -> a_k
def chebyshev_values(coefficients: Float[Array, " n1"]) -> Float[Array, " n1"]: ...  # inverse transform


class ChebyshevDerivative(AbstractOperator):  # final; "node" Fields on a ChebyshevGrid, along one axis
    grid: ChebyshevGrid
    axis: int = eqx.field(static=True)
    derivative_order: int = eqx.field(static=True)
    order: int | None = eqx.field(static=True, init=False, default=None)
    stencil_width: int | None = eqx.field(static=True, init=False, default=None)

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field: ...


class ChebyshevDirichletProblem(eqx.Module):  # final, plain; u'' - sigma u = f on interior nodes, u(ends) = (g0, g1)
    grid: ChebyshevGrid
    sigma: float = eqx.field(static=True, default=0.0)

    def operator(self, dtype: Any) -> lx.MatrixLinearOperator: ...  # interior rows and columns of D^2 - sigma I
    def solve(
        self, f: Float[Array, " n1"], solver: AbstractLinearSolver, boundary: tuple[float, float] = (0.0, 0.0)
    ) -> Float[Array, " n1"]: ...
```

`D` is the Gauss-Lobatto collocation matrix in the ascending sine-form node order of `ChebyshevGrid`:
`D_ij = (c_i / c_j) (-1)^{i+j} / (x_i - x_j)` with `c_0 = c_N = 2`, `c_j = 1` otherwise, differences
from the trigonometric identity `x_i - x_j = 2 cos(pi (i + j - N) / (2N)) sin(pi (i - j) / (2N))`
(Baltensperger and Trummer 2003), diagonal by the negative-sum rule (Weideman and Reddy 2000),
scaled by `2 / (upper - lower)`; `order = m` returns `D^m` (matrix power). The transforms are DCT-I
through one `rfft` of the even extension of length `2N` (the ascending nodes are `-cos(pi j / N)`,
so the values are reversed first), `a_0` and `a_N` halved.

### 3.4 `spectral/shen.py`

```python
class ShenDirichletBasis(eqx.Module):  # final, plain; phi_k = T_k - T_{k+2}, k = 0..n-2
    n: int = eqx.field(static=True)

    def stiffness(self, dtype: Any = None) -> Float[Array, "m m"]: ...  # a_kj = -(phi_j'', phi_k)_w
    def mass(self, dtype: Any = None) -> Float[Array, "m m"]: ...  # b_kj = (phi_j, phi_k)_w
    def load(self, f_values: Float[Array, " n1"]) -> Float[Array, " m"]: ...  # (I_N f, phi_k)_w
    def to_chebyshev(self, u_hat: Float[Array, " m"]) -> Float[Array, " n1"]: ...
    def solve(
        self, f_values: Float[Array, " n1"], solver: AbstractLinearSolver, sigma: float = 0.0
    ) -> Float[Array, " n1"]: ...
```

Closed forms (Shen 1995, Lemma 2.1; weight `w = (1 - x^2)^{-1/2}`): `a_kk = 2 pi (k+1)(k+2)`,
`a_kj = 4 pi (k+1)` for `j > k`, `j - k` even, else 0; `b_kk = (pi/2)(c_k + 1)`, `b_{k,k+-2} = -pi/2`,
`c_0 = 2`, `c_k = 1` otherwise; `load_k = (pi/2)(c_k f_k - f_{k+2})` from the Chebyshev coefficients
`f_k` of the GL interpolant. `solve` returns the GL-node values of `u` for `u'' - sigma u = f`,
`u(+-1) = 0`, from `(-A - sigma B) u_hat = load`. The closed forms are checked against
Gauss-Chebyshev quadrature (exact for these polynomials) in the unit test.

### 3.5 `spectral/models1d.py`

```python
class Burgers1D(AbstractModel[Complex[Array, " m"]]):  # final; u_t + b (u^2/2)_x = nu u_xx
    metadata: ClassVar[SolverMetadata]  # key "spectral.burgers1d"
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)
    b: float = eqx.field(static=True, default=1.0)

    def linear_part(self) -> DiagonalLinearOperator: ...  # -nu k^2, complex dtype as measured
    def explicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]: ...
    def implicit_rhs(self, s: Complex[Array, " m"], t: ScalarLike, params: Params) -> Complex[Array, " m"]: ...
    def max_stable_dt(self, s: Complex[Array, " m"], params: Params) -> Scalar: ...  # 1.0 / (max|u| k_max) (advective)
    def conserved_totals(self, s: Complex[Array, " m"]) -> Float[Array, " 1"]: ...  # [mean u]
    def ops_per_step(self) -> int: ...  # 4 ceil(log2 N) + 10


class KuramotoSivashinsky1D(
    AbstractModel[Complex[Array, " m"]]
):  # final; u_t + b (u^2/2)_x + psi1 u_xx + psi2 u_xxxx = 0
    metadata: ClassVar[SolverMetadata]  # key "spectral.ks1d"
    grid: FourierGrid
    dealias: Dealiasing
    b: float = eqx.field(static=True, default=1.0)
    psi1: float = eqx.field(static=True, default=1.0)
    psi2: float = eqx.field(static=True, default=1.0)
    # linear_part, explicit_rhs, implicit_rhs, max_stable_dt, conserved_totals, ops_per_step as Burgers1D;
    # linear symbol psi1 k^2 - psi2 k^4; max_stable_dt = 2 / max|psi1 k^2 - psi2 k^4| (linear forward-Euler bound)


def conservative_convection(
    s: Complex[Array, " m"], grid: FourierGrid, dealias: Dealiasing, b: float
) -> Complex[Array, " m"]: ...
```

`explicit_rhs = -(b/2) (i k) product(s, s)` (Nyquist zeroed by the odd derivative); `implicit_rhs = L s`
with `L` the linear symbol, so `cfdlab.time.exponential.check_linear_part` holds. Both models share
`conservative_convection` (composition, no inheritance).

### 3.6 `spectral/ns2d.py`

```python
class VorticityNS2D(AbstractModel[Complex[Array, "nx my"]]):  # final; w_t + u . grad w = nu Lap w
    metadata: ClassVar[SolverMetadata]  # key "spectral.ins2d.vorticity"
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)

    def linear_part(self) -> DiagonalLinearOperator: ...  # -nu |k|^2
    def streamfunction(
        self, s: Complex[Array, "nx my"]
    ) -> Complex[Array, "nx my"]: ...  # psi_hat = w_hat / |k|^2, psi_hat_0 = 0
    def velocity(self, s: Complex[Array, "nx my"]) -> Float[Array, "2 nx ny"]: ...  # u = psi_y, v = -psi_x

    # explicit_rhs, implicit_rhs, conserved_totals (empty), ops_per_step = 10 ceil(log2 N) + 20;
    # max_stable_dt = 1 / (max|u| kmax_x + max|v| kmax_y) (advective bound)


class KolmogorovFlow2D(AbstractModel[Complex[Array, "nx my"]]):  # final; adds the forcing curl f, f_x = chi sin(kf y)
    metadata: ClassVar[SolverMetadata]  # key "spectral.ins2d.kolmogorov"
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)
    chi: float = eqx.field(static=True, default=1.0)
    kf: int = eqx.field(static=True, default=4)

    def forcing(self, dtype: Any = None) -> Complex[Array, "nx my"]: ...  # rfft2 of -chi kf cos(kf y)
    def laminar_state(self) -> Complex[Array, "nx my"]: ...  # rfft2 of -(chi / (nu kf)) cos(kf y)

    # linear_part, explicit_rhs (advection + forcing), implicit_rhs, max_stable_dt, conserved_totals (empty), ops_per_step


def vorticity_advection(
    s: Complex[Array, "nx my"], grid: FourierGrid, dealias: Dealiasing
) -> Complex[Array, "nx my"]: ...


class Energy2D(AbstractObservable):  # final; 0.5 sum(w |w_hat|^2 / |k|^2) / prod(N)^2
    name: ClassVar[str] = "energy2d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]: ...


class Enstrophy2D(AbstractObservable):  # final; 0.5 sum(w |w_hat|^2) / prod(N)^2
    name: ClassVar[str] = "enstrophy2d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]: ...
```

Axis 0 is `x` (full FFT), axis 1 is `y` (rFFT). `vorticity_advection` forms, with the injected
dealiasing mask `P`, `u, v, w_x, w_y` by four inverse transforms of `P`-masked spectra and returns
`-P rfft2(u w_x + v w_y)` (one forward transform). At the Kolmogorov laminar state `w_x` and `v` are
exactly zero (only `k_x = 0` modes), so the nonlinear term is exactly 0.0 (measured).

### 3.7 `spectral/ns3d.py`

```python
class RotationalNS3D(AbstractModel[Complex[Array, "3 nx ny mz"]]):  # final; u_t = P(u x omega) + nu Lap u
    metadata: ClassVar[SolverMetadata]  # key "spectral.ins3d.rotational"
    grid: FourierGrid
    dealias: Dealiasing
    nu: float = eqx.field(static=True)

    def linear_part(self) -> DiagonalLinearOperator: ...  # -nu |k|^2, broadcast over the component axis

    # explicit_rhs, implicit_rhs, conserved_totals ([mean u_x, mean u_y, mean u_z]), ops_per_step = 18 ceil(log2 N) + 40;
    # max_stable_dt = 1 / sum_d max|u_d| kmax_d (advective bound)


def curl_hat(s: Complex[Array, "3 nx ny mz"], grid: FourierGrid) -> Complex[Array, "3 nx ny mz"]: ...
def leray_project(
    f: Complex[Array, "3 nx ny mz"], grid: FourierGrid
) -> Complex[Array, "3 nx ny mz"]: ...  # I - k k^T/|k|^2, identity at k = 0
def taylor_green_state(
    grid: FourierGrid, dtype: Any = None
) -> Complex[Array, "3 nx ny mz"]: ...  # Brachet et al. 1983 initial field


class KineticEnergy3D(AbstractObservable):  # final; 0.5 sum(w |u_hat|^2) / prod(N)^2
    name: ClassVar[str] = "kinetic_energy3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]: ...


class Helicity3D(AbstractObservable):  # final; sum(w Re(u_hat . conj(omega_hat))) / prod(N)^2
    name: ClassVar[str] = "helicity3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]: ...


class DissipationRate3D(AbstractObservable):  # final; nu sum(w |k|^2 |u_hat|^2) / prod(N)^2
    name: ClassVar[str] = "dissipation3d"
    units: ClassVar[str] = "1"
    grid: FourierGrid
    nu: float = eqx.field(static=True)

    def __call__(self, s: PyTree, t: ScalarLike, params: Params) -> Float[Array, ""]: ...
```

`explicit_rhs`: `omega_hat = curl_hat(P s)`, `u, omega` by six inverse transforms, `u x omega`
pointwise, three forward transforms, mask `P`, `leray_project`. The `k = 0` mode of `u x omega` is
round-off (measured 9.9e-14 and 6.0e-14 at N = 16), so the mean momentum is conserved.

### 3.8 `spectral/channel.py` and `spectral/orr_sommerfeld.py`

```python
class FourierChebyshevGrid(
    AbstractGrid
):  # final; x periodic Fourier (nx points), y Chebyshev GL (ny + 1 nodes) on [-1, 1]
    shape: tuple[int, ...] = eqx.field(static=True)  # (nx, ny)
    length_x: float = eqx.field(static=True)
    halo: int = eqx.field(static=True)  # 0
    ndim: int = eqx.field(static=True)  # 2

    def __init__(self, nx: int, ny: int, length_x: float | int) -> None: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "node": (nx, ny + 1, 2)
    def measure(
        self, location: Location
    ) -> Float[Array, "*pts"]: ...  # "node": (length_x / nx) x Clenshaw-Curtis weights in y
    def wall_grid(self) -> ChebyshevGrid: ...  # the 1D Chebyshev factor


class PoiseuilleChannel(eqx.Module):  # final, plain; nu u'' = dpdx, u(+-1) = 0, u independent of x
    grid: FourierChebyshevGrid
    nu: float = eqx.field(static=True)

    def solve(
        self, dpdx: float, solver: AbstractLinearSolver
    ) -> Float[Array, "nx ny1"]: ...  # through ChebyshevDirichletProblem
```

```python
def orr_sommerfeld_operator(
    n: int, alpha: float, re: float
) -> tuple[Complex[Array, "m m"], Float[Array, "m m"]]: ...  # (A, L), m = n - 1 interior nodes
def orr_sommerfeld_eigenvalues(n: int, alpha: float, re: float) -> Complex[Array, " m"]: ...  # c, A v = c L v
def max_growth(n: int, alpha: float, re: float) -> float: ...  # max Im c (forward-only)
def critical_point(
    n: int, *, alpha_bounds: tuple[float, float] = (0.98, 1.06), re_bracket: tuple[float, float] = (5000.0, 7000.0)
) -> tuple[float, float]: ...  # (alpha_c, re_c), SciPy, forward-only
```

Orr-Sommerfeld for plane Poiseuille `U = 1 - y^2` (Orszag 1971 JFM, eq. 1; Trefethen 2000, Program
40): `(U - c)(D^2 - alpha^2) v - U'' v = (D^2 - alpha^2)^2 v / (i alpha Re)`, `v = Dv = 0` at the
walls. Collocation on the interior nodes of `ChebyshevGrid((n,), (-1,), (1,))`, clamped condition by
`v = (1 - y^2) w`: `D4c = (diag(1 - y^2) D^4 - 8 diag(y) D^3 - 12 D^2) diag(s)`, `s_j = 1/(1 - y_j^2)`
inside and 0 at the walls, restricted to interior rows and columns. `L = D2 - alpha^2 I`,
`A = diag(1 - y^2) L + 2 I - (D4c - 2 alpha^2 D2 + alpha^4 I) / (i alpha Re)`. Eigenvalues:
`jnp.linalg.eigvals(jnp.linalg.solve(L, A))` (complex128 on CPU; `L` is invertible, so there are no
infinite eigenvalues). `critical_point`: for each `alpha`, `scipy.optimize.brentq` on `max_growth` over
`re_bracket` (`xtol = 1e-9`, `rtol = 4 eps`), then `scipy.optimize.minimize_scalar(method="bounded",
xatol=1e-9)` over `alpha_bounds`.

### 3.9 `spectral/ad.py`

```python
def rollout_objective(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_snapshots: int,
    every: int,
    params: Params,
    *,
    to_state: Callable[[Float[Array, "*phys"]], PyTree],
    qoi: Callable[[PyTree], Scalar],
    checkpoint_inner: bool,
) -> Callable[[Float[Array, "*phys"]], Scalar]: ...
```

Called with `case.model`, `case.stepper`, `case.dt` and `case.params` of the `Case` returned by
`require_ad_mode(entry, mode)` and an explicit checkpoint flag; it performs no mode check (the check is
Phase 03's `cfdlab.registry.admodes.require_ad_mode`, section 6). It returns
`u0 -> qoi(integrate(model, stepper, to_state(u0), t0=0.0, dt=dt, n_snapshots=n_snapshots,
recorder=SnapshotRecorder((), every), params=params, checkpoint_inner=checkpoint_inner)[0])`.
Real physical input keeps every gradient real (complex coefficient states stay internal). The
smoke-case `objective` (section 4) is `rollout_objective(..., to_state=identity, qoi=mean square,
checkpoint_inner=True)` on the coefficient state.

### 3.10 `sem/gll.py`, `sem/mesh.py`, `sem/poisson.py`

```python
def legendre(p: int, x: Float[Array, " n"]) -> Float[Array, " n"]: ...  # three-term recurrence
def gll_nodes_weights(p: int) -> tuple[Float[Array, " p1"], Float[Array, " p1"]]: ...
def gll_differentiation_matrix(p: int) -> Float[Array, "p1 p1"]: ...


class SEMMesh(AbstractMesh):  # final; box of shape (E_0, ..., E_{d-1}) quad/line elements of order p, d in {1, 2}
    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]  # global dof index per element GLL point, n_vert = (p + 1)^d
    ndim: int = eqx.field(static=True)
    elements: tuple[int, ...] = eqx.field(static=True)
    order: int = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)

    def __init__(
        self, elements: tuple[int, ...], order: int, lower: tuple[float | int, ...], upper: tuple[float | int, ...]
    ) -> None: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "dof" (= nodes)
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # "dof": assembled diagonal GLL mass
    def boundary_mask(self) -> Bool[Array, " n_nodes"]: ...


class SEMPoisson(eqx.Module):  # final, plain; -Lap u + sigma u = f, u = 0 on the boundary
    mesh: SEMMesh
    sigma: float = eqx.field(static=True, default=0.0)

    def apply(
        self, u: Float[Array, " n_nodes"]
    ) -> Float[Array, " n_nodes"]: ...  # matrix-free gather, local tensor kernel, scatter-add
    def operator(
        self, dtype: Any
    ) -> lx.FunctionLinearOperator: ...  # interior dofs, tags symmetric and positive semi-definite
    def load(self, f: Float[Array, " n_nodes"]) -> Float[Array, " n_nodes"]: ...  # M f (diagonal GLL mass)
    def solve(self, f: Float[Array, " n_nodes"], solver: AbstractLinearSolver) -> Float[Array, " n_nodes"]: ...
```

GLL (Canuto et al. 2006, section 2.2.3; Deville, Fischer and Mund 2002, section 2.4): interior nodes
are the roots of `P_p'`, found by Newton on `x P_p - P_{p-1}` from the Chebyshev guess `-cos(pi j / p)`
until the update is exactly zero, ends set to `+-1`, symmetrized; weights `2 / (p (p+1) P_p(x_i)^2)`,
symmetrized; `D_ij = P_p(x_i) / (P_p(x_j)(x_i - x_j))`, `D_00 = -p(p+1)/4`, `D_pp = p(p+1)/4`, else 0.
Element stiffness on an element of widths `h_d`: in 1D `(2/h) D^T W D`; in 2D
`(h_1/h_0) (D^T W D) (x) W + (h_0/h_1) W (x) (D^T W D)` applied as tensor contractions (Patera 1984).
The 2D assembled matrix equals `K1 (x) M1 + M1 (x) K1` for the 1D assembled `K1` and diagonal `M1`
on a uniform box (unit test, round-off).

## 4. Registry rows and smoke cases (`spectral/cases.py`, `registry/entries.py`)

`spectral/cases.py` defines `SPECTRAL_ENTRIES: tuple[SolverEntry, ...]` (five rows) with factories
and smoke cases; `registry/entries.py` gets one appended line `*SPECTRAL_ENTRIES,` in `ALL`
and its import line (append-only, section 14). Identity rule (as Phase 05 section 9): `entry.metadata is ModelClass.metadata`
and `entry.factory(...)` returns an instance of that class, checked by
`tests/unit/registry/test_spectral_rows.py::test_row_metadata_is_class_metadata[key]` (single writer,
step 10; it counts only `family="spectral"` rows, never `len(ALL)`). Every row: `family =
"spectral"`, `ad_modes = {"jvp", "vjp_unrolled", "vjp_checkpointed"}`, `space_order = time_order =
None`, `dtypes_verified = {"float64"}`, `gpl_oracles = ()`. Smoke cases use
`ETDRK4(linear=model.linear_part(), n_points=16, radius=1.0)` and the objective
`s0 -> mean(to_physical(final state)^2)` through `integrate(..., checkpoint_inner=True)`.

| Key | Equations | Invariants | Smoke case | Measured |
| --- | --- | --- | --- | --- |
| `spectral.burgers1d` | `burgers1d` | conservation | N = 64 on `[0, 2 pi)`, `nu = 0.02`, `b = 1`, two_thirds (K = 21), `u0 = sin x + 0.5`, `dt = 0.01`, 40 steps | mean 0.5, drift 2.2e-16 (tol 7.6e-13) |
| `spectral.ks1d` | `ks1d` | conservation | N = 64 on `[0, 22)`, two_thirds, `u0 = cos(2 pi x/22) + 0.1 sin(4 pi x/22) + 0.3`, `dt = 0.05`, 40 steps | mean 0.3, drift 0.0 (tol 4.5e-13) |
| `spectral.ins2d.vorticity` | `ins2d` | dt_independence | N = 32 on `[0, 2 pi)^2`, `nu = 0.01`, two_thirds, `w0 = R2(seed 4, k0 = 4, amp 8)`, `dt = 0.05`, 16 steps | CATALOG procedure: fit 3.999 (local 3.938, 4.025, 4.025), 4 levels, margin 62.2 |
| `spectral.ins2d.kolmogorov` | `ins2d.kolmogorov` | steady_state | N = 32, `nu = 1/40`, `chi = 1`, `kf = 4`, two_thirds, laminar state, `dt = 0.01`, 100 steps | defect 5.55e-11, scale 5.12e3, tol 3.98e-8 (0.0014) |
| `spectral.ins3d.rotational` | `ins3d` | conservation | N = 16 on `[0, 2 pi)^3`, `nu = 0.05`, two_thirds, `u0 = R3(seed 7, k0 = 2, amp 2, mean (0.3, -0.2, 0.1))`, `dt = 0.02`, 50 steps | drift 0.0 (tol 1.9e-12) |

`R2(seed, k0, amp)`: with `rng = numpy.random.default_rng(seed)`, a spectrum `normal + 1j normal` of
shape `(N, N/2 + 1)` on `|n_x| <= k0`, `n_y <= k0`, `n != 0`, then `irfft2`, scaled to `max|w| = amp`,
then `rfft2`. `R3(seed, k0, amp, mean)`: three such components on `(3, N, N, N/2 + 1)`, `irfftn`,
`rfftn`, `leray_project`, `irfftn`, scaled to `max|u| = amp`, mean added, `rfftn`.

Non-vacuity: every conserved total is nonzero (0.5, 0.3, (0.3, -0.2, 0.1)); the steady state is
nonzero (`max|s0| = 5120`) and a 1e-3 perturbation of it moves by 0.93 over the same 100 steps
(`test_kolmogorov_perturbation_moves`, unit tier); dt_independence fits 4 levels above the floor.
Generated tests: `tests/invariants/test_generated_invariants.py` picks up the five rows with no
edit (five new cases; the total depends on the Phase 03 and 05 rows merged before).

Runtime of the five generated cases (measured: prototype models with the formulas of section 3 and
the exact smoke cases above, wrapped in `SolverEntry` and `Case` and run through `CATALOG[inv]` with
`cfdlab.time.integrate` on CPU, each case timed from case construction to the end of the check, JIT
compile included): `spectral.burgers1d-conservation` 0.90 s, `spectral.ks1d-conservation` 0.21 s,
`spectral.ins2d.vorticity-dt_independence` 4.10 s, `spectral.ins2d.kolmogorov-steady_state` 0.80 s,
`spectral.ins3d.rotational-conservation` 2.48 s; total 8.49 s. The checks reported conservation
defects 0.0 (tolerances 7.5e-13, 4.5e-13, 1.9e-12), steady-state defect 5.55e-11 (tolerance 3.98e-8)
and dt_independence observed order 3.9993.

Stop-and-amend rule (as Phase 03 step 9): step 10 measures
`uv run pytest tests/invariants/test_generated_invariants.py -q --durations=0`. If the file exceeds
60 s or any single case exceeds 10 s, the step stops before committing and reports the per-case
durations; the conductor writes an amendment in docs/decisions/phase06-contract-amendments.md (cheaper
smoke cases, same invariants) and the verifier reviews it before the step resumes. The section 10 rule
"above 10 s is marked `slow`" does not apply to that file; the worker never marks generated cases slow,
changes smoke cases or drops claims on its own.

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| spectral/fourier.py | core.interfaces |
| spectral/dealias.py | spectral.fourier |
| spectral/chebyshev.py | core.interfaces, grids.chebyshev |
| spectral/shen.py | core.interfaces, spectral.chebyshev |
| spectral/models1d.py, ns2d.py, ns3d.py | core.interfaces, spectral.fourier, spectral.dealias, time.exponential |
| spectral/channel.py | core.interfaces, grids.chebyshev, spectral.chebyshev |
| spectral/orr_sommerfeld.py | grids.chebyshev, spectral.chebyshev |
| spectral/ad.py | core.interfaces, time.integrate; never `cfdlab.registry` (entries.py imports spectral.cases, so a registry import from a spectral module would close a cycle) |
| spectral/cases.py | core.interfaces, spectral.models1d, ns2d, ns3d, dealias, fourier, time.exponential, time.integrate |
| sem/gll.py | none |
| sem/mesh.py | core.interfaces, sem.gll |
| sem/poisson.py | core.interfaces, sem.gll, sem.mesh |
| registry/entries.py | core.interfaces, spectral.cases (plus the rows of other phases) |

No Phase 06 library module imports `cfdlab.registry`, `cfdlab.testing` or a Phase 03/05 module. Tests
import `cfdlab.registry.admodes` (Phase 03 build step 9, read-only here). Conductor
exports at merge: `cfdlab.spectral` re-exports every public name of sections 3.1 to 3.9 except
`cases`; `cfdlab.sem` those of section 3.10.

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| the five registered models | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure jnp FFTs; ETDRK4 coefficients fixed by `init` | tests/ad/test_spectral_ad.py |
| `fourier_derivative`, `Dealiasing.product`, `helmholtz_solve`, Chebyshev transforms, `FourierDerivative`, `ChebyshevDerivative` | yes | yes (linear or bilinear maps) | pure jnp | `check_grads(order=1, modes=["fwd", "rev"])` in each unit file |
| `ChebyshevDirichletProblem.solve`, `ShenDirichletBasis.solve`, `PoiseuilleChannel.solve`, `SEMPoisson.solve` | yes | `vjp_implicit` w.r.t. `f` | injected `AbstractLinearSolver` (Phase 02 `DenseLU`, lineax `linear_solve`) | `check_grads` w.r.t. `f` in each unit file |
| Orr-Sommerfeld, `critical_point`, GLL setup, Shen matrices | not claimed | not claimed | forward-only (non-symmetric `eig`, SciPy, NumPy setup) | none (docstring limitation, as Phase 02 continuation) |

Every AD tier test (tests/ad/test_spectral_ad.py, parametrized over
`registry.select(family="spectral", ad_mode=mode)` for each declared mode, which satisfies
`.claude/rules/tests.md`) begins with `case = require_ad_mode(entry, mode)` (Phase 03's
`cfdlab.registry.admodes`: `ValueError` for an undeclared mode, otherwise `entry.smoke_case()`) and
reaches the model only through that `case`; no test calls `entry.smoke_case()` before differentiating.
Then `J = rollout_objective(case.model, case.stepper, case.dt, n_snapshots, every, case.params,
to_state=to_spectral, qoi=mean(to_physical(s)^2), checkpoint_inner=flag)` and
`u0 = to_physical(case.state0)`:

- `test_jvp_taylor[entry]`: `case = require_ad_mode(entry, "jvp")`, `flag = False`,
  `dJ = jax.jvp(J, (u0,), (du,))[1]`; `assert_taylor_slopes(hs, r0, r1, scale=|J(u0)|)`,
  `hs = 1e-3 * 2^-k`, `k = 0..4`, `du = jax.random.normal(jax.random.key(0), u0.shape)` (jvp checked
  with jvp itself).
- `test_vjp_unrolled_taylor[entry]`: `case = require_ad_mode(entry, "vjp_unrolled")`, `flag = False`,
  `dJ = vdot(jax.grad(J)(u0), du)`, same slopes.
- `test_vjp_checkpointed[entry]`: `case = require_ad_mode(entry, "vjp_checkpointed")`, `flag = True`
  (checkpointing through `integrate`): Taylor slopes, and the unrolled gradient of the same case compared
  by `assert_array_roundoff(g_ckpt, g_plain, n_ops = n_steps * 4 * ops_per_step)`.
- `test_undeclared_modes_raise[entry][mode]` for `mode in {"none", "vjp_implicit"}`:
  `pytest.raises(ValueError, match=mode)` around `require_ad_mode(entry, mode)`.

Per-row `(n_snapshots, every)`: `(4, case.n_steps // 4)` for the four 1D and 2D rows (40, 40, 16 and
100 steps, as measured) and `(2, 5)` for the 3D row (its first 10 steps, as measured). Prototype (same formulas, JAX, ETDRK4 16/1.0), `hs = 1e-3 * 2^-k`:

| Row | J0 | p0 | p1 | r1 range | floor `1000 u |J0|` |
| --- | --- | --- | --- | --- | --- |
| Burgers (N 64, dt 0.01, 40 steps) | 0.741730 | 0.9997 | 2.0000 | 2.89e-7 .. 1.13e-9 | 8.2e-14 |
| KS (N 64, L 22, dt 0.05, 40 steps) | 0.799267 | 0.9998 | 2.0000 | 1.76e-7 .. 6.88e-10 | 8.9e-14 |
| Vorticity 2D (N 32, nu 0.01, dt 0.05, 16 steps) | 6.381551 | 0.9988 | 2.0000 | 1.74e-7 .. 6.79e-10 | 7.1e-13 |
| Rotational 3D (N 16, nu 0.05, dt 0.02, 10 steps) | 0.309465 | 0.9929 | 2.0000 | 3.49e-7 .. 1.36e-9 | 3.4e-14 |
| Kolmogorov (N 32, nu 1/40, dt 0.01, 100 steps, from the laminar state) | 50.000000 | 0.9999 | 2.0009 | 1.10e-7 .. 4.28e-10 | 5.6e-12 |

jvp, unrolled and checkpointed values are identical to the printed digits; Burgers
`max|g_ckpt - g_plain| = 1.0e-17` with `max|g| = 0.046`. At `hs = 1e-2 * 2^-k` the 3D p0 was 0.921,
which is why the contract fixes `1e-3`. Prototype directions were `numpy.random.default_rng` normals
(seeds 0 to 5); the tests use `jax.random.key(0)`, so slopes are reproduced within the factor-2 rule.
Kolmogorov uses `every = 25` (4 snapshots, the 100 smoke steps).

## 7. Invariants

CATALOG claims (section 4): `conservation` (Burgers1D, KS1D, RotationalNS3D), `dt_independence`
(VorticityNS2D), `steady_state` (KolmogorovFlow2D). CATALOG is unchanged; no deferred name becomes
implemented. Not claimed, with reason: `translation` and `free_stream` (coefficient states, decision
1); `positivity`, `entropy` (no such structure); `energy_budget`, `galilean`, `similarity`, `limits`
(deferred to Phase 05 operators).

Properties claimed in docstrings and gated directly (not CATALOG names): Galerkin conservation of
energy and enstrophy (2D, two_thirds; measured) and of energy and helicity (3D, rotational form,
two_thirds and none; measured); exactness of the 3/2 and 2/3 products; GLL exactness to degree `2p - 1`;
symmetry and positive definiteness of `SEMPoisson.operator` (Dirichlet-reduced).

Scoped exception (decision record, build step 0): tests/invariants/test_spectral_invariants.py
(P06-C04) tests semi-discrete and fully discrete quadratic invariants of the 2D and 3D models on
configurations that differ from the smoke cases (inviscid, broadband data, SSPRK3 levels), so it
parametrizes over configurations, with the precedent of tests/invariants/test_ssp.py. It builds
models only from `registry.select(family="spectral", equations=...)` factories. The exception
applies to that file only.

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions go through
`cfdlab.testing.tolerances`; docstrings name the law and the reference key. "Ratio" is the measured
defect over the tolerance; JAX implementations must reproduce the measured magnitudes within a
factor of 2 (Phase 02 rule), and changes to a planned level, problem or parameter need a recorded
measurement in docs/decisions/phase06-contract-amendments.md (created by the conductor).

### P06-C01 tests/unit/spectral (unit)

The gate runs the whole directory: every unit file of section 9 plus the C03 file. Criterion tests:

- `test_fourier.py::test_derivative_exact_bandlimited_1d[N][m]`, N in {8, 16, 32, 64, 128, 256, 512,
  1024}, m in {1, 2, 3, 4}, period `3 pi`: data `0.7 + sum_k (c_k cos th_k + s_k sin th_k)` on modes
  `{1, K//3, K//2, K}`, `K = N/2 - 1`, `(c_k, s_k)` from `numpy.random.default_rng(1)`, with exact
  phases `th_k = 2 pi ((k j) mod N) / N`. Exact derivative by rotating `(c, s)` m times by `pi/2` and
  scaling by `(2 pi k / L)^m` with the same phases. `assert_roundoff(max|D_m u - u^(m)|, scale = sum_k
  (2 pi k/L)^m (|c_k| + |s_k|), n_ops = 2 ceil(log2 N) + 2)`. Measured worst ratio per m: 0.031,
  0.036, 0.048, 0.062. (Evaluating the data at rounded `x_j` instead gave ratios up to 21 at N = 1024:
  the reference error `u k L` was the defect, not the FFT; hence exact phases.)
- `test_derivative_exact_3d[N]`, N in {8, 16}: spectrum normal on `|n_d| <= N/2 - 1`, physical
  `real(ifftn)`, exact derivative along axis 2 by the direct triple sum; `scale = sum|spec| |n_z| /
  N^3`, `n_ops = 6 ceil(log2 N) + 2`. Measured ratios 0.010, 0.011 (0.006 at N = 32).
- `test_parseval[shape]`, shapes (8,), (64,), (512,), (4096,), (8, 8), (64, 64), (16, 16, 16),
  (32, 32, 32), period 3: `assert_roundoff(|mean-square physical - parseval_mean_square|, scale =
  physical value, n_ops = prod(N) + 2 d ceil(log2 N_0))`. Measured defects 0 to 4.4e-16 (ratios at
  most 8.6e-5).
- `test_chebyshev.py::test_derivative_exact_polynomial[N][m]`, N in {4, 8, 16, 32, 64}, m in {1, 2}:
  random Chebyshev series of degree N (`default_rng(0)`), exact derivative by `numpy.polynomial.
  chebyshev.chebder`; `scale = max_i (|D|^m |u|)_i`, `n_ops = m (N + 1)`. Measured worst ratio 0.218
  (N = 32, m = 1); N = 128 gave 0.684 and is not used.
- `test_transform_roundtrip[N]`, N in {4, 16, 64, 256, 1024}: coefficients from values of a random
  series; `scale = sum|a_k|`, `n_ops = 2 ceil(log2 2N) + 2`. Measured ratios at most 0.023.
- `test_shen.py::test_closed_form_matrices[n]`, n in {6, 10, 17}: closed forms against Gauss-Chebyshev
  quadrature with `2n + 8` points; `assert_array_roundoff(n_ops = 2n + 8)`. Measured `max|A diff|`
  3.6e-14, 3.4e-13, 4.9e-12 (`max|A|` 188.5, 565.5, 1709; ratios at most 0.06), `max|B diff|` at most
  2.3e-15.
- `test_shen_exact_on_polynomial[N]` and `test_chebyshev.py::test_collocation_exact_on_polynomial[N]`,
  N in {8, 16, 32, 48}: `u = (1 - x^2) q(x)`, `deg q = N - 2`, random `q`. Collocation: forward-error
  scale `||A^{-1}||_inf max_i(|A||u| + |b|)_i`, `n_ops = N + 1`: ratios at most 0.0008. Shen: scale
  `2 ||A^{-1}||_inf max(|A||u_hat| + |load|) + max|u|`, `n_ops = 3(N + 1)`: ratios at most 0.034.

### P06-C02 tests/verification/spectral/test_exponential.py (verification)

`assert_exponential_convergence(ns, errs, reference_abs)`, error = max-norm at the grid nodes
against the SymPy-generated exact solution; floor `100 * roundoff_atol(1, reference_abs)`:

| Case | Problem | Levels | reference_abs | Rate | R^2 | Finest error | Margin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fourier1d | `-u'' + u = f`, `u = 1/(2 - cos x)` | N = 8, 12, ..., 32 | 1.0 | -0.755 | 0.9988 | 1.30e-10 | 1171 |
| fourier2d | `-Lap u + u = f`, `u = 1/((2 - cos x)(2 - cos y))` | N = 8, 12, ..., 32 | 1.0 | -0.749 | 0.9991 | 2.58e-10 | 2324 |
| chebyshev | `u'' = f`, `u(+-1) = 0`, `u = 1/(1 + 4x^2) - 1/5` | N = 8, 16, ..., 48 | 0.8 | -0.570 | 0.9965 | 1.84e-11 | 207 |
| shen | same problem, `ShenDirichletBasis.solve`, error at the GL nodes | N = 8, 16, ..., 48 | 0.8 | -0.552 | 0.9931 | 2.99e-11 | 337 |

Solvers: `helmholtz_solve` (sigma 1), `ChebyshevDirichletProblem(sigma=0).solve` and
`ShenDirichletBasis.solve` with `DenseLU(throw=True)`. N = 56 and 64 were measured on the round-off
plateau (2.9e-13, 9.8e-14 for collocation) and are excluded a priori. The analyticity strips give
geometric rates (Fourier `ln(2 + sqrt 3) = 1.317` per mode pair, Chebyshev Bernstein `ln((1 + sqrt 5)/2)
= 0.481`); the test logs the fitted rate and does not assert it (no helper; measured rates are
pre-asymptotic, e.g. 0.570 against 0.481).

### P06-C03 tests/unit/spectral/test_dealias.py (unit)

- `test_three_halves_equals_truncated_convolution[shape]`, shapes (8,), (16,), (64,), (256,), (1024,),
  (8, 8), (16, 16), (32, 32), (8, 8, 8), (16, 16, 16): Hermitian integer spectra (`default_rng(3)`,
  entries in -8..8 on `|n_d| <= N/2 - 1`, plus their conjugate reflection), so the direct convolution
  `scipy.signal.convolve(method="direct")` is exact; truncated to `|n_d| <= N/2 - 1`, divided by
  `prod(N)`. `assert_roundoff(max|product - exact|, scale = max_k sum |A_p||B_q| / prod(N), n_ops = d *
  3 ceil(log2 M) + 2)`, `M = 3N/2`. Measured ratios 0.0006 to 0.0051.
- `test_two_thirds_equals_truncated_convolution[shape]`, shapes (16,), (64,), (256,), (16, 16),
  (32, 32), (16, 16, 16), spectra on `|n_d| <= K`, compared on `|n_d| <= K`; `n_ops = d * 3
  ceil(log2 N) + 2`. Measured ratios 0.0009 to 0.0050.
- `test_plain_product_aliases[shape]` (negative control): the `none` rule on the 3/2 data deviates
  from the exact convolution by 2.8 to 11.9 (tolerances at most 3.4e-12), asserted with
  `pytest.raises(ToleranceError)` on the same `assert_roundoff` call.
- `test_aliased_run_piles_up` (written by build step 13): `Burgers1D`, N = 64, `nu = 0.01`,
  `u0 = sin x`, ETDRK4 (16, 1.0), `dt = 1e-3`, T = 1.5 (1500 steps), rules `none` and `three_halves`.
  Pile-up index `P = E_top / E_mid` of the band energies `E_top = sum_{k = ceil(N/3)}^{N/2 - 1} |s_k / N|^2`
  and `E_mid = sum_{k = ceil(N/6)}^{ceil(N/3) - 1} |s_k / N|^2` (integer rfft indices; at N = 64,
  `k = 22..31` over `k = 11..21`, as the verifier reproduced). Assertions
  (strict inequalities, no tolerance: `P > 1` means the spectrum rises toward the cutoff, which a
  resolved viscous solution does not do): `P_none > 1 > P_three_halves`. Measured `P_none = 6.69`,
  `P_three_halves = 0.734`; a resolved N = 1024 reference (3/2 rule, `dt/4`) has `P = 0.258`; top-band
  energies 3.48e-2 (none), 3.44e-3 (3/2), 1.14e-3 (reference). At `nu = 0.005` the 3/2 run also has
  `P = 1.60` (edge Gibbs, not aliasing), which is why `nu = 0.01`.

### P06-C04 tests/invariants/test_spectral_invariants.py (invariants)

- `test_semidiscrete_2d[N]`, rule two_thirds, N in {16, 32, 64}, inviscid
  `VorticityNS2D` on `R2(seed 5, k0 = K, amp 1)` masked to the rule: `dE/dt = sum(w Re(conj(w_hat) N_hat)
  / |k|^2) / N^4`, `dZ/dt = sum(w Re(conj(w_hat) N_hat)) / N^4` with `N_hat = explicit_rhs`.
  `assert_roundoff(scale = the same sums of |w_hat||N_hat|, n_ops = N (N/2 + 1) + 10 ceil(log2 N) + 20)`.
  Measured ratios at most 0.0006 (two_thirds). Negative control `none` on full-band data: ratios 2.4e9
  to 1.7e11, asserted with `pytest.raises(ToleranceError)`.
- `test_semidiscrete_3d[rule][N]`, rules two_thirds and none, N in {8, 16, 32}, inviscid
  `RotationalNS3D` on `R3(seed 3, k0 = K, amp 1, mean 0)` masked to two_thirds, or with `k0 = N/2 - 1`
  for none: `dE/dt = sum(w Re(conj(u_hat)
  . N_hat)) / N^6`, `dH/dt = 2 sum(w Re(conj(omega_hat) . N_hat)) / N^6`, scales from absolute values,
  `n_ops = 3 N^2 (N/2 + 1) + 18 ceil(log2 N) + 40`. Measured `|dE/dt| <= 1.6e-18`, `|dH/dt| <= 8.8e-17`
  against tolerances at least 3.6e-14 (ratios below 1e-4) for both rules: the rotational form keeps
  `u . (u x omega) = omega . (u x omega) = 0` pointwise on the grid, so it conserves E and H even when
  aliased. There is no 3D aliased negative control (finding, section 10 item 4).
- `test_drift_order_2d[quantity]`, quantity in {energy, enstrophy}: inviscid `VorticityNS2D`, N = 32,
  two_thirds, `w0 = R2(seed 4, k0 = 4, amp 8)`, SSPRK3, T = 1, steps 32, 64, 128, 256;
  `assert_convergence_order(hs = T/steps, |Q(T) - Q(0)|, expected = 3, reference_abs = Q(0), n_ops_hint
  = 256 * 3 * 70 = 53760)`. Measured E: 9.05e-5, 1.15e-5, 1.43e-6, 1.79e-7, fit 2.994 (local 2.98, 3.00,
  3.002), floor 4.86e-9, margin 36.9, `E(0) = 0.81349`; Z: 3.69e-3 .. 7.59e-6, fit 2.976 (local 2.941,
  2.987, 2.997), margin 312, `Z(0) = 4.0789`. All drifts negative and monotone.
- `test_drift_order_3d[quantity]`, quantity in {energy, helicity}: inviscid `RotationalNS3D`, N = 16,
  two_thirds, `u0 = R3(seed 7, k0 = 2, amp 4, mean 0)`, SSPRK3, T = 1, steps 32, 64, 128, 256;
  `expected = 3`, `reference_abs = |Q(0)|`, `n_ops_hint = 256 * 3 * 112 = 86016`. Measured E:
  5.68e-4 .. 1.14e-6, fit 2.987 (local 2.97, 2.992, 2.997), margin 67.1, `E(0) = 1.7830`; H: 6.45e-4 ..
  1.37e-6, fit 2.961 (local 2.92, 2.972, 2.988), margin 474, `H(0) = -0.30262`. (amp 2 with 16..128
  steps gave a helicity fit of 2.901, 0.099 from 3; not used.)
- `test_drift_aliased_2d_does_not_converge` (negative control): the `none` rule with the drift-order
  configuration; E drifts 1.84e-4, 2.64e-4, 2.74e-4, 2.75e-4 (fit -0.18), Z 5.96e-2 .. 6.39e-2 (fit
  -0.03); `pytest.raises(ToleranceError)` on `assert_convergence_order(expected = 3)`.

Why SSPRK3 and not RK4: with RK4 the enstrophy drift converges at order 5 (local 4.97 to 4.99, the
skew-adjoint linearization gives `|R(iy)|^2 - 1 = y^6 (y^2 - 8)/576`, a per-step `O(h^6)` defect) and the
energy drift drops below its floor at the second level (5.5e-7, 2.3e-9, then 8.8e-10 against a floor of
6.5e-9). SSPRK3 has `|R(iy)|^2 - 1 = -y^4/12 + y^6/36`, so its drift is `O(h^3)`, the stepper order.

### P06-C05 tests/invariants/test_steady_state.py -k kolmogorov (invariants)

Shared, append-only file (conductor ruling, review 1 gap 3; section 14). Phase 05 defines
`test_steady_state_boussinesq[entry]` and `test_stratified_rest_boussinesq`; Phase 06 appends its own
function and replaces neither:

```python
@pytest.mark.invariants
@pytest.mark.parametrize(
    "entry", registry.select(invariant="steady_state", family="spectral"), ids=lambda e: e.metadata.key
)
def test_steady_state_spectral(entry): ...  # CATALOG["steady_state"](entry, entry.smoke_case())
```

Creation order: whichever phase merges first creates the file with its own functions and the
module-level imports (`pytest`, `cfdlab.registry`, `cfdlab.testing.invariants.CATALOG`); the other
appends its functions at the end. The only permitted non-append edit is adding a missing import line
to the top import block, recorded in the commit message. Ids after both merges (Phase 05 row key
`fd2d.boussinesq.mac.projection`, Phase 06 row `spectral.ins2d.kolmogorov`):

| Test id | Selected by `-k kolmogorov` (P06-C05) | Selected by `-k boussinesq` (P05-C10) |
| --- | --- | --- |
| `test_steady_state_spectral[spectral.ins2d.kolmogorov]` | yes | no |
| `test_steady_state_boussinesq[fd2d.boussinesq.mac.projection]` (Phase 05 ids) | no | yes |
| `test_stratified_rest_boussinesq` | no | yes |

Neither keyword occurs in the other phase's function names or row keys, so each gate string selects
only its own phase's tests; the criterion strings in phase_gates.json stay as they are. A spectral row
added later that claims `steady_state` would join `test_steady_state_spectral` but not the
`-k kolmogorov` selection unless its key contains "kolmogorov". The check runs the smoke case of
section 4. It asserts `assert_roundoff(max|s(100 dt) - s0|, scale = max|s0| = 5120, n_ops = 100 * 70 = 7000)`.
Measured defect 5.55e-11 (N = 64: 2.29e-10, scale 2.05e4), tolerance 3.98e-8, ratio 0.0014; RK4
instead of ETDRK4 gives 1.7e-12. Unit-tier companions in tests/unit/spectral/test_ns2d.py:
`test_kolmogorov_residual_roundoff` (`max|explicit_rhs + implicit_rhs|` at the laminar state, 1.1e-11
at N = 32, scale `nu |k|^2 max|s0|` = 2048, `n_ops = 70`), `test_kolmogorov_nonlinear_term_is_zero`
(exactly 0.0, `jnp.array_equal`) and `test_kolmogorov_perturbation_moves` (1e-3 perturbation moves by
0.93; asserting `steady_state` on it raises `ToleranceError`).

### P06-C06 tests/validation/spectral/test_exponax_oracle.py (validation)

Oracle: `exponax.stepper.KuramotoSivashinskyConservative(1, L, N, dt, order=4, dealiasing_fraction=
(K + 1)/(N // 2))` and `exponax.stepper.Burgers(1, L, N, dt, diffusivity=nu, conservative=True,
single_channel=True, order=4, dealiasing_fraction=(K + 1)/(N // 2))`, default contour (16 points,
radius 1), 100 steps by `jax.lax.scan` on `stepper(u[None])`. With `K = floor((N - 1)/3) = 42` the
oracle's documented cutoff `fraction * (N//2) - 1` equals K exactly (43/64 * 64 = 43 in binary
floating point); the test rebuilds the oracle's kept set from that rule and asserts it equals
`Dealiasing("two_thirds").mask` (`jnp.array_equal`). Ours: `KuramotoSivashinsky1D` / `Burgers1D`
with `Dealiasing("two_thirds")`, ETDRK4(16, 1.0), same `dt`, `u0` sampled at `x_j = j L / N`.

| Case | L, N, dt, steps | u0 | max abs difference | tol (`n_ops = 100 * 4 * 38`) | ratio |
| --- | --- | --- | --- | --- | --- |
| ks | 60, 128, 0.05, 100 (T = 5) | `cos(2 pi x/L) + 0.1 cos(4 pi x/L + 0.3) + 0.2 sin(6 pi x/L)` | 2.38e-14 | 2.83e-11 | 0.0008 |
| burgers | 2 pi, 128, 0.005, 100 (T = 0.5), `nu = 0.02` | `sin x + 0.5` | 1.92e-14 | 2.51e-11 | 0.0008 |

`assert_array_roundoff(ours, oracle, n_ops = 100 * 4 * (4 ceil(log2 N) + 10), dtype="float64")`.
Discrimination (logged, and negative controls asserted with `pytest.raises(ToleranceError)`): an
ETDRK2 oracle differs by 3.72e-4 (KS) and 2.02e-5 (Burgers); our own run at `dt/8` differs from the
oracle by 3.4e-7 (KS) and 6.1e-10 (Burgers), so a consistent fourth-order scheme with any formula
difference would fail by at least 24 tolerances. Cutoff `K - 1` differs by 8.9e-8 for KS (3155
tolerances) but only 3.1e-12 for Burgers (inside tolerance: the smooth Burgers solution has no
energy at k = 42), so only the KS case checks the cutoff. Over 400 steps both cases stay at ratio
0.0018 or less (measured with the default cutoff K = 41 on both sides); 100 steps is the gated
horizon.

### P06-C07 tests/validation/spectral/test_orr_sommerfeld.py (validation)

- `test_poiseuille_exact[N]`, N in {4, 8, 16, 32, 64}: `PoiseuilleChannel(FourierChebyshevGrid(8, N,
  2 pi), nu = 0.01).solve(dpdx = -2 nu, DenseLU(throw=True))` equals `1 - y^2` on every node;
  `assert_roundoff(error, scale = ||A^{-1}||_inf max_i(|A||u| + |b|)_i, n_ops = N + 1)`. Measured
  errors 1.1e-16 to 8.8e-14, ratios at most 0.0025; residual ratios at most 0.0046.
- `test_critical_reynolds_self_convergence`: `critical_point(N)` for N in {24, 32, 40} against N = 56;
  `assert_exponential_convergence([24, 32, 40], |Re_c(N) - Re_c(56)|, reference_abs = Re_c(56))`.
  Measured `Re_c`: 5498.79458, 5769.56331, 5772.21728, 5772.22169 (N = 48), 5772.22182 (N = 56);
  differences 273.4, 2.659, 4.53e-3, rate -0.688, R^2 0.9917, floor 6.4e-10. `alpha_c(48) = 1.0205474`.
  `max_growth` at the found point is 4.8e-16 (N = 48). Above N = 56 the `D^4` round-off grows:
  N = 64, 80, 100 gave 5772.22184, 5772.22149, 5772.22062 with the generalized SciPy solver.
- `test_critical_reynolds_matches_orszag` (marked `slow`): `Re_c(48)` against
  `reference("orszag1971_re_c")` with `assert_within_band(value, ref=ref.value, band=ref.band,
  band_kind=ref.band_kind)`. While the key is UNVERIFIED, `reference()` raises `UnverifiedReference`,
  the criterion is reference-blocked (section 16) and the fast tier stays green.
- `test_least_stable_mode_converges` (registry-free): least-stable `c` at `alpha = 1`, `Re = 1e4`
  (JAX `solve` + `eigvals`) for N in {24, 32, 40} against N = 80; `assert_exponential_convergence(
  reference_abs = |c(80)| = 0.2376)`. Measured differences 1.147e-3, 5.211e-5, 1.132e-6, rate -0.433,
  R^2 0.9962, floor 2.6e-14; `c(80) = 0.2375264888 + 0.0037396706 i`; N = 48, 56, 60 differ from
  N = 80 by 1.2e-8, 6.4e-11, 3.0e-12.

### P06-C08 tests/verification/sem (verification)

- `test_gll.py::test_quadrature_exact[p]`, p in {1, 2, 3, 4, 8, 16, 32, 64}: every Legendre `P_m`,
  `m <= 2p - 1`, integrated by GLL; `assert_roundoff(|Q - int|, scale = sum_i w_i |P_m(x_i)|, n_ops =
  p + 1)`. Measured worst ratio 0.09.
- `test_quadrature_degree_2p[p]`: derived (discrete Legendre norm at the Gauss-Lobatto points,
  Canuto et al. 2006, section 2.2.3): `sum_i w_i P_p(x_i)^2 = 2/p` while `int P_p^2 = 2/(2p + 1)`. Asserts `assert_roundoff(|Q - 2/p|, scale = 2/p, n_ops
  = p + 1)` (measured 0 to 2.8e-17) and `pytest.raises(ToleranceError)` for `assert_roundoff(|Q - 2/(2p+1)|,
  ...)` (gap `2(p + 1)/(p(2p + 1))`, 0.016 at p = 64). The test computes both closed forms itself.
- `test_differentiation_exact[p]`, p in {4, 8, 16, 32}: Legendre series of degree p; `scale = max(|D||u|)`,
  `n_ops = p + 1`; measured ratios at most 0.094. Weights positive, sum 2 at round-off.
- `test_sem_poisson.py::test_spectral_convergence[case]` with `assert_exponential_convergence` in the
  order p, `DenseLU(throw=True)`, error max over dofs, `reference_abs = 0.8`:

  | Case | Exact solution | Elements | p levels | Rate | R^2 | Finest | Margin |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 1d_e2 | `1/(1 + 4x^2) - 1/5` | 2 | 2, 4, ..., 20 | -1.276 | 0.9959 | 3.71e-11 | 418 |
  | 1d_e4 | same | 4 | 4, 6, ..., 14 | -1.717 | 0.9969 | 1.70e-11 | 191 |
  | 2d_e2 | `(1/(1 + 4x^2) - 1/5) sin(pi y)` | 2 x 2 | 2, 4, ..., 16 | -1.253 | 0.9974 | 3.95e-9 | 44473 |
  | 2d_e3 | same | 3 x 3 | 2, 4, ..., 16 | -1.393 | 0.9987 | 4.17e-10 | 4695 |

  (1d_e4 with p = 2 included: R^2 0.9898; p >= 18 sits on the plateau, 3.4e-14 .. 3.7e-13.)
- `test_exact_on_degree_p[E, p]`, (E, p) in {(2, 4), (4, 8), (3, 12)}: `u = (1 - x^2) q`, `deg u = p`,
  is reproduced at round-off; forward-error scale as P06-C07, `n_ops = p + 1`; ratios 0.0040, 0.0008,
  0.0007.
- `test_matrix_free_equals_assembled[E, p]` (2D, unit file), (E, p) in {(2, 4), (3, 8), (2, 12)}:
  element tensor kernel with scatter-add against `(K1 (x) M1 + M1 (x) K1) u` for random `u`;
  `assert_roundoff(scale = max(|K1 (x) M1| + |M1 (x) K1|) |u|, n_ops = 2 (p + 1) + 4)`. Measured ratios
  0.0085, 0.0075, 0.0096.

### P06-C09 tests/validation/spectral/test_tgv1600.py (validation, gpu, slow)

`RotationalNS3D` on `[0, 2 pi)^3`, N = 256, `nu = 1/1600`, two_thirds, `taylor_green_state`
(`u = sin x cos y cos z`, `v = -cos x sin y cos z`, `w = 0`), ETDRK4(16, 1.0), `dt = 1e-3`, T = 20,
`DissipationRate3D` recorded every 0.05 by `integrate`. Assertions: peak value and peak time of
`eps(t)` against `hiocfd_tgv1600.peak_dissipation` and `.peak_time`, and the max-norm deviation of the
series from `hiocfd_tgv1600.series` (interpolated), each with its own band (`assert_within_band`). Env gpu: deselected locally; the queue
line `06 P06-C09 tests/validation/spectral/test_tgv1600.py -m gpu` goes to scripts/vast/queue.txt
(build step 20). No CPU prototype was run (a 256^3 run is not a laptop job); the band, resolution
and `dt` are decided when the auditor reads the reference file (open question 8).

## 9. Unit tests without a gate criterion (fast tier, coverage, hierarchy)

tests/unit/spectral/{test_fourier.py, test_dealias.py, test_chebyshev.py, test_shen.py,
test_models1d.py, test_ns2d.py, test_ns3d.py, test_channel.py, test_orr_sommerfeld.py,
test_ad_helpers.py, test_cases.py} and tests/unit/sem/{test_gll_unit.py, test_mesh.py,
test_poisson_unit.py}, each following the D4 checklist (hand value, shapes and dtypes, jit/eager,
float32 stays float32 and complex64 stays complex64, vmap over initial states, invalid config raises,
`check_grads` where differentiable, no retrace by `eqx.debug.assert_max_traces`). Highlights:
`test_check_linear_part[model]` (Phase 02 `check_linear_part` at round-off for every model),
`test_mean_mode_exact` (k = 0 of `explicit_rhs` is exactly 0.0 in 1D, `jnp.array_equal`, since
`k_0 = 0`), `test_smoke_case_runtime` (each smoke case under 10 s), `test_gll_weights_positive`,
`test_orr_sommerfeld_shapes_and_spectrum` (no infinite eigenvalue; least-stable mode at N = 60 as in
P06-C07). Round-off assertions of this section, each with its scale and `n_ops` (measured, scratch
prototypes of section 10):

| Test | Quantity | Scale | `n_ops` | Measured |
| --- | --- | --- | --- | --- |
| test_ns3d.py::test_projection_divergence_free[N], N in {8, 16, 32} | `max_k |k . leray_project(f)|`, `f` complex normal (`default_rng(9)`) of shape `(3, N, N, N/2 + 1)` | `max_k sum_d |k_d| (|f_d| + |k_d| |k . f| / |k|^2)` (summed terms of `k . f - |k|^2 (k . f)/|k|^2`) | 8 | 2.0e-15, 6.4e-15, 1.8e-14; ratios 0.0065, 0.0088, 0.0098 |
| test_ns3d.py::test_taylor_green_divergence_free[N], N in {16, 32} | `max_k |k . u_hat|` of `taylor_green_state` | `max_k sum_d |k_d| |u_hat_d|` | `3 ceil(log2 N) + 3` | 3.4e-13, 4.1e-12; ratios 0.020, 0.025 (N = 64 gave 0.078 and is not used) |
| test_ns3d.py::test_mean_momentum_mode_roundoff[N], N in {8, 16} | `max_d |explicit_rhs(s)[d, 0, 0, 0]|` on `R3(seed 7, k0 = K, amp 2, mean (0.3, -0.2, 0.1))`, inviscid | `sum_x |u(x)| |omega(x)|` (the `k = 0` mode is the grid sum of `u x omega`) | `N^3 + 18 ceil(log2 N) + 40` | 7.1e-15, 2.8e-14 against tolerances 1.0e-9, 5.4e-8 (ratios below 1e-5); this is the mechanism of the `conservation` claim of `spectral.ins3d.rotational` |
| test_poisson_unit.py::test_sem_operator_symmetric_pd[E, p], (E, p) in {(2, 4), (3, 6)}, 2D | `max|A - A^T|` of the materialized interior operator (columns `operator(float64).mv(e_j)`) | `max|A|` | `2 (p + 1) + 4` | 4.4e-16 at `max|A|` 7.10 and 7.97; ratios 0.0040, 0.0028; smallest eigenvalue of `(A + A^T)/2`: 0.295, 0.0597 (asserted `> 0`) |
| test_fourier.py::test_fourier_derivative_operator_matches_function | `FourierDerivative(...)(field).data` against `fourier_derivative` on the same data | none | none | bitwise (`jnp.array_equal`): the operator calls the function on the Field data, no other arithmetic |
| test_ad_helpers.py::test_rollout_objective_matches_integrate | `jax.jit(rollout_objective(..., checkpoint_inner=True))(u0)` against eager `qoi(integrate(..., checkpoint_inner=False))` on the test-local toy model `ToyDecay` (`explicit_rhs = -s^3`, `implicit_rhs = -s`, state `linspace(0.1, 1, 8)`, Phase 02 `RK4`, `dt = 0.05`, 4 snapshots of 10 steps, `qoi = mean(s^2)`, `to_state` identity, `ops_per_step = 4`); no registry, no admodes import | `|J| = 0.004436` | `n_steps * 4 * ops_per_step = 40 * 4 * 4 = 640` | `|dJ| = 0.0` (bitwise in the prototype), tolerance 3.2e-15; asserted with `assert_roundoff`, not bitwise |
| test_gll_unit.py::test_gll_weights_sum[p], p in {1, 2, 3, 4, 8, 16, 32, 64} | `|sum_i w_i - 2|` | 2 | `p + 1` | at most 8.9e-16; worst ratio 0.033 |

## 10. Prototype measurements (design evidence)

Prototypes ran in the worktree scratch directory (deleted before this commit) with the pinned stack
(jax 0.12.0.1, x64), using the Phase 02 `ETDRK4`, `SSPRK3`, `RK4`, `integrate` and `observed_order`
from the repository, and Exponax 0.2.1 through `uv run --with exponax==0.2.1` (project environment
unchanged). Fourier, dealiasing, models and AD in JAX; Chebyshev, Shen, Orr-Sommerfeld and SEM in
float64 NumPy/SciPy with the formulas of section 3 (the Orr-Sommerfeld `critical_point` also in JAX
`solve` + `eigvals`, the tabulated route). Findings that fixed the design:

1. Fourier exactness needs exact-phase data (section 8, P06-C01); rounded abscissae made the reference
   the dominant error (ratios up to 21).
2. Chebyshev differentiation with the trigonometric difference identity and negative-sum diagonal is
   within 0.22 of tolerance up to N = 64 and 0.68 at N = 128; N <= 64 in tests.
3. Both dealiasing rules are exact Galerkin truncations at round-off (ratios at most 0.0051); the plain
   product misses by order 1 to 10. Pile-up needs `nu = 0.01` at N = 64 for a clean `P` separation.
4. Invariants: 2D advective form conserves E and Z semi-discretely only when dealiased (aliased ratios
   2e9 and more); 3D rotational form conserves E and H for every rule. RK4 drift is superconvergent
   (order 5) and too small for a 2D energy fit; SSPRK3 gives clean order 3 in 2D and 3D. In 3D the
   aliased run's drift also converges at order 3 (fits 2.938, 3.082), so no 3D negative control.
5. Kolmogorov: the nonlinear term at the laminar state is exactly 0.0; fixed-point defect 5.5e-11 over
   100 ETDRK4 steps (ratio 0.0014).
6. Exponax agreement at round-off requires the same cutoff: the default fraction 2/3 keeps
   `|k| <= 41` at N = 128 (`(2/3) 64 - 1 = 41.67`), the standard rule keeps 42; with fraction 43/64
   both keep 42. Contours of 16 and 32 points both agree (ratios 0.0007 to 0.0016).
7. Orr-Sommerfeld: `Re_c` converges to 5772.2217 by N = 48 (measured, not a reference value, and never
   written into a test);
   generalized SciPy and JAX `solve` + `eigvals` agree to 1.3e-4 at N = 48 to 56; round-off growth of
   `D^4` limits N to about 56.
8. SEM: exponential convergence in p in 1D and 2D (R^2 0.990 to 0.999); exact on degree-p solutions;
   matrix-free tensor kernel equals the assembled Kronecker form (ratios at most 0.0096).
9. AD: section 6 table; checkpointed gradient equals plain to 1.0e-17.
10. Mean conservation: Burgers drift 2.2e-16, KS 0.0, 3D 0.0 (ETDRK4, smoke configurations).

## 11. Reference keys

| Key | Criterion | Status now | Route | Plan |
| --- | --- | --- | --- | --- |
| `orszag1971_re_c` | P06-C07 | UNVERIFIED (seed) | rule 2 (tabulated: no closed-form dispersion relation; the value is a numerical eigenvalue computation) | provenance-auditor (step P) tries the open sources: author pages, Cambridge Core open archive, any arXiv or institutional copy of Orszag 1971 (doi:10.1017/S0022112071002842, which resolves and points to "Accurate solution of the Orr-Sommerfeld stability equation", Orszag, JFM 1971). Readable: record value, band from the printed digits, locator, quote, VERIFIED. Not readable: stays UNVERIFIED, BLOCKERS.md entry, `gate.py --block 06 P06-C07 --kind reference` |
| `hiocfd_tgv1600` (split: `series`, `peak_dissipation`, `peak_time`) | P06-C09 (gpu) | UNVERIFIED (seed) | rule 2 (tabulated time series) | auditor reads the HiOCFD case page (https://how4.cenaero.be/content/bs1-dns-taylor-green-vortex-re1600 answers HTTP 200 and links the case PDF `BS1_TaylorGreenVortexRe1600.pdf`) and the spectral 512^3 dissipation file. `series`: CSV `references/data/hiocfd_tgv1600_series.csv` (columns `t`, `eps`) with a provenance header and its sha256 in the entry; `peak_dissipation` and `peak_time`: scalars as printed by the source, or the maximum row of the file (locator states which) |

No other key: every other expected value is derived inside its test (section 1, decision 5), so
rule 1 entries are not needed (no criterion lists such a key).

`hiocfd_tgv1600` is split rather than kept as one sha256 table. Reason: P06-C09 makes three assertions
with different units and tolerances (peak dissipation, peak time, series deviation), and one registry
entry carries one `band` and one `band_kind`; a table entry would force one band onto all three. The
gate.py split-key rule applies: `phase_gates.json` keeps the key name `hiocfd_tgv1600`, which counts as
VERIFIED only when all three leaves are. Bands: published if the source states one, otherwise
`band_kind = "proposed"` with an entry in docs/decisions/phase06-contract-amendments.md.

Seed-test bookkeeping (docs/decisions/gates.md; tests/harness/test_provenance.py as merged from main):
the step P commit that touches the registry updates, in the same commit, `VERIFIED_KEYS` with
`"tabulated"` for each key or leaf it verifies (`orszag1971_re_c`, `hiocfd_tgv1600.series`,
`.peak_dissipation`, `.peak_time`; none is derived), `ADDED_KEYS` with the three leaves
`hiocfd_tgv1600.series`, `hiocfd_tgv1600.peak_dissipation`, `hiocfd_tgv1600.peak_time`, and
`SPLIT_KEYS` with `hiocfd_tgv1600`. The split and the additions happen even if every leaf stays
UNVERIFIED, because the leaf set must match exactly; unverified leaves stay in the seed state
(`value = nan`, empty quote). `orszag1971_re_c` is neither split nor added. Step P of Phase 06 runs
after the step P of Phases 03 and 05, one after another under the conductor (section 14), and runs
`uv run pytest tests/harness/test_provenance.py -q` and `uv run python scripts/guard_tests.py` before its
commit.

## 12. Algorithm references (DOIs checked 2026-11-19)

Each DOI below returned `responseCode 1` from `https://doi.org/api/handles/<doi>` and the Crossref
(or DataCite) record shows the cited title and authors:

- Orszag 1971, JFM 50, Orr-Sommerfeld: doi:10.1017/S0022112071002842.
- Orszag 1971, J. Atmos. Sci. 28, 2/3 rule: doi:10.1175/1520-0469(1971)028<1074:OTEOAI>2.0.CO;2.
- Patterson and Orszag 1971, Phys. Fluids 14, 3/2 padding: doi:10.1063/1.1693365.
- Orszag and Patterson 1972, PRL 28, pseudo-spectral 3D turbulence: doi:10.1103/PhysRevLett.28.76.
- Gottlieb and Orszag 1977, Numerical Analysis of Spectral Methods: doi:10.1137/1.9781611970425.
- Canuto, Hussaini, Quarteroni and Zang 2006, Spectral Methods (Fundamentals): doi:10.1007/978-3-540-30726-6.
- Trefethen 2000, Spectral Methods in MATLAB: doi:10.1137/1.9780898719598.
- Weideman and Reddy 2000, ACM TOMS 26 (negative-sum diagonal): doi:10.1145/365723.365727.
- Baltensperger and Trummer 2003, SIAM J. Sci. Comput. 24 (accurate differences): doi:10.1137/S1064827501388182.
- Shen 1994 (Legendre-Galerkin): doi:10.1137/0915089; Shen 1995 (Chebyshev-Galerkin): doi:10.1137/0916006.
- Dongarra, Straughan and Walker 1996 (spurious modes, Chebyshev tau-QZ): doi:10.1016/S0168-9274(96)00049-9.
- Patera 1984, JCP 54 (spectral element): doi:10.1016/0021-9991(84)90128-1.
- Deville, Fischer and Mund 2002: doi:10.1017/CBO9780511546792.
- Karniadakis and Sherwin 2005: doi:10.1093/acprof:oso/9780198528692.001.0001.
- Golub and Welsch 1969 (Gauss rules): doi:10.1090/S0025-5718-69-99647-1.
- Cooley and Tukey 1965: doi:10.1090/S0025-5718-1965-0178586-1; Higham 2002 (FFT error, gamma_n):
  doi:10.1137/1.9780898718027.
- Kraichnan 1967 (2D invariants): doi:10.1063/1.1762301; Moffatt 1969 (helicity): doi:10.1017/S0022112069000991.
- Platt, Sirovich and Fitzmaurice 1991 (Kolmogorov flow): doi:10.1063/1.858074.
- Brachet, Meiron, Orszag, Nickel et al. 1983 (Taylor-Green): doi:10.1017/S0022112083001159; Wang et al.
  2013 (HiOCFD workshop summary): doi:10.1002/fld.3767.
- Kassam and Trefethen 2005: doi:10.1137/S1064827502410633; Cox and Matthews 2002: doi:10.1006/jcph.2002.6995.
- Koehler, Niedermayr, Westermann and Thuerey 2024, APEBench (Exponax): doi:10.48550/arXiv.2411.00180
  (DataCite record).

## 13. Interface proposals and dependency change

Core interfaces: none. Fits as they are: `FourierGrid` and `FourierChebyshevGrid` implement
`AbstractGrid` with `halo = 0`; `SEMMesh` implements `AbstractMesh` (`cells` holds the gather map);
derivative operators implement `AbstractOperator` with `order = stencil_width = None`; the ETD linear
part is injected exactly as in Phase 02.

Dependency change (conductor, build step 0, Q1 accepted): add `"exponax==0.2.1"` to
`[dependency-groups] dev` in pyproject.toml and run `uv lock`. Measured without touching the worktree
lock (a copy of pyproject.toml and uv.lock in the session scratch directory, `uv lock --dry-run`
reported "Lockfile changes detected", then `uv lock` on the copy and `diff --strip-trailing-cr`):

- uv.lock changes in exactly two lines, both in the `cfdlab` package entry: `{ name = "exponax" }` in
  its `dev` dependency-group list and `{ name = "exponax", specifier = "==0.2.1" }` in
  `[package.metadata.requires-dev]`. The package count stays 142; no version of any package changes
  (exponax 0.2.1 and its dependencies are already locked through the `oracle` extra).
- Every frozen dev sync (`uv sync --frozen`, the default `dev` group) gains 8 packages, measured by
  `uv export --frozen --no-hashes --group dev` with and without `--extra oracle` (123 to 131 lines):
  exponax 0.2.1, matplotlib 3.11.2, contourpy 1.4.0, cycler 0.12.1, fonttools 4.68.0, kiwisolver 1.5.1,
  pillow 13.0.0, pyparsing 3.3.3. (The ephemeral `uv run --with exponax==0.2.1` environment of
  revision 1 installed 21 packages because it starts from an empty overlay; that count is not the sync
  impact.)

Step 0 records this in a new docs/decisions/deps.md entry "2026-11-19 Phase 06: exponax 0.2.1 in the
dev group" stating: MIT licence (read from `exponax-0.2.1.dist-info/licenses/LICENSE.txt`, copyright
2024 Felix Koehler); role: in-process test oracle for P06-C06 only, imported by
tests/validation/spectral/test_exponax_oracle.py and never by `src/cfdlab` (not GPL, so not a
`gpl_oracles` subprocess oracle and no NOTICE code entry; cited in NOTICE as APEBench,
doi:10.48550/arXiv.2411.00180); pin `==0.2.1`; the two-line lock change and the eight added sync
packages above; resolution with the pinned jax 0.12.0.1, equinox 0.13.8 and jaxtyping 0.3.11 unchanged.

## 14. Merge coordination (Phases 03 and 05 are designed concurrently)

| Shared file | Phase 06 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | one appended line `*SPECTRAL_ENTRIES,` in `ALL` (step 10), plus its import line `from cfdlab.spectral.cases import SPECTRAL_ENTRIES` at its sorted position in the import block (ruff I is enabled; the only non-`ALL` line, accepted in review 2). Precondition (conductor ruling, review 2): before step 10 starts, the conductor checks on main that `ALL` is the multi-line tuple literal of per-family splats left by Phase 03 step 9, `ALL: tuple[SolverEntry, ...] = (
    *FV1D_ROWS,
)` (plus any Phase 05 splats); if not, step 10 does not start | multi-writer, append-only (Phase 05 section 14): one splat line in `ALL` per commit, never editing or reordering an existing line; the conductor merges branches serially and runs the fast tier after each merge; row keys are disjoint (`spectral.*`) |
| tests/unit/registry/test_entries.py | none | owned by Phase 03; counts only `family="fv"` rows, never `len(ALL)`; every family's registry tests count only their own family's rows (Phase 06: `test_spectral_rows.py` counts `family="spectral"`, 5 rows) |
| tests/unit/registry/test_spectral_rows.py | created by step 10 (one case per row; counts only `family="spectral"` rows) | single writer (Phase 06); Phase 03 and 05 keep their own row files |
| src/cfdlab/registry/admodes.py | none: read-only, imported by Phase 06 tests | owned by Phase 03 (its build step 9); Phase 06 steps 10 and 19 start only when it is on main |
| src/cfdlab/references/registry.toml, src/cfdlab/references/data/, tests/harness/test_provenance.py | step P: `hiocfd_tgv1600` split into three leaves (CSV for `series`), `orszag1971_re_c` verified or left in the seed state; `VERIFIED_KEYS`, `ADDED_KEYS`, `SPLIT_KEYS` updated in the same commit | the step P of Phases 03, 05 and 06 run one after another under the conductor, never in parallel; the seed test's leaf set must match exactly after each |
| docs/decisions/index.md | toctree entry `phase06-contract-amendments` (step 0) | step 0 only, plus conductor amendments; the Phase 03 and 05 step 0 entries (`fv`, `phase03-contract-amendments`, Phase 05 files) are kept, Phase 06 only appends its line |
| docs/decisions/invariants.md | one appended entry "Phase 06 spectral properties" (step 0) | append-only, dated headings, no edits to other entries |
| docs/decisions/deps.md | one appended entry (exponax, step 0) | append-only |
| tests/invariants/test_steady_state.py | `test_steady_state_spectral[entry]` (step 16) | multi-writer, append-only (section 8 P06-C05): first merger creates, the other appends; only a missing import line may be added to the top block |
| src/cfdlab/testing/invariants.py | none | CATALOG unchanged by Phase 06 |
| tests/unit/testing/test_invariants.py | none | |
| src/cfdlab/testing/fixtures.py | none | `HARNESS_ENTRIES` unchanged |
| tests/invariants/test_generated_invariants.py | none (picks up new rows) | parameter count is not pinned |
| pyproject.toml, uv.lock | exponax in the dev group (step 0) | conductor only, separate commit |
| scripts/vast/queue.txt | one appended line for P06-C09 (step 20) | append-only |
| NOTICE, docs/api/index.md, package `__init__` files, PROGRESS.md | references and exports returned by workers | conductor only |

Phase 06 imports no Phase 03 or 05 module and edits none of their files.

## 15. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff
format, pyright, its tests and the fast tier, then a commit `06/<module>: ...`. Steps run in parallel
worktrees from main, at most 3 at a time; within a wave no two steps edit the same file.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: docs/decisions/invariants.md entry (section 7 scoped exception); docs/decisions/deps.md entry and exponax in the dev group with `uv lock` (section 13); new stub docs/decisions/phase06-contract-amendments.md (title "Phase 06 contract amendments" only); `phase06-contract-amendments` appended to the toctree of docs/decisions/index.md (no other new decision file in Phase 06). Check: `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: `orszag1971_re_c` and `hiocfd_tgv1600` with the bookkeeping of section 11 in the same commit; BLOCKERS.md and `gate.py --block 06 CID --kind reference` for what stays UNVERIFIED | contract OK; the step P of Phases 03 and 05 finished |
| 1 | spectral/fourier.py, tests/unit/spectral/test_fourier.py | none |
| 2 | spectral/chebyshev.py, test_chebyshev.py | none |
| 3 | sem/gll.py, tests/unit/sem/test_gll_unit.py | none |
| 4 | spectral/dealias.py, test_dealias.py (product cases of P06-C03) | 1 |
| 5 | spectral/shen.py, test_shen.py | 2 |
| 6 | sem/mesh.py, test_mesh.py | 3 |
| 7 | spectral/ad.py (`rollout_objective`), test_ad_helpers.py (test-local toy model `ToyDecay`; neither imports `cfdlab.registry`) | none |
| 8 | spectral/channel.py, test_channel.py | 1, 2 |
| 9 | sem/poisson.py, test_poisson_unit.py | 3, 6 |
| 10 | one commit, one worker: spectral/models1d.py, spectral/ns2d.py, spectral/ns3d.py (the five final models and the observables), spectral/cases.py (`SPECTRAL_ENTRIES`, smoke cases), the two appended lines of registry/entries.py, and their unit tests tests/unit/spectral/{test_models1d.py, test_ns2d.py, test_ns3d.py, test_cases.py} plus tests/unit/registry/test_spectral_rows.py. Merged as one unit so that no commit adds a final `AbstractModel` subclass without its registry row (tests/unit/core/test_class_hierarchy.py) and the fast tier, including test_generated_invariants.py with its stop-and-amend rule (section 4), is green in that commit | 1, 4, 7; Phase 03 step 9 on main |
| 11 | spectral/orr_sommerfeld.py, test_orr_sommerfeld.py | 2 |
| 12 | tests/verification/spectral/test_exponential.py (P06-C02) | 1, 2, 5 |
| 13 | tests/unit/spectral/test_dealias.py pile-up case (P06-C03) | 4, 10 |
| 14 | tests/invariants/test_spectral_invariants.py (P06-C04) | 0, 10 |
| 15 | tests/validation/spectral/test_exponax_oracle.py (P06-C06) | 0, 10 |
| 16 | tests/invariants/test_steady_state.py, `test_steady_state_spectral` (P06-C05; create or append, section 8) | 10 |
| 17 | tests/validation/spectral/test_orr_sommerfeld.py (P06-C07) | 8, 11, P |
| 18 | tests/verification/sem/test_gll.py, test_sem_poisson.py (P06-C08) | 3, 6, 9 |
| 19 | tests/ad/test_spectral_ad.py | 7, 10; Phase 03 step 9 on main |
| 20 | tests/validation/spectral/test_tgv1600.py (P06-C09, gpu) and its queue line | 10, P |

Waves (at most 3 workers each, every dependency in an earlier wave): A = {1, 2, 3}; B = {4, 5, 6};
C = {7, 8, 9}; D = {10, 11, 12}; E = {13, 14, 15}; F = {16, 17, 18}; G = {19, 20}. Step 0 precedes
wave A; step P runs beside the waves (serially after the step P of Phases 03 and 05) and gates only
steps 17 and 20. Steps 10 and 19 also wait for Phase 03 step 9 (`cfdlab.registry.admodes` and the
first entries.py rows) on main. Files with two writers inside Phase 06: tests/unit/spectral/test_dealias.py
(steps 4 and 13, waves B and E, sequential); entries.py has one Phase 06 writer (step 10). Then the
reviewer pass, `gate.py --check 06`, the verifier.

## 16. How the phase closes

- `gate.py --check 06` must show C01 to C06 and C08 passing. P06-C07 passes if the auditor verified
  `orszag1971_re_c`; otherwise it is reference-blocked (`--kind reference`, BLOCKERS.md entry), its
  slow test fails with `UnverifiedReference` and the line reads "blocked: unverified reference";
  the registry-free C07 tests still run and must pass (they are in the same file and are reported in
  the evidence).
- P06-C09 is `env = "gpu"`: pending with its queue line; it does not enter `--check` on CPU.
- `gate.py --mark 06` after a verifier PASS gives `passed_with_blocks` if C07 is reference-blocked,
  else `passed`; either is green for dependents (human standing rule 3). No block of kind `other` is
  planned.

## 17. Risks and open questions (with recommended rulings)

1. exponax in the gate environment. Ruled (review 1): accepted, subject to the deps.md entry and the
   measured impact of section 13 (two uv.lock lines, eight added packages in every frozen dev sync).
2. Shared tests/invariants/test_steady_state.py with Phase 05. Ruled (review 1 gap 3): append-only,
   one function per phase (`test_steady_state_spectral` here), ids in section 8 P06-C05.
3. AD mode check location. Ruled (review 1 gap 2): Phase 06 reuses Phase 03's
   `cfdlab.registry.admodes.require_ad_mode(entry, mode) -> Case`; `cfdlab.spectral.ad` keeps only
   `rollout_objective` (no mode check, no registry import). Phase 05's planned `cfdlab.testing.ad`
   helper is outside this contract.
4. P06-C04 stepper. Ruled accepted (review 1): accept SSPRK3 (drift order = stepper order 3) and the
   semi-discrete round-off checks as the meaning of "conserved to time-integrator error"; RK4 is
   rejected by measurement (section 8).
5. No 3D aliased negative control (rotational form conserves E and H on the grid). Ruled accepted: the 2D negative controls carry the dealiasing dependence.
6. Coefficient-space states exclude `translation` and `free_stream`. Ruled accepted; a
   physical-space variant would lose the Phase 02 ETD steppers that P06-C06 needs.
7. Thin margins: P06-C04 energy margin 36.9, C08 1d_e4 margin 191, C03 dealiased pile-up index 0.734
   (1.36 below the threshold 1). Mitigation: measured configurations are fixed here; any change is
   an amendment with measurements, never a retry.
8. P06-C09 design is incomplete by construction (GPU, reference not yet read): N = 256 against a
   512^3 reference, `dt = 1e-3`, and the band are proposals; the auditor's reading of the reference
   file decides the three bands of the split key (published if the file states one, else `proposed`
   with an amendment entry). Recommendation: keep C09 pending and revisit at queue time.
9. Orr-Sommerfeld reproducibility: `Re_c` differs by up to 1.3e-4 between eigen solvers at N = 48 to 56.
   Recommendation: the registry band (if VERIFIED) is the printed precision of Orszag's value, which
   the auditor records; if the printed precision is finer than 1e-3, P06-C07 uses N = 48 and the
   amendment process applies.
10. Smoke-case RNG. Recommendation: accept explicit `numpy.random.default_rng(seed)` at construction
    (setup-time data, never traced), as recorded in section 2.2.
