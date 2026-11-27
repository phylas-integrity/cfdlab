# Phase 01: grids, fields, boundary conditions, finite differences

Contract for criteria P01-C01 to P01-C09 (`phase_gates.json`, phase `01`, depends on `00`) and
KICKOFF_FULL.md Appendix F row 01. Status: revision 2 (closes verifier review 1: second-derivative
and all order-test levels re-audited and measured, round-off scales for flux, residual and symbol
tests, fixed-monomial tightness checks, named free_stream tests, mimetic decision record, IC-1
migration measured, pytest import-mode fix measured, parallel-worktree build rules), awaiting
CONTRACT-OK.

## 1. Scope and summary

Phase 01 builds the static geometry and the linear spatial operators every later phase uses:

- grids: uniform, stretched (tanh and sinh maps), staggered MAC, Chebyshev Gauss-Lobatto;
- meshes: simplex and quad/hex meshes with static connectivity, array-dict conversion;
- particles: a fixed-capacity container with an active mask and an overflow flag;
- fields: validated construction and location-checked arithmetic on `Field`;
- boundary conditions: ghost families (periodic, Dirichlet, Neumann, no-slip, inflow, convective
  outflow) and one weak family (penalty Dirichlet);
- finite differences: central 2/4/6, Lele compact 4/6, upwind 1/3, MAC mimetic operators,
  Fourier symbols;
- verification support: SymPy MMS code generation and a dense affine solve for small MMS problems;
- the `free_stream` invariant check (deferred from Phase 0); `rotation_reflection` is re-deferred
  to Phase 04 (section 9).

Decisions that shape everything else:

1. Two operator layers (section 6.1). Array-level stencil objects (`CentralDifference`,
   `CompactDifference`, `UpwindDifference`) are final `eqx.Module`s with `apply_padded` and
   `apply_periodic`; the D4 convergence example works unchanged. The Field-level operator is one
   final class, `Derivative(AbstractOperator)`, which receives a stencil and a boundary condition
   by injection.
2. One interface change, IC-1 (section 13): `AbstractOperator.order` and `stencil_width` become
   `AbstractVar[int | None]` instead of `AbstractClassVar[int | None]`, because the order of a
   `Derivative` is a property of the injected stencil, not of the class.
3. Ghost closures are polynomial: the ghost values are values of one polynomial fixed by the
   boundary datum and interior cells, with degree `p - 1` for Dirichlet-type rules and `p` for
   Neumann-type rules (section 5.2). With this choice the design-order face interpolant reproduces
   the Dirichlet datum exactly and the design-order face derivative reproduces the Neumann datum
   exactly. This is what makes "wall net normal flux zero" (P01-C03) a round-off statement.
   A NumPy prototype of exactly this closure (section 11) gives design order in L-infinity on
   1D and 2D Poisson MMS for p = 2, 4, 6.
4. Poisson and advection-diffusion MMS problems (P01-C04, P01-C09) are solved with a dense LU
   (`lineax.LU`) on the matrix materialized by `jax.jacfwd` of the affine residual, at most
   2304 unknowns. Phase 02 iterative solvers are not needed and not anticipated.
5. No `SolverEntry` is registered in Phase 01. `registry.ALL` stays `()`. Rule (c) of the class
   hierarchy test is vacuous for this phase. The generated invariant test gains one harness
   fixture entry claiming `free_stream`.
6. No reference keys. Every expected value is derived analytically or by exact rational
   arithmetic (section 12).

## 2. Conventions used in every module

Measured in this design session (pyright and Python in the project env; probe files lived in the
session scratchpad, except one probe that was placed under src/cfdlab for pyright's config,
run, and deleted; `git status` was clean afterwards):

- An `AbstractVar[T]` implemented by a property works at runtime in Equinox 0.13.8, but pyright
  reports `reportIncompatibleVariableOverride` ("property is not assignable to int") and a
  missing constructor argument. An implementing field whose declared type is narrower than the
  base (`order: int` for `AbstractVar[int | None]`) is also rejected ("Variable is mutable so
  its type is invariant"). An implementing field with exactly the base type passes with 0 errors.
  Rule: implement every `AbstractVar` with an `eqx.field(static=True)` of exactly the declared
  type. Derived values (for example `ndim = len(shape)`) are set in a custom `__init__`;
  `__check_init__` still runs after a custom `__init__` (measured).
- For a synthetic base with `order: AbstractVar[int | None]` (the IC-1 shape), three
  implementation forms were checked: `order: ClassVar[int | None] = 2` fails pyright ("Class
  variable overrides instance variable", reportIncompatibleVariableOverride); `order: int | None =
  eqx.field(static=True, init=False, default=2)` passes pyright with 0 errors and instantiates
  with `order == 2`; a static field assigned in a custom `__init__` also passes. At runtime an
  unannotated class attribute (`order = None`, the `Triple` pattern in
  tests/unit/core/test_interfaces.py) satisfies the AbstractVar, a subclass without `order` raises
  "Can't instantiate abstract class ... with abstract attributes {'order', 'stencil_width'}", and
  `dataclasses.fields` of the base is `[]`. Fixed-order operators therefore use the `init=False`
  default form; ClassVar implementations of `order` are not allowed after IC-1.
- Same rule for `AbstractClassVar`: `kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"`,
  that is the full base Literal, not `ClassVar[Literal["ghost"]]`.
- Modules declaring `AbstractVar` or `AbstractClassVar` never use `from __future__ import
  annotations` (docs/decisions/interfaces.md). Phase 01 declares none outside core, but the
  implementing modules also avoid it so the rule never needs case analysis. Exception: the
  existing `src/cfdlab/testing/fixtures.py` keeps its `from __future__ import annotations` line (it
  declares no AbstractVar); step 22 leaves it as is.
- Tuples of per-axis arrays use the anonymous dimension `" _"` (for example
  `tuple[Float[Array, " _"], ...]`): a named dimension binds across all tuple elements under the hook,
  so anisotropic grids would fail (measured in step 2).
- The jaxtyping/beartype hook checks every call at test time. Static float tuples are annotated
  `tuple[float | int, ...]` and coerced with `float()` in `__init__` (beartype does not accept
  `int` for `float`). No `numpy.typing.ArrayLike`. Callables stored in modules are annotated
  with `collections.abc.Callable[..., Any]` aliases.
- Objects with a custom `__init__` are never updated with `dataclasses.replace` (it calls the
  custom `__init__` with the wrong signature); use `eqx.tree_at`.
- Library code is dtype-generic: coordinates use the JAX default float dtype; stencil weights are
  exact `fractions.Fraction`s converted to Python floats at apply time, so float32 data stays
  float32. Verification runs in float64 (tests/conftest.py enables x64).
- Static configuration is validated in `__check_init__` (or in `__init__` before assignment when
  a derived field depends on it) and raises `ValueError` with the offending value. Shape checks
  that depend on a `Field` happen at trace time (static shapes) and raise `ValueError`.
- `eqx.filter_jit` only at public API boundaries; Phase 01 operators are plain functions of
  modules and arrays and are jitted by their callers.
- Each module docstring states discretization, design order, AD modes, claimed invariants and
  known limitations (CODING_STANDARDS). Package `__init__.py` re-exports, NOTICE and
  docs/api/index.md are shared files updated by the conductor at merge (section 14); workers list
  the exports, references and automodule entries in their return instead.
- Tests and in-library imports use full module paths (`from cfdlab.grids.uniform import
  UniformGrid`), never package re-exports, so a step works before the conductor updates
  `__init__.py`.

Dimension names: grids and fields use `*pts`, `ndim`, `ncomp`; array-level operators use
`*shape` when input and output shapes agree and `...` when they differ (padded input).

## 3. Grids (`src/cfdlab/grids/`)

All four grids are logically rectangular tensor products. Every array they return is computed
on demand from static configuration, so a grid has no array leaves: a `Field` on a grid flattens
to exactly one leaf (`data`), which is what makes plain `jax.jit`, `jax.vmap` and `jax.grad`
work on it (P01-C02).

Common location semantics on a grid with `n_d` cells along axis `d`:

| Location | Point shape | Coordinates | `measure` |
| --- | --- | --- | --- |
| `"cell"` | `(n_0, ..., n_{D-1})` | cell centers (definition per grid) | cell volumes |
| `"node"` | `(n_0 + 1, ...)` | cell corners | dual volumes (Chebyshev: Clenshaw-Curtis weights) |
| `"face{d}"`, `d < ndim` | `n_d + 1` along `d`, `n_e` along `e != d` | node coordinate along `d`, centers elsewhere | face areas (product of cell widths along `e != d`) |

Faces of family `face{d}` have unit normal `e_d`. Other locations (`"particle"`, `"dof"`, faces
with `d >= ndim`) raise `ValueError`. The staggered grid changes the counts on periodic axes
(section 3.3).

Shared private helper `grids/_tensor.py` (no public API):

```python
def tensor_coordinates(
    nodes_1d: tuple[Float[Array, " _"], ...],
    centers_1d: tuple[Float[Array, " _"], ...],
    location: Location,
    periodic: tuple[bool, ...],
) -> Float[Array, "*pts ndim"]: ...
def tensor_measure(
    nodes_1d: tuple[Float[Array, " _"], ...], location: Location, periodic: tuple[bool, ...]
) -> Float[Array, "*pts"]: ...
def check_location(location: Location, ndim: int) -> int | None: ...  # returns face axis or None
```

### 3.1 `grids/uniform.py`

```python
class UniformGrid(AbstractGrid):  # final; implements AbstractGrid
    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)  # set in __init__ from len(shape)

    def __init__(
        self, shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...], halo: int
    ) -> None: ...
    def __check_init__(self) -> None: ...
    # 1 <= ndim <= 3; len(lower) == len(upper) == ndim; every n_d >= 1; upper_d > lower_d; halo >= 0
    @property
    def spacing(self) -> tuple[float, ...]: ...  # h_d = (upper_d - lower_d) / n_d
    @property
    def volume(self) -> float: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...
```

Cell centers `x_i = lower + (i + 1/2) h`, nodes `lower + i h`. The D4 example
`UniformGrid(shape=(n,), lower=(0.0,), upper=(2 * jnp.pi,), halo=order // 2)` and
`float(g.spacing[0])` work as written.

### 3.2 `grids/stretched.py`

Per-axis maps from the computational coordinate `xi in [0, 1]` to `x in [lower, upper]`
(Vinokur 1983, doi:10.1016/0021-9991(83)90065-7; Thompson, Warsi and Mastin, Numerical Grid
Generation, 1985):

- `"uniform"`: `s(xi) = xi`;
- `"tanh"` (clusters at both ends, wall-resolved): `s(xi) = 1/2 (1 + tanh(beta (2 xi - 1)) / tanh(beta))`;
- `"sinh"` (clusters at the center): `s(xi) = 1/2 (1 + sinh(beta (2 xi - 1)) / sinh(beta))`;

with `x = lower + (upper - lower) s(xi)`. Jacobians `dx/dxi` are evaluated analytically:
`tanh`: `L beta sech^2(beta (2 xi - 1)) / tanh(beta)`, `sinh`: `L beta cosh(beta (2 xi - 1)) / sinh(beta)`.
Both are strictly positive for `beta > 0`; the smallest value (tanh at the ends) is
`L beta sech^2(beta) / tanh(beta)`, 9.1e-4 L at `beta = 5` and 8.2e-8 L at `beta = 10`.

```python
StretchMap: TypeAlias = Literal["uniform", "tanh", "sinh"]


class StretchedGrid(AbstractGrid):  # final; implements AbstractGrid
    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    maps: tuple[StretchMap, ...] = eqx.field(static=True)
    betas: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        lower: tuple[float | int, ...],
        upper: tuple[float | int, ...],
        maps: tuple[StretchMap, ...],
        betas: tuple[float | int, ...],
        halo: int,
    ) -> None: ...
    def __check_init__(self) -> None: ...
    # UniformGrid checks plus: len(maps) == len(betas) == ndim; 0 < beta <= 10 for tanh/sinh, beta ignored
    # (must be 0.0) for "uniform"
    @property
    def computational_spacing(self) -> tuple[float, ...]: ...  # 1 / n_d
    def map(self, xi: Float[Array, " n"], axis: int) -> Float[Array, " n"]: ...  # valid outside [0, 1]
    def jacobian(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # dx_d / dxi_d at the points
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...
```

Cell centers are images of computational centers, `x(xi_{i+1/2})`, not physical midpoints, so
finite differences in `xi` act on a smooth function and keep their order; the chain rule
`du/dx = (1 / x_xi) du/dxi` uses the analytic `jacobian("cell")`. Cell volumes are node
differences, so their sum telescopes to `upper - lower`. `map` accepts points outside `[0, 1]`
(ghost-cell coordinates, used by exact-ghost tests). The upper bound `beta <= 10` keeps the
smallest Jacobian above 1e-7 L. Second derivatives on stretched grids are not provided in
Phase 01 (`Derivative` raises `ValueError`; no Phase 01 criterion needs them).

### 3.3 `grids/staggered.py`

Marker-and-cell grid (Harlow and Welch 1965, doi:10.1063/1.1761178): pressure-like scalars at
`"cell"`, velocity component `d` at `"face{d}"`, 2D streamfunction and vorticity at `"node"`.

```python
class StaggeredGrid(AbstractGrid):  # final; implements AbstractGrid
    shape: tuple[int, ...] = eqx.field(static=True)
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    periodic: tuple[bool, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)
    ndim: int = eqx.field(static=True)

    def __init__(
        self,
        shape: tuple[int, ...],
        lower: tuple[float | int, ...],
        upper: tuple[float | int, ...],
        periodic: tuple[bool, ...],
        halo: int,
    ) -> None: ...
    def __check_init__(self) -> None: ...  # UniformGrid checks plus len(periodic) == ndim; n_d >= 2
    @property
    def spacing(self) -> tuple[float, ...]: ...
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...
```

On a periodic axis the face and node counts are `n_d` (the face at `upper` is the face at
`lower`); on a wall axis they are `n_d + 1`. Wall-axis boundary faces carry the wall normal
velocity as a dof.

### 3.4 `grids/chebyshev.py`

Tensor-product Chebyshev Gauss-Lobatto nodes, ascending, computed with the sine form
`x_j = sin(pi (2 j - N) / (2 N))`, `j = 0..N` on `[-1, 1]`, then mapped affinely. The sine form
makes the nodes exactly antisymmetric and the endpoints exact (Trefethen, Spectral Methods in
MATLAB, SIAM 2000, doi:10.1137/1.9780898719598, ch. 6). `measure("node")` is the tensor product
of Clenshaw-Curtis weights (Clenshaw and Curtis 1960, doi:10.1007/BF01386223; explicit formula of
Waldvogel 2006, doi:10.1007/s10543-006-0045-4), which integrate polynomials of degree `N` exactly
(degree `N + 1` for even `N`). `"cell"` points are midpoints of node intervals with volumes equal
to node differences.

```python
class ChebyshevGrid(AbstractGrid):  # final; implements AbstractGrid
    shape: tuple[int, ...] = eqx.field(static=True)  # N_d intervals, N_d + 1 nodes
    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    halo: int = eqx.field(static=True)  # must be 0
    ndim: int = eqx.field(static=True)

    def __init__(
        self, shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]
    ) -> None: ...
    def __check_init__(self) -> None: ...  # UniformGrid checks plus N_d >= 2 and halo == 0
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...
```

Differentiation matrices, transforms and mixed Fourier-Chebyshev grids belong to Phase 06.

## 4. Meshes, particles and fields

### 4.1 `meshes/simplex.py`

```python
class SimplexMesh(AbstractMesh):  # final; implements AbstractMesh
    nodes: Float[Array, "n_nodes ndim"]
    cells: Int[Array, "n_cells n_vert"]  # n_vert = ndim + 1, positively oriented
    facets: Int[Array, "n_facets ndim"]  # derived in __init__ (NumPy, outside jit)
    cell_facets: Int[Array, "n_cells n_vert"]  # facet opposite local vertex k
    facet_cells: Int[Array, "n_facets 2"]  # -1 marks a boundary facet
    ndim: int = eqx.field(static=True)

    def __init__(self, nodes: Float[Array, "n_nodes ndim"], cells: Int[Array, "n_cells n_vert"]) -> None: ...
    def __check_init__(self) -> None: ...  # ndim in (2, 3); cells.shape[1] == ndim + 1; integer dtype
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "node": nodes; "cell": centroids
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # "cell": volumes; "node": lumped V/(ndim+1)
    def facet_normals(self) -> Float[Array, "n_cells n_vert ndim"]: ...  # outward area-weighted normal per local facet
    def boundary_nodes(self) -> Int[Array, " n_bnd"]: ...


def check_simplex_mesh(mesh: SimplexMesh) -> None: ...  # outside jit: index range, positive volumes; ValueError
# (quad.py has check_quad_mesh(mesh: QuadMesh); one function per module so simplex.py never imports quad.py)
def structured_simplex_mesh(
    shape: tuple[int, ...], lower: tuple[float | int, ...], upper: tuple[float | int, ...]
) -> SimplexMesh: ...  # 2 triangles per square, 6 Kuhn tets per cube
```

Connectivity is static: it is fixed at construction (NumPy, concrete arrays; constructing inside
jit raises `ValueError`). Under transforms the integer arrays are leaves, so Field-level
transforms on mesh fields use `eqx.filter_jit`, `eqx.filter_vmap` and `eqx.filter_grad`.
Other locations raise `ValueError`.

### 4.2 `meshes/quad.py`

`QuadMesh(AbstractMesh)`, final, same fields with `n_vert = 2**ndim` (quadrilaterals in 2D in
counterclockwise order, hexahedra in 3D in the VTK order). Volumes by 2-point (2D) and
2x2x2-point (3D) Gauss quadrature of the bilinear or trilinear Jacobian determinant, exact for
these maps (the determinant has degree at most 2 per variable). `facet_normals` uses the
bilinear face normals integrated the same way; `structured_quad_mesh(shape, lower, upper)`.

### 4.3 `meshes/io.py`

CODING_STANDARDS restricts file formats to benchmarks/, deploy/ and packages/cfdlab-foam, so
`meshes/io.py` does no file access and imports no file library. It converts between meshes and
a plain dict of NumPy arrays in the meshio layout, which Phase 13 (benchmarks) and Phase 14
(cfdlab-foam) use for real files:

```python
def to_arrays(mesh: SimplexMesh | QuadMesh) -> dict[str, Any]: ...  # {"points", "cells", "cell_type"}
def from_arrays(arrays: dict[str, Any]) -> SimplexMesh | QuadMesh: ...  # cell_type in triangle, tetra, quad, hexahedron
```

### 4.4 `particles/container.py`

```python
class ParticleContainer(AbstractParticles):  # final; implements AbstractParticles
    positions: Float[Array, "cap ndim"]
    velocities: Float[Array, "cap ndim"]
    volumes: Float[Array, " cap"]
    active: Bool[Array, " cap"]
    overflow: Bool[Array, ""]
    ndim: int = eqx.field(static=True)

    def __check_init__(self) -> None: ...  # ndim in 1..3 and matches positions.shape[1]; consistent cap
    def coordinates(self, location: Location) -> Float[Array, "*pts ndim"]: ...  # "particle" only
    def measure(self, location: Location) -> Float[Array, "*pts"]: ...  # volumes * active


def empty_container(cap: int, ndim: int, dtype: Any) -> ParticleContainer: ...
def add_particles(
    c: ParticleContainer,
    positions: Float[Array, "m ndim"],
    velocities: Float[Array, "m ndim"],
    volumes: Float[Array, " m"],
    mask: Bool[Array, " m"],
) -> ParticleContainer: ...
def remove_particles(c: ParticleContainer, mask: Bool[Array, " cap"]) -> ParticleContainer: ...
def compact(c: ParticleContainer) -> ParticleContainer: ...  # stable: active slots first, order kept
def n_active(c: ParticleContainer) -> Int[Array, ""]: ...
def check_overflow(c: ParticleContainer) -> None: ...  # outside jit; RuntimeError if overflow
```

`add_particles` fills the first free slots in index order (cumulative sum of free slots), drops
what does not fit and sets `overflow`; it never changes shapes (`.claude/rules/jax.md`). Cell
lists and neighbour search are `particles/cell_list.py`, Phase 09 (P09-C02,
tests/unit/particles/test_neighbours.py).

### 4.5 `core/field.py`

`Field` stays in `core/interfaces.py` and gains no methods. `core/field.py` holds free functions:

```python
def point_shape(domain: AbstractDomain, location: Location) -> tuple[int, ...]: ...  # via jax.eval_shape of coordinates
def make_field(
    data: Float[Array, "*pts ncomp"], domain: AbstractDomain, location: Location, names: tuple[str, ...]
) -> Field: ...
# ValueError unless data.shape[:-1] == point_shape(domain, location), data.shape[-1] == len(names),
# names unique and non-empty
def from_function(
    domain: AbstractDomain,
    location: Location,
    fn: Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts ncomp"]],
    names: tuple[str, ...],
) -> Field: ...
def check_location(f: Field, location: Location) -> None: ...
def check_compatible(a: Field, b: Field) -> None: ...
# ValueError on different location, names, or domain (tree structure incl. static fields, leaf shapes and dtypes)
def with_data(f: Field, data: Float[Array, "*pts ncomp"]) -> Field: ...
def add(a: Field, b: Field) -> Field: ...
def sub(a: Field, b: Field) -> Field: ...
def scale(alpha: ScalarLike, f: Field) -> Field: ...
def axpy(alpha: ScalarLike, x: Field, y: Field) -> Field: ...
def inner(a: Field, b: Field) -> Scalar: ...  # sum(measure * sum_c a_c b_c)
def norm(f: Field, kind: Literal["l2", "linf"]) -> Scalar: ...  # l2 is measure-weighted
def component(f: Field, name: str) -> Float[Array, "*pts"]: ...
def uniform_like(f: Field) -> Field: ...  # per-component mean over points, broadcast
```

Domain comparison is trace-safe: grids compare by tree structure, which includes all their
static fields, so two grids with different bounds or periodicity never mix. Meshes and particle
sets compare by structure, leaf shapes and dtypes; coordinate values are not compared (they may
be tracers). All checks are static and raise at trace time, inside or outside jit.

## 5. Boundary conditions (`src/cfdlab/bc/`)

### 5.1 Structure

`AbstractBoundaryCondition.pad(f, t, params)` returns the data of the whole field extended by
`f.domain.halo` ghost layers on every axis. One final ghost class implements it for all sides;
per-side behavior comes from injected rule objects. The rules are final `eqx.Module` data
holders forming a closed union; they are not subclasses of a new abstract class (a new
interface would have to live in core, and the union keeps the set explicit, like the registry).

```python
BoundaryData: TypeAlias = Callable[[Float[Array, "*face ndim"], ScalarLike, Params], Float[Array, "*face ncomp"]]


class Periodic(eqx.Module): ...  # no fields


class Dirichlet(eqx.Module):
    value: BoundaryData = eqx.field(static=True)


class Neumann(eqx.Module):
    flux: BoundaryData = eqx.field(static=True)  # outward normal derivative du/dn


class NoSlip(eqx.Module):
    wall_velocity: tuple[float, ...] = eqx.field(static=True)  # one entry per component; zeros for a fixed wall


class Inflow(eqx.Module):
    profile: BoundaryData = eqx.field(static=True)  # prescribed state, may depend on t and params


class ConvectiveOutflow(eqx.Module):
    speed: float = eqx.field(static=True)  # c > 0 in u_t + c du/dn = 0


SideRule: TypeAlias = Periodic | Dirichlet | Neumann | NoSlip | Inflow | ConvectiveOutflow


class GhostBC(AbstractBoundaryCondition):  # final; implements AbstractBoundaryCondition
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[SideRule, SideRule], ...]  # (low, high) per axis
    order: int = eqx.field(static=True)  # closure design order, 2, 4 or 6

    def __check_init__(self) -> None: ...
    # order in (2, 4, 6); Periodic appears on both sides of an axis or on neither; ConvectiveOutflow speed > 0
    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]: ...  # NotImplementedError


def interior(padded: Float[Array, "..."], halo: int, ndim: int) -> Float[Array, "..."]: ...
def boundary_face_values(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Literal["low", "high"]
) -> Float[Array, "*face ncomp"]: ...
def boundary_face_normal_derivative(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Literal["low", "high"]
) -> Float[Array, "*face ncomp"]: ...
def convective_outflow_rate(
    bc: GhostBC, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid, axis: int, side: Literal["low", "high"]
) -> Float[Array, "*face ncomp"]: ...
```

`pad` validation (static, `ValueError`): `len(rules) == f.domain.ndim`; `f.domain.halo >= order // 2`
(the operator also checks its own halo); location `"cell"` on `UniformGrid` or `StretchedGrid`
for every rule; on `StaggeredGrid` only `Periodic` (any location, wrap with the periodic counts
of section 3.3); every other domain type, including `ChebyshevGrid` and meshes, raises (use the
weak family). This is an allowlist (`isinstance` against the three grid classes above), so
bc/ghost.py never imports chebyshev.py or the mesh modules; `Periodic` needs
`halo <= n_d`; `NoSlip.wall_velocity` length must equal `ncomp`.

Boundary data callables receive the boundary face coordinates (for later axes, including the
ghost rows of earlier axes, see corners below), `t` and `params`, so boundary values may depend
on parameters differentiably. Callables are static fields: rebuilding a lambda retraces, so
callers build BCs once.

Corners: axes are padded in order 0, 1, 2; the ghost slabs of axis `d` span the already padded
extent of axes `< d`. No Phase 01 operator reads a corner (all stencils are axis-aligned); a unit
test perturbs the corner ghosts and checks every operator output is unchanged bitwise.

### 5.2 Ghost closures and design order

Local coordinate `s`: distance from the boundary face along the inward normal in units of the
(computational) spacing. Interior centers are at `s = k + 1/2`, `k = 0, 1, ...`; ghosts at
`s = -(j + 1/2)`, `j = 0..halo-1`. Every ghost layer of one side is a value of a single
polynomial `P(s)`:

| Rule | Polynomial | Ghost error |
| --- | --- | --- |
| `Periodic` | wrap | exact |
| `Dirichlet`, `NoSlip`, `Inflow` (datum `g`) | degree `p - 1`: `P(0) = g`, `P(k + 1/2) = u_k`, `k = 0..p-2` | `O(h^p)` |
| `Neumann` (outward flux `g`) | degree `p`: `P'(0) = -g h_n`, `P(k + 1/2) = u_k`, `k = 0..p-1` | `O(h^{p+1})` |
| `ConvectiveOutflow` | degree `p`: `P(k + 1/2) = u_k`, `k = 0..p` (pure extrapolation, information leaves) | `O(h^{p+1})` |

Here `h_n = h` on a uniform grid and `h_n = J_b / n_d` on a stretched grid (`J_b` the analytic
Jacobian at the boundary face), since `dP/ds = h_n du/dx_in` and `du/dx_in = -g`. Weights are
exact rationals from `fd/weights.py` (Lagrange extrapolation for the first and last rows, a
rational linear solve for the Neumann row), converted to floats once.

Why these degrees keep design order (P01-C04): an error `e` in a ghost value enters the rows of
an order-`p` second-derivative operator within `p/2` cells of the wall as a forcing `O(e / h^2)`.
The discrete Green's function of the Poisson operator from such a row is `O(h)` in magnitude for
Dirichlet walls and `O(1)` for Neumann walls, and the forcing occupies `O(1)` rows of width `h`, so
the solution error is `O(h^2 e / h^2) = O(e)` for Dirichlet and `O(h e / h^2) = O(e / h)` for
Neumann (the argument of Gustafsson 1975, doi:10.1090/S0025-5718-1975-0386296-7, and Svard and
Nordstrom 2006, doi:10.1016/j.jcp.2006.02.014: boundary closures may be one or two orders below
the interior for second-order operators). Dirichlet needs `e = O(h^p)` (degree `p - 1`), Neumann
`e = O(h^{p+1})` (degree `p`). Measured with a NumPy prototype of exactly this closure (section
11): design order for p = 2, 4, 6 with Dirichlet-Dirichlet, Neumann-Dirichlet and
Dirichlet-Neumann sides in 1D and 2D.

Direct derivative evaluation is one order lower in the boundary rows (`O(h^{p-1})` for
Dirichlet-type ghosts), which is expected and harmless for the solves above; tests of operator
truncation error with walls therefore use exact ghost data (P01-C05) or the solve (P01-C04,
P01-C09), never closure ghosts with an L-infinity order of `p`.

Exactness that the tests rely on (exact arithmetic; round-off in floating point):

- Dirichlet-type ghosts reproduce any polynomial of degree `<= p - 1` exactly. The order-`p`
  midpoint interpolant (`2m = p` points, exact for degree `p - 1`) applied to ghosts and the
  first `m` interior cells only reads values of `P`, so `boundary_face_values` returns `g`
  exactly. With `NoSlip(wall_velocity=0)` the normal velocity on every wall face is zero, so the
  net normal flux `sum_faces A u.n` is zero to round-off (P01-C03).
- Neumann ghosts reproduce polynomials of degree `<= p`. The order-`p` staggered first
  derivative (`2m = p` points, antisymmetric, exact for degree `p`) reads only values of `P`, so
  `boundary_face_normal_derivative` returns `g` exactly, and with `g = 0` the net diffusive flux
  through the wall is zero to round-off (P01-C03).
- `convective_outflow_rate = -c * boundary_face_normal_derivative` is the Orlanski relation
  (Orlanski 1976, doi:10.1016/0021-9991(76)90023-1) evaluated from the extrapolated ghosts. It is
  `O(h^p)` accurate for a translating profile `u = F(x - c t)`; Phase 05 adds it to the boundary
  face tendency on MAC grids. The ghost fill itself is stateless, as `pad(f, t, params)` requires.

### 5.3 `bc/weak.py`

```python
class PenaltyDirichlet(AbstractBoundaryCondition):  # final; implements AbstractBoundaryCondition
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "weak"
    value: BoundaryData = eqx.field(static=True)
    tau: float = eqx.field(static=True)  # penalty weight > 0

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...  # NotImplementedError
    def residual(
        self, f: Field, t: ScalarLike, params: Params
    ) -> Float[Array, " ndof"]: ...  # tau * (u_b - g(x_b)), flattened


def boundary_node_indices(
    domain: AbstractDomain,
) -> Int[Array, " n_bnd"]: ...  # flat indices; grids and meshes, "node" location
```

The residual is the SAT/penalty boundary term (Carpenter, Gottlieb and Abarbanel 1994,
doi:10.1006/jcph.1994.1057; Nitsche 1971, doi:10.1007/BF02995904, for the FEM form used in
Phase 07). It applies to `"node"` fields on `UniformGrid`, `StaggeredGrid`, `ChebyshevGrid`,
`SimplexMesh` and `QuadMesh`. No Phase 01 criterion consumes it beyond the unit tests in
tests/unit/bc (P01-C03 runs that whole directory).

## 6. Finite differences (`src/cfdlab/fd/`)

### 6.1 API shape and why

`AbstractOperator.__call__` maps a `Field` to a `Field`, but derivative stencils are naturally
array maps along one axis with an explicit grid (the D4 example calls
`CentralDifference(order=order, axis=0).apply_periodic(jnp.sin(x), g)` on a bare array). Phase 01
therefore has two layers:

1. Stencil objects: final `eqx.Module`s (not `AbstractOperator`s) holding static configuration and
   exact weights, with `apply_padded(padded, grid)` (data already extended by at least the stencil
   halo on axis `axis`; returns the interior) and `apply_periodic(u, grid)` (wraps with
   `jnp.roll`, so the grid halo is irrelevant). Leading array axes are the grid axes; trailing axes
   (components) are carried along.
2. `Derivative(AbstractOperator)` in `fd/derivative.py`: receives a stencil and a boundary
   condition (dependency injection), pads `u.data` with the boundary condition, applies the stencil
   and returns a `Field` on the same domain and location. Models in later phases hold
   `Derivative`s; steppers receive models.

Stencil weights come from Fornberg's recursion (Fornberg 1988, doi:10.1090/S0025-5718-1988-0935077-0)
implemented in exact rational arithmetic (`fractions.Fraction`, no SymPy at runtime). The unit
tests compare them with `sympy.finite_diff_weights` (an independent implementation of the same
recursion) and with the classical closed-form tables. Lele's compact coefficients are fixed
constants of the scheme; the unit tests rederive them from Lele's Taylor order conditions with
SymPy rather than trusting the constants.

Central first derivatives are evaluated in the paired antisymmetric form
`sum_j w_j (u_{i+j} - u_{i-j}) / h`, so `D 1 = 0` and `D^T = -D` hold bitwise on periodic grids
(free-stream preservation needs the former).

### 6.2 `fd/weights.py`

```python
def fornberg_weights(derivative: int, x0: Fraction, points: tuple[Fraction, ...]) -> tuple[Fraction, ...]: ...
def central_weights(
    order: int, derivative: int
) -> tuple[tuple[int, ...], tuple[Fraction, ...]]: ...  # offsets, weights
def staggered_weights(
    order: int, derivative: int
) -> tuple[tuple[Fraction, ...], tuple[Fraction, ...]]: ...  # half-integer offsets; derivative 0 or 1
def upwind_weights(order: int, direction: int) -> tuple[tuple[int, ...], tuple[Fraction, ...]]: ...
def solve_rational(
    a: tuple[tuple[Fraction, ...], ...], b: tuple[Fraction, ...]
) -> tuple[Fraction, ...]: ...  # exact Gaussian elimination
```

ValueError on `derivative < 0`, too few points for the derivative, duplicate points, singular
systems, or unsupported orders.

### 6.3 `fd/central.py`

```python
class CentralDifference(eqx.Module):  # final stencil object
    order: int = eqx.field(static=True)  # 2, 4, 6
    axis: int = eqx.field(static=True)
    derivative: int = eqx.field(static=True, default=1)  # 1 or 2

    def __check_init__(self) -> None: ...
    @property
    def halo(self) -> int: ...  # order // 2
    @property
    def offsets(self) -> tuple[int, ...]: ...
    @property
    def weights(self) -> tuple[Fraction, ...]: ...
    def apply_padded(
        self, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid | StaggeredGrid
    ) -> Float[Array, "..."]: ...
    def apply_periodic(
        self, u: Float[Array, "*shape"], grid: UniformGrid | StretchedGrid | StaggeredGrid
    ) -> Float[Array, "*shape"]: ...
```

Weights (Fornberg 1988, Table 1): first derivative `[-1, 0, 1]/2`, `[1, -8, 0, 8, -1]/12`,
`[-1, 9, -45, 0, 45, -9, 1]/60`; second derivative `[1, -2, 1]`, `[-1, 16, -30, 16, -1]/12`,
`[2, -27, 270, -490, 270, -27, 2]/180`, all over `h^derivative`. On a `StretchedGrid` the first
derivative is taken in `xi` with spacing `1/n_d` and divided by `jacobian("cell")[..., axis]`;
`derivative=2` on a stretched grid raises `ValueError`. Design order `p`; exact for polynomials of
degree `<= p` (first derivative) and `<= p + 1` (second derivative, by symmetry).

### 6.4 `fd/compact.py`

Lele 1992 (doi:10.1016/0021-9991(92)90324-R) tridiagonal first-derivative schemes, eq. (2.1.1):
`alpha f'_{i-1} + f'_i + alpha f'_{i+1} = a (f_{i+1} - f_{i-1}) / (2h) + b (f_{i+2} - f_{i-2}) / (4h)`,
order 4: `alpha = 1/4, a = 3/2, b = 0` (Pade); order 6: `alpha = 1/3, a = 14/9, b = 1/9`.

```python
class CompactDifference(eqx.Module):  # final stencil object
    order: int = eqx.field(static=True)  # 4 or 6
    axis: int = eqx.field(static=True)

    def __check_init__(self) -> None: ...
    @property
    def halo(self) -> int: ...  # 1 (order 4) or 2 (order 6), right-hand side only
    @property
    def lhs(self) -> tuple[Fraction, Fraction, Fraction]: ...  # (alpha, 1, alpha)
    @property
    def rhs_offsets(self) -> tuple[int, ...]: ...
    @property
    def rhs_weights(self) -> tuple[Fraction, ...]: ...
    def relation_residual(
        self, f_padded: Float[Array, "..."], df_padded: Float[Array, "..."], grid: UniformGrid
    ) -> Float[Array, "..."]: ...  # LHS(df) - RHS(f) on the interior
    def apply_periodic(
        self, u: Float[Array, "*shape"], grid: UniformGrid | StaggeredGrid
    ) -> Float[Array, "*shape"]: ...
```

The periodic system is cyclic tridiagonal and is solved with the Sherman-Morrison correction
(Sherman and Morrison 1950, doi:10.1214/aoms/1177729893) around
`jax.lax.linalg.tridiagonal_solve`. Measured in this session with jax 0.12.0.1:
`tridiagonal_solve` supports `jvp`, `vjp`, `vmap` and `jax.test_util.check_grads(order=2,
modes=["fwd", "rev"])`. A real tridiagonal solve (rather than an FFT with the analytic symbol)
keeps the P01-C07 symbol comparison non-tautological. The system is diagonally dominant
(`1 - 2 alpha >= 1/3`). Non-periodic compact closures (Lele section 4) and compact second
derivatives are out of Phase 01 scope; `Derivative` with a compact stencil requires `Periodic`
rules on that axis and raises `ValueError` otherwise.

### 6.5 `fd/upwind.py`

```python
class UpwindDifference(eqx.Module):  # final stencil object
    order: int = eqx.field(static=True)  # 1 or 3
    axis: int = eqx.field(static=True)
    direction: int = eqx.field(static=True)  # +1: wind toward +x (bias to lower indices), -1 mirrored

    def __check_init__(self) -> None: ...
    @property
    def halo(self) -> int: ...  # max |offset|: 1 or 2
    @property
    def offsets(self) -> tuple[int, ...]: ...
    @property
    def weights(self) -> tuple[Fraction, ...]: ...
    def apply_padded(self, padded: Float[Array, "..."], grid: UniformGrid | StretchedGrid) -> Float[Array, "..."]: ...
    def apply_periodic(
        self, u: Float[Array, "*shape"], grid: UniformGrid | StretchedGrid
    ) -> Float[Array, "*shape"]: ...
```

Direction +1: order 1 `(u_i - u_{i-1}) / h`; order 3 `(u_{i-2} - 6 u_{i-1} + 3 u_i + 2 u_{i+1}) / (6h)`
(Fornberg weights on offsets `-2..1`, confirmed in the prototype: `[1/6, -1, 1/2, 1/3]`). Direction
-1 uses the mirrored weights `w'_j = -w_{-j}`. Space-varying wind and flux splitting are Phase 03.

### 6.6 `fd/derivative.py`

```python
Stencil: TypeAlias = CentralDifference | CompactDifference | UpwindDifference


class Derivative(AbstractOperator):  # final; implements AbstractOperator (needs IC-1)
    stencil: Stencil
    bc: AbstractBoundaryCondition
    order: int | None = eqx.field(static=True)  # set in __init__ from stencil.order
    stencil_width: int | None = eqx.field(static=True)  # number of explicit (right-hand side) points

    def __init__(self, stencil: Stencil, bc: AbstractBoundaryCondition) -> None: ...
    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field: ...
```

`__call__` checks (static, `ValueError`): `u.domain.halo >= stencil.halo`; `bc.kind == "ghost"`;
compact requires periodic rules on its axis; the domain must pass the same allowlist as
`GhostBC.pad` (`UniformGrid`, `StretchedGrid`, `StaggeredGrid`), so Chebyshev grids and meshes are
rejected without importing their modules. `Stencil` is defined here; fd/symbols.py imports it
from fd/derivative.py (edge 11 to 12). Output names
are `f"d{name}/dx{axis}"` (first derivative) or `f"d2{name}/dx{axis}2"`. `linearize` is the
inherited `JacobianLinearOperator` (exact, the map is affine in `u.data`).

### 6.7 `fd/mac.py` (MAC mimetic operators, added to the Appendix B list)

A new module, because these map between staggering locations (cell to faces and back) rather
than along one axis at fixed location, and Phase 05 projection methods consume them. All are
second order on a `StaggeredGrid`. Non-periodic axes have no-penetration walls: the gradient on
wall faces is zero (homogeneous Neumann for cell scalars), and the wall-normal velocity on wall
faces is the dof itself.

```python
def mac_gradient(p: Field) -> tuple[Field, ...]: ...  # "cell" -> ("face0", ..., "face{D-1}")
def mac_divergence(u: tuple[Field, ...]) -> Field: ...  # faces -> "cell"
def mac_curl_potential(
    psi: Field,
) -> tuple[Field, Field]: ...  # 2D: "node" -> ("face0", "face1"), u = dpsi/dy, v = -dpsi/dx
def mac_curl(u: tuple[Field, Field]) -> Field: ...  # 2D: faces -> "node", omega = dv/dx - du/dy


class MACLaplacian(AbstractOperator):  # final; implements AbstractOperator
    order: int | None = eqx.field(static=True, init=False, default=2)  # form measured in section 2
    stencil_width: int | None = eqx.field(static=True, init=False, default=3)

    def __call__(self, u: Field, t: ScalarLike, params: Params) -> Field: ...  # direct 2D 5-point / 3D 7-point stencil
```

`mac_curl` on wall axes sets boundary-node vorticity to zero (the free-slip, symmetry-plane
convention); no-slip wall vorticity comes with Phase 05. `mac_curl_potential` and `mac_curl` are
2D only and raise `ValueError` for `ndim == 3`: a 3D vector potential and vorticity live on
edges, and `Location` has no edge locations (see the deferred proposal IC-2, section 13).
`MACLaplacian` is implemented as its own stencil, not as `mac_divergence(mac_gradient(.))`, so the
identity `div grad = Laplacian` is a real test. References: Harlow and Welch 1965; Lipnikov,
Manzini and Shashkov 2014, doi:10.1016/j.jcp.2013.07.031 (mimetic finite differences).

### 6.8 `fd/symbols.py` (Fourier symbols)

Convention: for a real shift-invariant operator `D` on spacing `h`,
`D e^{i k x} = (sigma(theta) / h^d) e^{i k x}` with `theta = k h`; the modified wavenumber of a
first derivative is `kappa(theta) = -i sigma(theta)` (exact: `kappa = theta`). For compact
schemes `sigma = sum_j a_j e^{i j theta} / sum_j alpha_j e^{i j theta}`.

| Scheme | `sigma(theta)` |
| --- | --- |
| central 2 | `i sin(theta)` |
| central 4 | `i (8 sin(theta) - sin(2 theta)) / 6` |
| central 6 | `i (45 sin(theta) - 9 sin(2 theta) + sin(3 theta)) / 30` |
| central 2, second derivative | `-4 sin^2(theta/2)` |
| central 4, second derivative | `-(cos(2 theta) - 16 cos(theta) + 15) / 6` |
| central 6, second derivative | `(2 cos(3 theta) - 27 cos(2 theta) + 270 cos(theta) - 245) / 90` |
| compact 4 | `i (3/2) sin(theta) / (1 + (1/2) cos(theta))` |
| compact 6 | `i ((14/9) sin(theta) + (1/18) sin(2 theta)) / (1 + (2/3) cos(theta))` |
| upwind 1, direction +1 | `(1 - cos(theta)) + i sin(theta)` |
| upwind 3, direction +1 | `(1 - cos(theta))^2 / 3 + i (8 sin(theta) - sin(2 theta)) / 6` |
| direction -1 | `-conj(sigma_{+1}(theta))` |

For the semi-discrete advection `u_t + a D u = 0` with `D` biased by `direction = sign(a)`, the
eigenvalue is `lambda = -a sigma / h`, so `Re(lambda) <= 0` is `Re(-direction * sigma) <= 0`:
`-(1 - cos theta) <= 0` and `-(1 - cos theta)^2 / 3 <= 0`. Central and compact symbols are purely
imaginary (no dissipation). References: Lele 1992 section 3; Vichnevetsky and Bowles, Fourier
Analysis of Numerical Approximations of Hyperbolic Equations, SIAM 1982,
doi:10.1137/1.9781611970882.

```python
def analytic_symbol(stencil: Stencil, theta: Float[Array, " k"]) -> Complex[Array, " k"]: ...  # closed forms above
def weights_symbol(stencil: Stencil, theta: Float[Array, " k"]) -> Complex[Array, " k"]: ...  # from exact weights
def modified_wavenumber(
    stencil: Stencil, theta: Float[Array, " k"]
) -> Complex[Array, " k"]: ...  # -i sigma (first derivatives)
def measured_symbol(stencil: Stencil, n: int) -> tuple[Float[Array, " k"], Complex[Array, " k"]]: ...


# applies stencil.apply_periodic to cos(theta_m j) and sin(theta_m j) on UniformGrid(n cells, h = 1),
# theta_m = 2 pi m / n, m = 1..n/2, and returns (theta_m, h (D cos + i D sin)_j e^{-i theta_m j}) maximized over j
```

## 7. Verification support (`src/cfdlab/verification/`)

### 7.1 `verification/mms.py`

```python
def lambdify_jax(
    expr: sp.Expr, symbols: tuple[sp.Symbol, ...]
) -> Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]: ...
def manufactured_source(
    u: sp.Expr, operator: Callable[[sp.Expr], sp.Expr], symbols: tuple[sp.Symbol, ...]
) -> Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]: ...
def solve_affine_dense(
    residual: Callable[[Float[Array, " n"]], Float[Array, " n"]], n: int, dtype: Any
) -> tuple[Float[Array, " n"], Float[Array, ""]]: ...
```

`manufactured_source` forms `f = operator(u)` symbolically and lambdifies it with the `jax.numpy`
namespace (Roache 2002, doi:10.1115/1.1436090). `solve_affine_dense` writes the affine residual as
`R(u) = A u + r0`, materializes `A = jax.jacfwd(R)(0)` (exact for an affine map), solves
`A u = -r0` with `lineax.linear_solve(lineax.MatrixLinearOperator(A), -r0, lineax.LU())`, and
returns `u` with `max |R(u)|` for logging. It is a verification utility for at most a few
thousand unknowns, not a solver; Phase 02 brings the matrix-free solvers. The lambdify path is a
build risk (section 14); if `modules=[jnp]` fails under the hook, the step records the measurement
and falls back to an explicit name-to-`jnp` mapping dict.

`verification/order.py` is not created in Phase 01: error norms come from `core.field.norm`,
order fits from `cfdlab.testing.tolerances`. GCI arrives with its first consumer.

## 8. AD modes

Every Phase 01 operator is a pure `jax.numpy` composition, affine in the field data (linear when
the boundary data are zero), with no loops: `jvp` and reverse mode (`vjp_unrolled`) are exact,
and the VJP is the exact transpose. Compact schemes differentiate through
`tridiagonal_solve` (measured above). Phase 01 registers no solver, so no metadata declares AD
modes and the "undeclared modes raise" rule has nothing to apply to. AD is tested in the unit
tier (TESTING_STANDARDS checklist item 5), not in tests/ad (whose tests parametrize over the
registry):

- `jax.test_util.check_grads(..., order=2, modes=["fwd", "rev"])` on every stencil
  `apply_periodic`/`apply_padded`, `Derivative.__call__` (with data-dependent `params` in the
  boundary data, so gradients flow into BC parameters), `GhostBC.pad`, `PenaltyDirichlet.residual`,
  the MAC operators and the field arithmetic;
- a dot-product test `<D v, w> = <v, D^T w>` with `D^T` from `jax.vjp`, to round-off;
- `Derivative.linearize(u).mv(v)` equals `Derivative(v) - Derivative(0)` to round-off.

Grid geometry has no array leaves, so derivatives with respect to grid parameters (shape
optimization) are not available in Phase 01; that is a known limitation in the grid docstrings.

## 9. Invariants

Claimed in module docstrings (operator properties, not CATALOG names, tested in the unit and
invariants tiers): measures sum to the domain volume, face-area closure, periodic shift
commutation, antisymmetry of periodic first derivatives, symmetry and negative semi-definiteness
of the second-derivative and MAC Laplacian operators, mimetic identities.

CATALOG changes in `src/cfdlab/testing/invariants.py`:

- `free_stream` is implemented. Check: build `s_inf` from `case.state0` by replacing each leaf
  with its per-component mean (a `Field` via `core.field.uniform_like`; a raw array of
  `ndim >= 2` by the mean over all but the last axis; a 1D or 0D array by its mean), raise
  `ValueError` if `max |s_inf| == 0` (a zero state proves nothing for linear models), run the case
  from `s_inf`, and `assert_roundoff(max |s_1 - s_inf|, scale=max |s_inf|,
  n_ops=case.n_steps * ops_per_step, ...)`. Free-stream preservation is the discrete geometric
  conservation law (Thomas and Lombard 1979, doi:10.2514/3.61273; Visbal and Gaitonde 2002,
  doi:10.1006/jcph.2002.7089).
- Fixtures in `src/cfdlab/testing/fixtures.py` (exempt from rule (c)):
  `StretchedAdvection` (2D linear advection `u_t + a . grad u = 0` on a 16 x 12 `StretchedGrid`
  with tanh and sinh maps, `beta = 1.5`, periodic `GhostBC(order=4)`, `Derivative` with
  `CentralDifference(4)`, a = (1.0, 0.5), RK4, dt = 0.01, 20 steps, state0 `1 + 0.5 sin(x) cos(y)`
  as an array of shape (16, 12, 1)) and `NonUniformSource` (`u_t = (x - mean x) u`, violates free
  stream). `StretchedAdvection.ops_per_step()` returns 64 per state entry: 4 RK4 stages x
  (2 axes x (4 stencil multiply-adds + 1 metric divide + 1 wind multiply) + 2 adds) = 56, plus 8
  for the RK4 combination; `NonUniformSource.ops_per_step()` returns 16 (as `LinearDecay`).
  `conserved_totals` returns an empty array for both (neither claims conservation).
  Full metadata of `StretchedAdvection`:

  ```python
  SolverMetadata(
      key="toy.stretched_advection",
      family="toy",
      equations="advection2d",
      ad_modes=frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"}),
      space_order=4,
      time_order=4,
      invariants=frozenset({"free_stream"}),
      dtypes_verified=frozenset({"float64"}),
      references=("10.1007/978-3-540-78862-1", "10.1090/S0025-5718-1988-0935077-0", "10.1016/0021-9991(83)90065-7"),
  )
  ```

  `NonUniformSource` has metadata `key="toy.nonuniform_source"` with `invariants=frozenset()` and
  is not in `HARNESS_ENTRIES` (it exists only to make the check fail in a unit test).
  `HARNESS_ENTRIES` gains the `toy.stretched_advection` row, so the generated invariant test has a
  case with id `toy.stretched_advection-free_stream`.
- `rotation_reflection` is re-deferred to Phase 04: `_deferred("rotation_reflection", "04")`.
  Reasons: a generic check must know how a symmetry acts on the state (which components are
  vector components that change sign or permute, how parameters such as an advection velocity
  transform, whether the BCs are symmetric), and neither `SolverMetadata` nor `Case` carries that
  action; its first consumer is P04-C04 (tests/invariants/test_symmetry.py). The Phase 04 architect
  should propose an explicit `Case.symmetries: tuple[Callable[[PyTree], PyTree], ...]` (a
  defaulted trailing field, backward compatible) with Phase 01 helpers that flip or rotate grid
  data. Designing it now without a consumer would be speculative.
- Test consequences. In tests/unit/testing/test_invariants.py the computed parameter set of
  `test_deferred_invariants_raise` loses `free_stream` (8 cases to 7). guard_tests `n_cases`
  counts a computed list as one case, so the guard cannot see this shrink; it is compensated and
  made visible as follows (all required, step 22):
  - `test_free_stream_passes_stretched_advection`: `CATALOG["free_stream"]` on the
    `StretchedAdvection` smoke case passes (logged defect at round-off).
  - `test_free_stream_detects_nonuniform_source`: on `NonUniformSource` it raises `ToleranceError`
    (match `"free_stream"`). The match relies on the check passing
    `label=f"{entry.metadata.key}:free_stream"` to `assert_roundoff`, whose error message starts
    with the label (the convention of the existing checks); the label format is part of this
    contract.
  - `test_free_stream_zero_state_raises`: a case whose state0 has zero mean raises `ValueError`.
  - `test_deferred_invariant_phases`: asserts the exact deferred set
    `{"rotation_reflection": "04", "galilean": "05", "similarity": "05", "positivity": "03",
    "entropy": "03", "energy_budget": "05", "limits": "05"}` and, per name, that the check raises
    `NotImplementedError` matching `f"Phase {phase}"`. It also asserts that the deferred set plus
    the implemented set `{conservation, steady_state, translation, dt_independence, free_stream}`
    equals `NAMES`, so any later shrink of the deferred list fails a named test.
  - tests/invariants/test_generated_invariants.py needs no edit; its meta-test covers the new id
    `toy.stretched_advection-free_stream`.
  - docs/decisions/invariants.md gets an entry naming the removed case
    (`test_deferred_invariants_raise[free_stream]`), the commit that removes it, the replacing
    tests above, and the `rotation_reflection` re-deferral with its reasons. The commit message
    and the PROGRESS entry state the 8 to 7 change.

Registry: no `SolverEntry` in Phase 01. Phase 01 has operators but no semi-discrete model with a
smoke case; a registered model would need a Phase 02 stepper. `registry.ALL == ()`, rule (c) of
the hierarchy test is vacuous, and the generated invariant test parametrizes over
`HARNESS_ENTRIES` (now 2 entries, 4 cases: three `toy.identity` cases plus
`toy.stretched_advection-free_stream`), so it is never empty.

## 10. Tests per criterion

All tests run in float64. Float assertions go through `cfdlab.testing.tolerances`, which logs
absolute magnitudes to artifacts/test_metrics.jsonl. Each test docstring names the law it
checks; reference key: none. After step 0b pytest uses `--import-mode=importlib` with
`pythonpath = ["tests/harness"]` (still no `__init__.py` in tests/), so duplicate basenames no
longer collide; grid, mesh, particle and BC test files still carry a prefix (later phases will
have spectral `chebyshev`, FEM `quad` and LBM `boundaries` modules) so names stay unambiguous in
logs. Tests longer than about 5 s
also get `slow` (the gate command runs the file without a marker filter, so they still gate).

Round-off parameters used below: `assert_roundoff(scale, n_ops)` with `scale` the magnitude of
the summed terms (not of the result) and `n_ops` the number of floating-point operations in the
longest dependent chain, stated per test. Order fits use `assert_convergence_order`; the helper
floor is `100 * 10 * gamma(n_ops_hint) * reference_abs`, applied to every level. Two policies:

- Operator evaluations (P01-C05, stretched, outflow rate): `n_ops_hint = 1` and
  `reference_abs = sum|w| max|u| / h_finest^d` (divided by `1 - 2 alpha` for compact), the
  magnitude of the summed terms at the finest level. The floor is then `1000 r(n_finest)` with
  `r(n) = u sum|w| max|u| / h^d` and `u = 2^-53`, so a plateau level is dropped instead of
  silently entering the fit. Every planned level is above this floor (measured, tables below).
- Solves (P01-C04, P01-C09): `reference_abs = max |u_exact|` and `n_ops_hint = number of unknowns
  of the finest level` (the `gamma_{3n}` LU backward error count, Higham 2002 Thm 9.4,
  doi:10.1137/1.9780898718027).

Basename clash with Phase 02: phase_gates.json fixes both tests/verification/fd/test_orders.py
(P01-C05) and tests/verification/time/test_orders.py (Phase 02), which collide under the current
prepend import mode. Fix, applied in build step 0b (worker edits pyproject.toml and
docs/decisions/tooling.md; the conductor approves): in `[tool.pytest]` set
`addopts = [..., "--import-mode=importlib"]` and `pythonpath = ["tests/harness"]`. Measured in
this session without editing pyproject (command-line equivalents `--import-mode=importlib -o
pythonpath=tests/harness`): fast tier 145 passed, 146 deselected (same as the default mode);
`--import-mode=importlib` alone breaks collection of tests/harness/test_hooks.py and test_init.py
(`ModuleNotFoundError: No module named '_bash'`), and adding `pythonpath = ["tests/harness"]`
restores it (tests/harness: 203 collected). Two scratch directories each holding a
`test_orders.py` gave "2 passed" under importlib and a collection error under prepend. With
importlib the uniqueness rule for basenames is no longer needed, but Phase 01 keeps the prefixed
names anyway. Before committing, the step-0b worker runs, after the edit and with no marker
filter: (1) the fast tier, (2) `uv run pytest -q -p no:cacheprovider tests/harness` (all harness
tests including the slow test_init fresh-clone run and the hook matrix), (3) `uv run pytest -q
--collect-only` on all of tests/, and (4) one call in the exact form gate.py uses,
`uv run pytest -q -p no:cacheprovider tests/unit/core/test_interfaces.py` (a single path, as in
gate.py's `cmd`). It records the pass, deselect and collect counts of all four in a
docs/decisions/tooling.md entry and commits only if (1) and (2) match the pre-edit counts, which
it measures first on unmodified main (this session measured fast tier 145 passed and 146
deselected, tests/harness 203 collected; the full harness pass count was not measured here).

### P01-C01 tests/unit/grids (unit)

Files: test_grid_uniform.py, test_grid_stretched.py, test_grid_staggered.py, test_grid_chebyshev.py.
Configurations: ndim 1, 2, 3, anisotropic shapes (e.g. (7,), (6, 5), (4, 5, 3)), non-unit bounds.

- `test_cell_volumes_sum_to_domain_volume`: `|sum measure("cell") - V|`, `scale = V`, `n_ops = n_cells`.
- `test_node_and_face_measures_sum`: dual volumes sum to `V`; each face family sums to
  `(n_d + 1) * V / L_d` (wall axes) or `n_d * V / L_d` (periodic axes).
- `test_face_area_closure_per_cell`: `max_cells |sum_faces A_f n_f|`, `scale = max A_f`, `n_ops = 2 ndim`.
- `test_divergence_theorem_linear_field`: `sum_faces A_f n_f . x_f = ndim V_c` per cell, to round-off.
- `test_location_shapes` and `test_invalid_location_raises`.
- `test_invalid_config_raises` (each `__check_init__` rule, message names the value).
- `test_coordinates_jit_eager_agree` and `test_no_retrace` (`eqx.debug.assert_max_traces`).
- Stretched only: `test_jacobian_positive` (Hypothesis `beta` in (0, 10], both maps, 200 examples:
  `min J > 0` and `min volume > 0`); `test_jacobian_matches_node_differences` (node differences
  over `1/n` converge to `J` at centers with observed order 2, levels n = 16..256);
  `test_uniform_map_equals_uniform_grid` (round-off).
- Chebyshev only: `test_nodes_antisymmetric_and_endpoints_exact`, `test_clenshaw_curtis_weights`
  (positive, sum to `V`, integrate monomials up to degree `N` exactly, N = 4..32).
- Staggered only: `test_periodic_face_counts`.

### P01-C02 tests/unit/core/test_field.py (unit)

Step 6 must build before meshes and particles (steps 19, 20), so the non-grid cases use
synthetic domains defined in the test file: `_ToyMesh(AbstractMesh)` with float `nodes` and
integer `cells` array leaves, and `_ToyParticles(AbstractParticles)` with `positions` and an
`active` mask (the pattern of `Points` in tests/unit/core/test_interfaces.py; test-module classes
are outside the hierarchy walk, which only follows `cfdlab.*` modules). The real
`SimplexMesh`, `QuadMesh` and `ParticleContainer` field round trips are tested in steps 19a, 19b and 20
in their own files (`test_mesh_field_transforms`, `test_particle_field_transforms`), so
test_field.py is edited by step 6 only.

- `test_flatten_unflatten_roundtrip` (grid field: exactly one leaf; `_ToyMesh` and
  `_ToyParticles` fields keep their domain leaves).
- `test_jit_identity`, `test_vmap_over_data` (grid field with `jax.vmap`; `_ToyMesh` field with
  `eqx.filter_vmap` and an `in_axes` tree built by `eqx.tree_at`), `test_grad_through_field`
  (`jax.grad` of `sum(data^2)` returns a `Field` with data `2 u`, round-off; `eqx.filter_grad` for
  the `_ToyMesh` field, whose integer leaves rule out plain `jax.grad`).
- `test_mismatched_location_raises` (add cell + face0, inside and outside jit), 
  `test_mismatched_domain_raises` (different bounds, different periodicity),
  `test_mismatched_names_raises`, `test_make_field_shape_validation`.
- `test_inner_and_norm` (hand-computable values on a 2 x 3 grid), `test_uniform_like`,
  `test_float32_preserved`.

### P01-C03 tests/unit/bc (unit)

Files: test_bc_ghost.py, test_bc_weak.py.

- `test_ghost_fill_idempotent`: `pad(make_field(interior(pad(f)))) == pad(f)` and the interior of
  `pad(f)` equals `f.data`, for every rule and order (round-off with `n_ops = 1`, in practice 0).
- `test_periodic_shift_invariance`: for shifts `s` in {1, 3, n - 1} along each axis,
  `pad(roll(u, s))` equals the gather `u[(i - halo - s) mod n]`, and
  `CentralDifference(p).apply_padded(pad(roll u)) == roll(CentralDifference(p).apply_padded(pad u))`
  (step-7 stencils only; the `Derivative`-level version is `test_derivative_shift_invariance` in
  step 11).
- `test_wall_net_normal_flux_zero_noslip`: 2-component field on a 12 x 10 grid, random interior
  data of size O(1), `NoSlip(wall_velocity=(0, 0))` on the y walls; defect
  `sum_f A_f boundary_face_values(...)[f, 1]` for p = 2, 4, 6 on each wall. The face value is
  `sum_j w_j u_j` over the `p` points of the midpoint interpolant (ghosts and interior), so
  `scale = sum_f A_f sum_j |w_j| |u_j|` (the summed terms, not the near-zero result) and
  `n_ops = p + n_wall_faces` (stencil chain plus the face sum).
- `test_wall_net_normal_flux_zero_neumann`: homogeneous `Neumann` on the y walls, defect
  `sum_f A_f boundary_face_normal_derivative(...)[f]`, `scale = sum_f A_f sum_j |w_j| |u_j| / h_n`
  with the staggered first-derivative weights and `h_n` of section 5.2 (the `1/h` factor
  included), `n_ops = p + n_wall_faces`, p = 2, 4, 6.
- `test_mac_divergence_volume_sum_zero_with_walls`: on a wall-bounded 2D and 3D `StaggeredGrid`,
  random face velocities with the wall-normal faces set to zero,
  `sum_c V_c mac_divergence(u)_c` telescopes to the (zero) net wall flux; round-off with
  `scale = sum_c V_c sum_d (|u_{d,c+1}| + |u_{d,c}|) / h_d`, `n_ops = n_cells + 2 ndim`. (This
  test lives in test_bc_ghost.py because it is the MAC form of "wall net normal flux zero"; it
  depends on step 14 and is added by that step.)
- `test_dirichlet_ghosts_exact_for_polynomials` (degree <= p - 1) and
  `test_neumann_ghosts_exact_for_polynomials` (degree <= p), Hypothesis coefficients, uniform and
  stretched grids, round-off with `scale = sum_k |c_k| max|u|`, `n_ops = p + 1`.
- `test_closure_degree_is_tight[p]`: fixed monomials, no Hypothesis (a drawn near-zero leading
  coefficient could hide the failure). Boundary at `x = 0`, `h = 1/16`, data `x^p` for Dirichlet
  (datum 0) and `x^{p+1}` for Neumann (flux 0): the maximum ghost error must exceed 1000 times
  the round-off bound. Measured (prototype): Dirichlet 1.95e-3, 5.49e-4, 3.76e-4 and Neumann
  6.10e-5, 1.38e-4, 1.68e-4 for p = 2, 4, 6, against bounds below 1e-15; the exact cases one
  degree lower gave 0 to 5e-17.
- `test_boundary_data_time_and_params` (Inflow profile depending on `t` and `params`, gradient
  with respect to a parameter by `check_grads`).
- `test_convective_outflow_rate_order` (translating profile, observed order p, levels 16..128).
- `test_corner_ghosts_unused_central`: perturbing the corner ghosts leaves
  `CentralDifference.apply_padded` outputs (orders 2, 4, 6, derivatives 1, 2, every axis) unchanged
  bitwise. The same check for upwind, compact and `Derivative` is `test_corner_ghosts_unused` in
  step 11.
- `test_unsupported_domain_raises`: `pad` on a `ChebyshevGrid` field (step 5) and on a field over
  a synthetic in-test `AbstractMesh` raises `ValueError`. `pad` uses an allowlist
  (`isinstance(domain, UniformGrid | StretchedGrid)` for all rules, plus `StaggeredGrid` for
  `Periodic`), so bc/ghost.py imports neither chebyshev.py nor the meshes.
- `test_invalid_rules_raise`, `test_residual_raises_for_ghost`, `test_jit_vmap_eager_agree`,
  `test_check_grads_pad`.
- test_bc_weak.py: `test_penalty_residual_zero_on_exact_data`, `test_penalty_residual_linear`,
  `test_pad_raises_for_weak`, `test_boundary_node_indices` (grids and meshes),
  `test_check_grads_residual`, `test_invalid_tau_raises` (`tau` in {0.0, -1.0} raises `ValueError`
  naming the value; `PenaltyDirichlet.__check_init__` requires `tau > 0`).

### P01-C04 tests/verification/bc/test_closure_order.py (verification)

Poisson `u'' = f` (1D) and `Delta u = f` (2D) on `[0, 1]^D`, cell-centered `UniformGrid`, operator
`Derivative(CentralDifference(p, axis, derivative=2), GhostBC(rules, order=p))` summed over axes,
`f` and the boundary data from SymPy (`manufactured_source`), solve with `solve_affine_dense`,
error `max_cells |u_h - u|` (L-infinity). Boundary sides: DD (Dirichlet both), ND (Neumann low,
Dirichlet high), DN; in 2D the x sides are Dirichlet and the y sides follow the label.

- `test_poisson_closure_order_1d[p][bc]`, p in {2, 4, 6}, bc in {DD, ND, DN}:
  `u = sin(2x + 0.5)`; levels n = 16, 32, 64, 128, 256 (p = 2), 16, 32, 64, 128 (p = 4),
  24, 32, 40, 48, 64 (p = 6); `n_ops_hint = n_finest`.
- `test_poisson_closure_order_2d[p][bc]` (marked `slow`): `u = sin(2x + 0.5) cos(y + 0.25)`; levels
  n = 16, 24, 32, 48 (p = 2), 12, 16, 24, 32, 48 (p = 4), 12, 16, 24, 32 (p = 6);
  `n_ops_hint = n_finest^2` (at most 2304 unknowns, dense LU about 42 MB).
- `test_solve_residual_small`: logs `max |R(u_h)|` per level and asserts it is at round-off with
  `scale = max_i (|A| |u_h|)_i + max |r0|` (the LU backward-error bound, `|A||u|` is about
  `(4 ndim / h^2) |u|`, plus the boundary-data term) and `n_ops = 3 n_unknowns`. This guards
  against a failed solve masquerading as discretization error. Measured on the C09 prototype at
  n = 48: residual 1.8e-12 and 3.6e-12 against scales 8.1e3 and 1.3e4, tolerances 6.2e-8 and
  9.6e-8.

Expected magnitudes (NumPy prototype of the same closures, section 11):

| Case | Errors over the levels | Local orders |
| --- | --- | --- |
| 1D p=2 DD / ND / DN | 1.7e-3 .. 6.5e-6 / 2.4e-3 .. 9.2e-6 / 2.3e-3 .. 8.9e-6 | 2.00 (all) |
| 1D p=4 DD / ND / DN | 1.6e-6 .. 3.4e-10 / 1.6e-5 .. 4.5e-9 / 1.4e-5 .. 3.9e-9 | 3.88 .. 4.11 |
| 1D p=6 DD / ND / DN | 1.9e-9 .. 4.9e-12 / 2.1e-8 .. 6.2e-11 / 1.8e-8 .. 5.5e-11 | 5.85 .. 6.14 |
| 2D p=2 DD / ND / DN | 1.0e-3 .. 1.2e-4 / 1.3e-3 .. 1.5e-4 / 1.0e-3 .. 1.2e-4 | 1.95 / 2.00 / 1.95 |
| 2D p=4 DD / ND / DN | 4.7e-6 .. 1.7e-8 / 5.0e-6 .. 1.7e-8 / 4.7e-6 .. 1.7e-8 | 4.05 .. 4.13 |
| 2D p=6 DD / ND / DN | 6.9e-8 .. 2.1e-10 / 1.1e-7 .. 2.8e-10 / 7.7e-8 .. 2.2e-10 | 5.87 .. 6.09 |

All nine 2D and nine 1D combinations were prototyped (2D fits over n = 12..48: 1.949, 1.998,
1.953; 4.063, 4.090, 4.063; 5.897, 6.070, 5.966 for DD, ND, DN at p = 2, 4, 6).

For 1D p=6 DD the n = 64 level (4.9e-12) falls below the helper floor 7.1e-12 and is dropped and
logged, leaving 4 levels. The 2D p=6 finest level (2.1e-10) sits 1.9 times above the helper floor
1.1e-10 and about 200 times above the measured solve plateau (about 1e-12).

### P01-C05 tests/verification/fd/test_orders.py (verification)

Periodic `u = sin(x)` on `[0, 2 pi)` with `apply_periodic` (the D4 example shape), L-infinity
error, `n_ops_hint = 1`, `reference_abs = sum|w| / h_finest^d` (compact: divided by
`1 - 2 alpha`; `max|u| = 1`), so the helper floor is `1000 r(n_finest)`. Columns: prototype
errors at the first and last level, `100 r(n)` at the last level, the helper floor, and the fit
over all levels (all levels kept in every row). Second derivatives have their own levels because
`r(n)` grows like `n^2`.

| Test | Levels n | Errors | 100 r(n_fin) | Floor | Fit (local) |
| --- | --- | --- | --- | --- | --- |
| `test_central_order[2]` | 32, 64, 128, 256, 512 | 6.4e-3 .. 2.5e-5 | 9.0e-13 | 9.0e-12 | 1.999 |
| `test_central_order[4]` | 32, 64, 128, 256, 512 | 4.9e-5 .. 7.6e-10 | 1.4e-12 | 1.4e-11 | 3.999 |
| `test_central_order[6]` | 16, 32, 64, 128 | 2.5e-5 .. 1.0e-10 | 4.1e-13 | 4.1e-12 | 5.986 (5.97 .. 6.00) |
| `test_central_second_derivative_order[2]` | 32, 64, 128, 256, 512 | 3.2e-3 .. 1.3e-5 | 2.9e-10 | 2.9e-9 | 2.000 |
| `test_central_second_derivative_order[4]` | 16, 32, 64, 128, 256 | 2.6e-4 .. 4.0e-9 | 9.8e-11 | 9.8e-10 | 3.996 |
| `test_central_second_derivative_order[6]` | 16, 24, 32, 48, 64 | 6.4e-6 .. 1.6e-9 | 7.0e-12 | 7.0e-11 | 5.985 (5.97 .. 6.00) |
| `test_compact_order[4]` | 16, 32, 64, 128, 256 | 1.3e-4 .. 2.0e-9 | 1.4e-12 | 1.4e-11 | 4.006 |
| `test_compact_order[6]` | 16, 24, 32, 48, 64 | 1.8e-6 .. 4.3e-10 | 5.7e-13 | 5.7e-12 | 6.012 |
| `test_upwind_order[1][+1,-1]` | 64, 128, 256, 512, 1024 | 4.9e-2 .. 3.1e-3 | 3.6e-12 | 3.6e-11 | 1.000 |
| `test_upwind_order[3][+1,-1]` | 32, 64, 128, 256, 512 | 6.3e-4 .. 1.5e-7 | 1.8e-12 | 1.8e-11 | 2.998 |
| `test_stretched_first_derivative_order[2]` | 32, 64, 128, 256 | 2.0e-2 .. 3.1e-4 | 9.4e-12 | 9.4e-11 | 1.996 |
| `test_stretched_first_derivative_order[4]` | 32, 64, 128, 256 | 5.4e-4 .. 1.4e-7 | 1.4e-11 | 1.4e-10 | 3.977 (3.94 .. 4.00) |
| `test_stretched_first_derivative_order[6]` | 32, 48, 64, 96, 128 | 3.1e-5 .. 8.3e-9 | 8.5e-12 | 8.5e-11 | 5.942 (5.87 .. 5.99) |

The audit found the earlier plan wrong for second derivatives: the first-derivative levels put
p=6 at n=128 (error about 2.5e-11 against 100 r about 2.8e-11) and p=4 at n=512 on the plateau,
and with `reference_abs = 1` the helper floor (1.1e-13) would never have dropped them. The
stretched test uses `u = sin(3x)` on `[0, 1]` with a tanh map (`beta = 1.5`), exact ghost values
at the mapped ghost coordinates (`StretchedGrid.map` outside `[0, 1]`) and `apply_padded`, over all
cells; its `r(n)` uses `sum|w| max|u| n / min J`. The measurement also showed p=6 stretched is
pre-asymptotic at n = 16 (local 5.63, fit over 16..128 is 5.84, outside the band), hence levels
starting at 32. `test_convective_outflow_rate_order` (tests/unit/bc) follows the same
`reference_abs` policy with the staggered derivative weights.

### P01-C06 tests/unit/fd/test_exactness.py (unit)

Random polynomials (Hypothesis coefficients in [-1, 1], 200 examples) on `UniformGrid` with
16 cells on `[-1, 1]`, padded values sampled from the polynomial itself, `apply_padded`:

- `test_central_first_derivative_exact[p]`: degree <= p exact; `scale = sum|w| max|u| / h`,
  `n_ops = p + 1`.
- `test_central_second_derivative_exact[p]`: degree <= p + 1 exact, `scale / h^2`.
- `test_upwind_exact[q][direction]`: degree <= q exact.
- `test_compact_relation_exact[p]`: `relation_residual(f, f')` with exact `f'` is round-off for
  degree <= p (Lele's order conditions).
- `test_degree_above_p_not_exact[...]`: fixed monomials, not Hypothesis draws (a near-zero
  leading coefficient would hide the failure): `x^{p+1}` for first derivatives and the compact
  relation, `x^{p+2}` for second derivatives, `x^{q+1}` for upwind, on the same grid
  (`h = 0.125`). The error must exceed 1000 times the round-off bound
  `u sum|w| max|u| / h^d`. Measured (prototype), error against bound: central first derivative
  1.56e-2 / 1.1e-15, 9.77e-4 / 3.1e-15, 1.37e-4 / 1.1e-14 (p = 2, 4, 6); central second derivative
  3.12e-2 / 3.6e-14, 1.95e-3 / 1.1e-13, 2.75e-4 / 3.8e-13; upwind 1.25e-1 / 2.0e-15 (q=1),
  3.91e-3 / 3.5e-15 (q=3); compact relation residual 2.44e-4 (p=4, degree 5) and 1.53e-5 (p=6,
  degree 7). The exact cases one degree lower gave 0 to 1.8e-14, all below their bounds.

### P01-C07 tests/unit/fd/test_symbols.py (unit)

- `test_analytic_matches_weights[scheme]` on `theta = linspace(1e-3, pi, 513)`, round-off,
  `scale = sum|w|` (divided by `1 - 2 alpha` for compact), `n_ops = stencil width`.
- `test_measured_matches_analytic[scheme]`: `measured_symbol(stencil, n=64)` at
  `theta_m = 2 pi m / 64`, `m = 1..32` (so `theta` in `(0, pi]`), round-off with
  `n_ops = 10 n` for compact (tridiagonal plus Sherman-Morrison), stencil width otherwise.
- `test_central_and_compact_nondissipative`: `max |Re sigma|` over the sampled `theta` at
  round-off with `scale = sum|w|` (central) or `sum|a_j| / (1 - 2 alpha)` (compact: 3/2 / (1/2) = 3
  for order 4; (2 (7/9) + 2 (1/36)) / (1/3) = (29/18) / (1/3) = 4.83 for order 6, from the
  right-hand-side weights `a/2` on offsets +-1 and `b/4` on +-2), `n_ops` = stencil width (compact: `10 n` on
  the measured path).
- `test_upwind_real_part_nonpositive[q][direction]`: `max(Re(-direction * sigma), 0)` at
  round-off with `scale = sum|w|` (2 for q=1, 2 for q=3) and `n_ops` = stencil width, for the
  analytic, weights and measured symbols. Strict form also asserted:
  `Re(-direction * sigma(theta)) < -roundoff_atol(...)` for every analytic sample in `(0, pi]`
  with `theta >= 1e-3`. The analytic values `-(1 - cos theta)` and `-(1 - cos theta)^2 / 3` are at
  most -5.0e-7 and -8.3e-14 there, below `-roundoff_atol(n_ops=4, scale=2) = -8.9e-15`.
- `test_modified_wavenumber_small_theta[scheme]`: errors `|kappa(theta) - theta|` (complex modulus
  for upwind) on `theta_j = 0.4 / 2^j`, `assert_convergence_order(expected=p + 1)` (upwind
  `q + 1`), `reference_abs = theta_max = 0.4` (helper floor 4.4e-14), `n_ops_hint = 1`. Per-scheme
  `j` ranges, all levels above the floor (measured): central 2 `j = 0..6` (1.1e-2 .. 4.1e-8, fit
  3.00); central 4 `j = 0..5` (3.3e-4 .. 1.0e-11, fit 5.00); central 6 `j = 0..3` (1.1e-5 ..
  5.6e-12, fit 6.99; j = 4 gives 4.4e-14, at the floor); compact 4 `j = 0..5` (5.8e-5 .. 1.7e-12,
  fit 5.00); compact 6 `j = 0..3` (7.9e-7 .. 3.7e-13, fit 7.01); upwind 1 `j = 0..6` (8.0e-2 ..
  2.0e-5, fit 2.00); upwind 3 `j = 0..6` (2.1e-3 .. 1.3e-10, fit 4.00).

### P01-C08 tests/invariants/test_mimetic.py (invariants)

`StaggeredGrid` 2D with shape (8, 6) and 3D with shape (6, 5, 4), `h_0 != h_1` (catches swapped
axes), periodic and wall variants, random data from a fixed `jax.random.key(0)`:

- `test_div_curl_zero` (2D): `mac_divergence(mac_curl_potential(psi))`, round-off,
  `scale = 4 max|psi| / (h_0 h_1)`, `n_ops = 8`.
- `test_curl_grad_zero` (2D): `mac_curl(mac_gradient(p))`, same scale with `p`.
- `test_div_grad_equals_laplacian` (2D and 3D): `mac_divergence(mac_gradient(p))` versus
  `MACLaplacian(p)`, round-off, `scale = sum_d 4 max|p| / h_d^2`.
- `test_laplacian_symmetric_nsd_constant_nullspace` (2D and 3D): materialize `A` by `jax.jacfwd`;
  `max |A - A^T|` at round-off; eigenvalues (`numpy.linalg.eigvalsh`) equal the analytic set
  `-sum_d (4 / h_d^2) sin^2(pi k_d / n_d)` (periodic) or `-sum_d (4 / h_d^2) sin^2(pi k_d / (2 n_d))`
  (walls) after sorting, to round-off with `scale = max |lambda|`, `n_ops = n_unknowns`; exactly
  one eigenvalue at round-off level and `A 1 = 0`.

These are operator identities, not CATALOG invariants, so they parametrize over grid
configurations, not over `registry.select(...)`. .claude/rules/tests.md says invariant tests
parametrize over the registry; the verifier accepted the operator-identity reading on condition
that step 14 adds a decision record. Step 14 therefore appends to docs/decisions/invariants.md an
entry "Operator identities in tests/invariants/test_mimetic.py" that scopes the exception to that
one file: it tests discrete operator identities, involves no `SolverEntry`, and every other test in
tests/invariants keeps parametrizing over `registry.select(...)` or `invariant_cases(...)`.
Scale for `test_div_curl_zero`: the summed terms of each cell residual are the four `psi`
differences, `scale = 4 max|psi| / (h_0 h_1)`, `n_ops = 8`; the same form for `test_curl_grad_zero`.

### P01-C09 tests/verification/fd/test_mms2d.py (verification)

Steady `a . grad u - nu Delta u = f` on `[0, 1) x [0, 1]`, periodic in x, Dirichlet in y,
`a = (1, 0.5)`, `nu = 0.1`, `u = sin(2 pi x + 0.3) exp(sin(2y)) + cos(3y)` (`max |u| = 3.54`),
operators `Derivative(CentralDifference(p, axis, 1 or 2), GhostBC(order=p))`, `f` from SymPy,
`solve_affine_dense`, L-infinity error, `n_ops_hint = n_finest^2`.

- `test_mms2d_advection_diffusion_order[2]`: n = 16, 24, 32, 48; prototype errors 6.38e-2,
  2.82e-2, 1.58e-2, 7.01e-3, local orders 2.01, 2.01, 2.01, fit 2.011 over exactly these levels
  (helper floor `1000 gamma(2304) 3.54` = 9.1e-10).
- `test_mms2d_advection_diffusion_order[4]`: n = 16, 24, 32, 48; prototype errors 1.75e-3,
  3.51e-4, 1.12e-4, 2.23e-5, local orders 3.95, 3.97, 3.99, fit 3.971 over exactly these levels.
  (The first draft quoted fits over 16..64; they were remeasured over the planned 16..48.)
- `test_mms2d_solve_residual_small`: same residual check and scale as P01-C04 (measured 1.8e-12
  and 3.6e-12 at n = 48 against tolerances 6.2e-8 and 9.6e-8).
- `test_mms2d_source_codegen_matches_sympy`: the lambdified source equals `sp.N` evaluation at
  10 points to round-off.

### Unit tests without a gate criterion (fast tier, coverage, hierarchy)

tests/unit/fd/{test_fd_weights.py, test_central.py, test_compact.py, test_upwind.py,
test_derivative.py, test_mac.py}, tests/unit/meshes/{test_mesh_simplex.py, test_mesh_quad.py,
test_mesh_io.py}, tests/unit/particles/test_particle_container.py (uses
`strategies.particle_configurations`), tests/unit/verification/test_mms_codegen.py, and additions
to tests/unit/core/test_interfaces.py (IC-1) and tests/unit/testing/test_invariants.py
(`free_stream`). Each follows the D4 unit checklist (hand value, shapes and dtypes, jit/eager,
float32 preserved, invalid config raises, `check_grads`, no retracing). Highlights:
`test_fornberg_matches_sympy` (exact Fraction equality for derivatives 0..2 on up to 9 points),
`test_lele_coefficients_from_order_conditions`, `test_cyclic_solve_matches_dense`,
`test_derivative_equals_apply_periodic` (bitwise path equality), and in step 11's
tests/unit/fd/test_derivative.py also `test_derivative_shift_invariance` (`Derivative(roll u) ==
roll(Derivative u)` for central, upwind and compact with periodic rules), `test_corner_ghosts_unused`
(all stencils through `Derivative`) and `test_unsupported_domain_raises` (ChebyshevGrid and a
synthetic in-test mesh; `Derivative` uses the same allowlist as `pad`); mesh volume sums and
closure, `check_simplex_mesh` and `check_quad_mesh` reject an inverted cell, particle overflow is flagged and `check_overflow` raises.
Coverage targets: core and testing at least 95 percent branch coverage (core/field.py is in core).

## 11. Prototype measurements (design evidence)

NumPy prototypes in the session scratchpad (not part of the repo) implemented the section 5.2
closures with SymPy `finite_diff_weights` and dense solves (`numpy.linalg.solve` in 1D,
`scipy.linalg.solve_sylvester` for the 2D Kronecker-sum operator). Findings that fixed the design:

1. The closure degrees `p - 1` (Dirichlet) and `p` (Neumann) give design order: 1D local orders
   2.00 (p=2), 3.88 to 4.11 (p=4), 5.76 to 6.14 (p=6, n >= 16; 5.85 to 6.14 for n >= 24, hence
   the p=6 levels); condition numbers 1e4 to 2e5 at n = 256.
2. The manufactured solution matters for order 6 at affordable 2D sizes. With
   `sin(4x + 0.3) cos(3y + 0.2)` the p=6 local orders wandered between 5.24 and 5.85 for
   n = 8..64 (the L-infinity location moves between interior and boundary layer), which fails the
   0.15 band; with `sin(2x + 0.5) cos(y + 0.25)` they are 5.87 to 6.09. The contract fixes the
   latter a priori; changing it later needs a recorded measurement, never a retry to pass.
3. Round-off plateaus: 1D Poisson about 1e-13 (n = 128 to 256), 2D about 1e-12 (n = 96).
4. 2D advection-diffusion, x periodic and y Dirichlet: fits 2.01 and 3.98 over n = 16..64.

The JAX implementation must reproduce these magnitudes within a factor of 2; a larger deviation
is a finding to investigate before any test is adjusted.

## 12. Reference keys

None. Phase 01 criteria list no `reference_keys`, and no expected value needs the registry:
stencil weights and symbols are derived (exact rationals, closed forms), Lele's constants are
rederived from his order conditions in the tests, Clenshaw-Curtis exactness and the MAC
eigenvalues are analytic, MMS solutions are manufactured. `reference("...")` is not called in
Phase 01 and registry.toml is not touched.

## 13. Interface proposals

### IC-1 (needed for this phase): `AbstractOperator.order` and `stencil_width` become `AbstractVar`

Current: `order: AbstractClassVar[int | None]`, `stencil_width: AbstractClassVar[int | None]`.
Proposed: `order: AbstractVar[int | None]`, `stencil_width: AbstractVar[int | None]`; docstring:
"declared design order and explicit stencil width; implement as a static field of type
`int | None` (with `init=False` and a default when the order is fixed by the class)". A ClassVar
implementation is not offered: pyright rejects it (section 2, measured).

Why: `Derivative` wraps an injected stencil, so its order is an instance property. A class
variable would force one class per (scheme, order) pair (`Central2Derivative`, ...), which
duplicates code that CODING_STANDARDS says to share by composition, or declaring `order = None`,
which hides the design order the interface exists to declare.

Migration plan:

1. There are no `AbstractOperator` subclasses today (Phase 0 fixtures subclass only
   `AbstractModel`, `AbstractTimeStepper` and `AbstractObservable`; the build step greps to
   confirm). No caller reads `type(op).order` for an operator.
2. Edit the two annotations and the class docstring in core/interfaces.py; no
   `from __future__ import annotations` is introduced.
3. Strengthen `test_abstract_vars_are_not_fields` in tests/unit/core/test_interfaces.py: add
   `AbstractOperator` to the `dataclasses.fields(...) == []` loop, assert
   `AbstractOperator.__abstractvars__ == frozenset({"order", "stencil_width"})`, and assert neither
   name is in `AbstractOperator.__abstractclassvars__`. Add `test_operator_order_field` (a
   synthetic operator with `order` and `stencil_width` as static fields instantiates and reports
   them) and `test_operator_missing_order_raises` (TypeError matching "abstract attributes").
   The class-attribute `Triple` in `test_linearize_is_jacobian` stays unchanged: it now proves
   that a plain class attribute satisfies the AbstractVar at runtime (measured in section 2).
4. Implementations declare exactly `int | None` (section 2, measured pyright behavior).
5. Record the decision in docs/decisions/interfaces.md. The verifier reviews this proposal with
   the contract; IC-1 is build step 0.

Fallback if rejected: `Derivative.order: ClassVar[int | None] = None` plus a `design_order`
property, and the docstring states that `order` is not applicable. The rest of the contract is
unchanged.

### IC-2 (deferred, not needed for the Phase 01 gate): edge locations

Add `"edge0"`, `"edge1"`, `"edge2"` to `Location` so 3D MAC vector potentials and vorticity have a
home and `div curl = 0`, `curl grad = 0` can be stated in 3D. Widening a Literal is backward
compatible (no exhaustive matches exist). Proposed for the phase that first needs 3D MAC curl
(Phase 05 3D projection); recorded here so Phase 01 2D-only curl is a stated limitation, not an
oversight.

## 14. Build order

One module (plus its tests) per worker call; each step ends with ruff, ruff format, pyright, the
module tests and the fast tier green, then a commit in the `01/<module>: ...` format.

Steps run in parallel git worktrees, each branched from main. A step starts only after every
step in its "Depends on" column is merged to main; the column lists direct edges for every import
of the module and of its tests (audited: no module or test uses a step that is not listed or
reachable through a listed edge). Workers never edit the shared files `src/cfdlab/*/__init__.py`
(`__all__`), NOTICE or docs/api/index.md: they return the names to export, the references (with
DOIs) and the automodule lines, and the conductor applies them at merge.

Cycle and edge fixes in revision 3: step 6 tests mesh and particle fields on synthetic in-test
domains (the real mesh and particle field round trips moved to steps 19a/19b/20); step 10 tests
only step-7 stencils (the `Derivative` shift and corner checks moved to step 11); `GhostBC.pad`
and `Derivative` reject unsupported domains through an allowlist, so they import neither
chebyshev.py nor meshes (step 5 is an edge only because the rejection tests build a
`ChebyshevGrid`; meshes in those tests are synthetic); `check_mesh` is split per module so
simplex.py does not import quad.py.

Files edited by more than one step, with their ordering edges:

| File | Steps (in order) | Edge that serializes them |
| --- | --- | --- |
| tests/unit/bc/test_bc_ghost.py | 10 creates, 14 appends `test_mac_divergence_volume_sum_zero_with_walls` | 14 depends on 10 |
| docs/decisions/invariants.md | 14 (mimetic scope record), 22 (free_stream, re-deferral, removed case) | 22 depends on 14 |
| `src/cfdlab/*/__init__.py`, NOTICE, docs/api/index.md, PROGRESS.md | conductor only, at each merge | not edited by workers |

Every other file has exactly one writer: core/interfaces.py, tests/unit/core/test_interfaces.py and
docs/decisions/interfaces.md (0); pyproject.toml and docs/decisions/tooling.md (0b);
tests/unit/core/test_field.py (6); testing/invariants.py, testing/fixtures.py and
tests/unit/testing/test_invariants.py (22); each module and its own test file (its step).

| Step | Module | Tests | Depends on |
| --- | --- | --- | --- |
| 0 | core/interfaces.py (IC-1) | tests/unit/core/test_interfaces.py additions | contract OK |
| 0b | pyproject.toml pytest config (importlib mode, `pythonpath`), tooling.md entry | fast tier, full tests/harness, `--collect-only`, one gate.py-style call; counts recorded | contract OK |
| 1 | fd/weights.py | tests/unit/fd/test_fd_weights.py | none |
| 2 | grids/_tensor.py + grids/uniform.py | tests/unit/grids/test_grid_uniform.py | none |
| 3 | grids/stretched.py | test_grid_stretched.py | 2 |
| 4 | grids/staggered.py | test_grid_staggered.py | 2 |
| 5 | grids/chebyshev.py | test_grid_chebyshev.py (P01-C01 complete) | 2 |
| 6 | core/field.py | tests/unit/core/test_field.py (P01-C02; synthetic mesh and particle domains) | 2, 4 |
| 7 | fd/central.py | tests/unit/fd/test_central.py | 1, 2, 3, 4 |
| 8 | fd/upwind.py | tests/unit/fd/test_upwind.py | 1, 2, 3 |
| 9 | fd/compact.py | tests/unit/fd/test_compact.py | 1, 2, 4 |
| 10 | bc/ghost.py | tests/unit/bc/test_bc_ghost.py (step-7 stencils only) | 1, 2, 3, 4, 5, 6, 7 |
| 11 | fd/derivative.py (defines `Stencil`) | tests/unit/fd/test_derivative.py (shift, corner, allowlist checks) | 0, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| 12 | fd/symbols.py | tests/unit/fd/test_symbols.py (P01-C07) | 2, 7, 8, 9, 11 |
| 13 | (tests only) | tests/unit/fd/test_exactness.py (P01-C06) | 2, 7, 8, 9 |
| 14 | fd/mac.py + invariants.md decision record (P01-C08 scope) | tests/unit/fd/test_mac.py, tests/invariants/test_mimetic.py (P01-C08), MAC divergence test in test_bc_ghost.py | 0, 4, 6, 10 |
| 15 | verification/mms.py | tests/unit/verification/test_mms_codegen.py | none |
| 16 | (tests only) | tests/verification/fd/test_orders.py (P01-C05) | 0b, 2, 3, 7, 8, 9 |
| 17 | (tests only) | tests/verification/bc/test_closure_order.py (P01-C04) | 2, 6, 10, 11, 15 |
| 18 | (tests only) | tests/verification/fd/test_mms2d.py (P01-C09) | 2, 6, 10, 11, 15 |
| 19a | meshes/simplex.py (`check_simplex_mesh`) | test_mesh_simplex.py (incl. `test_mesh_field_transforms`) | 6 |
| 19b | meshes/quad.py (`check_quad_mesh`) | test_mesh_quad.py (incl. `test_mesh_field_transforms`) | 6 |
| 19c | meshes/io.py | test_mesh_io.py | 19a, 19b |
| 20 | particles/container.py | test_particle_container.py (incl. `test_particle_field_transforms`) | 6 |
| 21 | bc/weak.py | tests/unit/bc/test_bc_weak.py (P01-C03 complete) | 2, 4, 5, 6, 19a, 19b |
| 22 | testing/invariants.py free_stream + fixtures + invariants.md entry | tests/unit/testing/test_invariants.py, generated invariants | 3, 6, 7, 10, 11, 14 |

After all steps merge: the reviewer pass, `gate.py --check 01`, and the verifier.

## 15. Risks

1. Order 6 near the round-off floor and pre-asymptotic order 6 with Neumann walls. The 2D p=6
   finest level is only 1.9 times above the helper floor; 1D p=6 needs n >= 24 for Neumann sides.
   Mitigation: levels and manufactured solutions are fixed here from prototype data; the JAX
   build must reproduce the prototype magnitudes before any test is judged.
2. Typing and hook friction: AbstractVar overrides must repeat the exact base type, properties
   cannot implement AbstractVars under pyright, beartype rejects ints for floats, SymPy
   lambdify into jnp under the hook is unmeasured, and static callables retrace when rebuilt.
   Mitigation: section 2 patterns, measured in this session; the lambdify fallback in 7.1.
3. Free-stream coverage is weak on tensor-product grids: metric identities hold trivially there,
   so the Phase 01 fixture proves the check pipeline, not curvilinear GCL handling (Phase 04
   P04-C03 is the real test). Related: `rotation_reflection` is re-deferred and needs a Phase 04
   interface proposal; IC-1 needs verifier approval before step 11 (fallback defined).

Minor: Chebyshev conditioning is not exercised in Phase 01 (only nodes and Clenshaw-Curtis
weights; the sine form keeps nodes symmetric); differentiation-matrix round-off growth `O(N^2)`
belongs to Phase 06. Dense LU memory caps 2D MMS at about 2304 unknowns (42 MB). Stretched
grids with `beta` near 10 have a smallest Jacobian near 8e-8 L, which magnifies round-off in
`1/J` by up to 1e7; tests use `beta <= 5` for orders and reserve `beta` up to 10 for the
positivity check.
