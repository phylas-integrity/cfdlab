# Phase 7F: fluid-structure interaction

Contract for criteria P7F-C01 to P7F-C10 (`phase_gates.json`, phase `7F`, depends on `05` and `07`) and
KICKOFF_FULL.md Appendix F row 7F. Status: revision 2, closing the single verifier pass of 2026-11-26 (GAPS 1 plus amendments, section 17;
no further review by the human ruling of 2026-11-26). Criteria C01 to C08 and C10 have `env = "cpu"`; C09 has `env = "gpu"`. C07, C08 and
C09 need the reference keys `turek_hron2006_*` (rule 2, section 10); every other value is derived (rule 1).

## 1. Scope and summary

Phase 7F adds partitioned fluid-structure coupling and the structural and moving-mesh pieces it needs. It reuses,
and never re-implements:

- Phase 05: the MAC projection models (`cfdlab.incompressible`), the delta kernels and transfer operators
  (`cfdlab.ibm.kernels`, `cfdlab.ibm.transfer`), `DirectForcingSSPRK3` with option b (exact CG solve of the
  forcing system `(J P S) F = rhs`, regularized marker retraction `r_d / h = 0.42`), selected by the human ruling of
  2026-11-25 (Phase 05 amendments 22 to 27; commits 6bb314b and 23783e2, on main as of 2026-11-26);
- Phase 07: `QuadMesh` / `structured_quad_mesh`, `FunctionSpace`, `LagrangeElement` (Q1, Q2), quadrature,
  `MassForm`, `DiffusionForm`, `LoadForm`, `DirichletConstraint`;
- Phase 02: `NewtonSolver` (static SVK solves), lineax solvers, `ImplicitAdjoint` conventions;
- Phase 11: `adjoint.taylor` (`select_h0`, `step_sequence`, `taylor_remainders`, `case_rollout`), the generic
  registry Taylor sweep in tests/ad/test_taylor.py.

New library code, all under `src/cfdlab/fsi/`:

- `fsi.base`: abstract partitions (`AbstractFluidPartition`, `AbstractStructurePartition`), the coupled state and
  the coupling-solution record;
- `fsi.coupling`: interface fixed-point accelerators (constant relaxation, which is Gauss-Seidel at `omega = 1`,
  Aitken, IQN-ILS) run as an `optimistix.fixed_point` with `ImplicitAdjoint`;
- `fsi.stepping`: `PartitionedMidpoint`, a strongly coupled implicit-midpoint step (Dirichlet-Neumann), and the
  final model `PartitionedFSIModel` (one registry row);
- `fsi.ale1d`: the 1D ALE finite-volume fluid partition (linear acoustics, central fluxes, implicit midpoint);
- `fsi.ale2d`: a 2D ALE finite-volume transport operator on a moving `QuadMesh` (the GCL operator of P7F-C06);
- `fsi.mesh_motion`: harmonic extension of boundary displacements (Q1, Phase 07);
- `fsi.potential`: the inviscid incompressible channel partition with an elastic wall (Q1 pressure, Neumann
  acceleration data), the added-mass model problem of P7F-C05;
- `fsi.ibm_fluid`: the moving-marker IBM fluid partition around the Phase 05 stepper, with the moving-body force
  (inner-fluid inertia term of Uhlmann 2005);
- `fsi.rigid`, `fsi.beam`, `fsi.svk`: spring-mounted rigid body, Euler-Bernoulli beam (Hermite cubic FEM),
  St. Venant-Kirchhoff plane-strain FEM (Q2, total Lagrangian), each a structure partition;
- `fsi.closed_forms`: the derived reference quantities (piston frequency equation, annulus added mass, channel
  added-mass operator threshold) computed in the tests;
- `fsi.turek_hron`: geometry, marker sets, the tip point A, and drag and lift of cylinder plus flag.

Decisions that shape everything else:

1. Partitions, not models. Only one final `AbstractModel` subclass is added, `PartitionedFSIModel` (generic over
   its injected partitions), with one registry row (the piston, section 4). Every other driver (channel, added mass,
   Turek-Hron) composes partitions with `fsi.stepping.run_partitioned`, so the class-hierarchy rule (c) needs one
   row and the generated-invariants budget gains one row only.
2. Coupling is a fixed point on the interface displacement `x` (Dirichlet-Neumann): `x -> fluid(x) -> load ->
   structure(load) -> F(x)`. Convergence is `||F(x) - x||_2 <= atol + rtol ||x||_2` in a norm (never pointwise,
   docs/decisions/solvers.md (iii)), with `atol > 0` stated per test.
3. Forward iteration in `lax.while_loop` inside `optx.fixed_point` with a custom `optx.AbstractFixedPointSolver`;
   reverse mode by `optx.ImplicitAdjoint` only (one transposed linear solve with `I - dF/dx`); never reverse mode
   through the loop (KICKOFF JAX rules).
4. Implicit midpoint everywhere (fluid ALE, rigid body, beam, SVK dynamics): it satisfies the discrete GCL for
   vertex motion linear in time (Farhat, Geuzaine and Grandmont 2001), it gives the exact structural energy
   identity `E^{n+1} - E^n = dt L^{n+1/2} . v^{n+1/2}` for linear structures, and it is second order.
5. Closed forms are derived in the tests (rule 1): the piston frequency equation, the annulus added mass, the
   channel added-mass operator (continuous first mode as a cross-check of the discrete threshold). Turek-Hron
   values are tabulated (rule 2).
6. The IBM interface uses only the Phase 05 option b path (matrix-free `force_solver`, no assembled
   `forcing_matrix`, because markers move). Phase 05 code is not edited; moving markers are new
   `LagrangianBody` values passed with `eqx.tree_at` each coupling iterate.

## 2. Conventions

### 2.1 Inherited (docs/design/phase-11.md section 2.1, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; no `from __future__ import annotations` in
modules that implement abstract classes; static float configuration `float | int` coerced with `float()`, one
`test_int_config_accepted` case per unit file; dtype-generic library code, verification in float64;
`eqx.filter_jit` only at public API boundaries; module docstrings state discretization, design order, AD modes,
claimed invariants and limitations; workers never edit package `__init__.py`, NOTICE, docs/api/index.md or
PROGRESS.md and return exports instead. ValueError policy: value-range checks only, one
`test_invalid_config_raises[rule]` case per rule. Divide before multiply where products of small factors can
underflow; no `jnp.clip`, `jnp.minimum`, `jnp.maximum` or `jnp.abs` at a point where a derivative is claimed (the
`omega` safeguard of Aitken uses `jnp.where` on a sign, section 3.2). Forward-only eigen and singular-value
computations (GS spectral radius, thresholds) run in float64 NumPy. The beartype hook rejects `int` for `float`
and NumPy arrays for jax `Array` annotations: tests pass `jnp.asarray` values.

### 2.2 New in Phase 7F

- Round-off assertions: `assert_roundoff(defect, scale=S, n_ops=n, dtype)` with `S` the summed magnitudes of the
  terms that cancel, stated per assertion in section 8, and `n` the operation count of the computation that
  produced the terms.
- Coupling-tolerance assertions. A quantity that vanishes only at the converged interface (kinematic and dynamic
  defects, energy balance) is bounded by a derived bound `B = c_map (atol + rtol ||x||_2)`, where `c_map` is the
  Lipschitz constant of the map from the interface residual to that quantity, computed in the test from the
  operators (for linear partitions: the spectral norm of the map in float64 NumPy), plus the round-off term
  `roundoff_atol(n_ops, scale, dtype)`. The check is `assert_roundoff(max(0, defect - B), ...)`, so no literal
  threshold enters a test and the round-off part still comes from `cfdlab.testing.tolerances`.
- Coupling tolerances (solver settings, not assertion tolerances, Phase 02 amendment 22): `COUPLING_RTOL = 1e-12`,
  `COUPLING_ATOL = 1e-14 x` the interface scale of the case, `COUPLING_MAX_ITER = 100`, named constants in
  `fsi.coupling`; tests that need a different setting pass it explicitly and say why.
- Interface sign convention: the interface load `L` is the force the fluid exerts on the structure (pressure
  times outward normal of the fluid domain); the fluid receives `-L`. Work rates use `v^{n+1/2} = (x^{n+1} -
  x^n) / dt`.

## 3. Modules and typed public signatures

`I = Float[Array, " n_if"]` is the flattened interface displacement (real), `Load = Float[Array, " n_if"]` the
interface load in the same layout. Every class below is final unless its name starts with `Abstract`.

### 3.1 `fsi/base.py`

```python
class FSIState(eqx.Module):  # final record
    fluid: PyTree
    structure: PyTree


class CouplingSolution(eqx.Module):  # final record
    x: I  # converged interface displacement at t^{n+1}
    n_iter: Int[Array, ""]
    residual_norm: Float[Array, ""]  # ||F(x) - x||_2 at exit
    converged: Bool[Array, ""]


class AbstractFluidPartition(eqx.Module):
    @abc.abstractmethod
    def solve(self, fs: PyTree, x0: I, x1: I, dt: ScalarLike, params: Params) -> tuple[PyTree, Load]:
        ...
        # Dirichlet problem: interface moves x0 -> x1 over the step; returns fluid state at t^{n+1}
        # and the midpoint interface load L^{n+1/2} on the structure

    @abc.abstractmethod
    def interface_work(self, fs: PyTree, fs1: PyTree, x0: I, x1: I, dt: ScalarLike, params: Params) -> Scalar:
        ...
        # work done by the fluid on the interface over the step, from fluid quantities only

    @abc.abstractmethod
    def ops_per_solve(self) -> int: ...


class AbstractStructurePartition(eqx.Module):
    @abc.abstractmethod
    def solve(self, ss: PyTree, load: Load, dt: ScalarLike, params: Params) -> PyTree: ...  # Neumann problem
    @abc.abstractmethod
    def interface_displacement(self, ss: PyTree) -> I: ...
    @abc.abstractmethod
    def predict(self, ss: PyTree, dt: ScalarLike) -> I: ...  # x^n + dt v^n, the first iterate
    @abc.abstractmethod
    def energy(self, ss: PyTree, params: Params) -> Scalar: ...  # kinetic + elastic (+ spring) energy
    @abc.abstractmethod
    def ops_per_solve(self) -> int: ...
```

### 3.2 `fsi/coupling.py`

```python
class AbstractCouplingAccelerator(eqx.Module):
    @abc.abstractmethod
    def init(self, x0: I, fx0: I) -> PyTree: ...  # accelerator state, static shapes
    @abc.abstractmethod
    def update(self, x: I, fx: I, acc: PyTree) -> tuple[I, PyTree]: ...  # next iterate


class ConstantRelaxation(AbstractCouplingAccelerator):  # x+ = x + omega (F(x) - x); omega = 1 is Gauss-Seidel
    omega: float = eqx.field(static=True, converter=float)  # (0, 1]


class Aitken(AbstractCouplingAccelerator):  # Kuttler and Wall 2008, eq. for omega_k
    omega0: float = eqx.field(static=True, converter=float)  # first relaxation, (0, 1]
    omega_max: float = eqx.field(static=True, converter=float)  # |omega| cap by jnp.where on the sign


class IQNILS(AbstractCouplingAccelerator):  # Degroote, Bathe and Vierendeels 2009
    omega0: float = eqx.field(static=True, converter=float)  # first relaxed step
    history: int = eqx.field(static=True)  # columns kept (static capacity, masked)


def solve_interface(
    fn: Callable[[I, Params], I],
    x0: I,
    params: Params,
    accelerator: AbstractCouplingAccelerator,
    *,
    rtol: float,
    atol: float,
    max_iter: int,
    adjoint_solver: lx.AbstractLinearSolver,
) -> CouplingSolution: ...
```

IQN-ILS (Degroote et al. 2009, section 3): residual `r_k = F(x_k) - x_k`, differences `V = [r_k - r_{k-1}, ...]`,
`W = [F(x_k) - F(x_{k-1}), ...]` stored newest first in `(history, n_if)` arrays with a validity mask (unused
columns are zero); `c = argmin ||V c + r_k||_2` by `jnp.linalg.lstsq` (minimum-norm, so zero columns are harmless);
`x_{k+1} = F(x_k) + W c`. Without history (`k = 0`) `x_1 = x_0 + omega0 r_0`. Columns from earlier time steps are
not reused (`# PHASE2:` reuse and filtering). `solve_interface` wraps a private `_PartitionedFixedPoint
(optx.AbstractFixedPointSolver)` whose `step` calls `accelerator.update`, and calls `optx.fixed_point(fn, solver,
x0, params, max_steps=max_iter, adjoint=optx.ImplicitAdjoint(adjoint_solver.as_lineax()), throw=False)`;
`converged` is from the solution's result code. Raises ValueError for `rtol < 0`, `atol <= 0`, `max_iter < 1`,
`omega` outside `(0, 1]`, `history < 1`.

### 3.3 `fsi/stepping.py`

```python
class PartitionedMidpoint(AbstractTimeStepper[FSIState, None]):
    order: ClassVar[int] = 2
    accelerator: AbstractCouplingAccelerator
    adjoint_solver: lx.AbstractLinearSolver
    rtol: float
    atol: float
    max_iter: int  # static

    def init(self, model, s, t0, dt, params) -> None: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[FSIState, None]: ...  # AbstractTimeStepper order
    def step_with_coupling(self, model, s, t, dt, params) -> tuple[FSIState, CouplingSolution, StepRecord]: ...


class StepRecord(eqx.Module):  # final: per-step interface diagnostics (section 8 C01, C02)
    kinematic_defect: Scalar  # ||x_fluid - x_structure||_2 (x used by the fluid vs produced by the structure)
    work_fluid: Scalar  # fluid.interface_work
    work_structure: Scalar  # L^{n+1/2} . (x^{n+1} - x^n), structure side
    energy_change: Scalar  # structure.energy(ss1) - structure.energy(ss)


class PartitionedFSIModel(AbstractModel[FSIState]):
    fluid: AbstractFluidPartition
    structure: AbstractStructurePartition


def run_partitioned(
    model: PartitionedFSIModel, stepper: PartitionedMidpoint, s0: FSIState, dt: float, n_steps: int, params: Params
) -> tuple[FSIState, StepRecord, CouplingSolution]: ...
```

Step: `x^n = structure.interface_displacement(ss)`; `F(x1) = structure.interface_displacement(structure.solve(ss,
fluid.solve(fs, x^n, x1, dt, params)[1], dt, params))`; `x* = solve_interface(F, structure.predict(ss, dt), ...)`;
then one more fluid and structure solve at `x*` gives `s^{n+1}` and the `StepRecord` (so the kinematic defect is
`||F(x*) - x*||`). `run_partitioned` is a `lax.scan` returning stacked records. `PartitionedFSIModel`:
`explicit_rhs` and `implicit_rhs` raise `TypeError("partitioned model: advance with PartitionedMidpoint")` (no
semi-discrete form exists for an IBM partition; no CATALOG check that calls them is claimed);
`max_stable_dt` returns `+inf` (implicit midpoint; accuracy sets dt); `conserved_totals` returns an empty array;
`ops_per_step = fluid.ops_per_solve() + structure.ops_per_solve()` times `COUPLING_MAX_ITER` (upper bound, the
round-off scale convention of section 2.2).

### 3.4 `fsi/ale1d.py`

```python
class ALEAcoustics1D(AbstractFluidPartition):
    n_cells: int  # static
    length0: float  # L_0, wall at x = 0, piston at x = L_0 + d
    rho: float
    c: float  # static, linear acoustics p_t + rho c^2 u_x = 0, rho u_t + p_x = 0

    def solve_nodes(self, q, nodes0, nodes1, w_b, dt, params) -> tuple[Float[Array, "n 2"], Scalar]: ...


def linear_nodes(length: Scalar, n_cells: int) -> Float[Array, " n+1"]: ...  # harmonic extension in 1D
```

`solve_nodes(q, nodes0, nodes1, w_b, dt, params)` is the midpoint step on given node sets (`Float[Array, " n+1"]`
each, piston-face velocity `w_b`) returning `(q^{n+1}, p_b^{n+1/2})`; `solve` calls it with `linear_nodes(L_0 +
x0)`, `linear_nodes(L_0 + x1)` and `w_b = (x1 - x0) / dt`; P7F-C06 calls it directly with arbitrary interior
nodes (ends fixed, `w_b = 0`).

State `q: Float[Array, "n 2"]` (cell averages of `(p, u)`), interface `x = (d,)`. Semi-discrete ALE form
`d/dt (|K_i| q_i) + G_{i+1/2} - G_{i-1/2} = 0`, `G = (A - w I) q_f`, `A = [[0, rho c^2], [1/rho, 0]]`, central face
state `q_f = (q_i + q_{i+1}) / 2`, wall face `q_b = (p_1, 0)`, piston face `q_b = (p_N, w_b)`, nodes
`linear_nodes(L_0 + d)`. Implicit midpoint: `|K|^{n+1} q^{n+1} - |K|^n q^n + dt (G_R - G_L)(q^{n+1/2}) = 0` with
`q^{n+1/2} = (q^n + q^{n+1}) / 2`, node velocity `w = (x^{n+1} - x^n) / dt` (exactly the midpoint mesh velocity, so
`|K|^{n+1} - |K|^n = dt (w_R - w_L)` holds to round-off, the DGCL). The step is linear in `q^{n+1}`; the
`(2n x 2n)` block-tridiagonal system is solved with the injected lineax solver (dense LU for `n <= 256`, the gate
levels). Load `L^{n+1/2} = p_b^{n+1/2}` (piston area 1). `interface_work = dt p_b^{n+1/2} w_b`. Design order 2 in
space and time. Energy `E_f = sum |K_i| (p_i^2 / (2 rho c^2) + rho u_i^2 / 2)`; on a fixed mesh the central scheme
with midpoint gives `E_f^{n+1} - E_f^n = -dt p_b^{n+1/2} u_b^{n+1/2}` exactly (`H A` symmetric, `H = diag(1/(rho
c^2), rho)`, telescoping).

### 3.5 `fsi/ale2d.py`

```python
class ALETransport2D(eqx.Module):  # final operator, not a partition (P7F-C06 only)
    mesh: QuadMesh  # reference configuration; moving nodes are passed per step
    velocity: tuple[float, float]  # static transport velocity a (0, 0 allowed)

    def step(
        self,
        phi: Float[Array, " n_cells"],
        nodes0: Float[Array, "n_nodes 2"],
        nodes1: Float[Array, "n_nodes 2"],
        dt: ScalarLike,
    ) -> Float[Array, " n_cells"]: ...
    def swept_volumes(self, nodes0, nodes1) -> Float[Array, "n_cells n_faces"]: ...


def quad_areas(nodes: Float[Array, "n_nodes 2"], cells: Int[Array, "n_cells 4"]) -> Float[Array, " n_cells"]: ...
```

Cell-centered FV, scalar `phi`, face flux `(a . n_f - w_f . n_f) |f| phi_f` with the face normal, length and mesh
velocity of the midpoint configuration `nodes^{n+1/2} = (nodes^n + nodes^{n+1}) / 2` and `w = (nodes^{n+1} -
nodes^n) / dt`; central face value; zero flux on boundary faces whose nodes slide along a straight wall (normal
mesh velocity zero, `a . n = 0` on walls in the tests). Implicit midpoint, linear system solved by `lx.GMRES` (rtol
1e-13, atol 1e-15 x mean |phi|; solver settings). Bilinear-in-time quad areas are quadratic in `t`, their rate is
linear, so the midpoint rule integrates the swept area exactly: `A^{n+1} - A^n = dt sum_f (w_f . n_f) |f|` at the
midpoint configuration is an identity (Farhat et al. 2001, Thomas and Lombard 1979). `negative_control=True`
(static, tests only, documented) evaluates the geometry at `nodes^n` instead, which breaks the DGCL.

### 3.6 `fsi/mesh_motion.py`

```python
class HarmonicExtension(eqx.Module):
    space: FunctionSpace  # Q1 on the reference QuadMesh, one component
    boundary_dofs: Int[Array, " nb"]
    solver: AbstractLinearSolver  # injected (CG with atol, or DenseLU)

    def __call__(self, boundary_displacement: Float[Array, "nb 2"]) -> Float[Array, "n_nodes 2"]: ...
```

Each displacement component solves `-div grad u = 0` with Dirichlet data on `boundary_dofs` (Phase 07
`DiffusionForm`, `DirichletConstraint`). Q1 reproduces bilinear data exactly (unit test), the extension is linear
in the boundary data (unit test, round-off). Mesh-stiffening by cell size is `# PHASE2:`.

### 3.7 `fsi/potential.py`

```python
class PotentialChannel(AbstractFluidPartition):
    space: FunctionSpace  # Q1 on [0, L] x [0, H], structured
    rho_f: float  # static
    solver: AbstractLinearSolver

    def added_mass_operator(self) -> Float[Array, "n_if n_if"]: ...  # M_A, dense, float64 tests only
```

Inviscid incompressible fluid at rest (linear): `-lap p = 0`, `p = 0` at `x = 0, L`, `dp/dn = 0` on `y = 0`,
`dp/dy = -rho_f a` on the elastic wall `y = H`, with the midpoint acceleration implied by the iterate,
`a^{n+1/2} = (v^{n+1} - v^n) / dt`, `v^{n+1} = 2 (x^{n+1} - x^n) / dt - v^n` (the fluid state stores the wall
velocity `v^n`). Load `L^{n+1/2} = p^{n+1/2} = -rho_f M_A a^{n+1/2}` at the wall nodes (lumped boundary mass). `M_A` is SPD; its continuous first-mode value is `(L / pi) coth(pi H / L)` (derived in
the test from separation of variables, section 8 C05 cross-check). `interface_work = L^{n+1/2} . (x^{n+1} - x^n)`.

### 3.8 `fsi/ibm_fluid.py`

```python
class IBMFluid(AbstractFluidPartition):
    model: AbstractProjectionModel  # Phase 05 MAC model
    stepper: DirectForcingSSPRK3  # option b: force_solver set, forcing_matrix None
    body: LagrangianBody  # reference marker set (retracted by r_d, Phase 05)
    kinematics: AbstractBodyKinematics  # maps interface x to marker positions and velocities
    rho_f: float


class AbstractBodyKinematics(eqx.Module):
    @abc.abstractmethod
    def markers(self, x0: I, x1: I, dt: ScalarLike) -> LagrangianBody: ...  # midpoint positions, velocities


class RigidKinematics(AbstractBodyKinematics): ...  # x = (X, Y) translation


class SurfaceKinematics(AbstractBodyKinematics): ...  # x = SVK boundary-node displacements (Turek-Hron)


def moving_body_load(stepper, model, s, s1, body, dt, rho_f, inner_volume) -> Float[Array, " ndim"]: ...
```

Each coupling iterate builds the marker set with `eqx.tree_at(lambda st: st.body, stepper, kinematics.markers(x0,
x1, dt))` and calls `stepper.step` once (no Phase 05 edit). Load on a rigid body (Uhlmann 2005, eq. for the
particle momentum): `L = -sum_k F_k Delta V_k + rho_f d/dt int_{V_b} u dV`, the second term by the rigid-body form
`rho_f V_b (U^{n+1} - U^n) / dt`; for the flexible flag the inner-fluid term uses the marker velocities and the
cell volumes inside the flag polygon (`# PHASE2:` exact inner-volume integral). Limitations: diffuse interface
(first order at the interface); markers whose stencil crosses a wall raise (Phase 05).

### 3.9 `fsi/rigid.py`

```python
class SpringMountedRigidBody(AbstractStructurePartition):
    mass: float
    stiffness: float
    damping: float  # static, per translational dof
    ndim: int  # 1 (piston) or 2 (cylinder)
```

State `(X, V)`; midpoint `X^{n+1} - X^n = dt V^{n+1/2}`, `m (V^{n+1} - V^n) = dt (-k X^{n+1/2} - c V^{n+1/2} +
L^{n+1/2})`, solved in closed form (linear). Energy `m |V|^2 / 2 + k |X|^2 / 2`; identity `E^{n+1} - E^n = dt
(L^{n+1/2} - c V^{n+1/2}) . V^{n+1/2}` exact up to round-off.

### 3.10 `fsi/beam.py`

```python
class EulerBernoulliBeam(AbstractStructurePartition):
    n_elements: int
    length: float  # static
    rho_s_h: float
    ei: float  # mass per length, bending stiffness
    supports: Literal["clamped-clamped", "clamped-free"]
```

Hermite cubic elements (deflection and rotation per node, Gauss 4-point quadrature), consistent mass `M` and
stiffness `K`; midpoint with the linear solve `(M + dt^2 K / 4)` (dense LU, assembled once). Interface `x` = nodal
deflections at the wetted nodes; load `L` lumped to the deflection dofs through the consistent load vector of a
nodal pressure interpolated linearly. Energy `v^T M v / 2 + w^T K w / 2`, identity exact.

### 3.11 `fsi/svk.py`

```python
class SaintVenantKirchhoff2D(AbstractStructurePartition):
    space: FunctionSpace  # Q2, two components, reference configuration (Phase 07)
    rho_s: float
    lame_mu: float
    lame_lambda: float  # static
    clamped_dofs: Int[Array, " nc"]
    wet_nodes: Int[Array, " n_wet"]
    newton: AbstractNonlinearSolver  # injected, Phase 02 NewtonSolver (ImplicitAdjoint)

    def static_solve(self, load: Load, body_force: tuple[float, float], params: Params) -> Float[Array, "n 2"]: ...
    def tip_displacement(self, u: Float[Array, "n 2"], point: tuple[float, float]) -> Float[Array, " 2"]: ...
```

Total Lagrangian, `F = I + grad u`, `E = (F^T F - I) / 2`, `S = lambda tr(E) I + 2 mu E`, residual `int P : grad v
- int rho_s b . v - int_wet L . v` with `P = F S`; Newton with the Jacobian by `jax.jvp` through the assembled
residual, linear solves by the injected dense or CG solver. Dynamics: midpoint on `(u, v)`, `M (v^{n+1} - v^n) =
-dt R_int(u^{n+1/2}) + dt (f_ext + L)` (energy-conserving only to `O(dt^2)` for the nonlinear SVK residual; the
exact energy identity is claimed for linear partitions only). `tip_displacement` evaluates the Q2 field at point A
by the reference-element map (point inside the mesh, raises otherwise).

### 3.12 `fsi/closed_forms.py`

```python
def piston_frequencies(mass, stiffness, rho, c, length, n_roots: int) -> np.ndarray: ...  # float64 NumPy
def piston_mode(t, x, *, omega, amplitude, rho, c, length) -> tuple[...]: ...  # (p, u, d, v)
def annulus_added_mass(radius, outer_radius, rho) -> float: ...
def channel_mode_added_mass(length, height, mode: int) -> float: ...  # (L/(m pi)) coth(m pi H/L)
```

Derivations (section 8 tests repeat them in SymPy):

- Piston (wall at `x = 0`, piston of mass `m`, spring `k`, unit area at `x = L_0`): `p = P cos(kappa x) cos(omega
  t)`, `u = P / (rho c) sin(kappa x) sin(omega t)`, `d = -P sin(kappa L_0) / (rho c omega) cos(omega t)`, `kappa =
  omega / c`; `d_t = u(L_0)` holds identically, and `m d_tt + k d = p(L_0)` gives the frequency equation `(m omega^2
  - k) sin(omega L_0 / c) = rho c omega cos(omega L_0 / c)`. For `rho = c = L_0 = m = 1`, `k = 10`: roots 2.529397,
  3.829167, 6.482900 (brentq, prototype).
- Annulus: potential `phi = U cos(theta) (A r + B / r)` between a cylinder of radius `R` moving with `U` and a fixed
  concentric wall `R_o`; `phi_r(R) = U cos(theta)`, `phi_r(R_o) = 0`; the pressure force gives `m_a = rho pi R^2
  (R_o^2 + R^2) / (R_o^2 - R^2)` (reduces to `rho pi R^2` as `R_o -> inf`). Frequency `omega_0 = sqrt(k / (m_s +
  m_a))`.
- Channel: `p = sum_m p_m sinh-cosh modes`, wall acceleration `a = sin(m pi x / L)` gives `p(x, H) = -rho_f (L / (m
  pi)) coth(m pi H / L) a`; so `M_A` has continuous eigenvalues `(L / (m pi)) coth(m pi H / L)` and Gauss-Seidel
  (`omega = 1`) diverges iff `rho_f lambda_max((rho_s h_s I + dt^2 K / 4)^{-1} M_A) > 1`.

### 3.13 `fsi/turek_hron.py`

```python
class TurekHronGeometry(eqx.Module): ...  # channel, cylinder, flag rectangle, point A, all from registry params


def flag_mesh(geom, nx: int, ny: int) -> QuadMesh: ...  # Q2-ready structured mesh, left edge on the cylinder arc
def body_markers(geom, h: float, deformed: Float[Array, "n_wet 2"] | None) -> LagrangianBody: ...
def drag_lift(record, geom, params) -> Float[Array, " 2"]: ...  # total force on cylinder + flag
```

Every geometric and material number is read with `reference("turek_hron2006_<part>.params")` (section 10), never
typed in a test.

## 4. Registry row

One row, appended to `registry/entries.py` in the same commit as `PartitionedFSIModel` (build step 8):

| Field | Value |
| --- | --- |
| key | `fsi1d.acoustics.ale.piston.iqnils` |
| family | `fsi` (new family; the Phase 11 sweep selects by key, other tests by `family == "fsi"`) |
| equations | `acoustics1d_piston` |
| ad_modes | `{"jvp", "vjp_implicit"}` |
| space_order, time_order | 2, 2 |
| invariants | `{"dt_independence"}` (implemented, not `_deferred`) |
| dtypes_verified | `{"float64"}` |
| smoke_case | `n = 16` cells, `eps = 1e-6`, `dt = 0.5 h / c`, 8 steps, `IQNILS(omega0 = 0.5, history = 4)`, DenseLU |
| refine | `None` (no claimed check needs levels) |

`dt_independence` runs 5 levels of the smoke case (8 to 128 steps); the state is smooth and the stepper order is
2. `free_stream` is not claimed: a uniform pressure accelerates the piston, so a uniform state is not a solution
(the GCL claim lives in P7F-C06 instead). Budget: the generated case is pre-registered at <= 10 s and the file at
<= 60 s (docs/decisions/invariants.md 2026-11-23); stop-and-amend if measured above (section 16 R4).

## 5. Import graph and exports

`fsi.base` imports only `cfdlab.core`; `fsi.coupling` imports `fsi.base`, optimistix, lineax; partitions import
`fsi.base` and their Phase 05 or 07 modules; `fsi.stepping` imports `fsi.base` and `fsi.coupling`; `fsi.models`
does not exist (the final model lives in `fsi.stepping`). No module under `cfdlab.incompressible`, `cfdlab.ibm` or
`cfdlab.fem` imports `cfdlab.fsi`. The conductor adds the `__all__` re-exports of `cfdlab.fsi.__init__` (workers
return the lists).

## 6. AD modes

- `solve_interface`: forward mode and `vjp_implicit` through `optx.ImplicitAdjoint` (the linear system `(I -
  dF/dx)^T lambda = g` by the injected `adjoint_solver`; DenseLU in the tests). No unrolled reverse mode: the loop is
  `lax.while_loop`; a unit test asserts `jax.grad` of the converged `x` equals the implicit-function value
  `(I - F_x)^{-1} F_p` computed densely in float64 (round-off times the condition number, section 8 C10).
- Registry row: `jvp` and `vjp_implicit`, both obtained through `require_ad_mode(entry, mode)`;
  `vjp_unrolled` and `vjp_checkpointed` raise ValueError there (test in tests/ad/test_fsi_ad.py). The `jvp` mode is
  checked with `jax.jvp` itself (Taylor remainders of the forward derivative), not with `grad`.
- Partitions: `ALEAcoustics1D`, `SpringMountedRigidBody`, `EulerBernoulliBeam`, `PotentialChannel` are linear in
  the state for a fixed mesh and differentiable in the interface position (smooth geometry); `SaintVenantKirchhoff2D`
  differentiates through Phase 02 `NewtonSolver` (ImplicitAdjoint). `IBMFluid` declares no AD mode in this phase
  (the Phase 05 stepper is `vjp_unrolled` only for fixed markers; moving-marker gradients are `# PHASE2:`).
- Taylor convention (Phase 11 section 2.2): `select_h0` ladder, start condition `h0 |dJ| / r1(h0) >= 10` asserted
  with `assert_positive`, `assert_taylor_slopes` on `h0 2^-k`, `k = 0..4`. The coupling residual floor
  (`COUPLING_RTOL = 1e-12`) lies below `r1` at the smallest step (`r1 ~ h^2 |J''|`, `h = h0 / 16`); the Taylor test
  uses `rtol = 1e-14`, `atol = 1e-30 + 1e-14 x` the interface scale, so iteration-count jumps between perturbed runs
  stay below `r1` (section 16 R3).

## 7. Invariants

Only `dt_independence` is claimed in CATALOG (section 4). The FSI identities are criterion tests, not CATALOG
entries: interface balance and the structure energy identity (C02), the DGCL and free-stream preservation on moving
meshes (C06). No CATALOG entry is added or un-deferred.

## 8. Tests per criterion

Every gate file is the path fixed by `phase_gates.json`. Fast cases are budgeted at <= 10 s each and <= 60 s per
file; a case measured above 10 s is marked `slow` with its measured time in a comment. Cases marked `slow` below are
pre-registered as slow.

### P7F-C01 tests/unit/fsi/test_interface.py (unit)

Problems: (a) piston, `n = 32`, `eps = 1e-6`, 1 period (159 steps); (b) channel `L = 1`, `H = 0.25`, Q1 `32 x 8`,
beam 32 elements clamped-clamped, `h_s = 0.1`, `EI = 1`, `dt = 1e-3`, `rho_s / rho_f in {10, 1, 0.1}`, one step with
random load `normal(key(0))`; (c) cylinder plus spring in a closed MAC box, `16 x 16`, 3 steps (IBM smoke).

- `test_kinematic_condition[piston|channel|ibm]`: every step's `StepRecord.kinematic_defect <= B` with `B =
  COUPLING_ATOL + COUPLING_RTOL ||x||_2` (the exit criterion itself) and, independently, the fluid's boundary
  velocity `w_b` equals the structure's `v^{n+1/2}` to `c_map B / dt` (`c_map = 1`) plus round-off
  (`assert_roundoff(max(0, |w_b - v| - B / dt), scale = |v|, n_ops = 4)`).
- `test_dynamic_condition[...]`: the load the structure used equals the load the fluid returned at `x*`
  (bitwise: the same array is passed; asserted with `assert_array_roundoff(n_ops = 1)`), and the structure momentum
  change equals `dt L^{n+1/2}` (rigid, beam) to round-off, scale `|m V^{n+1}| + |m V^n| + dt |L|`, `n_ops = 6`.
- `test_partitioned_equals_monolithic[piston|channel]`: the converged step equals the dense monolithic midpoint step
  (one joint linear solve in float64 NumPy: piston `(2n + 2)` unknowns; channel `(S + rho_f M_A) a = g`):
  `|x - x_mono| <= kappa (B) + roundoff_atol(n_ops = N^3, scale = ||x_mono||)`, `kappa` the 2-norm condition number of
  the monolithic matrix (float64 NumPy). Measured (FD channel prototype, tol 1e-10): relative error 2.3e-11, 8.2e-12,
  4.9e-11, 4.1e-12, 6.9e-14 at ratios 100 to 0.01.
- Accelerator unit tests: `ConstantRelaxation(1.0)` is plain substitution (bitwise); `Aitken` reproduces the
  Kuttler-Wall formula on a 2x2 linear map (hand value); `IQNILS` on an affine map of dimension `n` converges in at
  most `n + 1` iterations (theory: the least-squares update spans the Krylov space, Degroote et al. 2009 section
  3.3); jit/eager agreement; ValueError cases; no retracing on equal shapes.

### P7F-C02 tests/invariants/test_fsi_energy.py (invariants)

Piston, `n = 32`, `eps = 1e-6`, 1 period; rigid body and beam additionally for the structure identity.

- `test_structure_energy_identity[rigid|beam]`: per step `|E_s^{n+1} - E_s^n - dt (L - c V)^{n+1/2} . V^{n+1/2}|`
  by `assert_roundoff`, scale = sum of the magnitudes of the four terms, `n_ops = 10 n_dof`.
- `test_interface_energy_balance_per_step`: per step `|W_fluid - W_structure| <= |L^{n+1/2}| B` (B of C01, `c_map =
  |L|`) plus round-off with scale `|W_fluid| + |W_structure|`, `n_ops = 8`; asserted for every step. Measured: max
  relative imbalance 5.0e-12 (tight, 2 IQN iterations per step).
- `test_fixed_mesh_fluid_energy_identity`: with the piston frozen (`w = 0`), `E_f^{n+1} - E_f^n + dt p_b u_b` at
  round-off (scale `E_f^n + E_f^{n+1} + dt |p_b u_b|`, `n_ops = 12 n`).
- Negative control `test_loose_coupling_breaks_balance`: one structure solve per step (no iteration, `max_iter =
  1`): the balance check raises `ToleranceError`. Measured: relative imbalance 1.60 (against 5.0e-12), kinematic
  defect 8.0e-10 m against 8.5e-22 m, displacement error 1.74e-2 against 4.20e-3 (relative to `eps L_0`).

### P7F-C03 tests/validation/fsi/test_added_mass.py (validation, slow)

Problem: rigid cylinder radius `R = 0.5` on a spring in still fluid inside a fixed concentric IBM ring `R_o = 2 R`
(both marker rings, option b forcing), MAC box `[-1.25, 1.25]^2` with walls, `D / h = 32` (80 x 80), mass ratio
`m_s / (rho_f pi R^2) = 2`, `k` set so `omega_0 = 2 pi`, initial displacement `0.01 R`, 3 periods, IQN-ILS
coupling on `X`. Marker rings: the cylinder uses Phase 05 `circle_body(..., radius = R, retraction = r_d)` (inward,
fluid outside). The container needs outward retraction (fluid inside), which `circle_body` does not offer, so
`fsi.ibm_fluid.ring_body(center, radius, h, capacity, dtype, *, retraction)` places the markers on `R_o + r_d` by
calling `circle_body(center, R_o + 2 r_d, h, capacity, dtype, retraction = r_d)` (marker radius `R_o + 2 r_d - r_d`,
weights `2 pi (R_o + r_d) h / n`; no Phase 05 edit); `r_d / h = 0.42` (Phase 05 amendment 27) for both rings.

Reference (rule 1, derived in the test with SymPy): `omega_0 = sqrt(k / (m_s + m_a))`, `m_a(R, R_o) = rho_f pi R^2
(R_o^2 + R^2) / (R_o^2 - R^2)` (section 3.12); for `R_o = 2 R`, `m_a = (5/3) rho_f pi R^2`.

Bound (derived in the test, no literal band; replaces revision 1's `ADDED_MASS_BAND`):

- Geometric part: the diffuse interface places each effective wall within `dR = dR_o = c h` of its nominal radius,
  with `c = 1/2`. Justification: the Phase 05 retraction was calibrated so the circular-Couette torque zero sits on
  the nominal radius, and the calibrated zeros (0.443 / 0.412 / 0.399 h over D / h = 10 / 20 / 40; 0.39 to 0.42 h
  over the forcing options) all stay below h / 2; the calibration measures the effective radius directly, so the
  kernel support does not enter separately. Then `b_geom = (1/2) (|dm_a/dR| dR + |dm_a/dR_o| dR_o) / (m_s + m_a)`
  (frequency `~ (m_s + m_a)^{-1/2}`), derivatives by SymPy. At `D / h = 32`: `dm_a/dR = 8.0285 rho_f`, `dm_a/dR_o =
  1.3963 rho_f`, `m_a = 1.3090`, `m_s = 1.5708` (units `rho_f = 1`, `D = 1`), `b_geom = 0.0256`. Any fallback
  resolution recomputes `b_geom` from its own `h` (`D / h = 24`: 0.0341).
- Viscous part (modeling gap measured, never absorbed into a fixed band; references.md standing rule): runs at
  Stokes numbers `beta = omega R^2 / nu = 250` and `1000`; the Stokes-layer gap scales as `beta^{-1/2}` (Stokes
  1851), so `f_inf = 2 f(1000) - f(250)`. The layer `delta = R sqrt(2 / beta)` is 1.43 h and 0.72 h at `D / h = 32`,
  fewer than a few cells, so the extrapolation is not trusted to resolve it: the unresolved part is bounded by one
  full measured viscous difference, `b_visc = |f(1000) - f(250)| / f_0`, added to the bound. Resolved levels
  (`delta >= 3 h`) would need `beta <= 57`, where `delta` exceeds 0.37 of the gap `R_o - R` and the thin-layer
  expansion fails, so they are not used. `f(1000) > f(250)` is asserted (viscosity adds effective mass).
- Frequency: zero crossings of `X(t)` over periods 2 and 3 give the damped `omega_d`; the damping ratio `zeta` from
  the logarithmic decrement of successive extrema corrects it, `omega = omega_d / sqrt(1 - zeta^2)`, before the
  extrapolation.

Assertion: `assert_within_band(f_inf / f_0, ref = 1, band = b_geom + b_visc, band_kind = "proposed")`, the band
computed in the test and logged with both parts; the step-0 decision entry records the formula, not a number.
Pre-registered spike S-AM (section 9) decides before step 16.

### P7F-C04 tests/verification/fsi/test_piston.py (verification)

Problem: section 3.12 piston, `rho = c = L_0 = m = 1`, `k = 10`, first mode `omega = 2.529397...` (brentq on the
frequency equation in the test), `eps = 1e-6`, one period, CFL 0.5, IQN-ILS.

- `test_piston_displacement_order`: levels `n = 8, 16, 32, 64`; error `|d(T) - d_exact(T)| / (eps L_0)`;
  `assert_convergence_order(hs, errs, expected = 2, reference_abs = 1.0)`. Measured: 6.740e-2, 1.790e-2, 4.203e-3,
  1.049e-3 (local orders 1.91, 2.09, 2.00). Runtime of the NumPy prototype 0.3 / 1.1 / 3.9 / 70 s (loaded); the jax
  build is re-timed and the `n = 64` level is `slow` if above 10 s.
- `test_piston_modeling_gap`: the geometric nonlinearity (mesh moves with `d`) is `O(eps)`: at `n = 32` the error
  changes by 4.32e-5 between `eps = 1e-6` and `1e-4` and by 4.38e-4 at `1e-3` (linear in `eps`); the test asserts
  the gap at `eps = 1e-6`, estimated as `|e(2 eps) - e(eps)|`, is below `1 / PLATEAU_FACTOR` of the finest error
  (measured ratio about 2400), so the order fit measures discretization only.
- `test_frequency_equation_derivation`: SymPy substitutes the mode into the PDE, the wall and piston conditions
  (residuals simplify to 0).

### P7F-C05 tests/unit/fsi/test_coupling_stability.py (unit)

Problem: C01 (b) channel, ratios `rho_s / rho_f in {100, 10, 1, 0.1, 0.01}`, one coupled step with random load,
`rtol = 1e-10`, `max_iter = 200`.

- `test_gauss_seidel_radius_and_threshold`: the GS amplification `rho_GS = rho_f lambda_max(S^{-1} M_A)` (float64
  NumPy, from the assembled operators) and the threshold ratio `r*` (brentq on `rho_GS(r) = 1`); cross-check of
  `lambda_max(M_A)` against the continuous first mode `(L / pi) coth(pi H / L)` = 0.4853 within the observed Q1
  discretization error (order 2 over Q1 `16 x 4, 32 x 8, 64 x 16`, `assert_convergence_order`). Prototype (FD
  operator): `lambda_max(M_A)` 0.48526 vs continuous 0.48525; `r*` = 4.848.
- `test_gauss_seidel_diverges_below_threshold`: divergence is decided from `rho_GS` itself, no literal threshold.
  GS residuals are `r_k = G^k r_0` with `G = -rho_f S^{-1} M_A = Q Lambda Q^{-1}` (eigen-decomposition and
  `kappa_Q = cond(Q)` in float64 NumPy), so `||r_k|| <= kappa_Q rho_GS^k ||r_0||` and, with the dominant-component
  share `alpha = |(Q^{-1} r_0)_1| / ||Q^{-1} r_0||` of the random `r_0`, `||r_k|| >= (alpha / kappa_Q) rho_GS^k
  ||r_0||`. With `K = max_iter_GS = 30`: every ratio with `rho_GS > 1` (measured 4.84, 47.5, 424 at 1, 0.1, 0.01)
  must give `||r_K|| / ||r_0|| >= (alpha / kappa_Q) rho_GS^K`, and that bound must exceed 1 (diverged; 424^30 =
  7e78 is finite in float64); every ratio with `rho_GS < 1` (0.049, 0.485 at 100, 10) must converge within
  `K_conv = ceil(log(rtol / kappa_Q) / log(rho_GS))` iterations. The criterion's "diverges below threshold" is then
  the equivalence `diverged <=> r < r*` over the five ratios.
- `test_iqnils_iterations_bounded`: `IQNILS(omega0 = 0.5, history = 32)` (history at least `n_if = 31`, so no
  column is dropped before the theory bound) converges at every ratio with `n_iter <= n_if + 1 = 32` (theory bound,
  C01 unit test); measured 5, 8, 12, 14, 15 iterations (Aitken 7, 11, 27, 77, 200 = not converged at 0.01, printed,
  not asserted).

### P7F-C06 tests/invariants/test_free_stream.py -k ale (invariants, appended)

Appended functions, every name contains `ale` and no existing name does (checked: the current file has
`compressible`, `inconsistent_metric` names only, so `-k ale` selects exactly the new tests); the Phase 04
`test_free_stream_rows_are_the_five_compressible_keys` is unchanged (family-scoped).

- `test_ale_free_stream_1d`: `ALEAcoustics1D`, `n = 32`, uniform `(p, u) = (1.3, 0)`, both ends fixed, interior nodes
  moved randomly (amplitude `0.3 / n`, `default_rng(0)` pattern replaced by `jax.random.key(3)`), 20 steps, `dt =
  0.01`: `assert_roundoff(max |q - q_bar|, scale = 1.3, n_ops = 20 x 40 n)`. Measured 2.3e-15.
- `test_ale_dgcl_2d_harmonic`: `ALETransport2D` on the unit square `16 x 16`, `a = (0, 0)`, mesh motion = harmonic
  extension (`HarmonicExtension`, Q1) of the boundary displacement `(0.04 sin(pi x) sin(t), 0)` on `y = 0` and
  zero on the other three sides (bottom nodes slide tangentially, corners fixed; the interior motion is the Q1
  extension itself, nothing else is prescribed), 20 steps of `dt = 0.05`. A second case
  `test_ale_dgcl_2d_prescribed` uses the prototype's analytic field `dx = 0.08 sin(pi x) sin(pi y) sin(3 t) + 0.04
  sin(pi x) (1 - y)^2 sin(t)`, `dy = 0.06 sin(2 pi x) sin(pi y) cos(2 t)`. Both assert
  per-cell `|A^{n+1} - A^n - dt sum_f (w_f . n_f) |f||` by `assert_roundoff`, scale = `max A`, `n_ops = 16` per
  cell; and uniform `phi = 1.7` preserved (`assert_array_roundoff`). Prototype (prescribed motion with the tangential
  wall term): defect 2.2e-16 at area scale 4.9e-3.
- Negative control `test_ale_geometry_at_old_time_breaks_dgcl`: `negative_control=True` (geometry at `nodes^n`):
  the same check raises `ToleranceError`. Measured defect 2.55e-6 against round-off about 1e-16.

### P7F-C07 tests/validation/fsi/test_turek_hron_parts.py (validation, slow, reference keys)

- CSM1, CSM2 (static, gravity): `SaintVenantKirchhoff2D.static_solve` on `flag_mesh`, Q2, levels `nx x ny = 20 x
  2, 40 x 4, 80 x 8`; tip displacement `(u_x, u_y)` at A; assert the finest level within the registry band of
  `turek_hron2006_csm.csm{1,2}.{ux,uy}` and the level differences monotone (discretization gap measured).
- CSM3 (dynamic, gravity): midpoint, `dt` from the key's params, finest level; mean and amplitude of `u_x, u_y` and
  the frequency over the last 2 periods, against `turek_hron2006_csm.csm3.*`.
- CFD1, CFD2 (rigid flag, Re 20 and 100 steady): `IBMFluid` with fixed markers on cylinder and flag (option b),
  `D / h = 20, 40`, steady by pseudo-time to `STEADY_TOL` (Phase 05); drag and lift of the whole body against
  `turek_hron2006_cfd.cfd{1,2}.{drag,lift}`; the `D / h` difference is printed as the measured discretization gap.
- Bands: `band_kind` per section 10 (rule 2 auditor outcome); if UNVERIFIED, C07 is reference-blocked.

### P7F-C08 tests/validation/fsi/test_turek_hron_fsi1.py (validation, slow, reference key)

Steady FSI1 (Re 20): steady coupled fixed point on the wet-node displacement `x`: `x -> markers(x) -> steady
IBMFluid (warm-started pseudo-time) -> load -> SVK static_solve -> x`, IQN-ILS (`history = n_wet`, at least the
interface dof count), coupling `rtol = 1e-8`; every fluid solve stops at `FSI1_STEADY_TOL = 1e-10` (relative steady
residual, 100 times below the coupling rtol, so fluid-solve noise cannot stall the interface iteration).
`D / h = 40` fluid, SVK `40 x 4` Q2. Tip `(u_x, u_y)` at A, drag and lift against `turek_hron2006_fsi1.*`; the
`D / h = 20` result is printed (gap). Pre-registered spike S-TH (section 9) sets the runtime fallback.

### P7F-C09 tests/validation/fsi/test_turek_hron_fsi23.py (validation, gpu)

FSI2, FSI3 with `PartitionedMidpoint` and `IBMFluid` + dynamic SVK, `D / h = 40`, marked `gpu`; queued in
`scripts/vast/queue.txt` as `7F P7F-C09 tests/validation/fsi/test_turek_hron_fsi23.py`. Frequencies (zero
crossings of `u_y(A)`) and amplitudes (half peak-to-peak over the last 3 periods) against
`turek_hron2006_fsi{2,3}.*`. A CPU smoke (`D / h = 10`, 50 steps, no reference) runs in the fast tier to keep the
code path green.

### P7F-C10 tests/ad/test_taylor.py -k fsi (ad, appended)

- `test_taylor_fsi_coupled_step` (fast): `case = require_ad_mode(get("fsi1d.acoustics.ale.piston.iqnils"),
  "vjp_implicit")`, one `PartitionedMidpoint.step` from `case.state0` with the section 6 Taylor tolerances, `J(x) =
  mean(Phi(x)^2) + <c, Phi(x)>` on the real view (Phase 11 objective), `select_h0` ladder, start condition,
  `assert_taylor_slopes(scale = |J0|)`.
- `test_implicit_gradient_equals_monolithic_fsi`: the reverse gradient of the coupled step equals the gradient of
  the dense monolithic midpoint step (C01) by `assert_array_roundoff` with `n_ops = N^3` and the monolithic
  condition number folded into the scale.
- The Phase 11 sweep `test_taylor_registry` picks up `fsi1d...-vjp_implicit` automatically (id contains `fsi`;
  `slow` by its non-dg rule). `test_taylor_registry_pairs` count rule is unaffected (computed from metadata).
- Family file tests/ad/test_fsi_ad.py (not a gate file): `jvp` Taylor remainders with `jax.jvp`, undeclared
  `vjp_unrolled` and `vjp_checkpointed` raise through `require_ad_mode`.

## 9. Prototype evidence and pre-registered spikes

Prototypes ran in float64 NumPy (worktree `.scratch/`, deleted before this commit) with the formulas of sections 3
and 8: the piston ALE midpoint scheme with scalar IQN-ILS (C02, C04, C06 1D), the FD analogue of the channel
added-mass operator with GS, Aitken and IQN-ILS (C01, C05), and the 2D swept-area identity (C06). Numbers are
quoted in section 8. The Q1 channel, the jax builds and the IBM cases are not prototyped; their numbers are
re-measured at the build step and recorded in docs/decisions/phase7F-contract-amendments.md.

Spikes, pass conditions fixed now (debug cycles may change `src`, never the test, levels, band or rule; after 3
cycles without progress the criterion is blocked with kind `other` and reported to the human):

- S-AM (before step 16, P7F-C03): run the C03 case at `beta = 250, 1000`. Pass: (1) the coupled run is stable for
  3 periods with IQN-ILS at mass ratio 2 (no `converged = False` step); (2) `f(1000) > f(250)`; (3) `|f_inf / f_0 -
  1| <= b_geom + b_visc` (section 8 C03). Budget fallback (smoke reduction first, same claims, `b_geom`
  recomputed at the fallback `h`): `D / h = 24` and 2 periods if a run
  exceeds 2 h on the loaded laptop; claim dropping only as an approved exception.
- S-TH (before step 20, P7F-C07 CFD part and P7F-C08): time CFD1 at `D / h = 20` and estimate `D / h = 40`. Pass:
  estimated `D / h = 40` CFD1 run <= 4 h on the loaded laptop, the estimate `t_40 = t_20 2^p` with the
  runtime-scaling exponent `p = 3` (cells `~ (D/h)^2`, pseudo-time steps to steady `~ D/h` at fixed CFL, pressure
  and forcing solves at bounded iteration counts); S-TH also times `D / h = 10` and uses the measured `p` when it
  exceeds 3. Fallback: the same claims at `D / h = 32` with the `D / h = 16, 32` gap printed (recomputing the
  estimate with the same `p`). No GPU move: that needs a human seed change and is not a contract option.

## 10. Reference keys

| Key (criterion) | Route | Sub-keys (step P splits; SPLIT_KEYS in tests/harness/test_provenance.py) |
| --- | --- | --- |
| `turek_hron2006_csm` (C07) | rule 2, tabulated | `.params` (table), `.csm1.{ux,uy}`, `.csm2.{ux,uy}`, `.csm3.{ux_mean,ux_amp,uy_mean,uy_amp,freq_x,freq_y}` |
| `turek_hron2006_cfd` (C07) | rule 2, tabulated | `.params`, `.cfd1.{drag,lift}`, `.cfd2.{drag,lift}` |
| `turek_hron2006_fsi1` (C08) | rule 2, tabulated | `.params`, `.{ux,uy,drag,lift}` |
| `turek_hron2006_fsi2`, `_fsi3` (C09) | rule 2, tabulated | `.params`, `.{ux_mean,ux_amp,uy_mean,uy_amp,freq_x,freq_y}` |

Sources for the auditor, in order: the chapter (doi:10.1007/3-540-34596-5_15, resolves, Crossref title "Proposal
for Numerical Benchmarking of Fluid-Structure Interaction between an Elastic Object and Laminar Incompressible
Flow", Turek); the Featflow FSI benchmark pages and data of the authors (TU Dortmund); the authors' preprint. Values
are entered only from a read source with quote and locator; parameters (`.params`: geometry, densities, viscosity,
Young's modulus, Poisson ratio, mean inflow) come from the same tables. Bands: the paper prints per-level values,
not intervals, so each band is `band_kind = "proposed"`: half the spread of the paper's two finest levels for that
quantity, fixed in a docs/decisions/references.md entry at step P before any 7F run (OQ2). Where the two finest
levels print the same digits, the spread is zero and the band falls back to half a unit of the last printed digit
(the P05-C07 `half_digit` rule). If no source is
readable, the keys stay UNVERIFIED and C07, C08, C09 are reference-blocked (`gate.py --block 7F CID --kind
reference`, BLOCKERS.md entries), and the phase closes `passed_with_blocks`.

Derived values (rule 1, computed in the tests, no registry entry, Phase 11 precedent): the piston frequency
equation and mode (C04), the annulus added mass (C03), the channel added-mass modes and GS threshold (C05), the
DGCL identity (C06).

## 11. Algorithm references (DOIs checked 2026-11-26: doi.org handle responseCode 1 and Crossref title/author)

- Degroote, Bathe, Vierendeels (2009), Performance of a new partitioned procedure versus a monolithic procedure in
  fluid-structure interaction, Comput. Struct. 87, doi:10.1016/j.compstruc.2008.11.013 (IQN-ILS).
- Kuttler, Wall (2008), Fixed-point fluid-structure interaction solvers with dynamic relaxation, Comput. Mech. 43,
  doi:10.1007/s00466-008-0255-5 (Aitken).
- Causin, Gerbeau, Nobile (2005), Added-mass effect in the design of partitioned algorithms for fluid-structure
  problems, CMAME 194, doi:10.1016/j.cma.2004.12.005 (GS instability, channel model).
- Piperno, Farhat, Larrouturou (1995), Partitioned procedures for the transient solution of coupled aeroelastic
  problems Part I, CMAME 124, doi:10.1016/0045-7825(95)92707-9 (piston model, staggered schemes).
- Farhat, Geuzaine, Grandmont (2001), The discrete geometric conservation law and the nonlinear stability of ALE
  schemes, J. Comput. Phys. 174, doi:10.1006/jcph.2001.6932.
- Thomas, Lombard (1979), Geometric conservation law and its application to flow computations on moving grids, AIAA
  J. 17, doi:10.2514/3.61273.
- Donea, Giuliani, Halleux (1982), An arbitrary Lagrangian-Eulerian finite element method for transient dynamic
  fluid-structure interactions, CMAME 33, doi:10.1016/0045-7825(82)90128-1.
- Peskin (2002), The immersed boundary method, Acta Numerica 11, doi:10.1017/S0962492902000077.
- Taira, Colonius (2007), The immersed boundary method: a projection approach, J. Comput. Phys. 225,
  doi:10.1016/j.jcp.2007.03.005 (option b forcing, reused).
- Uhlmann (2005), doi:10.1016/j.jcp.2005.03.017 (moving-body load, already cited in Phase 05).
- Turek, Hron (2006), doi:10.1007/3-540-34596-5_15 (benchmark).
- Lamb, Hydrodynamics (book, no DOI; potential flow of cylinders, annulus derivation) and Stokes (1851, Trans.
  Camb. Phil. Soc. 9, no DOI; oscillating-cylinder Stokes layer scaling): the auditor records locators.

## 12. Interface proposals

None to `src/cfdlab/core/interfaces.py`. New abstract classes live in `fsi.base`; the class-hierarchy test walks
them unchanged (abstract partitions have abstract methods; the only final `AbstractModel` has one row). No Phase 05
or 07 source is edited; Phase 05 option b is on main (6bb314b, 23783e2; checked 2026-11-26).

## 13. Merge coordination (append-only multi-writer files; the conductor merges serially)

| File | 7F change | Rule |
| --- | --- | --- |
| `src/cfdlab/registry/entries.py` | one splat line `*FSI_ROWS,` plus its sorted import | step 8, with the model |
| `tests/invariants/test_free_stream.py` | append `ale` tests and their imports | step 12; never edit Phase 04 lines |
| `tests/ad/test_taylor.py` | append two `fsi` tests | step 19; Phase 03/11 lines untouched |
| `tests/harness/test_provenance.py` | SPLIT_KEYS / VERIFIED_KEYS for `turek_hron2006_*` | step P, same commit as the registry |
| `src/cfdlab/references/registry.toml` | split and fill `turek_hron2006_*` | step P (auditor) |
| `docs/decisions/index.md` | add `phase7F-contract-amendments` to the toctree | step 0 |
| `scripts/vast/queue.txt` | one line for P7F-C09 | step 21 (conductor) |
| `src/cfdlab/fsi/__init__.py`, NOTICE, docs/api | exports and references | conductor after each wave |

## 14. Build order

One module (with its unit tests, tests first) or one gate test per step; one green test file per commit. Waves run
in parallel worktrees (at most 3) and never edit the same file.

| Step | Content | Depends on | Wave |
| --- | --- | --- | --- |
| 0 | conductor: docs/decisions/phase7F-contract-amendments.md, index.md toctree, references.md entry for the C03 bound formula (`c = 1/2`) | contract OK | - |
| P | provenance-auditor: `turek_hron2006_*` split and verification, SPLIT_KEYS / VERIFIED_KEYS in the same commit | 0 | any time, alone among step Ps |
| 1 | `fsi/base.py` + tests/unit/fsi/test_base.py | 0 | - |
| 2 | `fsi/coupling.py` + test_coupling.py (accelerator unit tests of C01) | 1 | A |
| 3 | `fsi/rigid.py` + test_rigid.py | 1 | A |
| 4 | `fsi/closed_forms.py` + test_closed_forms.py | 1 | A |
| 5 | `fsi/ale1d.py` + test_ale1d.py | 1 | B |
| 6 | `fsi/beam.py` + test_beam.py | 1 | B |
| 7 | `fsi/potential.py` + test_potential.py | 1 | B |
| 8 | `fsi/stepping.py` (`PartitionedMidpoint`, `PartitionedFSIModel`, `run_partitioned`) + `FSI_ROWS` line in registry/entries.py, same commit | 2, 3, 5 | - |
| 9 | P7F-C01 tests/unit/fsi/test_interface.py | 6, 7, 8 | C |
| 10 | P7F-C02 tests/invariants/test_fsi_energy.py | 6, 8 | C |
| 11 | P7F-C05 tests/unit/fsi/test_coupling_stability.py | 6, 7, 8 | C |
| 12 | `fsi/mesh_motion.py`, then `fsi/ale2d.py` (two commits, one worker) | 1 | D |
| 13 | P7F-C04 tests/verification/fsi/test_piston.py | 4, 8 | D |
| 14 | `fsi/ibm_fluid.py` + test_ibm_fluid.py (C01 case (c) added to test_interface.py by step 9's owner after merge) | 8, Phase 05 option b on main | D |
| 15 | P7F-C06 appended tests in tests/invariants/test_free_stream.py | 5, 12 | E |
| 16 | spike S-AM, then P7F-C03 tests/validation/fsi/test_added_mass.py (slow) | 3, 4, 14 | E |
| 17 | `fsi/svk.py` + test_svk.py | 1 | E |
| 18 | P7F-C10 tests/ad/test_taylor.py appends + tests/ad/test_fsi_ad.py | 8 | F |
| 19 | `fsi/turek_hron.py` + test_turek_hron.py, spike S-TH | 14, 17 | F |
| 20 | P7F-C07 tests/validation/fsi/test_turek_hron_parts.py (slow) | 19, P | G |
| 21 | P7F-C08 tests/validation/fsi/test_turek_hron_fsi1.py (slow) | 19, P | G |
| 22 | P7F-C09 tests/validation/fsi/test_turek_hron_fsi23.py (gpu) + queue line (conductor) | 19, P | G |
| 23 | idle re-time of the 7F fast files and the generated-invariants file (Phase 05 amendment 25 method) | all | final quiet window |

## 15. How the phase closes

- Dependencies: the option b commits 6bb314b and 23783e2 are on main (checked 2026-11-26), but the Phase 05 gate
  is not marked yet (C07 and C08 still blocked pending the gate run and the D/h = 80 confirmation of amendment 27)
  and Phase 04 is open. KICKOFF rule 6 forbids starting 7F before 05 is
  green; steps 0 to 13 and 17 do not import `cfdlab.ibm` and can be built, but `gate.py --check 7F` and steps 14,
  16, 19 to 22 wait for the Phase 05 gate (OQ1).
- `gate.py --check 7F` passes when C01 to C08 and C10 pass on CPU (C07 and C08 may be reference-blocked).
  Reference-blocked C07 or C08 give `passed_with_blocks` (rule 3). C09 is `gpu`: pending with its queued command
  (KICKOFF end condition) and ingested by `gate.py --ingest 7F`.
- A failed spike (S-AM, S-TH) after 3 cycles blocks its criterion with kind `other`; the phase is then not done
  and the human is asked.

## 16. Risks and open questions (recommended rulings)

- OQ1 Dependency order. 7F depends on 05, which is not green. Recommended: build steps 0 to 13, 17 and 18 now
  (no `cfdlab.ibm` import), hold 14, 16 and 19 to 22 until gate 05 passes (option b is already on main).
- OQ2 Turek-Hron bands. The paper gives per-level values, not intervals. Recommended: `proposed` bands of half the
  spread of the two finest published levels (half a unit of the last printed digit where they agree), fixed at
  step P before any run; the measured IBM discretization gap (two `D / h` levels) is printed and never added to the
  band.
- H2 Turek-Hron band versus our error. The bands are the reference's spread only; the first-order IBM interface
  error at `D / h = 40` may exceed them. Pre-registered: a C07 or C08 miss with VERIFIED keys is a kind-`other`
  block (`gate.py --block 7F CID --kind other`, BLOCKERS.md entry with both `D / h` values), reported to the human;
  the band is never widened and the level is never changed after a run.
- OQ3 (closed in revision 2) C03 bound derived in the test, `b_geom + b_visc` (section 8), with `c = 1/2`; no
  literal band.
- OQ4 Turek-Hron via IBM, not body-fitted ALE-FEM. Appendix F lists IBM-FEM and ALE-FV coupling; a body-fitted
  ALE-FEM Navier-Stokes fluid is not in this phase (`# PHASE2:`). The flag (0.2 D thick) is resolved by 8 cells at
  `D / h = 40`. Recommended: accept, with the S-TH fallback (`D / h = 32`, scaling exponent 3).
- R1 Moving-marker IBM load: omitting or double counting the inner-fluid inertia term shifts the C03 frequency by
  the inner mass `rho_f pi R^2` (about 11 percent in frequency at mass ratio 2: 1 - sqrt(11/3 / (14/3))). Mitigation: `test_ibm_fluid.py` checks a
  prescribed sinusoidal translation in a closed ring against the derived annulus load `-(m_a) a` at `D / h = 16,
  32` (order 1, interface-limited).
- R2 IQN-ILS least squares with masked zero columns: `jnp.linalg.lstsq` is SVD-based (min-norm), so zero columns
  are inert; a near-dependent column set gives large `c`. Mitigation: `rcond = n_if eps` and a unit test on a
  rank-deficient history.
- R3 AD floor: the implicit adjoint differentiates the exact fixed point, while forward runs stop at tolerance; with
  `rtol = 1e-14` the mismatch is below `r1` at `h0 / 16` (C10). If the start condition fails on the ladder, the
  remedy is a tighter coupling tolerance in the test, never a different ladder.
- R4 Generated invariants: the `dt_independence` case of the new row may exceed 10 s (five levels, each step a
  dense `34 x 34` solve per coupling iteration). Stop-and-amend: measure at step 8; above 10 s mark it slow under the
  invariants.md rule.
- R5 C04 finest level: the NumPy prototype took 70 s at `n = 64` (loaded, Python assembly); the jax build is
  expected far below, but if above 10 s the level is `slow` (marked, not dropped).
- R6 Load: every timing in this contract was taken on the loaded laptop; the final idle re-time (step 23) decides
  marks.

## 17. Single verifier pass (2026-11-26): GAPS 1 and amendments, closed in revision 2

- Gap 1 (C03 / OQ3): `ADDED_MASS_BAND = 0.02` replaced by the bound derived in the test, `b_geom = (1/2)
  (|dm_a/dR| + |dm_a/dR_o|) c h / (m_s + m_a)` with `c = 1/2` (justified in section 8 C03; 0.0256 at `D / h = 32`,
  recomputed at any fallback resolution) plus the unresolved-Stokes-layer part `b_visc` (the layer is 1.43 h and
  0.72 h at `beta = 250, 1000`); damping correction of the measured frequency added. Fixed before S-AM.
- OQ2: half-digit fallback where the two finest levels agree (P05-C07 `half_digit`).
- OQ4 / S-TH: runtime-scaling exponent `p = 3` stated (measured `p` used if larger); GPU fallback dropped.
- `PartitionedMidpoint.step(model, s, ss, t, dt, params)`, the `AbstractTimeStepper.step` argument order.
- Option b is on main: sections 1, 12, 15 and OQ1 updated.
- Outer ring with outward retraction: `fsi.ibm_fluid.ring_body` built on `circle_body` (section 8 C03).
- C05: divergence decided from `rho_GS^K` bounds with `kappa_Q` and `alpha`; IQN-ILS `history = 32 >= n_if`.
- C06: `ALEAcoustics1D.solve_nodes` takes node sets; the 2D harmonic case has no prescribed interior field, the
  prescribed analytic field is a separate case.
- C08: `FSI1_STEADY_TOL = 1e-10`, below the coupling `rtol = 1e-8`.
- H2: a Turek-Hron miss with VERIFIED keys is a pre-registered kind-`other` block reported to the human.
