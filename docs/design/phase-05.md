# Phase 05: incompressible flow, Boussinesq, immersed boundaries

Contract for criteria P05-C01 to P05-C14 (`phase_gates.json`, phase `05`, depends on `01` and `02`) and
KICKOFF_FULL.md Appendix F row 05. P05-C09 has `env = "gpu"` and stays pending (queued, section 10). Status:
revision 8 (closes contract review 7, 2 gaps: creation order and append-only rule of
tests/unit/registry/test_incompressible_rows.py). Revision 7 closed contract review 6 (2 gaps: the band-rejection check is its own test depending on D2; the
metadata identity rule `entry.metadata is ModelClass.metadata`). Revision 6 closed contract review 5 (3 gaps: run-dependent assertions for the symmetric control, append-only
multi-writer `entries.py`, step 29 as four commits). Revision 5 closed contract review 4 (3 gaps: mirror-symmetric C12 control as a true fixed point, registry rows
delivered with each final model step, S2 in wave D with a concrete fallback). Revision 4 closed contract review 3
(7 gaps: split-key gate rule, shared-file list and serial step Ps, frozen D2
and the Botella-Peyret route, symmetric-roll control, S2 failure rule, clipped Table 2 order, editorial). Revision
3 closed contract review 2 (8 gaps: Ghia-side-only `u_ref` with a Botella-Peyret key, audited Ouertatani
grid-study sub-keys, roll diagnostic on `psi(0.5, 0.5)` and `u(0.5, 0.75)`, measured PISO AD, pinned Galilean refine,
one energy data set, steady-tolerance margins, editorial). Revision 2 closed contract review 1 (14 gaps: solenoidal-subspace RB eigenvalues, registry conservation claims,
PISO checkerboard test, pre-registered DFG spike S1, V&V20 bands for C07 and C12, conductor ruling on C12, galilean
check details and fast-tier cost, Taylor-based AD item, explicit scales, wall energy budgets raise, Phase 03 merge
list, PISO dt agreement, derived free-free values, phase closing in section 16), awaiting CONTRACT-OK. Gate rules of
docs/decisions/gates.md (human standing rules 1 to 3, 2026-11-19) apply throughout. Phase 03 is designed
concurrently; nothing here imports a Phase 03 module, and the files both phases touch are listed in section 14
(merge list) for the conductor.

## 1. Scope and summary

Phase 05 builds the incompressible solvers and their verification and validation:

- MAC (marker-and-cell) projection on `StaggeredGrid`: a method-of-lines model `P(-C(u) + nu L u + f)` driven by
  any Phase 02 explicit stepper, plus the fractional-step steppers Chorin projection (order 1) and incremental
  pressure correction (BDF2, standard and rotational, order 2);
- skew-symmetric, divergence and advective convection forms (Morinishi et al. 1998);
- 2D vorticity-streamfunction with the Arakawa Jacobian (periodic);
- collocated finite volume with Rhie-Chow interpolation: SIMPLE and SIMPLEC (steady), PISO (transient);
- Boussinesq buoyancy on the MAC model, Nusselt observables, linear stability of the conduction state;
- immersed boundaries: Peskin 4-point and Roma 3-point kernels, interpolation and spreading, Uhlmann direct forcing
  (optionally multi-direct forcing), Brinkman penalization;
- staggered velocity boundary conditions (no-slip, free-slip, inflow, convective outflow, periodic) with order-2
  and order-4 tangential closures;
- CATALOG checks `energy_budget` and `galilean` (deferred to Phase 05 since Phase 0); `similarity` and `limits`
  are re-deferred with a recorded decision (section 9, open question Q4).

Decisions that shape everything else (each backed by a measurement in section 11):

1. One INS model, many steppers. `MACNavierStokes.explicit_rhs = P(-C(u) + nu L u + f)` is an ordinary
   `AbstractModel`, so every Phase 02 explicit stepper and `integrate` (with `vjp_checkpointed`) work unchanged.
   Fractional-step steppers need the unprojected parts; they get them through the abstract class
   `AbstractProjectionModel` (section 4.1), never through `isinstance` on a final class.
2. Projection inner product. The discrete projection `P = I - G A^{-1} D` is orthogonal and self-adjoint in the
   face inner product with the uniform dual-cell weight `prod_d h_d` on every unknown face, not in the face-area
   weight `grid.measure("face{d}")`. Measured on a 64 x 64 grid with `h = (1/64, 0.75/64)`: self-adjointness defect
   4.8e-2 to 1.0e-1 with face-area weights, 2.6e-18 to 1.4e-17 with `prod h` (|u|^2 about 1.5).
3. Pressure solves are injected. `MACProjection` holds a `PoissonProblem` (the Phase 02 operator on a
   `UniformGrid` twin with the same cells: periodic axes periodic, wall axes Neumann) and an
   `AbstractLinearSolver`. `FFTPoissonSolver` is a direct solver for every Phase 05 geometry (DFG channel
   included, because outflow uses a convective boundary face with flux correction and keeps the pressure problem
   pure Neumann); `MultigridSolver` and `CG` are injectable where the shape allows. No class builds a solver.
4. Wall closures for staggered velocity live in a new module `bc/staggered.py`. Phase 01 `GhostBC` supports
   `StaggeredGrid` only with periodic rules. Poiseuille flow is exact only with the order-4 tangential Dirichlet
   closure: measured error after 200 steps 0.0 (bitwise) for `ny = 8, 16, 32` with order 4, against 1.95e-2,
   4.75e-3, 1.17e-3 with order 2.
5. Rhie-Chow coefficient from the unrelaxed central coefficient. With `d_f` built from `a_P` (not `a_P / alpha_u`)
   the converged SIMPLE solution does not depend on the relaxation factors (difference 2.13e-11 at iteration
   tolerance 1e-11, scaling linearly with the tolerance); with the relaxed coefficient it differs by 9.7e-3
   (Majumdar 1988). Without Rhie-Chow a pressure checkerboard of amplitude 0.1 survives convergence unchanged;
   with it the checkerboard amplitude is 1.8e-18.
6. Energy and Galilean checks need model hooks the core does not have. Two additive core proposals (section 13):
   IC-1 adds abstract mixins `AbstractEnergyBudget` and `AbstractGalilean` and the final record `EnergyBudget`;
   IC-2 adds a defaulted trailing field `SolverEntry.refine` so a CATALOG check can run a refinement family.
7. First registry rows. One `SolverEntry` per final model class (hierarchy rule (c)): `fd2d.ins.mac.projection`,
   `fd2d.ins.vorticity.arakawa`, `fv2d.ins.collocated.rhiechow`, `fd2d.boussinesq.mac.projection`. Steppers
   (Chorin, IPC, PISO, direct forcing) and SIMPLE are not registry rows, as in Phase 02.
8. Six reference keys (section 12; `botella_peyret1998` is new in revision 3). Under gates.md rule 1 the free-free Rayleigh-Benard values are VERIFIED by
   derivation (the test derives them); the rest are tabulated and follow rule 2. The source of `ouertatani2008_nu`
   (doi:10.1016/j.crme.2008.02.004, "Numerical simulation of two-dimensional Rayleigh-Benard convection in an
   enclosure") is open access and was read for this revision: a square enclosure heated from below, cooled from
   above, adiabatic sides, no-slip walls, `Pr = 0.71`, 256^2 non-uniform grid, average Nusselt numbers in Table 5 and
   a grid study at Ra 1e5 in Table 2. Conductor ruling (recorded by step 0): P05-C12 follows this named source;
   "differentially heated" is read as "hot and cold walls". The DFG 2D-1 force model is chosen by the pre-registered
   spike S1 (section 10, P05-C08); the gate compares the finest computed values only.

## 2. Conventions used in every module

### 2.1 Inherited from Phases 01 and 02 (docs/design/phase-01.md section 2, phase-02.md section 2, all binding)

- `AbstractVar` implemented by `eqx.field(static=True)` of exactly the declared type, `AbstractClassVar` by a
  `ClassVar`; no `from __future__ import annotations` in any module that declares or implements them.
- Library code is dtype-generic; verification in float64. `eqx.filter_jit` only at public API boundaries.
- States are arrays or PyTrees of arrays whose every leaf is a state variable (Phase 02 section 2.2). MAC
  velocity states are tuples of face arrays without the trailing component axis (section 2.2 below).
- Everything a residual or a solve depends on reaches it through `params` or through injected modules.
- ValueError policy (Phase 02 section 2.2): value-range checks in `__check_init__` or at trace time, one
  `test_invalid_config_raises[rule]` case per rule (complete list in section 2.2); Literal and rank constraints get
  no hand-written branch.
- Requested solver tolerances in tests are upper-case module constants; they configure solvers and are not
  assertion tolerances (amendment 22 of docs/decisions/phase02-contract-amendments.md). Every assertion goes
  through `cfdlab.testing.tolerances`.
- Workers never edit package `__init__.py`, NOTICE, docs/api/index.md, PROGRESS.md or the amendments file; they
  return exports, references with DOIs and automodule lines.
- In-library imports and tests use full module paths.

### 2.2 New in Phase 05

- 2D models. Every Phase 05 model class is 2D (`grid.ndim == 2`, ValueError otherwise): all criteria are 2D,
  `fd.mac.mac_curl` is 2D, and `Location` has no edge locations (Phase 01 IC-2). The projection, the convection
  operators and the staggered BCs are dimension-generic (1 to 3) and the projection is unit-tested in 3D.
- MAC state layout. `MACState = tuple[Float[Array, "*f0"], Float[Array, "*f1"]]`, component `d` with shape
  `point_shape(grid, f"face{d}")` (Phase 01 `core.field`). On a wall axis the two boundary-face slabs of the
  normal component are boundary data: every operator overwrites them from the BC (`apply_normal`), and
  tendencies there are zero except on a `ConvectiveOutflow` side, where the Orlanski tendency is used. Scalars
  (pressure, temperature) are cell arrays of shape `grid.shape`.
- Gravity and buoyancy use nondimensional parameters in `params` (`"Ra"`, `"Pr"`); the INS models use
  `params["nu"]`; body forces `params["force"]` as a tuple of scalars. Penalization uses `params["eta"]`.
- Inner product of face fields: `<a, b>_W = sum_d sum_{unknown faces} (prod_k h_k) a_d b_d`. Unknown faces are all
  faces of periodic axes and the interior faces of wall axes (boundary faces are data). Kinetic energy is
  `E = <u, u>_W / 2`; discrete enstrophy is `sum_d sum_k h-weighted |D_k u_d|^2` with the same two-point
  differences as the viscous operator (definition in section 4.3).
- Round-off scales follow Phase 01 and 02: `scale` = summed term magnitudes of the computation whose defect is
  asserted, `n_ops` = longest dependent chain, both stated per assertion in section 10. A transform-based solve
  counts `n_ops = 4 ceil(log2 N_cells) + 8`; a two-point difference counts 2; a weighted sum over `N` faces counts
  `N` (Higham 2002, eq. 3.5 bound for summation).
- ValueError rules (each one `test_invalid_config_raises[rule]` case):

  | Object | ValueError rules |
  | --- | --- |
  | `StaggeredVelocityBC.__check_init__` | `order` not in (2, 4); `Periodic` on one side only; `ConvectiveOutflow` speed `<= 0` |
  | `StaggeredVelocityBC.pad`, `apply_normal` | rule pairs `!= grid.ndim`; `Periodic` rule on a non-periodic grid axis or a non-periodic rule on a periodic axis; `grid.halo < order // 2`; location not `face{d}`; an axis shorter than the closure stencil |
  | `StaggeredScalarBC.pad` | the Phase 01 `GhostBC` rules, applied on `uniform_twin(grid)`; location not `"cell"` |
  | `MACProjection.__check_init__` | `problem != poisson_problem_for(grid)` (kinds, shape, bounds) |
  | `MACNavierStokes`, `BoussinesqMAC`, `VorticityStreamfunction`, `CollocatedNavierStokes` `__check_init__` | `grid.ndim != 2`; BC rules inconsistent with `grid.periodic`; `VorticityStreamfunction` on a non-periodic axis; `BoussinesqMAC.gravity_axis` not in (0, 1) |
  | `ChorinProjection`, `IncrementalPressureCorrection`, `PISO`, `DirectForcingSSPRK3` `init` | model not an `AbstractProjectionModel` (PISO: not a `CollocatedNavierStokes`) |
  | `PISO.__check_init__` | `n_correctors < 1` |
  | `SIMPLE.__check_init__` | `relax_u` or `relax_p` outside `(0, 1]`; `tol <= 0`; `max_iter < 1` |
  | `DirectForcingSSPRK3.__check_init__` | `n_forcing_iterations < 1` |
  | `LagrangianBody`, `circle_body` | `radius <= 0`; `capacity < n_markers` |
  | `BrinkmanPenalization` | mask shapes differ from the face shapes of the grid |

## 3. Boundary conditions on staggered grids (`src/cfdlab/bc/staggered.py`, new module)

Phase 01 `GhostBC` fills cell ghosts on `UniformGrid` and `StretchedGrid` and handles `StaggeredGrid` with
`Periodic` only (bc/ghost.py, Limitations). Phase 05 adds a separate module so no Phase 01 test changes:

```python
VelocitySide: TypeAlias = Periodic | NoSlip | FreeSlip | Inflow | ConvectiveOutflow  # Periodic, NoSlip, Inflow,
# ConvectiveOutflow are the Phase 01 rule classes of bc/ghost.py, reused as data


class FreeSlip(eqx.Module):  # final: zero normal velocity, zero normal derivative of the tangential components
    pass


class StaggeredVelocityBC(AbstractBoundaryCondition):  # final, kind = "ghost"
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[VelocitySide, VelocitySide], ...]  # one (low, high) pair per axis
    order: int = eqx.field(static=True)  # tangential closure order p in (2, 4)

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...  # one face component
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]: ...  # NotImplementedError
    def apply_normal(self, u: MACState, t: ScalarLike, params: Params) -> MACState: ...  # boundary-face data
    def pad_velocity(self, u: MACState, t: ScalarLike, params: Params) -> tuple[Float[Array, "..."], ...]: ...
    def outflow_tendency(self, u: MACState, t: ScalarLike, params: Params) -> MACState: ...  # Orlanski rate on

    # ConvectiveOutflow boundary faces, zero elsewhere


class StaggeredScalarBC(AbstractBoundaryCondition):  # final, kind = "ghost"; cell scalars on a StaggeredGrid
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[SideRule, SideRule], ...]  # Phase 01 SideRule
    order: int = eqx.field(static=True)

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...  # GhostBC on the twin
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]: ...  # NotImplementedError


def uniform_twin(grid: StaggeredGrid) -> UniformGrid: ...  # same shape, bounds, halo; periodic flags dropped
```

Closure rules (Phase 01 section 5.2 polynomials, weights from `cfdlab.fd.weights`, local coordinate `s` in units of
`h_n`):

| Side rule | Normal component (boundary face) | Tangential components (ghost at `s = -(j + 1/2)`) |
| --- | --- | --- |
| `NoSlip(wall_velocity)` | wall-normal entry of `wall_velocity` | degree `p - 1` through `P(0) = ` tangential wall velocity and `P(k + 1/2) = u_k` |
| `Inflow(data)` | `data(x, t, params)` normal entry | degree `p - 1`, `P(0) = ` tangential data |
| `FreeSlip()` | 0 | degree `p`, `P'(0) = 0` (Phase 01 Neumann closure with zero flux) |
| `ConvectiveOutflow(speed)` | degree of freedom, tendency `-c D_n u` (order-p one-sided staggered difference) | degree `p` extrapolation (Phase 01 outflow closure) |
| `Periodic()` | wrap | wrap |

Normal-axis ghosts beyond a boundary face (never read by interior rows, checked by a NaN-fill test) are the
degree-`p - 1` extrapolation through the boundary-face value. Corner ghosts are filled axis by axis (axis 0 first)
and never read by axis-aligned stencils. With `order = 2` and a homogeneous no-slip wall the tangential ghost is
`-u_0`, so the viscous operator is symmetric; with `order = 4` it is not (CG is not applicable to implicit viscous
solves with order 4; GMRES or BiCGStab are).

Claimed exactness (round-off): order 2 reproduces velocity profiles linear in the wall-normal coordinate (Couette),
order 4 profiles up to cubic (Poiseuille), measured in section 11, item 4.

## 4. Incompressible solvers (`src/cfdlab/incompressible/`)

### 4.1 `incompressible/base.py`: abstract parts shared by the MAC models

```python
MACState: TypeAlias = tuple[Float[Array, "*f0"], Float[Array, "*f1"]]


class AbstractForcing(eqx.Module):
    """A body-force term f(u, t) on face velocities; linear ones may be treated implicitly."""

    implicit: AbstractVar[bool]  # static field; True: the term is linear in u and goes to implicit_linear/affine

    @abc.abstractmethod
    def __call__(self, u: MACState, t: ScalarLike, params: Params) -> MACState: ...
    @abc.abstractmethod
    def linear_part(self, u: MACState, params: Params) -> MACState: ...  # homogeneous linear part (zeros if none)
    @abc.abstractmethod
    def affine_part(self, t: ScalarLike, params: Params) -> MACState: ...  # f(0, t)


class AbstractProjectionModel(AbstractModel[State]):
    """A MAC model whose velocity is projected; the hooks fractional-step steppers need."""

    grid: AbstractVar[StaggeredGrid]
    projection: AbstractVar["MACProjection"]

    @abc.abstractmethod
    def velocity(self, s: State) -> MACState: ...
    @abc.abstractmethod
    def with_velocity(self, s: State, u: MACState) -> State: ...
    @abc.abstractmethod
    def explicit_part(
        self, s: State, t: ScalarLike, params: Params
    ) -> State: ...  # -C(u) + explicit forcing (+ scalar advection)
    @abc.abstractmethod
    def implicit_linear(
        self, s: State, params: Params
    ) -> State: ...  # nu L_0 u + implicit linear forcing (+ scalar diffusion), homogeneous BC
    @abc.abstractmethod
    def implicit_affine(
        self, t: ScalarLike, params: Params
    ) -> State: ...  # BC lift of the viscous operator + implicit affine forcing
    @abc.abstractmethod
    def implicit_is_symmetric(
        self,
    ) -> bool: ...  # True iff implicit_linear is W-symmetric (order-2 closure, no outflow)


class ConstantBodyForce(AbstractForcing):  # final; f = params["force"] on every unknown face, implicit = False
    implicit: bool = eqx.field(static=True, init=False, default=False)
```

`explicit_rhs` of a final MAC model is `P(explicit_part + implicit_linear + implicit_affine)` with zero tendency on
boundary data faces (outflow faces: Orlanski tendency). `implicit_rhs` returns zeros (the MOL model is explicit;
fractional-step steppers use the hooks). This keeps the abstract/final rule: the abstract class has no concrete
methods.

### 4.2 `incompressible/projection.py`

```python
class ProjectionResult(eqx.Module):  # final
    velocity: MACState
    phi: Float[Array, "*cells"]
    solve: LinearSolution


class MACProjection(eqx.Module):  # final
    grid: StaggeredGrid
    problem: PoissonProblem  # must equal poisson_problem_for(grid)
    solver: AbstractLinearSolver  # FFTPoissonSolver(problem), MultigridSolver(problem, ...), CG(...)

    def __call__(self, u: MACState, *, x0: Float[Array, "*cells"] | None = None) -> ProjectionResult: ...
    def divergence(self, u: MACState) -> Float[Array, "*cells"]: ...  # fd.mac.mac_divergence on the face fields
    def gradient(self, phi: Float[Array, "*cells"]) -> MACState: ...  # fd.mac.mac_gradient, zero on wall faces
    def inner(self, a: MACState, b: MACState) -> Scalar: ...  # <a, b>_W of section 2.2
    def inner_abs(self, a: MACState, b: MACState) -> Scalar: ...  # sum of |w a b|, the round-off scale of inner


def poisson_problem_for(
    grid: StaggeredGrid,
) -> PoissonProblem: ...  # UniformGrid twin, periodic -> periodic, wall -> neumann, sigma 0
def face_weights(grid: StaggeredGrid) -> MACState: ...  # prod h on unknown faces, 0 on boundary data faces
```

Algorithm: `b = -D u` (cells), `phi = solver.solve(problem.operator(b.dtype), b - mean(b) [singular case]).value`,
`P u = u - G phi`. `A = -D G` is exactly `PoissonProblem.apply` on the twin (MAC Laplacian with homogeneous
Neumann walls equals the order-2 cell-centered Neumann closure `u_g = u_0`; Phase 01 `MACLaplacian` docstring). On
a wall-bounded domain with nonzero boundary normal data the projection is applied to the interior faces only;
compatibility (zero net boundary flux) is the caller's responsibility, and the FFT solver's `residual_norm` then
equals `|mean D u|` (Phase 02 `fft_poisson_solve`), which the tests read.

Properties (P05-C01, all with `<., .>_W`): `D P u = 0` to the solver residual; `P^2 = P`; `<P u, (I - P) u> = 0`;
`<P u, w> = <u, P w>`; `P G q = 0`; `P` independent of the additive constant in `phi` (gauge). AD: linear map;
forward and reverse exact through the injected solver (FFT: linear transforms; multigrid: `custom_linear_solve`;
Krylov: lineax primitive).

### 4.3 `incompressible/convection.py`

```python
ConvectionForm: TypeAlias = Literal["divergence", "advective", "skew"]


def mac_convection(up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid, form: ConvectionForm) -> MACState: ...
def mac_viscous(
    up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid
) -> MACState: ...  # 3-point Laplacian per component
def mac_enstrophy(
    up: tuple[Float[Array, "..."], ...], grid: StaggeredGrid
) -> Scalar: ...  # sum_d sum_k prod(h) |delta_k u_d / h_k|^2
```

`up` is the padded velocity from `StaggeredVelocityBC.pad_velocity`. Forms (Morinishi et al. 1998, second order,
notation `bar^k` = two-point average along `k`, `delta_k` = two-point difference over `h_k`):
divergence `delta_k(bar^d(u_k) bar^k(u_d))`, advective `bar^k(bar^d(u_k) delta_k u_d)`, skew = half their sum.
Identities measured in section 11 (item 3): on periodic grids `<u, C_skew(u)>_W = 0` for every `u` (5.1e-17 to
1.1e-15 at scales 36 to 173), `<u, C_div(u)>_W = 0` and `<u, C_adv(u)>_W = 0` only for discretely divergence-free
`u` (non-solenoidal divergence form: 2.77 and 12.4); with the 3-point viscous operator
`<u, P nu L u>_W = -nu * mac_enstrophy(u)` exactly (defect 0.0 at n = 16, 9.1e-13 at scale 6.3e3 at n = 64).
Walls: the identities are claimed for periodic domains only in Phase 05; the CATALOG check raises ValueError on
a model with a wall axis (section 6.1).

### 4.4 `incompressible/mac_model.py`

```python
class MACNavierStokes(AbstractProjectionModel[MACState], AbstractEnergyBudget, AbstractGalilean):  # final
    metadata: ClassVar[SolverMetadata]  # key "fd2d.ins.mac.projection", section 9
    grid: StaggeredGrid
    bc: StaggeredVelocityBC
    projection: MACProjection
    forcing: tuple[AbstractForcing, ...]
    form: ConvectionForm = eqx.field(static=True)

    # AbstractModel
    def explicit_rhs(self, s: MACState, t: ScalarLike, params: Params) -> MACState: ...
    def implicit_rhs(self, s: MACState, t: ScalarLike, params: Params) -> MACState: ...  # zeros
    def max_stable_dt(
        self, s: MACState, params: Params
    ) -> Scalar: ...  # min(time.cfl.advective_dt(cfl=1), diffusive_dt(number=1))
    def conserved_totals(
        self, s: MACState
    ) -> Float[Array, " n_cons"]: ...  # W-weighted momentum per periodic axis (empty if none)
    def ops_per_step(self) -> int: ...  # 4 x (40 + 4 ceil(log2 N_cells) + 8): a four-stage step of the dependent chain
    # AbstractProjectionModel hooks (section 4.1)
    # AbstractEnergyBudget (IC-1)
    def kinetic_energy(self, s: MACState) -> Scalar: ...
    def energy_budget(
        self, s: MACState, t: ScalarLike, params: Params
    ) -> EnergyBudget: ...  # terms {"dissipation", "forcing"}
    # AbstractGalilean (IC-1)
    def boost(
        self, s: MACState, velocity: tuple[float, ...]
    ) -> MACState: ...  # add a uniform velocity (periodic axes only)
    def galilean_lengths(
        self,
    ) -> tuple[float | None, ...]: ...  # per axis: length if periodic, None on a wall axis
    # diagnostics
    def pressure(
        self, s: MACState, t: ScalarLike, params: Params
    ) -> Float[Array, "*cells"]: ...  # phi of P applied to the tendency
```

`EnergyBudget.terms`: `"dissipation" = -nu * mac_enstrophy(u)`, `"forcing" = <u, f>_W`; `scale` =
`inner_abs(u, tendency)`. `energy_budget` raises ValueError when any axis is a wall axis (revision 2: no
`boundary_work` term in Phase 05; a wall budget needs an independent boundary-flux formula and a consumer).

### 4.5 `incompressible/fractional_step.py`

```python
class ChorinProjection(AbstractTimeStepper[PyTree, None]):  # final, order 1 (Chorin 1968; Temam 1969)
    order: ClassVar[int] = 1
    implicit_solver: AbstractLinearSolver  # solves (I / dt - implicit_linear) x = rhs


class IPCState(eqx.Module):  # final
    u_prev: PyTree
    explicit_prev: PyTree
    phi: Float[Array, "*cells"]
    started: Bool[Array, ""]


class IncrementalPressureCorrection(AbstractTimeStepper[PyTree, IPCState]):  # final, order 2 (van Kan 1986)
    order: ClassVar[int] = 2
    implicit_solver: AbstractLinearSolver
    rotational: bool = eqx.field(static=True)  # Timmermans rotational form (Guermond, Minev and Shen 2006)
```

Chorin: `u* = u + dt E(u)`, `(I - dt L_0) u** = u* + dt b(t + dt)`, `u^{n+1} = P u**` (no pressure in the
predictor). IPC (BDF2 with second-order extrapolation of `E`, the first step BDF1):
`(a0/dt - L_0) u* = (a1 u^n + a2 u^{n-1})/dt + (2 E^n - E^{n-1}) + b - G phi^n`, `phi^{n+1} = phi^n + psi
(- nu D u*` if rotational`)` with `psi` from the projection of `u*` scaled by `a0/dt`, `u^{n+1} = u* - (dt/a0) G psi`.
`E = explicit_part`, `L_0 = implicit_linear`, `b = implicit_affine`. The implicit operator is wrapped as a lineax
`FunctionLinearOperator`, tagged symmetric positive definite iff `model.implicit_is_symmetric()`. Prototype
(periodic NumPy, same algorithm): standard and rotational give the same Taylor-Green errors (section 11, item 2).
AD: forward and reverse through `integrate`; the solves are lineax primitives or `custom_linear_solve`.

### 4.6 `incompressible/vorticity.py`

```python
class VorticityStreamfunction(AbstractModel[Float[Array, "nx ny"]], AbstractEnergyBudget):  # final, periodic 2D
    metadata: ClassVar[SolverMetadata]  # key "fd2d.ins.vorticity.arakawa"
    grid: StaggeredGrid  # both axes periodic; omega at "node"
    problem: PoissonProblem  # periodic twin (nodes of a periodic grid form a shifted cell lattice)
    solver: AbstractLinearSolver

    def streamfunction(self, omega: Float[Array, "nx ny"]) -> Float[Array, "nx ny"]: ...  # -L psi = omega, zero mean
    def velocity(self, omega: Float[Array, "nx ny"]) -> MACState: ...  # fd.mac.mac_curl_potential


def arakawa_jacobian(psi: Float[Array, "nx ny"], omega: Float[Array, "nx ny"], h: float) -> Float[Array, "nx ny"]: ...
```

`explicit_rhs = -J(psi, omega) + nu L omega` with the Arakawa (1966) average `(J++ + J+x + Jx+)/3` and the
5-point Laplacian. Energy `E = <psi, omega>/2` (node weight `h^2`), budget `dE/dt = -nu <omega, omega>` (exact:
measured defect 4.4e-16 at scale 14.3, inviscid rate 4.3e-18), circulation `sum omega h^2` conserved.
Limitation: periodic only (wall vorticity closures are not needed by any criterion).

### 4.7 `incompressible/collocated.py` (Rhie-Chow)

```python
CollocatedState: TypeAlias = tuple[
    Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"], Float[Array, "nx ny"]
]  # (u, v, p, F_east, F_north)


class CollocatedNavierStokes(AbstractModel[CollocatedState]):  # final, periodic 2D in Phase 05
    metadata: ClassVar[SolverMetadata]  # key "fv2d.ins.collocated.rhiechow"
    grid: UniformGrid  # periodic flags are given by bc
    bc: GhostBC  # Phase 01, periodic rules (walls: Q5)

    def momentum_operator(
        self, flux: tuple[Array, Array], params: Params
    ) -> tuple[lx.AbstractLinearOperator, Float[Array, "nx ny"]]: ...  # (A(F), a_P)
    def central_gradient(self, p: Float[Array, "nx ny"]) -> tuple[Array, Array]: ...
    def pressure_correction_operator(
        self, d_face: tuple[Array, Array]
    ) -> lx.AbstractLinearOperator: ...  # sum_f d_f (p_N - p_P), symmetric NSD


def rhie_chow_flux(u: Array, v: Array, p: Array, d_cell: Array, grid: UniformGrid) -> tuple[Array, Array]: ...
```

Cell-centered `u, v, p`; finite-volume momentum with central convection on the stored face fluxes `F`, compact
diffusion, central cell pressure gradient. Rhie-Chow face velocity
`u_f = bar(u) - d_f [ (p_N - p_P)/h - bar(grad_c p) ]` with `d_f = bar(V / a_P)` from the unrelaxed central
coefficient (decision 5). `explicit_rhs` is the semi-discrete momentum tendency with the stored fluxes
(pressure and flux slots have zero tendency); it exists for the AbstractModel contract and the invariant checks,
and PISO uses the assembly hooks.

### 4.8 `incompressible/simple.py`

```python
class SteadyResult(eqx.Module):  # final
    state: CollocatedState
    iterations: Int[Array, ""]
    residual: Float[Array, ""]  # max of unrelaxed momentum and continuity residuals (stop_gradient)
    converged: Bool[Array, ""]


class SIMPLE(eqx.Module):  # final (Patankar and Spalding 1972; SIMPLEC: van Doormaal and Raithby 1984)
    variant: Literal["simple", "simplec"] = eqx.field(static=True)
    relax_u: float = eqx.field(static=True)
    relax_p: float = eqx.field(static=True)
    momentum_solver: AbstractLinearSolver  # GMRES or BiCGStab (A(F) is not symmetric)
    pressure_solver: AbstractLinearSolver  # CG on the negated correction operator (symmetric PSD, zero-mean)
    tol: float = eqx.field(static=True)
    max_iter: int = eqx.field(static=True)

    def solve(self, model: CollocatedNavierStokes, s0: CollocatedState, params: Params) -> SteadyResult: ...
```

Iteration (prototype, section 11 item 5): relaxed momentum `(a_P/alpha_u) u* + sum c_N u*_N = b - V grad_c p +
((1 - alpha_u)/alpha_u) a_P u`; Rhie-Chow fluxes of `u*` with unrelaxed `d`; correction
`sum_f d'_f (p'_N - p'_P) = sum_f F*_f` with `d' = bar(V alpha_u / a_P)` (SIMPLE) or
`bar(V / (a_P/alpha_u + sum_N c_N))` (SIMPLEC); `F = F* - d'_f (p'_N - p'_P)`, `u = u* - d' grad_c p'`,
`p += alpha_p p'`. Forward-only `lax.while_loop`. AD: none declared; `solve` is wrapped in a `jax.custom_jvp`
whose rule raises `ValueError("SIMPLE declares ad_modes = {'none'}")`, so forward and reverse mode both raise a
clear error (tested). Not a registry row.

### 4.9 `incompressible/piso.py`

```python
class PISO(AbstractTimeStepper[CollocatedState, PISOState]):  # final (Issa 1986)
    order: ClassVar[int] = (
        1  # time order claimed; BDF2 momentum, but the corrector splitting error is not O(dt^2) in the prototype
    )
    momentum_solver: AbstractLinearSolver
    pressure_solver: AbstractLinearSolver
    n_correctors: int = eqx.field(static=True)  # 2 in every gated test
```

Step: BDF2 implicit momentum predictor with the extrapolated flux `2F^n - F^{n-1}` (BDF1 first step), then
`n_correctors` corrections `H(u*)/a_P -> RC flux -> pressure equation -> flux and velocity update`. The time
order is declared 1 because the prototype's time error is not cleanly second order (section 11 item 6, Q3);
`dt_independence` is not claimed. AD: forward and reverse through `integrate` (fixed corrector count, linear solves
by lineax).

### 4.10 `incompressible/boussinesq.py`

```python
BoussinesqState: TypeAlias = tuple[Float[Array, "*f0"], Float[Array, "*f1"], Float[Array, "nx ny"]]  # (u, v, T)


class BoussinesqMAC(AbstractProjectionModel[BoussinesqState]):  # final
    metadata: ClassVar[SolverMetadata]  # key "fd2d.boussinesq.mac.projection"
    grid: StaggeredGrid
    bc: StaggeredVelocityBC
    temperature_bc: StaggeredScalarBC
    projection: MACProjection
    form: ConvectionForm = eqx.field(static=True)
    gravity_axis: int = eqx.field(static=True)  # buoyancy along +e_g (heated side low)


def conduction_state(
    model: BoussinesqMAC, params: Params
) -> BoussinesqState: ...  # u = 0, T linear between Dirichlet walls
def solenoidal_basis(model: BoussinesqMAC, remove_mean_flow: bool) -> Float[Array, "n_vel n_sol"]: ...
def rb_growth_rate(
    model: BoussinesqMAC, base: BoussinesqState, params: Params, basis: Float[Array, "n_vel n_sol"]
) -> Scalar: ...  # max Re eig of the Jacobian restricted to the solenoidal subspace
```

Nondimensional (thermal diffusion time): `u_t + C(u) = -grad p + Pr L u + Ra Pr T e_g`, `T_t + div(u T) = L T`.
Buoyancy at the `face{g}` unknowns is the two-point average of `T`; temperature flux on faces uses the face
velocity and the average of `T`, so `sum T h^2` changes only through boundary fluxes (exact conservation, used by
P05-C12).

Linear stability on the solenoidal subspace (revision 2). The Jacobian `J` of `explicit_rhs` contains
`P (...)`, which is rank-deficient: every gradient direction is mapped to zero, so `max Re eig(J) >= 0` for every
`Ra` (measured: full-`J` maxima 1.7e-10 and 1.3e-8 at subcritical `Ra`, section 11 item 12). `solenoidal_basis`
materializes `P` on the interior velocity unknowns (boundary-data faces excluded), which is symmetric because the
`W` weight is the constant `prod h`, and returns the orthonormal eigenvectors with eigenvalue 1 (`numpy.linalg.eigh`,
eigenvalues within 0.5 of 1; the others are 0). With `remove_mean_flow = True` (both horizontal walls free-slip,
`x` periodic) the uniform horizontal flow, an exact neutral mode (`sigma = 0` for every `Ra`), is projected out
and the basis re-orthonormalized by SVD. `rb_growth_rate` forms
`R = [[Q^T J_uu Q, Q^T J_uT], [J_Tu Q, J_TT]]` from `jax.jacfwd` of `explicit_rhs` at the conduction state and returns
`max Re numpy.linalg.eigvals(R)`. Forward only; a library helper because P05-C11 and later stability work need it.

### 4.11 `incompressible/observables.py`

`KineticEnergy`, `Enstrophy` (AbstractObservable, MAC states), `WallNusselt(wall: Literal["low", "high"],
axis: int)` (scheme-consistent boundary flux `sum (T_wall - T_0)/(h/2) h`, the flux the FV energy equation uses),
`CenterlineProfile(component, axis, index)` (cavity centerlines on the exact face lines when `n` is even),
and, in ibm/direct_forcing.py, `ImmersedForce(stepper, dt)` (DI: holds the direct-forcing stepper and `dt`,
returns the marker force sum; section 5.3).

## 5. Immersed boundaries (`src/cfdlab/ibm/`)

### 5.1 `ibm/kernels.py`

```python
class AbstractDeltaKernel(eqx.Module):
    support: AbstractClassVar[int]  # number of grid points per axis in the stencil

    @abc.abstractmethod
    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...


class Peskin4(AbstractDeltaKernel):  # final, support 4 (Peskin 2002, eq. 6.27)
    support: ClassVar[int] = 4


class Roma3(AbstractDeltaKernel):  # final, support 3 (Roma, Peskin and Berger 1999)
    support: ClassVar[int] = 3


def kernel_moments(kernel: AbstractDeltaKernel, r: Float[Array, " n"]) -> dict[str, Float[Array, " n"]]: ...


# {"sum", "first", "second", "square", "even_minus_half"} over the integer shifts j of r - j
```

`Peskin4`: `(3 - 2|r| + sqrt(1 + 4|r| - 4r^2))/8` on `|r| <= 1`, `(5 - 2|r| - sqrt(-7 + 12|r| - 4r^2))/8` on
`1 <= |r| <= 2`. `Roma3`: `(1 + sqrt(1 - 3r^2))/3` on `|r| <= 1/2`, `(5 - 3|r| - sqrt(1 - 3(1 - |r|)^2))/6` on
`1/2 <= |r| <= 3/2`. Moments measured over 10000 uniform offsets (section 11 item 8): `sum = 1` and first moment 0
to 4.4e-16 for both; `sum phi^2 = 3/8` (Peskin4) and `1/2` (Roma3) to 2.2e-16; even/odd sums 1/2 for Peskin4 only
(Roma3 deviates by 0.17, a negative control for that property).

### 5.2 `ibm/transfer.py`

```python
class LagrangianBody(eqx.Module):  # final
    markers: ParticleContainer  # Phase 01 particles/container.py (positions, active mask, fixed capacity)
    weights: Float[Array, " cap"]  # Delta V_k = arc length x h
    velocity: Float[Array, "cap ndim"]  # prescribed marker velocity U_b


def circle_body(center: tuple[float, float], radius: float, h: float, capacity: int, dtype: Any) -> LagrangianBody: ...
def interpolate(u: Field, body: LagrangianBody, kernel: AbstractDeltaKernel) -> Float[Array, " cap"]: ...
def spread(
    values: Float[Array, " cap"],
    body: LagrangianBody,
    kernel: AbstractDeltaKernel,
    grid: StaggeredGrid,
    location: Location,
) -> Field: ...
```

`J u(X_k) = sum_x u(x) delta_h(x - X_k) prod h`, `S F(x) = sum_k F_k delta_h(x - X_k) Delta V_k`,
`delta_h(x) = prod_d phi(x_d / h_d) / h_d`. Static shapes: each marker gathers a fixed `support^2` stencil (indices
from `floor`), spreading scatters with `.at[].add`; inactive markers contribute zero. Periodic axes wrap; on wall
axes a marker stencil that crosses the wall is an `eqx.error_if` runtime error. `spread` is implemented
independently of `interpolate` (not as `jax.linear_transpose`), so P05-C13 tests a real identity. AD: linear in
`u` and in `values`; differentiable in marker positions (kernels are C1); claimed modes `jvp`, `vjp_unrolled`.

### 5.3 `ibm/direct_forcing.py`

```python
class DirectForcingSSPRK3(
    AbstractTimeStepper[PyTree, None]
):  # final (Uhlmann 2005; multi-direct forcing, Luo et al. 2007)
    order: ClassVar[int] = 1  # declared conservatively: the forcing is first order in time at the interface
    body: LagrangianBody
    kernel: AbstractDeltaKernel
    n_forcing_iterations: int = eqx.field(static=True)  # 1 = Uhlmann on J P u~; ignored with force_solver
    force_solver: AbstractLinearSolver | None = None  # S1 option b (amendment 27)
    forcing_matrix: Float[Array, "m m"] | None = None  # optional assembled J P S, requires force_solver

    def marker_force(
        self, model: AbstractProjectionModel[Any], s: PyTree, t: ScalarLike, dt: ScalarLike, params: Params
    ) -> Float[Array, "cap ndim"]: ...
```

Each SSPRK3 stage (amended, Phase 05 amendment 27): predictor `u~ = a u^n + b (x_i + dt E(x_i))` (convex weights
of Shu-Osher form), then either `n_forcing_iterations` passes of `F = (U_b - J P u~)/(b dt)`, `u~ += b dt S F` (P is
the model projection; forcing `J u~` instead lets the closing projection re-open the slip by `b dt |J G phi|`, which
does not shrink with h at fixed CFL), or, with `force_solver` (S1 option b, Taira and Colonius 2007,
doi:10.1016/j.jcp.2007.03.005), one solve of `(J P S) F = (U_b - J P u~)/(b dt)`, optionally on the assembled
constant matrix `assemble_forcing_matrix(stepper, model)`; then `x_{i+1} = P u~`. The cylinder markers are retracted
inward by `r_d` (`circle_body(..., retraction=r_d)`, Breugem 2012, doi:10.1016/j.jcp.2012.02.026), with `r_d/h` per
option fixed before any DFG run as the circular-Couette torque zero at the finest level. The total force on the
body is `-sum_k F_k Delta V_k` (steady flow; the inner-fluid inertia correction is zero at steady state). Measured
prototype: DFG 2D-1 `c_D` 5.257 (`D/h = 10`) and 4.970 (`D/h = 20`), `c_L` 0.0113 and 0.0084 (section 11 item 9);
this is why the pre-registered spike S1 (section 10, P05-C08) precedes the DFG tests.

### 5.4 `ibm/brinkman.py`

```python
class BrinkmanPenalization(AbstractForcing):  # final (Angot, Bruneau and Fabrie 1999)
    implicit: bool = eqx.field(static=True, init=False, default=True)
    mask: MACState  # chi on every face, 1 in the solid, 0 in the fluid (static geometry, array leaves)
    solid_velocity: MACState


def mask_from_level_set(
    grid: StaggeredGrid, level_set: Callable[[Float[Array, "*pts ndim"]], Float[Array, "*pts"]]
) -> MACState: ...
```

Term `-chi (u - u_s) / eta` with `eta = params["eta"]`; `linear_part = -chi u / eta`, `affine_part = chi u_s / eta`.
Prediction (Angot et al. 1999, boundary-layer analysis): in a channel the penalized solution slips at the
interface by `G sqrt(eta / nu)` to leading order, so the fluid-region error is `O(eta^(1/2))`. Measured (section
11 item 10): error / sqrt(eta) = 1.099, 1.050, 1.025, 1.013, 1.009 for `eta = 1e-2 / 4^k`, `k = 0..4`.

## 6. Test support and invariant checks

### 6.1 `testing/invariants.py` (implement `energy_budget` and `galilean`; re-defer two names)

`energy_budget(entry, case)`:

1. `ValueError` unless `case.model` is an `AbstractEnergyBudget` (IC-1).
2. If any grid axis of the model is not periodic: `ValueError` (Phase 05 scope: a wall budget needs a
   `boundary_work` term with an independent boundary-flux formula, which Phase 05 does not provide). Then the
   semi-discrete identity at `K = 5` states `s_k = run_case(case, n_steps = k n/4)`, `k = 0..4` (`n = case.n_steps`,
   divisible by 4): `rate = jax.jvp(model.kinetic_energy, (s,), (F(s),))[1]` with `F = explicit_rhs + implicit_rhs`,
   `B = model.energy_budget(s, t_k, params)`, `assert_roundoff(rate - sum(B.terms), scale = B.scale + sum |terms|,
   n_ops = case.model.ops_per_step(), label = f"{key}:energy_budget:identity")`.
3. Per-step closure: for `j = 0..4`, `dt_j = case.dt / 2^j`, `M_j = n 2^j` steps by a jitted Python loop over
   `stepper.step`; `d_j = max_m |(E_{m+1} - E_m)/dt_j - (B_m + B_{m+1})/2|` (trapezoid rule of the budget);
   `assert_convergence_order(hs = dt_j, errs = d_j, expected = min(stepper order, 2), reference_abs = max_m |B_m|,
   n_ops_hint = M_4 ops_per_step)`.

`galilean(entry, case)`:

1. `ValueError` unless the model is an `AbstractGalilean` and `entry.refine is not None` (IC-2).
2. `lengths = c0.model.galilean_lengths()` has one entry per grid axis (`None` on a non-periodic axis; ValueError if
   all are `None`); `a` is the first periodic axis. For `k = 0..3`: `c = entry.refine(k)`, `T = c.n_steps c.dt`,
   `U = tuple(lengths[a] / T if d == a else 0.0 for d in range(len(lengths)))` (dimension-generic: a 1D model gets
   `U = (L/T,)`); the boost moves the solution by exactly one period in `T`, so the boosted exact solution at `T` is
   the unboosted one plus `U`; `d_k = max |boost(run(c, boost(s0, U)), -U) - run(c, s0)|`.
3. Spectral branch (`entry.metadata.space_order is None`): `assert_roundoff(d_0, scale = max |run(c0, boost(s0, U))|,
   n_ops = c0.n_steps x c0.model.ops_per_step(), label = f"{key}:galilean")`.
4. Otherwise `assert_convergence_order(hs = [2^-k], errs = d_k, expected = space_order, reference_abs = max |U| +
   max |s0|, n_ops_hint = c3.n_steps x c3.model.ops_per_step(), label = f"{key}:galilean")`.

Fast-tier cost (tests/invariants/test_generated_invariants.py runs every claimed invariant and is not edited): the
MAC row's `refine` is the cheap family `n = 8 x 2^k` (8 to 64), `state0` = the exact Taylor-Green field
`u = sin x cos y`, `v = -cos x sin y` sampled at the MAC points, `T = 1`, `nu = 0.1`, `U = 2 pi`,
`reference_abs = 2 pi + 1` (max |U| + max |state0|),
`dt = T / ceil(T / min(0.25 h/(U + 1), 0.3 h^2/nu))` (38, 75, 149, 297 steps). Measured (NumPy): `d_k` = 5.080e-1,
1.305e-1, 3.291e-2, 8.253e-3, local 1.961, 1.988, 1.996, 5.3 s for all eight runs in NumPy (the JAX build is faster:
4.1 ms per 128^2 step, section 11 item 7). The finer family 16..128 is only used by the slow
`test_galilean_incompressible_fine` (section 10, P05-C06). Revision 1's statement that this check is shared with
the Phase 08 `O(u^3)` Galilean criterion is withdrawn: Phase 08 defines its own check.

Fixture for the check's own unit tests (replacing revision 1's `ShiftedAdvection`): `ViscousBurgers1D` (periodic
viscous Burgers with first-order upwind convection, an exact Galilean symmetry in the continuum, `space_order = 1`):
passes at order 1, and the same model declared order 2 fails. The worker measures its window before writing the test
(Phase 02 rule: a measurement, recorded in the PROGRESS entry).

`similarity` and `limits` are re-deferred (Q4): `similarity` to Phase 13 (no criterion of any phase consumes it),
`limits` to Phase 10 (P10-C03 "laminar limit reproduces Poiseuille" is its first consumer). This changes the pinned
values of `tests/unit/testing/test_invariants.py::DEFERRED_PHASES` and `IMPLEMENTED` (step 0 records the decision in
docs/decisions/invariants.md; the test edit is compensated by new pass and fail tests of the two implemented
checks, the Phase 01 step 22 precedent). Fixtures for the checks' own unit tests (in `cfdlab.testing.fixtures`,
not registered): `RotatingHarmonic` (2-component linear model with exact energy `|s|^2/2` and a damping budget term,
passes), `LeakyEnergy` (budget omits a term, fails), and `ViscousBurgers1D` for `galilean` (above).

### 6.2 `verification/exact/incompressible.py`

Exact solutions as pure functions of `(x, y, t, params)`: `taylor_green`, `kovasznay` (`lam = Re/2 - sqrt(Re^2/4 +
4 pi^2)`), `poiseuille`, `couette`, `stokes_first_problem` (`U erfc(y / (2 sqrt(nu t)))`, `jax.scipy.special.erfc`),
and the sampling helper `on_faces(fn, grid, t, params) -> MACState`.

## 7. Import graph and package exports

| Module | Direct cfdlab imports |
| --- | --- |
| bc/staggered.py | core.interfaces, core.field, grids.staggered, grids.uniform, bc.ghost, fd.weights |
| incompressible/base.py | core.interfaces, grids.staggered |
| incompressible/projection.py | core.interfaces, core.field, grids.staggered, grids.uniform, fd.mac, linalg.poisson |
| incompressible/convection.py | grids.staggered |
| incompressible/mac_model.py | core.interfaces, bc.staggered, time.cfl, incompressible.{base, projection, convection} |
| incompressible/fractional_step.py | core.interfaces, incompressible.{base, projection} |
| incompressible/vorticity.py | core.interfaces, core.field, grids.staggered, fd.mac, linalg.poisson |
| incompressible/collocated.py | core.interfaces, grids.uniform, bc.ghost |
| incompressible/simple.py, incompressible/piso.py | core.interfaces, incompressible.collocated |
| incompressible/boussinesq.py | core.interfaces, bc.staggered, incompressible.{base, projection, convection} |
| incompressible/observables.py | core.interfaces, incompressible.{base, mac_model, boussinesq} |
| ibm/kernels.py | none |
| ibm/transfer.py | core.interfaces, core.field, grids.staggered, particles.container, ibm.kernels |
| ibm/direct_forcing.py | core.interfaces, incompressible.base, ibm.{kernels, transfer} |
| ibm/brinkman.py | core.interfaces, grids.staggered, incompressible.base |
| verification/exact/incompressible.py | grids.staggered, core.field |

Rules: `cfdlab.incompressible` and `cfdlab.ibm` never import `cfdlab.testing`, `cfdlab.time` steppers or
`cfdlab.nonlinear` (solvers and steppers arrive by injection); `incompressible.observables` is the only module
importing nothing from `ibm`; `ibm` imports only `incompressible.base` (no cycle). `ImmersedForce` therefore lives in ibm/direct_forcing.py. No Phase 01 or 02 module imports a Phase 05
module. Conductor exports at merge: `cfdlab.incompressible` and `cfdlab.ibm` re-export every public name above,
`cfdlab.bc` adds `StaggeredVelocityBC`, `StaggeredScalarBC`, `FreeSlip`, `uniform_twin`.

## 8. AD modes

| Component | jvp | reverse | Mechanism and test |
| --- | --- | --- | --- |
| `MACProjection` (FFT, multigrid, Krylov) | yes | yes | linear map through the injected solver; `check_grads(order=1, modes=["fwd", "rev"])` in tests/unit/incompressible/test_projection_unit.py |
| `MACNavierStokes`, `BoussinesqMAC`, `VorticityStreamfunction` with Phase 02 explicit steppers | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure jnp plus the projection; tests/ad/test_incompressible_ad.py over `registry.select(ad_mode="vjp_checkpointed")` |
| `ChorinProjection`, `IncrementalPressureCorrection`, `PISO` | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | implicit solves are lineax primitives (implicit differentiation); same AD file, parametrized over the stepper configurations (scoped exception, section 9) |
| `DirectForcingSSPRK3` | yes | `vjp_unrolled` | linear transfer operators, fixed iteration count; unit `check_grads` only (no Taylor test through long runs) |
| `interpolate`, `spread`, kernels | yes | yes | linear in values, C1 in positions; `check_grads` |
| `BrinkmanPenalization` | yes | yes | linear in `u`, differentiable in `eta`; `check_grads` |
| `SIMPLE.solve` | raises | raises | `custom_jvp` whose rule raises ValueError; test asserts `jax.jvp` and `jax.grad` raise with "ad_modes" in the message |
| `rb_growth_rate`, observables | not claimed | not claimed | forward-only diagnostics |

Registered metadata (section 9) declares `ad_modes = {"jvp", "vjp_unrolled", "vjp_checkpointed"}` for the four rows
from step 29 on (until then `{"none"}`, section 9 delivery rule).
tests/ad/test_incompressible_ad.py, per entry: (1) `jax.grad` of `J = sum(leaves(s_T)^2) + sum(snapshots)` with
respect to `state0` and `params` with `checkpoint_inner=True` equals `False` (`assert_array_roundoff`,
`n_ops = n_steps x ops_per_step`); (2) Taylor slopes of the smoke-case `objective` along a `jax.random.key(2)`
direction (`assert_taylor_slopes`, `hs = 1e-2 / 2^k`, `k = 0..4`) for `state0` and for `params["nu"]` (or `"Ra"`);
(3) forward mode: Taylor slopes of the one-step map `J1(s) = sum(leaves(step(s))^2)` with the directional derivative
from `jax.jvp` (`r1(h) = |J1(s + h d) - J1(s) - h jvp|`, direction `jax.random.key(3)`, same `hs`,
`assert_taylor_slopes(scale = |J1(s)|)`); (4) undeclared mode `vjp_implicit` raises a clear ValueError from a
registry-level helper `cfdlab.testing.ad.require_mode(entry, mode)` (new 10-line helper, step 20).

Stepper configurations (scoped exception, section 9), checks (1) to (3) each:

| Stepper | Problem | Size and steps | Solvers |
| --- | --- | --- | --- |
| `ChorinProjection` | periodic Taylor-Green plus `0.1 sin 2y` in `u`, `nu = 0.05` | 16 x 16, `dt = 0.1`, 4 snapshots x 4 steps | implicit `CG(rtol = atol = 1e-13)`, `FFTPoissonSolver` |
| `IncrementalPressureCorrection` (standard) | same | same | same |
| `PISO(n_correctors=2)` | collocated periodic Taylor-Green, `nu = 0.1` | 16 x 16, `dt = h/16`, 4 x 4 steps | `DenseLU` for momentum and pressure (exact solves, no tolerance in the derivative) |

Measured (JAX prototypes with lineax CG through `integrate`): MAC with RK4: checkpointed vs plain gradient 5.68e-14 at
scale 3.03e2, Taylor `r1` 1.66e-2 to 6.48e-5 (state) and 9.56e-2 to 3.81e-4 (`nu`), slopes 2.00. Chorin: 1.11e-15 at
scale 3.00e2, `r1` 7.99e-4 to 3.09e-6 (state) and 9.68e-2 to 3.86e-4 (`nu`). IPC: 1.78e-15 at scale 3.02e2, `r1`
5.05e-4 to 1.95e-6 and 9.57e-2 to 3.82e-4. All `assert_taylor_slopes` passed. PISO (revision 3, JAX, the table's configuration with `jnp.linalg.solve` as the
dense solves): checkpointed vs plain 1.42e-14 at scale 84.9; Taylor `r1` 3.23e-3 to 1.26e-5 (state) and 6.56e-3 to
2.57e-5 (`nu`); one-step `jvp` Taylor `r1` 3.29e-2 to 1.28e-4; all slopes pass (70 s including compilation). The
PISO stepper configuration of tests/ad/test_incompressible_ad.py claims these modes; the collocated row (RK4 smoke)
is upgraded to the same set in step 29 with its own passing checks. Rule for any row: modes are
registered only after a clean measurement; a later failure is a bug for the debugger, not a withdrawal.

## 9. Invariants and registry

Registry rows (`src/cfdlab/registry/entries.py`, four `SolverEntry`; key, smoke case, claimed CATALOG names, in
their final state after steps 21 and 29). Delivery rule (review 4, the Phase 03 lesson): each final model step (7,
9, 10, 13) delivers its row in the same commit, claiming only checks already implemented in CATALOG
(`conservation`, `translation`, `steady_state`, or none) and `ad_modes = {"none"}`; step 21 adds `energy_budget` and
`galilean` after step 19 implements them; step 29 upgrades the AD modes in four commits, one per row, each with that row's passing AD tests. No commit adds
an unregistered final `AbstractModel` or claims a `_deferred` CATALOG entry, so the fast tier stays green in every
wave. Identity rule (review 6): for each of the four rows `entry.metadata is ModelClass.metadata` (the factory passes
the class attribute itself, never a copy or a `dataclasses.replace`), so steps 21 and 29 change claims only through
the `ClassVar`. Fast-tier test (created by step 10, the first final-model step in wave order: step 10 is in wave B,
steps 7, 9 and 13 in wave C; steps 7, 9 and 13 then append their cases):
`tests/unit/registry/test_incompressible_rows.py::test_row_metadata_is_class_metadata[key]` asserts
`entry.metadata is cls.metadata` and that `entry.factory(...)` returns an instance of `cls`, one case per row.

| Key (class) | Smoke case (CPU, float64, < 10 s) | invariants | refine |
| --- | --- | --- | --- |
| `fd2d.ins.mac.projection` (`MACNavierStokes`) | periodic `[0, 2 pi]^2`, 32 x 32, skew, `FFTPoissonSolver`, RK4, `nu = 0.05`, `dt = 0.0625`, 8 steps; `state0 = P(u_TG + 0.3 cos(2y + 0.4) + 0.2 sin(x + 3y), v_TG + 0.1 sin 2x) + (1, 0.5)`: the projection makes it discretely solenoidal (measured `max |D s0|` 2.8e-15) and the stated mean flow `(1, 0.5)` gives O(1) momentum totals (39.48, 19.74) | conservation, translation, energy_budget, galilean | `n = 8 x 2^k`, Taylor-Green `state0`, `nu = 0.1`, `reference_abs = 2 pi + 1`, section 6.1 |
| `fd2d.ins.vorticity.arakawa` (`VorticityStreamfunction`) | periodic 32 x 32, RK4, `nu = 0.05`, `omega0` = random normal field (key 3), spectrally filtered by `exp(-|k|^2/16)`, zero mean, scaled to `max |omega0| = 1`; `dt = 0.01`, 8 steps | translation, energy_budget | None |
| `fv2d.ins.collocated.rhiechow` (`CollocatedNavierStokes`) | periodic 16 x 16 Taylor-Green, Phase 02 `RK4` on `explicit_rhs` (step 10 precedes PISO, step 12), `nu = 0.1`, `dt = h/16`, 8 steps; PISO is exercised by P05-C02, C05 and the stepper configurations of section 8 | translation | None |
| `fd2d.boussinesq.mac.projection` (`BoussinesqMAC`) | 16 x 16 box, no-slip order 2, `T = 1` low wall, `T = 0` high wall along `gravity_axis = 1`, adiabatic sides, `Ra = 1e5`, `Pr = 0.71`, conduction state, RK4, `dt = 1e-5`, 50 steps | steady_state | None |

Measured on these smoke states (NumPy, same discretization, the exact formulas of section 6.1; this is the single
energy data set of the contract, quoted again in section 10 P05-C04): MAC momentum drift over the 8 steps 0.0 and
2.2e-15 (totals 39.48 and 19.74; `conservation` tolerance with `n_ops = 8 x ops_per_step`, about 1.2e-10 at scale
39.5); energy identity defect at the five states `k n/4`: 0.0, 3.1e-15, 5.8e-15, 5.3e-15, 6.7e-15 at scales
(`B.scale + sum |terms|`) 41.1, 40.1, 39.2, 38.3, 37.5 (tolerance about 1.6e-11 with `n_ops = ops_per_step = 352`);
MAC per-step trapezoid closure 1.596e-4, 3.768e-5, 9.281e-6, 2.315e-6,
5.791e-7 (local 2.083, 2.021, 2.003, 1.999, `max |B| = 2.70`); vorticity per-step closure 2.368e-6, 5.952e-7,
1.492e-7, 3.735e-8, 9.345e-9 (local 1.992, 1.996, 1.998, 1.999, `max |B| = 0.208`).

Metadata: `family` "fd" or "fv"; `equations` "ins2d" or "boussinesq2d"; `space_order = 2`; `time_order = None`
(the stepper is injected); `dtypes_verified = {"float64"}`; `ad_modes` as section 8; `references` the DOIs of
section 12. The four model classes are registered exactly once (hierarchy rule (c)). Galilean is not claimed by the
vorticity model (a uniform velocity is not a periodic streamfunction) nor by the collocated one (not measured).
`conservation` is claimed by the MAC row only (revision 2: dropped from the vorticity row).
Translation for the collocated row was not measured with the JAX build; the NumPy MAC roll test gives 2.5e-16 at
`max|u| = 0.70` and the PISO prototype is shift-equivariant by construction (periodic stencils, direct solves). The
collocated claim is confirmed by the generated invariant case in step 10's own commit (the row is delivered with
the model); if it fails, the row keeps an
empty invariant set and the finding goes to the amendments file.

Scoped exceptions (docs/decisions/invariants.md entry "Phase 05 operator properties", step 0), same precedent as
tests/invariants/test_mimetic.py: the C04 file also holds operator identities parametrized over grid
configurations (`test_skew_identity_incompressible`, `test_inviscid_energy_incompressible`), and
tests/ad/test_incompressible_ad.py parametrizes the fractional-step and PISO steppers over stepper configurations in
addition to the registry entries. Everything else in tests/invariants and tests/ad parametrizes over
`registry.select(...)`.

Properties claimed in docstrings, gated directly (not CATALOG names): projection idempotent, orthogonal,
self-adjoint, gauge invariant (P05-C01); Rhie-Chow null space is the constants (P05-C05); SIMPLE fixed point
independent of relaxation (P05-C05); IBM adjointness, kernel moments, force and torque conservation, translation
invariance (P05-C13).

## 10. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions use `cfdlab.testing.tolerances`; each
docstring names the law and the reference key if any. Order-test policy (Phase 02 section 10 adapted to space):
`reference_abs = max |exact solution|` over the compared points, `n_ops_hint = N_steps(finest) x 4 x c` with
`c = 40 + 4 ceil(log2 N_cells) + 8` (dependent chain of one right-hand side), so the floor
`PLATEAU_FACTOR C_ROUNDOFF gamma(n_ops_hint) reference_abs` is listed per test; every planned level is above it.
Requested solver tolerances are module constants (`MG_RTOL = 1.0e-10`, `CG_RTOL = 1.0e-12`,
`SIMPLE_TOLS = (1.0e-7, 1.0e-9, 1.0e-11)`). Fast-tier budget about 60 s per file; tests measured above 10 s are
marked `slow` (planned: C02 PISO and Galilean finest levels, C03 Kovasznay, C07, C08, C11, C12, C14).

### P05-C01 tests/unit/incompressible/test_projection.py (unit)

Configurations: 2D `StaggeredGrid` shapes (32, 24) and (64, 48) on `[0, 1] x [0, 0.75]` (equal spacing) and (64, 64)
(unequal spacing `1/64, 0.75/64`), each with `periodic` in {(T, T), (F, F), (T, F)}; 3D (16, 12, 8) on
`[0, 1] x [0, 0.75] x [0, 0.5]` with (T, T, T) and (F, F, F). Solvers: `FFTPoissonSolver` for all;
`MultigridSolver(rtol=MG_RTOL, atol=0, max_cycles=50)` for (64, 64) in 2D (the only shape it accepts). Random
inputs `u, w` from `jax.random.key(1)` and `key(7)` with boundary-data faces zero. Measured values are the NumPy
and JAX prototype with the Phase 02 `fft_poisson_solve` and `MultigridSolver` (section 11 item 1).

- `test_divergence_free[config]`: `assert_roundoff(max |D P u|, scale = max_i sum_d (|Pu_{d,i+1}| + |Pu_{d,i}|)/h_d,
  n_ops = 4 ceil(log2 N_cells) + 8)`. Measured 7.5e-14 to 1.0e-12 at scales 3.0e2 to 1.5e3 (ratio at most
  7e-16; tolerances 1.6e-11 to 1.1e-10).
- `test_divergence_below_multigrid_tolerance[config]`: `assert sol.converged`; `assert_roundoff(max(max |D P u| -
  MG_RTOL max |D u|, 0), scale = same, n_ops = 8)`. Measured `max |D P u|` 5.6e-9 (walls) and 4.5e-8 (periodic)
  against `MG_RTOL max |D u|` = 6.1e-8 and 5.2e-8.
- `test_idempotent[config]`: `assert_array_roundoff(P(P u), P u, n_ops = 2 (4 ceil(log2 N) + 8))`. Measured 1.2e-15
  to 2.9e-15 at `max |Pu|` about 4.
- `test_orthogonal[config]`: `assert_roundoff(<P u, u - P u>_W, scale = inner_abs(P u, u - P u), n_ops = N_faces)`.
  Measured 6e-18 to 3.6e-16 (|u|^2_W about 1.5).
- `test_self_adjoint[config]`: `assert_roundoff(<P u, w>_W - <u, P w>_W, scale = inner_abs(P u, w) + inner_abs(u, P w),
  n_ops = N_faces + 4 ceil(log2 N) + 8)`. Measured 8.7e-19 to 1.4e-17.
- `test_face_area_weight_is_not_self_adjoint` (negative control for decision 2): with `grid.measure("face{d}")` as
  weights on the unequal-spacing (64, 64) grids the defect exceeds `1000 roundoff_atol(N_faces, scale)`; measured
  4.8e-2 to 1.0e-1.
- `test_gauge_invariant[config]`: a test-local `ShiftedSolver(AbstractLinearSolver)` returns the inner solver's
  value plus 3.7; `assert_array_roundoff(P_shifted u, P u, n_ops = 2)` with scale `max |G phi|`; and
  `G(phi + c) = G phi` at round-off with `scale = 2 |c| / min h` (measured 1.4e-14 to 5.7e-14 for `|c| = 3.7`).
- `test_gradient_annihilated[config]`: `assert_array_roundoff(P G q, 0, ...)` with `scale = max |G q|`.
- `test_projection_jit_vmap_grad`: the D4 checklist (jit and eager agree, vmap over two inputs, `check_grads`,
  float32 stays float32, no retrace).

### P05-C02 tests/verification/incompressible/test_taylor_green.py (verification)

Taylor-Green on `[0, 2 pi]^2` periodic, `nu = 0.1`, `T = 1`: `u = sin x cos y e^{-2 nu t}`,
`v = -cos x sin y e^{-2 nu t}`; error `max` over both components at the MAC points. `reference_abs = 1`.

| Test | Method | Levels n | dt | Errors | Local orders | Fit | Floor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `test_tg_mac_projection[skew]` | `MACNavierStokes` + RK4 | 16, 32, 64, 128 | `T/ceil(T/min(0.5h, 0.3h^2/nu))` | 2.056e-3, 5.230e-4, 1.313e-4, 3.287e-5 | 1.975, 1.994, 1.998 | 1.989 | 6.4e-9 |
| `test_tg_mac_projection[divergence]` | same, divergence form | same | same | identical to skew (to 4 digits) | same | 1.989 | 6.4e-9 |
| `test_tg_ipc[standard]`, `[rotational]` | `IncrementalPressureCorrection(implicit_solver = CG(rtol=CG_RTOL, atol=0))` (periodic: the Helmholtz operator is SPD) | 16, 32, 64, 128 | `T/ceil(T/(0.5h))` | 2.666e-3, 7.084e-4, 1.823e-4, 4.622e-5 | 1.912, 1.959, 1.980 | 1.951 | 1.9e-9 |
| `test_tg_vorticity` | `VorticityStreamfunction` + RK4, error in `omega` (`reference_abs = 2`) | 16, 32, 64, 128 | as MAC | 4.192e-3, 1.051e-3, 2.630e-4, 6.576e-5 | 1.996, 1.999, 2.000 | 1.998 | 1.3e-8 |
| `test_tg_piso` (slow) | `CollocatedNavierStokes` + `PISO(n_correctors=2)` | 16, 32, 64 | `h/16` (and `h/32` for the agreement check) | 1.941e-3, 4.619e-4, 1.165e-4 | 2.071, 1.987 | 2.03 | 7.0e-9 |

Why these step sizes (measured, section 11 item 6; the `dt = h/2` numbers here and there are the same run, n = 8
to 128): PISO with `dt = h/2` is dominated by the corrector splitting error (6.179e-2, 1.094e-2, 3.787e-3, 1.406e-3,
4.523e-4, local 2.50, 1.53, 1.43, 1.64), and with `dt` proportional to `h^2` temporal and spatial errors cancel
(local 3.37, 1.76, 1.87). With `dt = h/16` the window 16, 32, 64 measures the spatial order. Condition accepted
with Q3: `test_tg_piso` also runs `dt = h/32` at every level and asserts that the two errors agree within 10
percent: `assert_within_band(e(h/32) / e(h/16), ref = 1, band = PISO_DT_AGREEMENT, band_kind = "proposed")` with
`PISO_DT_AGREEMENT = 0.10` recorded in the step-0 decision list. Measured ratios 0.946, 1.052, 1.078 at n = 16, 32,
64 (inside), and 1.105 at n = 128 (outside). Recorded risk: the n = 64 ratio 1.078 is within 0.022 of the limit
1.10; a coarser extra level does not help (n = 8 is pre-asymptotic, local 2.50 at `dt = h/2`) and a finer one fails
the condition, so the window stays 16, 32, 64; if the JAX build gives a ratio above 1.10 at n = 64, the conductor
records an amendment with the measurement rather than widening the band. n = 128 fails the condition which is why n = 128 is not a gated level: the declared first-order
temporal error grows relative to the second-order spatial error under refinement at fixed `h/dt`. IPC is second
order in time with `dt = h/2`, so its combined error is `O(h^2)`. The prototype solved the IPC Helmholtz exactly by
FFT; CG at `CG_RTOL` must reproduce the errors within a factor 2. The PISO linear solvers are
`GMRES(rtol=0, atol=1e-13)` for momentum and `CG(rtol=CG_RTOL)` for pressure (the prototype used direct sparse LU;
the factor-2 reproduction rule applies). The PISO floor (7.0e-9) uses `N_steps = 163` at n = 64.

### P05-C03 tests/verification/incompressible/test_exact.py (verification)

- `test_poiseuille_exact[ny]`, `ny in (8, 16, 32)`: periodic `x` (`nx = 8`), no-slip walls at `y = 0, 1`,
  `StaggeredVelocityBC(order=4)`, `ConstantBodyForce` with `params["force"] = (1, 0)`, `nu = 0.1`; start from
  `u = G y (1 - y)/(2 nu)`, 200 SSPRK3 steps with `dt = 0.2 h^2/nu`; `assert_array_roundoff(u, exact, n_ops = 200 x
  ops_per_step)` (scale `max u` = 1.230 to 1.249) and `max |v|` at round-off with the same scale. Measured: 0.0 for
  `u` and `v` (bitwise).
- `test_poiseuille_order2_closure_not_exact` (negative control for decision 4): same with `order = 2`, error
  above `1000 roundoff_atol(...)`; measured 1.95e-2, 4.75e-3, 1.17e-3.
- `test_couette_exact[order]`, `order in (2, 4)`: lid `NoSlip((1, 0))` at `y = 1`, `u = y`; measured 0.0.
- `test_kovasznay_order` (slow): `Re = 40`, `[-0.5, 1] x [-0.5, 1.5]`, `Inflow(kovasznay)` on all four sides,
  `order = 4`, start from the exact field, SSPRK3 to `T = 1` with `dt = T/ceil(T/min(0.16 h, 0.2 h^2/nu))`,
  `h = 1/k`, `k = 16, 32, 64` (grids 24 x 32 to 96 x 128); errors 1.720e-2, 4.366e-3, 1.097e-3, local 1.978, 1.993
  (`reference_abs = max |exact| = 2.58`, `MIN_LEVELS = 3` levels, floor 6.1e-8 with 512 steps at k = 64). Boundary data are compatible:
  the midpoint sums of `cos 2 pi y` over two periods and the values of `sin 2 pi y` at `y = -0.5, 1.5` vanish, so
  the FFT solver's removed mean is round-off; the test asserts `assert_roundoff(removed_mean, scale = sum over
  boundary faces of |u.n| h / area, n_ops = N_boundary_faces)`; measured mean 4.2e-17, -3.2e-17, -3.2e-17 at
  scale 1.489 (k = 16, 32, 64; 112, 224, 448 boundary faces; tolerances 1.8e-13 to 7.4e-13).
- `test_stokes_first_problem_order`: periodic `x` (`nx = 4`), wall `y = 0` with `NoSlip((1, 0))`, `y = 1` at rest,
  `nu = 0.01`, `order = 4`, start at `t0 = 0.25` from `erfc(y / (2 sqrt(nu t0)))`, SSPRK3 with
  `dt = 0.25 h^2/nu` to `T = 1` (`erfc(5) = 1.5e-12` at the far wall); `ny = 32, 64, 128`: errors 1.620e-3,
  4.183e-4, 1.050e-4, local 1.954, 1.994 (floor 1.8e-8). (With `order = 2` the window 16..128 is also clean: 2.032, 2.008, 2.001;
  the gate uses order 4, the closure of the exactness tests.)

### P05-C04 tests/invariants/test_energy_budget.py -k incompressible (invariants)

- `test_energy_budget_incompressible[entry]` for `entry in registry.select(invariant="energy_budget",
  equations="ins2d")` (the MAC and vorticity rows): `CATALOG["energy_budget"](entry, entry.smoke_case())`
  (section 6.1). Measured values are the single set of section 9 (MAC smoke state with mean flow): identity
  defects 0.0 to 6.7e-15 at scales 37.5 to 41.1; per-step trapezoid defect 1.596e-4, 3.768e-5, 9.281e-6, 2.315e-6,
  5.791e-7 for `dt = 0.0625 / 2^j`, `j = 0..4` (local 2.083, 2.021, 2.003, 1.999; `max |B| = 2.70`, floor 1.2e-8);
  vorticity smoke state: per-step closure 2.368e-6 to 9.345e-9 (local 1.992 to 1.999). (Revision 1 and 2 quoted an
  earlier prototype without mean flow here; superseded.)
- `test_skew_identity_incompressible[grid]` (periodic 16 x 16 and 64 x 64, random `u` not divergence-free, keys 0 and
  3): `assert_roundoff(<u, C_skew(u)>_W, scale = inner_abs(u, C_skew(u)), n_ops = 2 N_faces)`; measured 5.1e-17 and
  1.1e-15 at scales 36 and 173; and the negative control: the divergence form on the same non-solenoidal `u` exceeds
  `1000 roundoff_atol` (measured 2.77 and 12.4).
- `test_inviscid_energy_incompressible[entry]`: the MAC and vorticity smoke cases with `nu = 0`: the identity of
  step 2 of the check with all terms zero (`rate` measured 7.9e-16 MAC at scale 173, 4.3e-18 vorticity at 0.70).
  Fully discrete inviscid drift is not asserted: RK4 drift over `T = 0.5` decays with local orders 5.25, 5.68, 7.28,
  no clean asymptotic order (section 11 item 3).

### P05-C05 tests/unit/incompressible/test_rhie_chow.py (unit)

Periodic 16 x 16, `nu = 0.1`, steady forced Taylor-Green (`f = 2 nu (sin x cos y, -cos x sin y)`), DenseLU for both
linear solves inside SIMPLE (exact; the Krylov path is in the unit tests of step 11).

- `test_correction_operator_null_space`: materialize `pressure_correction_operator(d_f)` at the converged state;
  exactly one eigenvalue with `|lambda| <= roundoff_atol(5, max |lambda|)` (constants). Negative control: the
  linear-interpolation operator `D(bar(G_c p))` has four (constant and three checkerboards).
- `test_no_checkerboard[variant]` (`simple`, `simplec`): from `p0 = 0.1 (-1)^{i+j}`, `relax = (0.7, 0.3)`,
  `tol = 1e-11`: `converged`, and `assert_roundoff(|mean(p (-1)^{i+j})|, scale = max |p|, n_ops = N_cells)`;
  measured 1.8e-18 (SIMPLE, max|p| = 0.39). Negative control (`rhie_chow=False` test-local flux): amplitude stays
  0.1000 (`>= 0.5 x 0.1`, through `assert_within_band(amplitude, ref = 0.1, band = 0.05, band_kind = "proposed")`).
- `test_no_checkerboard_piso` (revision 2): `CollocatedNavierStokes` periodic 16 x 16 Taylor-Green,
  `p0 = p_TG + 0.1 (-1)^{i+j}`, `nu = 0.1`, `dt = h/16`, 8 PISO steps with 2 correctors, momentum `DenseLU`, pressure
  `CG(rtol = 1e-13, atol = 0)` warm-started from the previous pressure (`x0 = p^n`, as the stepper does); same
  assertion as above (scale `max |p|`, `n_ops = N_cells`). Measured (NumPy/SciPy, same algorithm): amplitude
  2.5e-16 at `max |p| = 0.447` (tolerance 1.3e-13), face-flux divergence 7.3e-16. Negative control: the same stepper
  with linear interpolation of `d grad_c p` to the faces (no Rhie-Chow, wide-stencil pressure operator whose null
  space holds the checkerboards): amplitude 0.1000 retained, because the warm-started CG never changes a
  null-space component.
- `test_simple_independent_of_relaxation[variant]`: relaxation pairs (0.7, 0.3), (0.6, 0.4), (0.8, 0.2); for each
  `tol in SIMPLE_TOLS` the maximum state difference `d(tol)` over the pairs; `assert_convergence_order(hs = SIMPLE_TOLS,
  errs = d, expected = 1, reference_abs = max |u|)`: the difference vanishes with the iteration tolerance. Measured
  (SIMPLE): 1.327e-7, 1.600e-9, 2.133e-11 (local 0.959, 0.940 per tolerance factor, fit 0.95); iterations 93 to 188.
  Negative control: with `d_f = bar(V alpha_u / a_P)` the difference stays 9.7e-3 and 9.2e-3 at `tol = 1e-11`.
- (0.5, 0.5) is excluded: it diverged in the prototype with the unrelaxed coefficient (recorded, not a claim).

### P05-C06 tests/invariants/test_galilean.py -k incompressible (invariants)

- `test_galilean_incompressible[entry]` for `registry.select(invariant="galilean", equations="ins2d")` (the MAC row):
  `CATALOG["galilean"](entry, entry.smoke_case())` (section 6.1) with the row's cheap `refine` (`n = 8..64`):
  `d_k` 5.080e-1, 1.305e-1, 3.291e-2, 8.253e-3, local 1.961, 1.988, 1.996 (`reference_abs = 2 pi + 1`,
  `n_ops_hint = 297 x ops_per_step(64^2) = 114048`, floor 9.2e-8). Fast tier.
- `test_galilean_incompressible_fine` (slow): the same check on the family `n = 16..128` (a test-local
  `dataclasses.replace(entry, refine=...)`): 1.305e-1, 3.291e-2, 8.253e-3, 2.065e-3, local 1.988, 1.996, 1.999
  (floor 2.0e-7, finest 594 RK4 steps).

The file name is also used by Phase 08 with `-k lbm`; the function names carry `incompressible`.

### P05-C07 tests/validation/incompressible/test_cavity.py (validation, slow)

Unit square, lid `NoSlip((1, 0))` at `y = 1`, other walls at rest, `order = 2`, SSPRK3 with
`dt = min(0.35 h, 0.2 h^2 Re)`, `Re in (100, 1000)`. Levels n = 32, 64, 128 for both Re (the same levels in S2);
n = 128 is compared, n = 32 and 64 feed `u_num`.

Steady residual (also the definition used by P05-C12): `res = max over unknown faces |explicit_rhs(s)|` (velocity
units per unit time), `STEADY_TOL = 1.0e-8`. Margin rule (review 2): S2 fixes the step count of every level so that
the measured residual is at most `0.5 STEADY_TOL`; the test runs exactly those counts and asserts
`assert_roundoff(max(res - STEADY_TOL, 0), scale = max over faces of (|C(u)| + nu |L u| + |G phi|)` (summed term
magnitudes of the right-hand side), `n_ops = 40 + 4 ceil(log2 N_cells) + 8` (one right-hand side, 104 at 128^2)).
Measured so far (NumPy): Re 100 residuals 3.1e-9, 7.0e-9, 9.1e-9 at n = 32, 64, 128 after `T` = 32.8, 31.3, 30.8
(3000, 6400, 25200 steps); Re 1000 9.3e-9 at n = 64 after `T = 182` (33200 steps); revision 4: Re 1000 at n = 32
reaches 4.46e-9 (below `0.5 STEADY_TOL`) after 18200 steps, `T = 199` (21 s). Re 1000 at n = 128 is not measured
(the NumPy n = 64 run took 403 s, so n = 128 exceeds the 5-minute call limit); S2 runs in wave D, right after steps 7 and 13.

S2 failure rule (pre-registered, like S1): if at any gated level of P05-C07 or P05-C12 the residual does not reach
`0.5 STEADY_TOL` (`0.5 STEADY_TOL_NU`) or the run exceeds its budget (stated below and in P05-C12), the conductor
writes an amendment with the S2 measurement, reviewed by the verifier, choosing (1) more steps at the same `dt`,
up to twice the budget; or, if that is not enough, (2) the fallback: the steady state is computed from the
time-marched state by `NewtonSolver(rtol = 0, atol = 0.1 STEADY_TOL, max_steps = 20, linear_solver =
GMRES(rtol = 0, atol = 0.01 STEADY_TOL, restart = 50), adjoint_solver = GMRES(rtol = 0, atol = 0.01 STEADY_TOL,
restart = 50), throw = True)` (Phase 02 signature; the adjoint solver is required by the constructor even though
no derivative is taken) on the residual restricted to the solenoidal subspace in the streamfunction basis:
unknowns `psi` at the interior nodes (`psi = 0` on the walls, the no-penetration condition), velocity
`u = fd.mac.mac_curl_potential(psi)` (discretely divergence-free with zero wall flux by construction) and the
Galerkin residual `R(psi) = C^T W explicit_rhs(C psi)` with `C` the linear map `psi -> u`; for P05-C12 the cell
temperatures are appended unchanged. (P05-C11 uses the dense eigenbasis of `P` instead, which is affordable only at
its 1520 and 3056 unknowns.) The same residual assertion follows. `STEADY_TOL` and `STEADY_TOL_NU` themselves never change. The 0.5 margin needs a few more
time units. Budget for S2 and the test (slow tier, all of C07): Re 100 up to `T = 40` (n = 128: about 33000 steps,
1.7 minutes); Re 1000 up to `T = 250` (n = 64: 45600 steps; n = 128: 91500 steps, the one level not yet measured,
estimated 4.6 minutes at 3 ms per projected SSPRK3 step at 128^2, scaled from the measured 4.1 ms per four-stage RK4
step).

Comparison: `ref = reference("ghia1982.re100_u")` etc. (CSV columns `y, u` and `x, v`, sha256 in the registry); our
centerline `u(0.5, y)` lives on the face line `i = n/2` (y at cell centers), `v(x, 0.5)` on `j = n/2`; values are
linearly interpolated to Ghia's points; per point `assert_within_band(value, ref = ref_i, band = b_i, label,
band_kind = "proposed")` with the V&V20-style band (ASME V&V 20-2009, validation uncertainty without input
uncertainty) `b_i = sqrt(u_num,i^2 + u_ref,i^2)`:

- `u_num,i` (cfdlab side) = grid convergence index of the cfdlab value at n = 128 from n = 32, 64, 128 (Roache 1994,
  doi:10.1115/1.2910291: `F_s = 1.25`, `u_num = F_s |f_64 - f_128| / (2^p - 1)` with `p` the observed order of the
  three levels clipped to `[1, 2]`).
- `u_ref,i` (Ghia side only, conductor ruling of review 2: revision 2 reused cfdlab runs at Ghia's spacing 1/128 and
  so double-counted cfdlab's own error) `= sqrt((0.5 x 10^(-q_i))^2 + d_ind,i^2)`: `q_i` the number of decimals Ghia
  print for that entry (recorded by the auditor in the CSV header), and `d_ind,i = |Ghia_i - BP_i|` with `BP` the
  independent audited high-resolution solution of Botella and Peyret 1998 (doi:10.1016/S0045-7930(98)00002-4,
  resolves to "Benchmark spectral results on the lid-driven cavity flow", Comput. Fluids 27, 421-433; Re 1000 only),
  read through `reference("botella_peyret1998.re1000_u")` and `.re1000_v` at the points both tabulate; at Ghia points
  without a Botella-Peyret value, `d_ind` is the maximum over the common points. Re 100 has no independent key, so
  `d_ind = 0`. If `botella_peyret1998` stays UNVERIFIED, `u_ref` is the half-digit term only.

D2 freeze and the Botella-Peyret route (conductor ruling, review 3): D2 is frozen at this formula with whatever
inputs are VERIFIED when step 30 starts. If `botella_peyret1998` is UNVERIFIED then, the Re 1000 band uses the
half-digit term only; a later verification of the key changes D2 only through an amendment with verifier review.
The test calls `reference("botella_peyret1998.re1000_u")` (and `.re1000_v`) inside `try ... except
UnverifiedReference`, records the branch taken (`u_ref=half_digit` or `u_ref=half_digit+botella`) in every
assertion label and in a `tolerances` metrics record (`kind = "band"` label suffix), so the gate log shows which
band applied. If Re 1000 then fails while `botella_peyret1998` is UNVERIFIED, this is a block outside the human's
standing rules: `botella_peyret1998` is not in P05-C07's `reference_keys`, so `gate.py --block --kind reference`
is refused. The conductor reports the failure and the branch to the human (BLOCKERS entry) and does not route it
to the debugger as a code failure. A Re 100 failure, or a Re 1000 failure with the Botella-Peyret branch, is an
ordinary failing criterion for the debugger.

Every input is a `reference()` read or a cfdlab result at the fixed levels. The formula and its inputs are fixed
here; the conductor records the resulting per-point bands as decision D2 (docs/decisions/references.md) before step
30 runs any comparison (no human sign-off). Prototype convergence at Re 100: centerline minimum of `u` -0.20893
(n = 32), -0.21279 (64), -0.21374 (128), differences 3.9e-3 and 9.5e-4 (ratio 4.1).

### P05-C08 tests/validation/incompressible/test_dfg_2d1.py (validation, slow)

Schafer and Turek 2D-1: channel `[0, 2.2] x [0, 0.41]`, cylinder centre (0.2, 0.2), `D = 0.1`, `nu = 1e-3`,
parabolic inflow with `U_max = 0.3` (`U_mean = 0.2`, `Re = 20`), no-slip walls, `ConvectiveOutflow(1.5 U_mean)` with
flux correction to the inflow flux, `FFTPoissonSolver` (pure Neumann). `c_D = 2 F_D/(U_mean^2 D)`,
`c_L = 2 F_L/(U_mean^2 D)` from the body force. Values from `reference("schafer_turek1996_2d1.c_d")` and `.c_l`
(the published lower and upper bounds stored as `value` = midpoint and `band` = half-width,
`band_kind = "published"`; no interval is quoted here, the key is UNVERIFIED), `assert_within_band`.

Pre-registered spike S1 (this protocol is fixed before any S1 run; its amendment returns for verifier review V1):

- Options, in this order: (a3) multi-direct forcing with 3 iterations, (a5) with 5 iterations (Luo et al. 2007);
  (b) implicit Lagrangian force solve `(J S) F = (U_b - J u~)/(b dt)` by `CG(rtol = 1e-12)` on the marker space
  (Taira and Colonius 2007; `J S` is symmetric positive semi-definite by the P05-C13 adjointness); (c) Brinkman
  penalization with the cylinder mask on faces, `eta = 1e-5`, implicit through `ChorinProjection` with
  `CG + JacobiPreconditioner`. Baseline (a1, single pass) is reported for reference only.
- Levels `D/h = 10, 20, 40` (`h = 0.01, 0.005, 0.0025`; 220 x 41, 440 x 82, 880 x 164), run to the steady tolerance
  of P05-C07 with `STEADY_TOL = 1.0e-8`.
- Outputs per option and level: `c_D`, `c_L`, steady residual, maximum marker slip `max_k |J u(X_k) - U_b|`, wall
  time; the table goes into docs/decisions/phase05-contract-amendments.md.
- Selection rule: the first option in the order above for which (i) `c_D` and `c_L` change monotonically over the
  three levels, (ii) the observed order of `c_D` from the three levels lies in `[0.8, 2.2]`, and (iii)
  `|c_L(40) - c_L(20)| < |c_L(20) - c_L(10)|`. The gate test uses that option at `D/h = 40` and compares the finest
  computed `c_D` and `c_L` with the registry interval. No Richardson-extrapolated value is ever compared (conductor
  ruling, review 1).
- If no option satisfies the rule, P05-C08 is blocked with `gate.py --block 05 P05-C08 --kind other` and a BLOCKERS
  entry with the S1 table. A block of kind `other` keeps Phase 05 red for its dependents (7F, 10, 13) under gates.md
  rule 3; P05-C09 (same force model) is then blocked the same way.

### P05-C09 tests/validation/incompressible/test_dfg_2d2.py (validation, gpu)

2D-2 (`U_max = 1.5`, `Re = 100`) with the S1 option at `D/h = 40`, run past the transient (`t in [0, 8]`, then
statistics over the last periodic window): `max c_D`, `max c_L` and `St = f D / U_mean` (`f` from the zero
crossings of `c_L`) against `reference("schafer_turek1996_2d2.c_d_max")`, `.c_l_max`, `.st` with
`assert_within_band`. Marked `@pytest.mark.validation` and `@pytest.mark.gpu`; the conductor adds
`05 P05-C09 tests/validation/incompressible/test_dfg_2d2.py` to scripts/vast/queue.txt. The criterion stays pending.

### P05-C10 tests/invariants/test_steady_state.py -k boussinesq (invariants)

- `test_steady_state_boussinesq[entry]` for `registry.select(invariant="steady_state", equations="boussinesq2d")`:
  `CATALOG["steady_state"](entry, entry.smoke_case())`. Measured (NumPy, same discretization, 32 x 32, 50 steps,
  `dt = 1e-5`, buoyancy increment `dt max |b| = 0.69` per step): `max |u| <= 3.6e-15`, periodic-x variant
  `max |v| = 1.2e-15`; the temperature is linear, so its update is exact for the order-2 Dirichlet closure.
- `test_stratified_rest_boussinesq`: `T0(y) = 1 - y + 0.3 sin(pi y)` (not steady): velocity stays zero,
  `assert_roundoff(max |u|, scale = dt max |Ra Pr T| x n_steps, n_ops = n_steps x ops_per_step)`, because any
  buoyancy depending on `y` only is a discrete gradient on the `face1` unknowns and is removed by `P`.

### P05-C11 tests/validation/boussinesq/test_rb_onset.py (validation, slow)

Box periodic in `x` with width `2 pi / k` (one wavelength), height 1, `nx = 16`; rigid-rigid: no-slip order 2,
`ny = 64`; free-free: `FreeSlip`, `ny = 32`; `T` Dirichlet 1 and 0; `Pr = 0.71`. `sigma(Ra) = rb_growth_rate(...)`
on the solenoidal subspace (section 4.10; free-free with `remove_mean_flow = True`). `Ra_h` is found by secant
iteration on `sigma` from the bracket `(0.99 Ra_ref, 1.01 Ra_ref)` (at most 8 iterations, stop at
`|Delta Ra| <= 1e-9 Ra_ref`); if 8 iterations do not meet the stopping rule the test fails with
`AssertionError("secant did not converge")` carrying the last two iterates and `sigma` values (measured: 2 to 4
iterations). Assertions: the bracket signs, through `assert_within_band(sign(sigma(0.99 Ra_ref)),
ref = -1, band = 0, ...)` and `(sign(sigma(1.01 Ra_ref)), ref = +1, band = 0)`, and
`assert_within_band(Ra_h, ref = Ra_ref, band = 0.01 Ra_ref, band_kind = "proposed")` (the 1 percent is the criterion
text; step 0 records it).

- Free-free (gates.md rule 1): the test derives `Ra_ref = 27 pi^4 / 4` and `k = pi / sqrt 2` itself in SymPy by
  minimizing the free-free dispersion relation `Ra(k) = (pi^2 + k^2)^3 / k^2` (Rayleigh 1916; Chandrasekhar 1961,
  chapter II, the auditor records section and equation number), and never reads the stored number. The key
  `chandrasekhar1961_ra_c.free_free` (and `.free_free_k`) becomes VERIFIED with `method = "derived"`, the source
  formula as locator and the SymPy derivation as quote.
- Rigid-rigid (rule 2): `Ra_ref` from `reference("chandrasekhar1961_ra_c.rigid_rigid")` and `k` from
  `.rigid_rigid_k` (tabulated, locator recorded by the auditor). Revision 1's remembered wavenumber is withdrawn.
  The box width needs `k` only loosely: measured sensitivity of `Ra_h` to `k` is +0.058 and +0.057 percent for
  `k` 2 percent below and above the discrete minimizer, so the key's printed precision is ample. Derived
  independently (prototype, not a reference): the minimizer of the 1D-reduced discrete problem over `k` is 3.11547,
  3.11611, 3.11627 for `ny = 64, 128, 256` with `Ra_h` 1705.567, 1707.212, 1707.624. If `rigid_rigid` stays
  UNVERIFIED, P05-C11 is blocked with kind `reference` (rule 2) and the free-free test still runs.

Measured (JAX, the planned sizes, section 11 item 12): free-free 16 x 32 (1520 unknowns, solenoidal dimension 496
after removing the mean flow): `sigma(0.99 Ra_ref) = -6.651e-2`, `sigma(1.01 Ra_ref) = +5.579e-2`,
`Ra_h = 658.0721` (+0.085 percent of `27 pi^4/4`) after 4 secant steps; basis 5.3 s, 3.1 s per `sigma`. Without the
mean-flow removal the neutral mode gives `sigma(0.99 Ra_ref) = -4.3e-12` and the secant stops at -1.0 percent (the
failure the removal prevents). Rigid-rigid 16 x 64 (3056 unknowns, solenoidal dimension 1009) at the probe values
(`k = 3.11547`, `Ra = 1705.5668`, the derived discrete numbers above): `sigma = -0.1146` and `+0.1127` at 0.99 and
1.01, `Ra_h = 1705.668` after 4 secant steps; basis 24.6 s, 14.7 s per `sigma` (about 2.5 minutes in total, slow).
The NumPy 1D-reduced values agree (free-free 658.0721; rigid-rigid 1705.567, 0.006 percent apart), so the 1D
reduction remains the cheap cross-check in the unit tests of step 13.

### P05-C12 tests/validation/boussinesq/test_cavity_nu.py (validation, slow)

Conductor ruling (review 1, under the human's ambiguity authority; step 0 records it): follow the named source,
Ouertatani et al. 2008, a square Rayleigh-Benard enclosure: bottom wall hot, top wall cold, side walls adiabatic,
no-slip everywhere, `Pr = 0.71` (paper sections 2 and 4); "differentially heated" means "hot and cold walls".
Discretization: `BoussinesqMAC`, `gravity_axis = 1`, `T = 1` at `y = 0`, `T = 0` at `y = 1` (the paper's
`+1/2, -1/2` shifted by a constant, which changes neither Nu nor the flow), no-slip order 2, SSPRK3 from
`T0 = 1 - y + 0.01 cos(pi x) sin(pi y)`, `u = 0`, to `STEADY_TOL_NU = 1.0e-7` with
`res = max(max |T_t|, max |u_t| / (1 + max |u|))` (the prototype stopping rule; assertion as P05-C07 with the same
scale and `n_ops` definitions). Levels n = 32, 64, 128 (the same in S2); S2 fixes step counts so that
`res <= 0.5 STEADY_TOL_NU` at every level. Measured (NumPy, SSPRK3, `dt = min(0.2 h^2/Pr, h/sqrt(Ra Pr))`): Ra 1e4
4000 and 13000 steps to residuals 9.3e-11 and 1.6e-8 at n = 32, 64; Ra 1e5 8000 and 15000 steps to 3.4e-8 and
4.5e-8 (all at or below `0.5 STEADY_TOL_NU = 5e-8`; 12 s to 98 s). Budget for n = 128 (not yet measured): the
viscous limit makes `dt` 4 times smaller than at n = 64 and `T` is about 0.9, so about 52000 steps at about 4 ms
(128^2 with the temperature equation), 3.5 minutes per Ra; S2 measures it, and the test is slow.

Roll pattern (measured, section 11 item 13). Diagnostic (review 2: the mean vorticity of a no-slip box is a
boundary integral of the wall velocity and vanishes, so it is dropped): the streamfunction at the centre
`psi_c = psi(0.5, 0.5) = sum_{j < n/2} u(0.5, y_j) h` (`psi = 0` on the bottom wall, `u = dpsi/dy`) and
`u(0.5, 0.75)` (mean of the two face values around `y = 0.75`). The `cos(pi x)` perturbation (hot fluid on the
left) selects one clockwise roll filling the cavity, the pattern the paper describes for Ra 1e4 ("dominated by a
recirculating motion in the core region", corner eddies at higher Ra); on `x = 0.5` the maximum of `u` sits at
`y = 0.781, 0.797, 0.805` (n = 16, 32, 64; paper Table 4 locator `y(u_max)`) and the hot-wall local Nusselt maximum
at `x = 0.719, 0.734, 0.711` (the paper reports this location in section 4, Fig. 6 discussion).

| Ra | perturbation | n | `psi_c` | `u(0.5, 0.75)` | Nu (hot = cold) | state |
| --- | --- | --- | --- | --- | --- | --- |
| 1e4 | `cos(pi x)` | 32, 64 | -6.9700, -6.9368 | 20.185, 20.219 | 2.16973, 2.16100 | one clockwise roll |
| 1e4 | `sin(pi x)` | 32 | 6.6e-11 (grows) | -1.5e-10 (grows) | 1.53509 | symmetric two rolls, unstable: a fixed point only under imposed mirror symmetry (`test_roll_pattern_symmetric_control`) |
| 1e5 | `cos(pi x)` | 32, 64 | -25.8785, -25.9794 | 67.015, 67.732 | 3.93348, 3.91640 | one clockwise roll |
| 1e5 | `sin(pi x)` | 32 | -25.8785 | 67.015 | 3.93348 | the same roll (symmetry broken numerically) |

Assertion (thresholds from the measurement, recorded in step 0): `assert_within_band(psi_c, ref = PSI_C[Ra],
band = 0.5 |PSI_C[Ra]|, band_kind = "proposed")`, and the same for `u(0.5, 0.75)` with `U75[Ra]`, where
`PSI_C = -6.94` (Ra 1e4) and `-25.98` (Ra 1e5) and `U75 = 20.2` and `67.7` (the n = 64 values): the right sign and at
least half the magnitude. The `sin(pi x)` start at Ra 1e4 is the negative control (`psi_c = 0` lies outside the
band); at Ra 1e5 it reaches the same roll and is not a control. Nu at Ra 1e4 is also 2.20396 at n = 16.

Final resolution `n = 128` for both Ra. Tests:

- `test_nusselt_matches_reference[Ra]`, `Ra in (1e4, 1e5)`: `assert_within_band(Nu_hot(n = 128),
  ref = reference(f"ouertatani2008_nu.ra{Ra}").value, band = b, band_kind = "proposed")`,
  `b = sqrt(u_num^2 + u_ref^2)`: `u_num` the GCI of cfdlab at n = 32, 64, 128 (`F_s = 1.25`, order clipped to
  `[1, 2]`); `u_ref` from the paper's own grid study, read only through `reference()` from the audited sub-keys
  `ouertatani2008_nu.table2_ra1e5_n32`, `_n64`, `_n128`, `_n256` (Table 2, Nu_H at Ra 1e5 on 32^2 to 256^2):
  `|Nu_256 - Nu_128| / (2^p - 1)` with `p = log2(|Nu_128 - Nu_64| / |Nu_256 - Nu_128|)` from the last three
  grids clipped to `[1, 2]` as in P05-C07; if the differences `Nu_64 - Nu_128` and `Nu_128 - Nu_256` are
  non-monotone (opposite signs, or `|Nu_256 - Nu_128| >= |Nu_128 - Nu_64|`), the fallback is the unscaled
  `u_ref = |Nu_128 - Nu_256|` (the more conservative choice: it equals the `p = 1` value times `2^1 - 1 = 1`);
  the branch is logged in the label. `u_ref` is applied as a relative uncertainty to
  Ra 1e4 (the paper gives no Ra 1e4 grid study), in quadrature with half a unit of the 4th printed decimal of
  Table 5. D2 for P05-C12 uses only VERIFIED sub-keys: if any of `ra1e4`, `ra1e5` or the four Table 2 sub-keys stays
  UNVERIFIED, P05-C12 is blocked with kind `reference` (rule 2) and D2 is not computed for it.
- `test_hot_cold_balance[Ra]`: the exact discrete identity `Nu_hot - Nu_cold = d/dt sum T h^2` (finite-volume
  conservation), `assert_roundoff(Nu_hot - Nu_cold - sum(T_t) h^2, scale = sum over both walls |flux| h + sum |T_t|
  h^2, n_ops = 4 N_cells)`, then `assert_roundoff(max(|sum T_t h^2| - STEADY_TOL_NU, 0), scale = same,
  n_ops = 4 N_cells)`. Measured `|Nu_hot - Nu_cold|` 2.7e-8 to 4.4e-8 at residuals 5e-8 to 8e-8 in the revision 1
  runs (equal to the residual, as the identity says). This test reads no reference.
- `test_roll_pattern[Ra]`: the `psi_c` and `u(0.5, 0.75)` assertions above at n = 128. The band also fixes the
  rotation direction: a counter-clockwise roll (mirror image, `psi_c > 0`, `u(0.5, 0.75) < 0`) fails it, which is
  intended, because the `cos(pi x)` start defines the clockwise branch the paper reports.
- `test_roll_pattern_symmetric_control`: Ra 1e4, n = 32, `sin(pi x)` start, 12000 SSPRK3 steps
  (`dt = 2.7509e-4`, `T = 3.30`), with mirror symmetry about `x = 0.5` imposed after every step by a test-local
  stepper wrapper `MirrorSymmetric(inner)` (an `AbstractTimeStepper` in the test file): `u` odd,
  `u_i <- (u_i - u_{n-i}) / 2` on the `face0` index; `v` and `T` even, `q_i <- (q_i + q_{n-1-i}) / 2` on the cell
  index. Chosen over a half-domain solve because it needs no new boundary rule. Without the wrapper the two-roll
  state is unstable (`psi_c` 4.1e-13, 6.6e-11, 1.1e-8, 1.7e-6 after 3000 to 12000 steps; the verifier measured
  5.44 times per 1000 steps), so it is a fixed point only under the imposed symmetry. Conductor ruling (review 5):
  `psi_c` and `u(0.5, 0.75)` read only the centre face line, which the odd projection sets to zero for any state, so
  they are not asserted under the wrapper. Assertions that depend on the run:
  (a) steady residual under the wrapper: `assert_roundoff(max(res - 0.5 STEADY_TOL_NU, 0), ...)` with the P05-C07
  scale and `n_ops`; measured `res = 4.95e-12` after 12000 steps (`0.5 STEADY_TOL_NU = 5e-8`).
  (b) the inner step preserves the symmetry by itself: at every step, before the wrapper symmetrizes, the mirror
  defect of the inner step's output from a symmetric input, `max(max |u_i + u_{n-i}|, max |v_i - v_{n-1-i}|)`, is
  asserted with `assert_roundoff(defect, scale = max |u^{n+1}| + dt max |Ra Pr T^n|` (the summed magnitudes of the
  velocity update: the old velocity plus the buoyancy increment, which dominates early when `u` is small),
  `n_ops = 3 (40 + 4 ceil(log2 N_cells) + 8) = 264` (three SSPRK3 right-hand sides at 32^2)), and the
  temperature defect `max |T_i - T_{n-1-i}|` with `scale = max |T^{n+1}| = 1`, the same `n_ops`. Measured maxima
  over the 12000 steps: velocity defect 1.24e-14 (`u`) and 1.02e-14 (`v`), largest defect / scale ratio 3.5e-15
  against the allowed `10 gamma(264) = 2.9e-13` (margin 84; with `max |u|` alone as the scale the early steps reach
  a ratio of 2.8e-13, which is why the buoyancy increment is part of the scale); temperature defect 2.2e-16 against
  a tolerance of 2.9e-13. So the wrapper only removes round-off seeds; the scheme itself is mirror-equivariant.
  This test reads no reference and runs while `ouertatani2008_nu.ra1e4` is UNVERIFIED. Revision 5's round-off
  assertions on `psi_c` and `u(0.5, 0.75)` are withdrawn.
- `test_symmetric_control_rejected_by_band` (revision 7, split out of the control): the two-roll Nusselt number of the
  same wrapped run (measured 1.53509) is rejected by the one-roll band of `test_nusselt_matches_reference[1e4]`:
  `pytest.raises(ToleranceError)` around the same `assert_within_band` call (same reference, same D2 band). It reads
  `ouertatani2008_nu.ra1e4` and depends on D2 (step 33 dependencies include D2), so it belongs to the reference group
  of P05-C12 and is blocked with kind `reference` while that sub-key is UNVERIFIED.

### P05-C13 tests/unit/ibm (unit)

tests/unit/ibm/test_kernels.py and tests/unit/ibm/test_transfer.py (the criterion path is the directory).

- `test_kernel_moments[kernel]` (Hypothesis, offsets `r in [0, 1)`, 200 examples): `sum_j phi(r - j) = 1`, first
  moment 0, `sum phi^2 = 3/8` (Peskin4) or 1/2 (Roma3), each `assert_roundoff(scale = sum |terms|, n_ops = support)`;
  even-odd sums 1/2 for Peskin4; measured worst 4.4e-16.
- `test_roma_even_odd_differs` (negative control): Roma3 even sum deviates from 1/2 by more than 0.1 (measured 0.17).
- `test_spread_is_interpolate_transpose[kernel, periodic]`: `<J u, F>_markers - <u, S F>_W` with random `u`
  (key 0) and `F` (key 1), 50 markers in `[0.3, 0.7]^2`, `n = 32`; `assert_roundoff(defect, scale =
  sum_k Delta V_k |F_k| sum_x prod(h) |delta_h(x - X_k)| |u(x)|` (the summed term magnitudes of both inner
  products, measured 0.28 and 0.28), `n_ops = support^2 + N_markers` (= 66 for Peskin4, 59 for Roma3;
  tolerance 2.0e-14); measured 6.9e-18 at scale 0.28 (Peskin4), 0.0 (Roma3). Also the materialized matrices
  satisfy `S = W_grid^{-1} J^T W_markers` at round-off.
- `test_force_conservation[kernel]`: `sum_x S F h^2 - sum_k F_k Delta V_k`; measured 2.0e-17 (scale 0.65).
- `test_torque_conservation[kernel]`: `sum_x (x f_y - y f_x) h^2 - sum_k (X f_y - Y f_x) Delta V_k`; measured 0.0.
- `test_translation_invariance[kernel]`: markers shifted by 3 whole cells spread to the rolled field
  (`assert_array_roundoff`, measured 4.4e-15 and 1.2e-14 at `max |f|` 5.3 and 7.3); and sub-cell: `J S` of a single
  marker is independent of its offset (`sum phi^2` constant).
- D4 checklist for `interpolate` and `spread` (shapes, inactive markers contribute zero, vmap, jit, `check_grads`
  in values and positions, float32 preserved).

### P05-C14 tests/verification/ibm/test_brinkman.py (verification, slow)

Channel periodic in `x` (`nx = 2`), `y in [-1.5, 1.5]`, fluid `|y| < 1`, solid `1 < |y| < 1.5`, no-slip order 2 at
`|y| = 1.5`, `ny = 3072` (`h = 9.8e-4`), `nu = 1`, `G = 1`, `BrinkmanPenalization` implicit;
`ChorinProjection(implicit_solver = CG(rtol=CG_RTOL, preconditioner = JacobiPreconditioner))`, `dt = BRINKMAN_DT =
1e6`, 4 steps (each step is a steady solve; the flow is `x`-independent so `P` is the identity on it and the steady
state is dt-independent); `eta = 1e-2 / 4^k`, `k = 0..4` (`sqrt(nu eta) >= 6.4 h`); error `max |u - G (1 - y^2)/(2 nu)|`
over fluid faces; `assert_convergence_order(hs = eta, errs, expected = 0.5, reference_abs = 0.5)`. Measured
(NumPy, the identical cell-centered operator): 1.099e-1, 5.250e-2, 2.563e-2, 1.267e-2, 6.308e-3, local 0.533,
0.517, 0.508, 0.503 (fit about 0.515); at `ny = 12288` the same to three digits (grid-converged). Second assertion:
`err / sqrt(eta / nu)` tends to `G` (the leading-order slip): logged and asserted through
`assert_convergence_order(hs = sqrt(eta), errs = abs(err / sqrt(eta) - 1), expected = 1)` on `k = 0..3`;
measured 0.0986, 0.0500, 0.0252, 0.0133 (local 0.98, 0.99, 0.92); `k = 4` is excluded because the grid error shows
there (0.0093 at `ny = 3072` against 0.0064 at `ny = 12288`).

### Unit tests without a gate criterion

tests/unit/bc/test_staggered.py (closure polynomial exactness at round-off per rule and order, NaN-fill test that
interior rows never read normal-axis or corner ghosts, outflow tendency on a translating profile at design order,
invalid config), tests/unit/incompressible/{test_projection_unit.py, test_convection.py, test_mac_model.py,
test_fractional_step.py, test_vorticity.py, test_collocated.py, test_simple.py, test_piso.py, test_boussinesq.py,
test_observables.py}, tests/unit/ibm/{test_direct_forcing.py, test_brinkman_unit.py},
tests/unit/verification/test_exact_incompressible.py (each exact solution satisfies the PDE in SymPy),
tests/unit/testing/test_invariants.py additions (energy_budget and galilean pass and fail on the section 6.1 fixtures;
updated deferred set). Each follows the D4 checklist. Highlights: `test_mac_skew_momentum_conserved` (measured drift
2.1e-14 at scale 572 over 50 RK4 steps), `test_mac_translation` (2.5e-16), `test_vorticity_arakawa_conserves`
(`<psi, J> = 2.1e-18`, `<omega, J> = 6.8e-17` at scales 0.43 and 5.4), `test_simple_raises_under_ad`,
`test_piso_divergence` (face-flux divergence 1.8e-17 to 2.7e-16 after each step),
`test_ipc_first_step_is_bdf1`, `test_chorin_requires_projection_model`.

## 11. Prototype measurements (design evidence)

Scratch prototypes (deleted before commit; not in the repo): JAX with the Phase 01/02 modules
(`fd.mac.mac_gradient`, `mac_divergence`, `linalg.fft_poisson.fft_poisson_solve`, `MultigridSolver`,
`time.explicit.RK4`, `time.integrate`) for items 1 and 7; NumPy and SciPy reimplementations of the section 3 to 5
algorithms for the rest (the Phase 02 precedent: truncation errors do not depend on the language, so the JAX build
must reproduce these magnitudes within a factor of 2; a larger deviation is a finding, and changing a planned level
or problem needs an entry in docs/decisions/phase05-contract-amendments.md, created by the conductor at the first
amendment).

1. Projection (JAX, Phase 02 solvers): divergence after projection 7.5e-14 to 1.0e-12 (scales 3.0e2 to 1.5e3);
   idempotence 1.2e-15 to 2.9e-15; orthogonality and self-adjointness 8.7e-19 to 3.6e-16 with the `prod h` weight;
   face-area weight on unequal spacing: self-adjointness 4.8e-2 to 1.0e-1, orthogonality 6.7e-2 to 1.7e-1 (the
   finding behind decision 2); gauge 1.4e-14 to 5.7e-14; multigrid V(2,2) at `rtol = 1e-10`: divergence 5.6e-9
   (walls) and 4.5e-8 (periodic) against `rtol max |D u|` = 6.1e-8 and 5.2e-8. `MultigridSolver` rejects (64, 48)
   (48 is not `2 x 2^k`), which is why it is tested on (64, 64) only.
2. Taylor-Green (NumPy): MAC MOL RK4 skew and divergence forms identical errors 7.657e-3 (n = 8) to 3.287e-5
   (n = 128); the first version with `dt = 0.5 h` was unstable at n = 64 (viscous limit), hence the
   `min(0.5 h, 0.3 h^2/nu)` rule. IPC BDF2 standard and rotational identical, 9.753e-3 (n = 8) to 4.622e-5.
   Chorin with `dt = 0.5 h^2`: 1.100e-2 to 5.256e-5 (local 1.76, 1.96, 1.99, 2.00), not gated.
   Vorticity-streamfunction: a sign error in the first Arakawa transcription gave `<omega, J> = 9.3e-2`; corrected,
   6.8e-17, with errors 1.658e-2 (n = 8) to 6.576e-5.
3. Energy (NumPy MAC periodic): see section 10 P05-C04; inviscid RK4 drift over `T = 0.5` 3.3e-8, 8.8e-10, 1.7e-11,
   1.1e-13 for `N = 8..64` (local 5.25, 5.68, 7.28), which is why the fully discrete inviscid drift is not gated.
   Momentum drift of the skew MAC MOL over 50 RK4 steps 2.1e-14 and 7.1e-15 at scale 572.
4. Exact solutions (NumPy wall MAC with the section 3 closures): Poiseuille order 4 bitwise 0, order 2 1.95e-2 to
   1.17e-3; Couette 0 for both orders; Kovasznay and Stokes first problem as in section 10 P05-C03.
5. SIMPLE (NumPy/SciPy, direct sparse solves): iterations 93 to 211 to `tol = 1e-11`; a first prototype had the
   Rhie-Chow term scaled by `1/h` (dimension error), which left the null-space property intact but gave a steady
   error of 0.19 at n = 16; corrected: 9.7e-2, 6.2e-3, 3.2e-4 at n = 16, 32, 64 (steady forced Taylor-Green; local
   ratios 15.7 and 19.3, not an asymptotic order and not gated). (0.5, 0.5) relaxation diverged with the unrelaxed
   coefficient.
6. PISO (NumPy/SciPy, BDF2, 2 correctors, extrapolated flux): `dt = h/2`, n = 8, 16, 32, 64, 128: 6.179e-2,
   1.094e-2, 3.787e-3, 1.406e-3, 4.523e-4, local 2.50, 1.53, 1.43, 1.64 (section 10 quotes the same run) (lagged instead of extrapolated flux: same within 1 percent, so the flux linearization is not the
   cause); at n = 16, 32 errors versus `dt = h/2, h/4, h/8, h/16`: 1.094e-2, 4.054e-3, 2.019e-3, 1.941e-3 and 3.787e-3,
   7.253e-4, 3.932e-4, 4.619e-4 (non-monotone in dt: temporal and spatial errors of opposite sign); 3 and 4 correctors
   at `dt = h/2`, n = 32: 1.878e-3, 1.038e-3 (the corrector splitting error dominates); `dt = h/16`: section 10.
   Face-flux divergence after every step 1.8e-17 to 1.9e-15. `dt = h/32`: 1.837e-3, 4.859e-4, 1.256e-4, 3.184e-5
   (n = 16..128); relative to `h/16`: 5.4, 5.2, 7.8, 10.5 percent. Checkerboard (section 10 P05-C05).
7. AD (JAX): section 8. Cost: one projected RK4 step at 128^2 takes 4.1 ms after compilation (5.4 s first call for
   1000 steps), which sets the slow markers and the C07 and C08 budgets.
8. IBM kernels and transfer (NumPy): section 10 P05-C13.
9. DFG 2D-1 (NumPy, MAC SSPRK3, single-pass Uhlmann direct forcing with Peskin4 on the last stage force, markers
   at spacing `h`, `Delta V = pi D h / n_m`, convective outflow with flux correction, DCT pressure): `D/h = 10`
   (220 x 41): `c_D` 5.2573, `c_L` 0.0113 steady by `t = 6` (50 s); `D/h = 20` (440 x 82): `c_D` 4.9697, `c_L`
   0.0084 (243 s). The drag decreases with resolution. Hypotheses not yet tested (step S1): residual slip at the
   markers after one forcing pass (multi-direct forcing fixes it), the force from the last stage only, the outflow
   treatment, and the effective-diameter bias of the diffuse interface.
10. Brinkman (NumPy, 1D reduction of the section 10 P05-C14 problem, which is exact because the 2D flow is
    `x`-independent): section 10.
11. Boussinesq rest and Rayleigh-Benard onset: section 10 P05-C10 and P05-C11. Lid-driven cavity Re 1000 at n = 64:
    steady residual 9.3e-9 at `T = 182` (33200 steps, 403 s in NumPy); centerline minimum of `u` -0.36614 at
    `y = 0.1797`.
12. Rayleigh-Benard on the solenoidal subspace (JAX, `jax.jacfwd` plus NumPy `eigh` and `eigvals`, CPU): section 10
    P05-C11. Full-Jacobian maxima 1.73e-10 (free-free) and 1.31e-8 (rigid) at subcritical Ra, the rank-deficiency
    artefact of gap 1. Timing: free-free basis 4.8 to 5.3 s, 3.1 to 4.8 s per growth rate; rigid basis 24.6 s,
    14.7 s per growth rate, 36.6 s for one full-Jacobian eigensolve.
13. Rayleigh-Benard enclosure (NumPy MAC, SSPRK3): section 10 P05-C12; the first prototype of revision 1 used
    `sin(pi x) sin(pi y)` and stopped near the symmetric two-roll state at n = 32, 64 (Nu 1.535, 1.517) when the
    residual test fired; that state is not a fixed point of the unconstrained scheme (the antisymmetric mode grows
    about 160 times per 3000 steps at n = 32) and is one only under imposed mirror symmetry (revision 5). This is why
    the perturbation is fixed in the test and the control imposes the symmetry.
14. Smoke states and the vorticity closure: section 9 (revision 3 re-measured the MAC identity at the five states
    of the check with the section 6.1 scale; that single set replaces the earlier numbers in P05-C04 and section 15).
15. AD of the fractional-step steppers (JAX, lineax CG) and of PISO (JAX, dense solves, revision 3): section 8.
16. PISO checkerboard (NumPy/SciPy): section 10 P05-C05.
17. Cheap Galilean family (NumPy): section 6.1; with `T = 0.5` instead of 1 the local orders are 1.955, 1.986, 1.995
    (not used).
18. Kovasznay compatibility: removed mean 4.2e-17, -3.2e-17, -3.2e-17 (section 10 P05-C03).

## 12. Reference keys

Six keys: five Appendix G seed keys in src/cfdlab/references/registry.toml (all `status = "UNVERIFIED"`,
`value = nan`), split into sub-keys by step P, and one new key, `botella_peyret1998`, added by step P through
`ADDED_KEYS`. No value is entered from memory; the provenance-auditor fills them (build step P). Sub-keys are
dotted tables under the parent key.

Split keys and the gate (main at db42534): `scripts/gate.py` treats a reference key that has been split into
sub-keys as VERIFIED only when every leaf under it is VERIFIED. phase_gates.json therefore keeps the original key
names (`ghia1982`, `ouertatani2008_nu`, ...) and needs no edit; a criterion blocked with kind `reference` on a
split key stays blocked while any leaf is UNVERIFIED, and `--mark` detects a stale block once all leaves are
VERIFIED.

| Key (sub-keys) | Criterion | Source and locator for the auditor | Status | Notes |
| --- | --- | --- | --- | --- |
| `ghia1982` (split: `re100_u`, `re100_v`, `re1000_u`, `re1000_v`; CSV data files with sha256) | P05-C07 | Ghia, Ghia and Shin, J. Comput. Phys. 48 (1982) 387-411, doi:10.1016/0021-9991(82)90058-4, Table I (u along the vertical centerline) and Table II (v along the horizontal centerline), columns Re = 100 and 1000; the CSV header records the printed decimals `q_i` | UNVERIFIED (rule 2: try open copies, else block kind reference) | band: V&V20 proposed, decision D2 |
| `botella_peyret1998` (new key, sub-keys `re1000_u`, `re1000_v`) | P05-C07 (`u_ref` only) | Botella and Peyret, Comput. Fluids 27 (1998) 421-433, doi:10.1016/S0045-7930(98)00002-4 (handle responseCode 1 and Crossref title checked 2026-11-19), the Re 1000 centerline tables (table numbers and tabulated points recorded by the auditor) | UNVERIFIED (rule 2); if it stays so, `u_ref` is the half-digit term and P05-C07 is not blocked by it | no band of its own |
| `schafer_turek1996_2d1` (split: `c_d`, `c_l`) | P05-C08 | Schafer and Turek, Notes Numer. Fluid Mech. 52 (1996) 547-566, doi:10.1007/978-3-322-89849-4_39, the 2D-1 table of lower and upper bounds (table number recorded by the auditor); the Featflow benchmark page as an open source to try first (rule 2) | UNVERIFIED | value = midpoint, band = half-width, published |
| `schafer_turek1996_2d2` (split: `c_d_max`, `c_l_max`, `st`) | P05-C09 | same chapter, 2D-2 table of intervals | UNVERIFIED | gpu criterion |
| `chandrasekhar1961_ra_c` (split: `free_free`, `free_free_k`) | P05-C11 | Chandrasekhar, Hydrodynamic and Hydromagnetic Stability, Oxford 1961, the free-free dispersion relation (chapter II; section and equation recorded by the auditor); Rayleigh 1916 | VERIFIED by derivation (rule 1, `method = "derived"`, quote = SymPy minimization, value `27 pi^4/4`, `pi/sqrt 2`); the test derives and never reads it | step P |
| `chandrasekhar1961_ra_c` (`rigid_rigid`, `rigid_rigid_k`) | P05-C11 | same book, the table of critical Rayleigh numbers and wavenumbers (locator by the auditor); cross-check Reid and Harris 1958, doi:10.1063/1.1705871 | UNVERIFIED (rule 2) | band 1 percent proposed from the criterion |
| `ouertatani2008_nu` (split: `ra1e4`, `ra1e5`, `table2_ra1e5_n32`, `table2_ra1e5_n64`, `table2_ra1e5_n128`, `table2_ra1e5_n256`) | P05-C12 | Ouertatani, Ben Cheikh, Ben Beya and Lili, C. R. Mecanique 336 (2008) 464-470, doi:10.1016/j.crme.2008.02.004, Table 5 (Nu_H at Ra 1e4 and 1e5) and Table 2 (Nu_H at Ra 1e5 on four grids, for `u_ref`); open access at comptes-rendus.academie-sciences.fr (read for revision 2; the auditor transcribes and quotes) | UNVERIFIED until the auditor records it; any UNVERIFIED sub-key blocks P05-C12 with kind reference and D2 is not computed for it | configuration ruled in section 10 P05-C12 |

Seed-test bookkeeping (docs/decisions/gates.md; tests/harness/test_provenance.py as merged from main at 6b54a1b):
the commit of step P that verifies, adds or splits a key updates in the same commit `VERIFIED_KEYS` (key to method:
`"derived"` for `chandrasekhar1961_ra_c.free_free` and `.free_free_k`, `"tabulated"` for every audited table value),
`ADDED_KEYS` (dotted leaf keys added after the seed: every sub-key in the table above, including all
`botella_peyret1998.*` and `ouertatani2008_nu.table2_*` leaves) and `SPLIT_KEYS` (seed leaves turned into
containers: `ghia1982`, `schafer_turek1996_2d1`, `schafer_turek1996_2d2`, `chandrasekhar1961_ra_c` (split into
`free_free`, `free_free_k`, `rigid_rigid`, `rigid_rigid_k`), `ouertatani2008_nu`). The derived entries
`chandrasekhar1961_ra_c.free_free` and `.free_free_k` carry `method = "derived"` and a `quote` that begins
"Derivation:" followed by the SymPy minimization of `(pi^2 + k^2)^3 / k^2` (the seed test checks for the word). Keys that stay UNVERIFIED are still added or split there (the leaf set must match exactly) and
remain in the seed state, so the harness is green on every path of rules 1 and 2.

Derived without the registry (Appendix G rule, the test computes the value): every exact solution of P05-C03 and
C02, the Brinkman slip coefficient `G sqrt(eta/nu)`, kernel moments (3/8, 1/2), the free-free critical values (also
the key is VERIFIED by derivation, rule 1), and every identity of C01, C04, C05, C06, C10, C13.

Algorithm references (DOIs checked with `curl -s https://doi.org/api/handles/<doi>`, responseCode 1, and the title
checked on api.crossref.org, 2026-11-19): Harlow and Welch 1965, doi:10.1063/1.1761178; Chorin 1968,
doi:10.1090/S0025-5718-1968-0242392-2; Temam 1969, doi:10.1007/BF00247696; van Kan 1986, doi:10.1137/0907059; Kim and
Moin 1985, doi:10.1016/0021-9991(85)90148-2; Brown, Cortez and Minion 2001, doi:10.1006/jcph.2001.6715; Guermond,
Minev and Shen 2006, doi:10.1016/j.cma.2005.10.010; Morinishi, Lund, Vasilyev and Moin 1998,
doi:10.1006/jcph.1998.5962; Arakawa 1966, doi:10.1016/0021-9991(66)90015-5 (reprint 1997,
doi:10.1006/jcph.1997.5697); Patankar and Spalding 1972, doi:10.1016/0017-9310(72)90054-3; van Doormaal and
Raithby 1984, doi:10.1080/01495728408961817; Rhie and Chow 1983, doi:10.2514/3.8284; Majumdar 1988,
doi:10.1080/10407788808913607; Issa 1986, doi:10.1016/0021-9991(86)90099-9; Ferziger and Peric 2002,
doi:10.1007/978-3-642-56026-2; Spiegel and Veronis 1960, doi:10.1086/146849 (Boussinesq approximation); Peskin
2002, doi:10.1017/S0962492902000077; Roma, Peskin and Berger 1999, doi:10.1006/jcph.1999.6293; Uhlmann 2005,
doi:10.1016/j.jcp.2005.03.017; Luo, Wang, Fan and Cen 2007 (multi-direct forcing), doi:10.1103/PhysRevE.76.066709;
Taira and Colonius 2007 (S1 option b), doi:10.1016/j.jcp.2007.03.005; Angot, Bruneau and Fabrie 1999,
doi:10.1007/s002110050401; Kovasznay 1948, doi:10.1017/S0305004100023999; Taylor and Green 1937,
doi:10.1098/rspa.1937.0036; 
Roache 1994 (GCI, used for `u_num` in P05-C07 and P05-C12), doi:10.1115/1.2910291. Found and corrected while checking: the first candidate DOIs for
Taylor and Green (10.1098/rspa.1937.0010, an ion-formation paper), Reid and Harris (10.1063/1.1705872, a turbulence
paper) and Majumdar (10.1080/10407788808913615, an enthalpy-porosity paper) resolve to other articles. Stokes
1851 (first problem) and Rayleigh 1916 have no DOI in the contract; workers cite the full bibliographic entry.

## 13. Interface proposals

### IC-1 (needed for P05-C04 and P05-C06): `AbstractEnergyBudget`, `AbstractGalilean`, `EnergyBudget`

Additive, in `src/cfdlab/core/interfaces.py`:

```python
class EnergyBudget(eqx.Module):  # final
    terms: dict[str, Scalar]  # signed contributions to dE/dt; names documented by the model
    scale: Scalar  # summed term magnitudes of <dE/ds, F>, the round-off scale of the identity


class AbstractEnergyBudget(eqx.Module):
    @abc.abstractmethod
    def kinetic_energy(self, s: PyTree) -> Scalar: ...
    @abc.abstractmethod
    def energy_budget(self, s: PyTree, t: ScalarLike, params: Params) -> EnergyBudget: ...


class AbstractGalilean(eqx.Module):
    @abc.abstractmethod
    def boost(self, s: PyTree, velocity: tuple[float, ...]) -> PyTree: ...
    @abc.abstractmethod
    def galilean_lengths(self) -> tuple[float | None, ...]: ...
```

Why core: the CATALOG checks (`cfdlab.testing`) and the models (`cfdlab.incompressible`) both need the types, and
nothing outside `cfdlab.testing` may import it. Considered and rejected: duck typing (no abstract/final
enforcement, silent attribute errors), new `AbstractModel` methods (forces every model, including Phase 02 test
models and Phase 03 rows, to implement them), and a `Case` field (the energy is a property of the model, not of a
run). Migration plan: no existing class changes; `__all__` gains three names; tests/unit/core/test_interfaces.py
adds the two abstract classes to `ABSTRACT` and a construction test for `EnergyBudget` (additions, nothing removed);
the hierarchy test needs no change (mixins are abstract, final models implement them). Phase 04, 06 and 08 rows
that claim the checks implement the same mixins.

### IC-2 (needed for P05-C06): `SolverEntry.refine`

```python
refine: Callable[[int], "Case"] | None = None  # trailing, defaulted; refine(k) = level k of a refinement family
```

Why: Appendix C7 defines `galilean` as "converging at design order" for non-spectral schemes, which needs several
resolutions, while `CATALOG` checks receive one `Case`. A defaulted trailing field of the frozen dataclass changes no
existing construction (Phase 03 rows written without it stay valid). Contract for `refine(k)`: grid spacing
`h_0 / 2^k`, the same physical problem and final time, and a time step stable under the check's boost. Migration:
the field and a unit test in tests/unit/core/test_interfaces.py (`refine` defaults to None, a callable round-trips);
no registry row needs it unless it claims `galilean`. Rotation and reflection (Phase 04, `Case.symmetries` per
docs/decisions/invariants.md) are unaffected.

### Not proposed

The pressure stays a diagnostic of the MOL model (not a state variable); IBM forces are read through the stepper
(`marker_force`) and an observable holding the stepper (DI), so `SnapshotRecorder` needs no stepper access.

## 14. Build order

One module (plus its tests) per worker call; each step ends with ruff, ruff format, pyright, its tests and the fast
tier, then a commit `05/<module>: ...`. At most 3 worktrees at a time. "Depends on" lists direct edges for the imports
of the module and of its tests. Conductor-only files: package inits, NOTICE, docs/api/index.md, PROGRESS.md, the
amendments file, scripts/vast/queue.txt, and the merge of `tests/unit/testing/test_invariants.py` with Phase 03's
edit of the same pinned sets.

Multi-writer, append-only file (conductor ruling, review 5): `src/cfdlab/registry/entries.py`. Each final-model
step (7, 9, 10, 13) appends exactly one line to the `ALL` tuple in its own commit (the entry built by a factory
function defined in the model's module), so the worker's own fast tier (hierarchy rule (c), generated invariant
cases) is green in that commit. No step edits or reorders an existing line. The conductor merges the wave's
branches serially, resolves the adjacent-line conflicts by keeping every appended line, and runs the fast tier
after each merge. Steps 21 and 29 change claims through the metadata `ClassVar` in the model modules, not through
entries.py; the identity rule `entry.metadata is ModelClass.metadata` (section 9) and its fast-tier test
`test_row_metadata_is_class_metadata` enforce that the row and the class cannot diverge.

Second multi-writer, append-only file, same rule as entries.py: `tests/unit/registry/test_incompressible_rows.py`.
Step 10 creates it with the collocated case; steps 7, 9 and 13 each append exactly one case (one parametrize entry)
in their own commit, never editing or reordering an existing one; the conductor merges the wave's branches
serially, keeps every appended case and runs the fast tier after each merge.

| Step | Module or test | Tests | Depends on |
| --- | --- | --- | --- |
| 0 | decision records. invariants.md: "Phase 05 operator properties" (scoped exceptions), re-deferral of `similarity` (13) and `limits` (10), `energy_budget` raises on wall axes in Phase 05, `galilean_lengths` returns `None` on wall axes. references.md (new): Ra_c band 1 percent (P05-C11), `PISO_DT_AGREEMENT = 0.10` (P05-C02, Q3 condition), the V&V20 band formulas of P05-C07 and P05-C12 (numbers follow as D2), the P05-C12 conductor ruling (Ouertatani's enclosure; "differentially heated" read as "hot and cold walls"; perturbation `0.01 cos(pi x) sin(pi y)`; n = 128), the negative-control bands of P05-C05 and the sign bands of P05-C11. Revision 3 additions: the P05-C07 `u_ref` ruling (Ghia side only: half a printed digit and `d_ind` against the new rule-2 key `botella_peyret1998`, whose seed-test entries step P adds to `ADDED_KEYS`); the P05-C12 roll thresholds `PSI_C`, `U75`; the rule that P05-C12's D2 uses only VERIFIED `ouertatani2008_nu` sub-keys; the steady margin `res <= 0.5 STEADY_TOL` (and `STEADY_TOL_NU`) set by S2; the registration rule for AD modes (only after a clean measurement). Revision 4: D2 frozen at step 30 with the VERIFIED inputs of that moment (Botella-Peyret route of P05-C07); the P05-C12 symmetric control (revision 5: `MirrorSymmetric` wrapper and round-off assertions; revision 4's `1e-6`
bands withdrawn; revision 6: run-dependent assertions (a) to (c) under the wrapper); the registry delivery rule of
section 9 and the append-only `entries.py` rule of section 14; the S2 failure rule; the Table 2 order clip and non-monotone fallback. interfaces.md: IC-1 and IC-2 after verifier approval | none | contract OK |
| P | provenance-auditor: the six keys of section 12 (five seed keys split into sub-keys plus the new `botella_peyret1998`); rule 1 for the derived free-free values (quotes beginning "Derivation:"; `chandrasekhar1961_ra_c` in `SPLIT_KEYS`), rule 2 for the tabulated ones; runs after Phase 03's step P under the conductor, never in parallel with it; the same commit updates `VERIFIED_KEYS`, `ADDED_KEYS` and `SPLIT_KEYS` in tests/harness/test_provenance.py (section 12, seed-test bookkeeping) | guard; tests/harness/test_provenance.py | 0 |
| 1 | core/interfaces.py IC-1 and IC-2 (conductor applies the approved proposal) | tests/unit/core/test_interfaces.py additions | contract OK |
| 2 | bc/staggered.py | tests/unit/bc/test_staggered.py | none |
| 3 | incompressible/projection.py | tests/unit/incompressible/test_projection_unit.py, test_projection.py (P05-C01) | none |
| 4 | incompressible/convection.py | tests/unit/incompressible/test_convection.py | 2 |
| 5 | incompressible/base.py | tests/unit/incompressible/test_base.py (abstractness) | 3 |
| 6 | verification/exact/incompressible.py | tests/unit/verification/test_exact_incompressible.py | none |
| 7 | incompressible/mac_model.py and its registry row `fd2d.ins.mac.projection` (same commit; one line appended to `ALL` in entries.py), claiming `conservation`, `translation`, `ad_modes = {"none"}` | tests/unit/incompressible/test_mac_model.py; the generated invariant cases of the row; tests/unit/registry/test_incompressible_rows.py (one case appended) | 1, 2, 3, 4, 5, 6 |
| 8 | incompressible/fractional_step.py | tests/unit/incompressible/test_fractional_step.py | 5, 7 |
| 9 | incompressible/vorticity.py and its row `fd2d.ins.vorticity.arakawa` (same commit), claiming `translation`, `ad_modes = {"none"}` | tests/unit/incompressible/test_vorticity.py; generated cases; tests/unit/registry/test_incompressible_rows.py (one case appended) | 1, 6 |
| 10 | incompressible/collocated.py and its row `fv2d.ins.collocated.rhiechow` (same commit), smoke stepper Phase 02 RK4, claiming `translation`, `ad_modes = {"none"}` | tests/unit/incompressible/test_collocated.py; generated cases; tests/unit/registry/test_incompressible_rows.py (created with its case) | 6 |
| 11 | incompressible/simple.py | tests/unit/incompressible/test_simple.py, test_rhie_chow.py (P05-C05) | 10 |
| 12 | incompressible/piso.py | tests/unit/incompressible/test_piso.py | 10 |
| 13 | incompressible/boussinesq.py and its row `fd2d.boussinesq.mac.projection` (same commit), claiming `steady_state` (implemented since Phase 0), `ad_modes = {"none"}` | tests/unit/incompressible/test_boussinesq.py; generated cases; tests/unit/registry/test_incompressible_rows.py (one case appended) | 1, 2, 3, 4, 5 |
| 14 | ibm/kernels.py | tests/unit/ibm/test_kernels.py (P05-C13 part) | none |
| 15 | ibm/transfer.py | tests/unit/ibm/test_transfer.py (P05-C13 part) | 14 |
| 16 | ibm/brinkman.py | tests/unit/ibm/test_brinkman_unit.py | 5 |
| 17 | ibm/direct_forcing.py | tests/unit/ibm/test_direct_forcing.py | 5, 7, 15 |
| 18 | incompressible/observables.py (ImmersedForce lives in ibm/direct_forcing.py, so observables imports no ibm module) | tests/unit/incompressible/test_observables.py | 7, 13 |
| 19 | testing/invariants.py energy_budget and galilean; fixtures | tests/unit/testing/test_invariants.py | 0, 1 |
| 20 | testing/ad.py `require_mode` | tests/unit/testing/test_ad.py | none |
| 21 | claim upgrade, once step 19 has implemented both checks: `energy_budget` and `galilean` on the MAC row, `energy_budget` on the vorticity row; files: the metadata `ClassVar` in incompressible/mac_model.py and incompressible/vorticity.py, and the MAC entry factory in mac_model.py (adds `refine`); entries.py untouched | tests/invariants/test_generated_invariants.py (unchanged file; new cases) | 7, 9, 19 |
| 22 | tests only | tests/verification/incompressible/test_taylor_green.py (P05-C02) | 6, 7, 8, 9, 12 |
| 23 | tests only | tests/verification/incompressible/test_exact.py (P05-C03) | 2, 6, 7 |
| 24 | tests only | tests/invariants/test_energy_budget.py (P05-C04) | 21 |
| 25 | tests only | tests/invariants/test_galilean.py (P05-C06) | 21 |
| 26 | tests only | tests/invariants/test_steady_state.py (P05-C10) | 21 |
| 27 | tests only | tests/verification/ibm/test_brinkman.py (P05-C14) | 8, 16 |
| 28 | tests only | tests/validation/boussinesq/test_rb_onset.py (P05-C11) | 13, P |
| 29 | four commits, one per row (29a MAC, 29b vorticity, 29c collocated, 29d Boussinesq), each adding that row's cases to tests/ad/test_incompressible_ad.py and upgrading that row's `ad_modes` to `{"jvp", "vjp_unrolled", "vjp_checkpointed"}` in the metadata `ClassVar` of incompressible/mac_model.py, vorticity.py, collocated.py or boussinesq.py respectively, only with its passing checks (the stepper-configuration cases go with 29a) | tests/ad/test_incompressible_ad.py | 8, 10, 12, 13, 20, 21 |
| S1 | spike (no gate test): the protocol pre-registered in section 10 P05-C08; output table and the selected option recorded in the amendments file | scratch only | 7, 15, 16, 17 |
| V1 | verifier review of the S1 amendment (accept the selection or block P05-C08 kind `other`) | none | S1 |
| S2 | spike in wave D, right after steps 7 and 13 (n = 128 at Re 1000 is the one level too slow to measure in the NumPy prototype): cavity Re 100 and 1000 at n = 32, 64, 128 (the C07 levels) and the RB enclosure at Ra 1e4 and 1e5 on n = 32, 64, 128 (the C12 levels): step counts with `res <= 0.5 STEADY_TOL` (`STEADY_TOL_NU`), `u_num`; budget about 10 minutes for the cavity and 8 minutes for the enclosure; the conductor enters the bands as decision D2 before steps 30 and 33 (P05-C12 only from VERIFIED sub-keys) | scratch only | 7, 13 |
| D2 | conductor records the P05-C07 and P05-C12 bands (formula fixed in section 10) in docs/decisions/references.md | none | S2, P |
| 30 | tests only | tests/validation/incompressible/test_cavity.py (P05-C07) | 18, 21, S2, P, D2 |
| 31 | tests only | tests/validation/incompressible/test_dfg_2d1.py (P05-C08) | S1, V1, P |
| 32 | tests only | tests/validation/incompressible/test_dfg_2d2.py (P05-C09, gpu, queued) | 31 |
| 33 | tests only | tests/validation/boussinesq/test_cavity_nu.py (P05-C12) | 18, S2, P, D2 |

Parallel waves (at most 3 workers at once, in this order): A = {0, 2, 3, 6, 14, 20}; B = {1, 4, 5, 10, 15};
C = {7, 9, 11, 12, 13, 16}; D = {S2, 8, 17, 18, 19, 23}; E = {21, 22, 27}; F = {24, 25, 26, 28, 29, S1};
G = {30, 31, 33}; then 32 (queued for the GPU run). P runs beside wave A; V1 and D2 are outside the waves. No cycles:
every edge points to an earlier wave. After all steps: reviewer pass, `gate.py --check 05`, verifier.

## 15. Risks and open questions (with recommended rulings)

Resolved by conductor rulings in review 1 (recorded by step 0): Q1 (P05-C12 configuration: Ouertatani's enclosure,
section 10), Q2 (DFG: the pre-registered S1 with finest-value comparison replaces revision 1's extrapolation
ruling), Q3 (PISO order 1 accepted with the 10 percent dt-agreement assertion), Q6 (Ghia band: V&V20-style
`sqrt(u_num^2 + u_ref^2)` with a Ghia-side-only `u_ref` (review 2), recorded as D2 by the conductor).

Q4. Re-deferral of `similarity` (to 13) and `limits` (to 10). No Phase 05 criterion consumes either. Recommended
ruling: re-defer, edit the pinned `DEFERRED_PHASES` in the same commit as step 19 with compensating pass and fail
tests (Phase 01 step 22 precedent).

Q5. Collocated walls. `CollocatedNavierStokes` is periodic-only in Phase 05. Recommended ruling: accept; walls arrive
with the first consumer.

Q7. Merge list with Phase 03 (concurrent; the conductor merges, workers never edit these against each other):

| File | Phase 05 change | Phase 03 change (expected) |
| --- | --- | --- |
| `src/cfdlab/registry/entries.py` | multi-writer, append-only: one line appended to `ALL` by each of steps 7, 9, 10, 13 (section 14) | first FV rows, also appended |
| `tests/unit/registry/test_incompressible_rows.py` | multi-writer, append-only: created by step 10, one case appended by each of steps 7, 9, 13 (section 14) | none expected (Phase 03 rows get their own file) |
| `src/cfdlab/testing/invariants.py` | `energy_budget`, `galilean` implemented; `similarity`, `limits` re-deferred | `positivity`, `entropy` implemented |
| `tests/unit/testing/test_invariants.py` | `IMPLEMENTED`, `DEFERRED_PHASES`, new pass and fail tests | same pinned sets |
| `src/cfdlab/testing/fixtures.py` | `RotatingHarmonic`, `LeakyEnergy`, `ViscousBurgers1D` | positivity and entropy fixtures |
| `docs/decisions/invariants.md` | step 0 entries | Phase 03 entries |
| `src/cfdlab/core/interfaces.py` | IC-1, IC-2 (step 1) | whatever Phase 03 proposes |
| `tests/unit/core/test_interfaces.py` | `ABSTRACT` additions, `EnergyBudget` and `refine` tests | possibly additions |
| `src/cfdlab/references/registry.toml` | five seed keys split, `botella_peyret1998` added (step P) | Toro keys verified or split |
| `src/cfdlab/references/data/` | Ghia and Botella-Peyret CSV files with sha256 | Toro tables if any |
| `tests/harness/test_provenance.py` | `VERIFIED_KEYS`, `ADDED_KEYS`, `SPLIT_KEYS` entries of step P | the same sets for Phase 03 keys |

Conductor ruling (review 3): the step P of Phase 03 and the step P of Phase 05 run one after the other under the
conductor, never in parallel, because both edit the last three files and the seed test's leaf set must match
exactly after each.

Q8. Registry-level AD helper. `cfdlab.testing.ad.require_mode` is new (step 20); if Phase 03 introduces an
equivalent first, step 20 reuses it instead.

Risks (non-blocking): floor margins (finest error / floor) are at least 1.7e4 for the gated PISO window and at least
5.1e3 elsewhere in the C02, C03 and C06 order tests, 50 for the P05-C04 per-step closure (5.791e-7 vs 1.2e-8); runtime
of C07 Re 1000 (estimated 4 to 5 minutes at n = 128), C11 rigid (about 2.5 minutes), C12 (3 to 4 minutes per Ra),
C14 (CG on 12k unknowns with condition about 4e6, measured by the worker; above 1e5 iterations the worker reports and
the conductor rules on `lx.Tridiagonal` for this x-independent case); PISO and SIMPLE prototypes used direct sparse
solves, JAX uses Krylov solves at stated tolerances (factor-2 reproduction rule).

## 16. How Phase 05 closes

- `gate.py --check 05` passes when every CPU criterion passes or is reference-blocked (gates.md rule 3). The criteria
  that can be reference-blocked are those with registry keys: P05-C07 (`ghia1982`), P05-C08 (`schafer_turek1996_2d1`),
  P05-C11 (`chandrasekhar1961_ra_c.rigid_rigid` if it stays UNVERIFIED; the free-free part is derived), P05-C12
(any UNVERIFIED `ouertatani2008_nu` sub-key, including the four Table 2 grid-study sub-keys behind its band; D2 is
  then not computed for P05-C12). An UNVERIFIED `botella_peyret1998` does not block P05-C07; it only reduces `u_ref`
  to the half-digit term. Each such block needs `gate.py --block 05 CID --kind reference` and a BLOCKERS.md entry
  (rule 2). Criteria without keys (C01 to C06, C10, C13, C14) must pass.
- If only reference-blocked criteria remain, the verifier PASS leads to `gate.py --mark 05` with status
  `passed_with_blocks`, which is green for dependents (7F, 10, 13) as long as every non-passing CPU criterion is
  reference-blocked.
- P05-C09 (`env = "gpu"`) stays pending with its queued command; it does not block the CPU gate.
- P05-C08: if S1 selects no option (section 10), P05-C08 is blocked with kind `other`; Phase 05 then cannot be marked
  (`--mark` refuses non-reference blocks) and stays red for its dependents until a force model passes. If S1 selects
  an option and the key is VERIFIED, the finest computed values must lie in the published interval or the test is a
  failing CPU criterion routed to the debugger (never weakened).
- Split keys: phase_gates.json keeps the original key names; `gate.py` (main at db42534) counts a split key as
  VERIFIED only when every leaf is VERIFIED, so a reference block on `ghia1982` or `ouertatani2008_nu` stays valid
  while any sub-key is UNVERIFIED and becomes stale (detected by `--mark`) once all are.
- P05-C07 at Re 1000 failing with `botella_peyret1998` UNVERIFIED is reported to the human (section 10, P05-C07);
  it is neither a reference block (refused, the key is not in the criterion's list) nor a debugger case.
- Lifting: when an auditor later verifies a blocked key, the conductor runs `gate.py --unblock 05 CID`, reruns
  `--check 05`, and the verifier reviews that criterion.

