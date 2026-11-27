# Phase 09: SPH, vortex methods, DEM, CFD-DEM

Contract for criteria P09-C01 to P09-C11 (`phase_gates.json`, phase `09`, depends on `02`) and KICKOFF_FULL.md
Appendix F row 09. Status: revision 5 (step B defects and the human OQ15' ruling), awaiting CONTRACT-OK. Every criterion has `env = "cpu"`; there is no gpu or
openfoam criterion in this phase.

Revision 5 closes the seven contract defects found by build step B and records the human ruling on OQ15' (2026-11-25:
`wen_yu1966` added to P09-C11's `reference_keys` through `gate.py --add-key`): TVF dense pairs and the `TVFKDK`
stepper (section 3.6); `FloatRK4` and `VICRemeshStepper` with `cap >= grid cells` (section 3.9); the sticky-flag rule
of `PredictorKDK` (section 3.2); an `eta` field on `ISPH` (section 3.7); every row parameter fixed to the values step B
ran (section 4); the halving list made consistent (section 14); the C11 gate uses the Wen-Yu closure (section 8,
P09-C11; sections 11, 17).

Revision 3 closes contract review 2 (4 gaps): `wen_yu1966` removed and the hindered-settling gate rebuilt from
P09-C11's own keys (Ergun branch; no defensible separating band, open question 15' for the human); the S-TANK pass
condition requires the negative control to fail at `nx = 10, 20, 40`; blocks are per criterion and a kind-`other`
block leaves the phase not done; stale text in sections 16 and 18 corrected.

Revision 2 closes contract review 1 (9 gaps) and applies the conductor rulings of 2026-11-24 (section 17): (1) ten
rows, one per final model (TVF and ISPH rows added; DEM split into `LinearDEM` and `HertzMindlinDEM`; vortex
models land with their rows in step 14); (2) the hydrostatic tank was prototyped in the ruling's band form (Mach-scaled
`assert_within_band(band_kind="proposed")`, every step, `20 sqrt(H/g)`, negative control); the band holds but the
velocity is not bounded or decaying at `nx = 40`, so, as the ruling directs, the gate is pressure convergence,
with a pre-registered spike S-TANK; (3) the ISPH and CFD-DEM divergence bounds use only the residual
identity and a `roundoff_atol` slack, through one named helper; (4) P09-C04 gates the semi-discrete decay rate, the
time-integrated TVF Taylor-Green decay (prototype non-convergent: pre-registered spike S-TVF with a fixed pass
condition) and the ISPH divergence; the ISPH time-integrated decay is not gated; (5) the Lamb-Oseen test integrates a multi-blob lattice in time against the exact solution; (6)
`two_way` added to `UnresolvedCFDDEM`; (7) C11 negative controls and an independent closure for the
Richardson-Zaki gate (revision 3: Ergun branch from P09-C11's own keys; no `wen_yu1966` key); (8) the VIC background vorticity is documented; (9) numbers corrected.

Lessons applied up front (contract and build reviews of Phases 03 to 07, docs/decisions/phase0{3,4,5,6,7}-contract-
amendments.md): every round-off assertion states its scale (summed magnitudes of the terms that cancel) and `n_ops`;
every order test states levels, expected order and the measured floor margin; every numeric claim below was measured
by a prototype that uses the formulas of this contract (section 10); no reference value is remembered (the Hertz,
rolling, Kirchhoff, pair-speed, Stokes and Lamb-Oseen values are derived in the tests; the Ergun, Richardson-Zaki and
Martin-Moyce values come from the registry); solver tolerances never use `atol = 0` on near-zero right-hand sides
(measured failure, section 10 item 9); no `jnp.clip` at a branch breakpoint (kernels and the Coulomb cap use
`jnp.where`); every AD mode is reached through `cfdlab.registry.admodes.require_ad_mode`; every registry row lands in
the same commit as its final model; selections in shared test files are family- and key-scoped.

## 1. Scope and summary

Phase 09 builds four particle method families on one particle substrate:

- `cfdlab.particles.cell_list`: fixed-capacity cell lists and neighbour lists (periodic and bounded boxes, 1 to 3
  dimensions) with sticky overflow flags; `cfdlab.particles.kdk`: `PredictorKDK`, a kick-drift-kick stepper for
  particle models whose acceleration depends on velocity (artificial viscosity, drag, friction). Both reuse the Phase
  01 `ParticleContainer` (positions, velocities, volumes, active mask, overflow) unchanged.
- `cfdlab.sph`: cubic-spline (M4) and Wendland C2 kernels; weakly compressible SPH (Tait equation of state,
  Monaghan artificial viscosity, Morris laminar viscosity, delta-SPH density diffusion, transport-velocity
  formulation); dummy-particle (Adami) and mirror walls; incompressible SPH with an exact discrete projection.
- `cfdlab.vortex`: 2D Gaussian vortex blobs (inviscid, core spreading), particle strength exchange (PSE) and a
  periodic vortex-in-cell (VIC) method with the M4' kernel and the Phase 02 FFT Poisson solver.
- `cfdlab.dem`: spheres with linear spring-dashpot and Hertz-Mindlin normal laws (Tsuji damping), a tangential
  spring with Coulomb cap (Cundall-Strack), elastic-plastic rolling resistance, plane walls, dense pair history and a
  dedicated kick-drift-kick stepper; `cfdlab.dem.cfd_dem`: unresolved CFD-DEM (volume-averaged incompressible
  Stokes-regime fluid on a periodic MAC grid, void fraction by Phase 05 kernel deposition, Stokes, Schiller-Naumann,
  Di Felice and Ergun-Wen-Yu drag) and the resolved coupling operators on Phase 05 direct forcing.

Decisions that shape everything else:

1. One state layout per family, each an `eqx.Module` that holds a Phase 01 `ParticleContainer` plus the extra
   per-particle arrays (density, strength, core size, angular velocity, contact history). No field is added to
   `ParticleContainer` and no core interface changes (section 13).
2. Neighbour lists are rebuilt from a cell list at every force evaluation (no skin, no rebuild heuristic, no
   data-dependent control flow), with static capacities `max_per_cell` and `max_neighbours`. Overflow sets a sticky
   flag in the state, checked outside `jit` by `check_overflow`. P09-C02 asserts that the list equals brute force
   exactly (integer sets) and that the flag fires at capacity minus one (section 8).
3. Pairwise forms are written so that the exchanged quantity is antisymmetric in `(i, j)`: momentum (SPH pressure,
   artificial and Morris viscosity, DEM contacts, vortex blob velocity), mass (delta-SPH) and circulation (PSE).
   Totals are therefore conserved to round-off by construction, and linear invariants survive every Runge-Kutta
   stepper exactly. Angular momentum needs central forces and the kick-drift-kick structure: measured drift 0.0
   (SPH droplet, artificial viscosity) and 1.4e-14 (frictional DEM cluster, scale 0.578) (section 10 items 3, 6).
4. DEM lever arms are `a_i = R_i - delta/2`, so `a_i + a_j` equals the centre distance and frictional contacts
   conserve total angular momentum exactly; walls use the same arm. The sliding-sphere test therefore derives its
   predicted time and velocity with the arm `a = R - delta_eq/2` (exactly `2 v0 / (7 mu g)` and `5/7 v0` as
   `delta_eq -> 0`); measured agreement 2.7e-15 to 1.5e-13 (relative, section 8, P09-C09).
5. The normal force is not clipped at zero (the dashpot may pull during unloading); only the Coulomb cap uses
   `max(F_n, 0)`. This is the assumption under which the linear spring-dashpot restitution formula is exact; with a
   clipped force the measured restitution error stalls at 0.051 instead of converging (section 10 item 5).
6. ISPH uses an exact discrete projection: with the momentum-conserving gradient `G` (sum form) and
   `D = -G^*` (the difference divergence, the negative adjoint in the particle-volume inner product), the pressure
   operator `D G` is symmetric negative semi-definite and one CG solve makes `D u` vanish to the solver tolerance.
   Measured: `max|D u|` 1.7e-9 and 6.2e-9 after the projection against 1.6 and 0.78 before (section 8, P09-C04).
7. Taylor-Green decay is gated in two forms: the semi-discrete decay rate of the Morris viscous operator (order 2
   with `h = 3 dx`, measured fit 1.96; fixed `h / dx = 1.3` or `2` stalls at 2.7 and 0.2 percent) and, by conductor
   ruling OQ3, the time-integrated TVF decay rate at three levels with order 2. The TVF prototype did not converge
   at a definite order (fit 3.46, non-monotone; section 8, P09-C04), so that part carries a pre-registered debug
   spike with a fixed pass condition. The time-integrated ISPH decay is not gated (measured non-monotone).
8. The unresolved CFD-DEM coupling is written in momentum form with the same kernel for deposition (`S`) and
   interpolation (`J`), so the drag exchange, the pressure (buoyancy) exchange and the void fraction are exactly
   consistent: `sum (1 - eps) h^3 = sum V_p` (measured 3.5e-18 against 1.07e-2) and `sum S F h^3 = sum F` (measured
   at most 1.8e-15 against 98.5), reusing Phase 05 `cfdlab.ibm.transfer` unchanged.
9. Validation values that are tabulated (Ergun constants, the Richardson-Zaki exponent, Martin-Moyce front
   positions) are read from the registry; drag closures take every coefficient as a required constructor field, so
   library code holds no unverified constant and the C11 tests build their closures from `reference(...)` values.
   Derivable values (Hertz, restitution, rolling, Stokes, Kirchhoff, pair speed, Lamb-Oseen) are derived in the
   tests (human standing rule 1).
10. Limitation (conductor ruling 2026-11-24, reported to the human at the gate): resolved CFD-DEM ships only its
    exchange operators (marker velocities, particle loads and their exact balance); no moving-particle resolved
    simulation is gated in Phase 09.
11. AD: blob vortex methods and WCSPH without artificial viscosity are smooth and claim `jvp`, `vjp_unrolled`,
    `vjp_checkpointed` (measured clean Taylor slopes); artificial viscosity, DEM contacts and the Coulomb cap are
    switches, so those rows claim fewer modes (section 6).

## 2. Conventions

### 2.1 Inherited (docs/design/phase-01.md, phase-02.md, phase-06.md and phase-07.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as a `ClassVar`; no
`from __future__ import annotations` in modules that implement abstract classes; static floats annotated
`float | int` and coerced with `eqx.field(static=True, converter=float)` (beartype rejects `int` for `float`), one
`test_int_config_accepted` case per unit file; `eqx.tree_at` for updates; dtype-generic library code;
`eqx.filter_jit` only at public API boundaries; module docstrings state discretization, design order, AD modes,
invariants and limitations; in-library imports use full module paths; workers never edit package `__init__.py`,
NOTICE, docs/api/index.md or PROGRESS.md. ValueError policy: value-range checks only, one
`test_invalid_config_raises[rule]` case per rule with `pytest.raises(ValueError, match=<field>)`. Literal-typed static
options are rejected by the beartype hook (Phase 03 amendment 8). Hypothesis strategies draw no subnormal floats and
map magnitudes below 1e-150 to exactly 0 (Phase 04 amendments 6 and 9). Kernel and contact branches use `jnp.where`,
never `jnp.clip` or `min`/`max` ties at a breakpoint (Phase 05 amendment 15(e)). Every `sqrt` and `**p` with
`p < 1` is evaluated on an argument guarded by `jnp.where` so no NaN reaches a gradient outside the active branch.

### 2.2 New in Phase 09

- Dimensions. Cell and neighbour lists: 1 to 3 dimensions. SPH kernels: cubic spline in 1 to 3 dimensions,
  Wendland C2 in 2 and 3 (`ndim = 1` raises ValueError: the 2D/3D Wendland function is not the 1D one). SPH models:
  2 and 3 dimensions (tests and rows are 2D). Vortex methods: 2D only. DEM: spheres in 3D only (`ndim != 3` raises;
  `# PHASE2:` discs). Unresolved CFD-DEM: 3D periodic MAC grid with 3D spheres.
- Pair notation. `x_ij = x_i - x_j`, `r_ij = |x_ij|`, `v_ij = v_i - v_j`, `grad_i W_ij = W'(r_ij) x_ij / r_ij`
  (zero for `i = j` and for `r_ij = 0`). On periodic axes `x_ij` is the minimum image `d - L round(d / L)`; positions
  are wrapped into the box only by `wrap_positions` (cell lists wrap internally, so unwrapped positions are valid
  input). The support radius is `2h` for both kernels (`q = r / h < 2`).
- Particle volumes. `V_i = m_i / rho_i` (SPH), `V_i = h^2` lattice cell (vortex quadrature weights `Gamma_i =
  omega(x_i) V_i`), `V_p = pi d^3 / 6` (DEM and CFD-DEM). `ParticleContainer.volumes` holds the reference volume
  `m_i / rho_0` (SPH), the quadrature weight (vortex) or `V_p` (DEM); inactive slots are masked out of every sum.
- Static capacities. `cap` (particle slots), `max_per_cell` and `max_neighbours` are static ints; DEM history and
  wall contacts are dense `(cap, cap, 3)` and `(cap, n_walls, 3)` arrays (Phase 09 DEM targets `cap <= 512`;
  `# PHASE2:` neighbour-list contact detection with history remapping).
- Round-off scale rule (all phases since 03). A round-off assertion's `scale` is the summed magnitude of the terms
  that cancel; for a conserved total `T = sum_i t_i` the scale of its drift is `max(sum_i |t_i|)` over the initial
  and final states (for SPH momentum `sum_i m_i |v_i|` per component, for circulation `sum_i |Gamma_i|`), never the
  near-zero result; `n_ops = n_steps x ops_per_step` unless stated. `ops_per_step` of a pairwise model is
  `c_pair x n_pairs` with `n_pairs = cap x max_neighbours` (or `cap^2` for dense models) and `c_pair` the flop count
  of one pair interaction stated in the model docstring.
- Event interpolation (DEM). Contact events and extrema are located on the step bracket by the cubic Hermite
  interpolant of `(delta, d delta/dt)` at the two samples (root of `delta` for the contact end, root of its
  derivative for the peak); the interpolation error is `O(dt^4)`, below the stepper error, so measured orders are
  the stepper's (section 10 item 4).
- ValueError rules (each one case of `test_invalid_config_raises` in the module's unit file):

  | Object | ValueError rules |
  | --- | --- |
  | `CellListSpec` | `cutoff <= 0`; `max_per_cell < 1`; `max_neighbours < 1`; `upper <= lower` on an axis; a periodic axis shorter than `3 cutoff` (three cells needed for the 27/9/3-cell stencil to be duplicate-free); `len(lower)`, `len(upper)`, `len(periodic)` differ from `ndim` |
  | `CubicSpline`, `WendlandC2` | `ndim` outside 1..3 (cubic) or 2..3 (Wendland) |
  | `TaitEOS` | `rho0 <= 0`; `c0 <= 0`; `gamma < 1` |
  | `WCSPH`, `TransportVelocitySPH` | `h <= 0`; `alpha < 0`; `delta < 0`; `nu < 0`; `eta < 0`; `background_pressure < 0` (TVF) |
  | `DummyWall`, `MirrorWall` | `n_layers < 1`; wall normal not a unit coordinate vector (mirror walls are axis-aligned planes) |
  | `ISPH` | `h <= 0`; `nu < 0`; `rtol <= 0`; `atol <= 0` (the pointwise criterion never converges with `atol = 0`, section 10 item 9) |
  | `GaussianBlobs` | `sigma <= 0`; `nu < 0` |
  | `PSE` | `epsilon <= 0`; `nu < 0` |
  | `VortexInCell` | grid not 2D periodic `StaggeredGrid`; `remesh_every < 0`; `cap` below the number of grid cells |
  | `HertzMindlin`, `LinearSpringDashpot` | `E <= 0`, `nu_p` outside `(-1, 0.5)` (Hertz); `k_n <= 0` (linear); `e` outside `(0, 1]`; `mu < 0`; `mu_r < 0`; `k_t <= 0`, `gamma_t < 0` (linear) |
  | `PlaneWall` | `abs(norm(normal) - 1) > 1e-12` |
  | `DEMSpheres` | `ndim != 3`; `radius <= 0` or `density <= 0` for an active slot (checked outside jit by `check_spheres`) |
  | `StokesDrag`, `SchillerNaumann`, `DiFelice`, `ErgunWenYu`, `VoidageStokes` | `mu <= 0`; `rho_f <= 0`; any coefficient `<= 0`; `eps_switch` outside `(0, 1)` |
  | `VoidFraction` | `eps_min` outside `(0, 1)` |
  | `UnresolvedCFDDEM` | grid not 3D and fully periodic; `mu <= 0`; `rho_f <= 0`; `rtol <= 0`; `atol <= 0`; `frozen_particles` and not `two_way` (nothing would be coupled) |
  | `LinearDEM`, `HertzMindlinDEM` | `contact.normal` not the class's law |

## 3. Modules and typed public signatures

Python blocks are signatures only (`...` bodies). Every final class names the abstract class it implements; classes
marked "plain" implement none. Arrays carry jaxtyping annotations with the dims `cap`, `ndim`, `k` (neighbour slots),
`n_walls`, `nx ny nz` (grid).

### 3.1 `particles/cell_list.py` (P09-C02)

```python
class CellListSpec(eqx.Module):  # plain, final; all fields static
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    periodic: tuple[bool, ...]
    cutoff: float
    max_per_cell: int
    max_neighbours: int
    ndim: int

    def n_cells(self) -> tuple[int, ...]: ...  # floor((upper - lower) / cutoff) per axis, >= 3 when periodic


class CellList(eqx.Module):  # plain, final
    cell_of: Int[Array, " cap"]  # flat cell index; -1 for inactive slots
    slots: Int[Array, "n_cells max_per_cell"]  # particle ids per cell, padded with cap
    counts: Int[Array, " n_cells"]
    overflow: Bool[Array, ""]  # some cell held more than max_per_cell particles


class NeighbourList(eqx.Module):  # plain, final
    idx: Int[Array, "cap k"]  # neighbour ids, padded with cap (a sentinel row of zeros)
    mask: Bool[Array, "cap k"]
    overflow: Bool[Array, ""]  # cell overflow or more than max_neighbours within cutoff


def wrap_positions(x: Float[Array, "cap ndim"], spec: CellListSpec) -> Float[Array, "cap ndim"]: ...
def pair_vectors(
    xi: Float[Array, "... ndim"], xj: Float[Array, "... ndim"], spec: CellListSpec
) -> Float[Array, "... ndim"]: ...
def build_cell_list(c: ParticleContainer, spec: CellListSpec) -> CellList: ...
def neighbour_list(c: ParticleContainer, spec: CellListSpec) -> NeighbourList: ...
def brute_force_neighbours(
    c: ParticleContainer, spec: CellListSpec
) -> NeighbourList: ...  # O(cap^2), same r^2 < rc^2 test
def check_overflow(nl: NeighbourList | CellList) -> None: ...  # outside jit, RuntimeError naming the capacity
```

Algorithm: cell index `floor((x - lower) / w)` with `w = (upper - lower) / n_cells` (clamped into range on bounded
axes, wrapped on periodic ones); a stable `argsort` by cell id and a rank-in-cell scan fill `slots` (static shapes,
drop beyond `max_per_cell`, flag); each particle scans the `3^ndim` neighbouring cells (periodic wrap, bounded axes
skip out-of-range cells), keeps candidates with `r^2 < cutoff^2` and `j != i` computed by `pair_vectors`, and packs
them into `k = max_neighbours` slots by a cumulative-sum rank (drop beyond, flag). Neighbours are returned in
ascending id order (the packing order of the sorted candidate ids), so `idx` is a deterministic function of the
positions. The brute-force list uses the identical `pair_vectors` and `r^2 < cutoff^2` expression, so ties at the
cutoff are decided by the same floating-point value in both (P09-C02 compares integer sets exactly). Positions on a
cell boundary belong to the upper cell; positions outside a bounded box are a runtime error (`eqx.error_if`).
AD: integer outputs carry no tangent; consumers differentiate through `pair_vectors` of the gathered positions.

### 3.2 `particles/kdk.py`

```python
class KDKModel(Protocol):  # runtime-checkable, structural
    def split_state(self, s: PyTree) -> tuple[PyTree, PyTree, PyTree]: ...  # (x, v, aux)
    def merge_state(self, x: PyTree, v: PyTree, aux: PyTree, like: PyTree) -> PyTree: ...
    def merge_flags(self, s: PyTree, tendency: PyTree) -> PyTree: ...  # OR the tendency's bool flag leaves into s


class KDKState(eqx.Module):  # final
    acceleration: PyTree  # dv/dt at the current state (first same as last)


class PredictorKDK(AbstractTimeStepper[PyTree, KDKState]):  # final, order = 2 (conservative forces)
    order: ClassVar[int] = 2

    def init(self, model, s, t0, dt, params) -> KDKState: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[PyTree, KDKState]: ...
```

One step (`a_n` cached): `v_half = v_n + dt/2 a_n`; `x_{n+1} = x_n + dt v_half`; predictor `v* = v_n + dt a_n`;
`(_, a_{n+1}, r) = explicit_rhs((x_{n+1}, v*, aux_n))` (plus `implicit_rhs`, evaluated explicitly as Phase 02
`VelocityVerlet` does); `aux_{n+1} = aux_n + dt r` (SPH density, vortex core size); `v_{n+1} = v_half + dt/2
a_{n+1}`. One right-hand-side evaluation per step. For forces that depend on positions only it is velocity Verlet
(order 2, symplectic); with velocity-dependent forces the predictor keeps the force error `O(dt^2)` per step.
Kicks of central pairwise forces leave `sum m x x v` unchanged and the drift adds `dt v x v = 0`, so angular momentum
is conserved to round-off (section 10 item 3). `TypeError` if the model is not a `KDKModel`. AD: pure `jnp`, all
modes of the model. Phase 02 `VelocityVerlet` is not reused because it requires a separable model (its docstring
precondition), which artificial viscosity, drag and friction violate.

Sticky flags (revision 5, step B defect 5): `split_state` and `merge_state` move inexact leaves only, so they cannot
carry `nl_overflow`. Rule: `explicit_rhs` builds its neighbour list at the state it is given and writes that list's
`overflow` into the bool flag leaf of the tendency it returns (the tendency has the state's structure; its other
bool leaves are copies of the state's); `PredictorKDK.step` ends with `model.merge_flags(s_new, tendency)`, which
returns `s_new` with `nl_overflow = s.nl_overflow | tendency.nl_overflow` (and, for containers, `overflow` likewise).
No arithmetic ever touches a bool leaf. Unit test: a configuration that overflows `max_neighbours` at the second
step sets the flag after `integrate` and `check_overflow` raises.

### 3.3 `sph/kernels.py` (P09-C01)

```python
class AbstractSPHKernel(eqx.Module):
    ndim: AbstractVar[int]
    support: AbstractClassVar[float]  # 2.0 (in units of h)

    @abc.abstractmethod
    def w(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]: ...  # dimensionless shape, W = sigma_d w(q) / h^d
    @abc.abstractmethod
    def dw(self, q: Float[Array, "*p"]) -> Float[Array, "*p"]: ...  # dw/dq
    @abc.abstractmethod
    def sigma(self) -> float: ...  # normalization of the shape
    def W(self, r: Float[Array, "*p"], h: ScalarLike) -> Float[Array, "*p"]: ...  # concrete, never overridden
    def dWdr(self, r: Float[Array, "*p"], h: ScalarLike) -> Float[Array, "*p"]: ...
    def grad(
        self, xij: Float[Array, "*p ndim"], h: ScalarLike
    ) -> Float[Array, "*p ndim"]: ...  # W'(r) x_ij / r, 0 at r = 0


class CubicSpline(AbstractSPHKernel): ...  # final; M4: 1 - 3/2 q^2 + 3/4 q^3 (q < 1), (2 - q)^3 / 4 (1 <= q < 2)


class WendlandC2(AbstractSPHKernel): ...  # final; (1 - q/2)^4 (2q + 1), q < 2; ndim 2 and 3


def lattice_moments(
    kernel: AbstractSPHKernel, dx: float, h: float, offset: Float[Array, " ndim"]
) -> dict[str, Array]: ...
```

`sigma` is the closed form (cubic `2/3`, `10/(7 pi)`, `1/pi` for d = 1, 2, 3; Wendland `7/(4 pi)`, `21/(16 pi)` for
d = 2, 3), written in the module and checked by a SymPy derivation in the test (section 8, P09-C01), never read from
a table. Branches by `jnp.where` on `q`; `grad` divides by `jnp.where(r > 0, r, 1)`. `lattice_moments` sums over the
`(2 ceil(2h/dx) + 1)^d` lattice points `x_j = offset + dx k`: `m0 = sum dx^d W`, `m1 = sum dx^d x_j W` (vector),
`mg = sum dx^d (x_j - 0) (x) grad_0 W(0 - x_j)` (matrix, tends to the identity) with `scale` entries (summed
magnitudes) for each. AD: `C^2` (Wendland) and `C^1` with a piecewise-continuous second derivative (cubic) in `r`.

### 3.4 `sph/eos.py`, `sph/operators.py`

```python
class TaitEOS(eqx.Module):  # plain, final; static rho0, c0, gamma (default 7)
    def pressure(
        self, rho: Float[Array, " cap"]
    ) -> Float[Array, " cap"]: ...  # B ((rho/rho0)^gamma - 1), B = rho0 c0^2 / gamma
    def density(self, p: Float[Array, " cap"]) -> Float[Array, " cap"]: ...  # inverse


class PairGeometry(eqx.Module):  # plain, final: gathered pair data of one neighbour list
    xij: Float[Array, "cap k ndim"]
    r: Float[Array, "cap k"]
    gW: Float[Array, "cap k ndim"]
    W: Float[Array, "cap k"]
    j: Int[Array, "cap k"]
    mask: Bool[Array, "cap k"]


def pair_geometry(
    x, active, nl: NeighbourList, spec: CellListSpec, kernel: AbstractSPHKernel, h: ScalarLike
) -> PairGeometry: ...
def continuity_rate(pg, m, v) -> Float[Array, " cap"]: ...  # sum_j m_j v_ij . gradW_ij
def pressure_acceleration(
    pg, m, rho, p
) -> Float[Array, "cap ndim"]: ...  # -sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) gradW_ij
def artificial_viscosity(pg, m, rho, v, *, alpha, c0, h) -> Float[Array, "cap ndim"]: ...  # Monaghan Pi_ij, central
def morris_viscosity(
    pg, m, rho, v, *, nu, eta, h
) -> Float[Array, "cap ndim"]: ...  # sum_j m_j nu (rho_i + rho_j)/(rho_i rho_j) (x_ij.gradW)/(r^2 + eta^2 h^2) v_ij
def delta_sph_rate(pg, m, rho, *, delta, c0, h) -> Float[Array, " cap"]: ...  # Molteni-Colagrossi
def gradient_sum(pg, V, p) -> Float[Array, "cap ndim"]: ...  # G p_i = sum_j V_j (p_i + p_j) gradW_ij
def divergence_difference(
    pg, V, u
) -> Float[Array, " cap"]: ...  # D u_i = sum_j V_j (u_j - u_i) . gradW_ij = -(G^* u)_i
```

Every pair term is summed over `k` neighbour slots and masked; the `j` sentinel is `cap`, gathered from an appended
row of zeros. Each function is a pairwise sum whose exchanged quantity is antisymmetric (`gradW_ji = -gradW_ij`):
`sum_i m_i a_i = 0` and, for the central terms (pressure, artificial viscosity, both along `x_ij`), `sum_i m_i x_i x
a_i = 0`; Morris viscosity (Morris, Fox and Zhu 1997 with `mu = rho nu`, coefficient symmetric in `(i, j)`) is along `v_ij`
and conserves linear momentum only. The non-symmetric variant `2 nu m_j / rho_j` breaks linear momentum when
densities differ (measured drift 1.85e-5 on the droplet, section 10 item 3) and is not used. Artificial viscosity
`Pi_ij = -alpha c0 h (v_ij . x_ij) / (rho_bar_ij (r_ij^2 + 0.01 h^2))` where `v_ij . x_ij < 0`, else 0 (the switch is
the reason for the reduced AD claim, section 6). delta-SPH: `delta h c0 sum_j V_j psi_ij . gradW_ij` with
`psi_ij = 2 (rho_j - rho_i) x_ji / (r_ij^2 + 0.01 h^2)` (antisymmetric, conserves total mass `sum m_i` trivially and
`sum V_i rho_i`-weighted density sums). `gradient_sum` and `divergence_difference` are exact negative adjoints in
`<a, b>_V = sum V_i a_i . b_i` (tested at round-off).

### 3.5 `sph/walls.py`

```python
class SPHState(eqx.Module):  # plain, final; the state of every WCSPH/TVF model
    particles: ParticleContainer  # positions, velocities, reference volumes, active, overflow
    rho: Float[Array, " cap"]
    is_wall: Bool[Array, " cap"]  # static role mask stored as an array leaf (walls are particles that never move)
    nl_overflow: Bool[Array, ""]  # sticky neighbour-list overflow, OR-ed at every force evaluation


class AbstractSPHWall(eqx.Module):
    @abc.abstractmethod
    def wall_values(
        self, s: SPHState, pg: PairGeometry, eos: TaitEOS, g: Float[Array, " ndim"]
    ) -> tuple[Float[Array, " cap"], Float[Array, " cap"], Float[Array, "cap ndim"]]:
        ...
        # (p_w, rho_w, v_w) on wall slots; fluid slots unchanged


class DummyWall(AbstractSPHWall): ...  # final; Adami, Hu and Adams 2012


class MirrorWall(AbstractSPHWall): ...  # final; axis-aligned planes, ghost values mirrored from fluid


def wall_layers(
    lower, upper, dx, n_layers, sides: tuple[str, ...]
) -> Float[Array, "n ndim"]: ...  # lattice of wall particles
```

`DummyWall`: `p_w = (sum_f p_f W_wf + g . sum_f rho_f x_wf W_wf) / sum_f W_wf` over fluid neighbours `f` (zero where
the sum is empty), `rho_w = eos.density(p_w)`, `v_w = 0` (no slip; free slip `# PHASE2:`); wall particles enter
every fluid pair sum with mass `rho_w V_w0`, never move and get zero tendencies. `MirrorWall`: for a plane
`x_d = c`, fluid particles within `2h` get a ghost at the mirror position with equal `p`, `rho` and the normal
velocity component reversed; the ghosts are slots of the same container refreshed at every force evaluation
(fixed count `n_ghost` static, overflow flagged). Both walls exert pressure forces along `x_ij`, so momentum is
exchanged with the wall (not conserved; the hydrostatic and dam-break tests use walls, the conservation tests do not).

### 3.6 `sph/wcsph.py`, `sph/delta_sph.py`, `sph/tvf.py`

```python
class AbstractSPHModel(AbstractModel[SPHState]):
    kernel: AbstractVar[AbstractSPHKernel]; eos: AbstractVar[TaitEOS]; spec: AbstractVar[CellListSpec]
    h: AbstractVar[float]
    def split_state(self, s): ...; def merge_state(self, x, v, aux, like): ...     # KDKModel (concrete)
    def total_momentum(self, s) -> Float[Array, " ndim"]: ...                     # sum m_i v_i over fluid slots
    def angular_momentum(self, s) -> Float[Array, ""]: ...                        # 2D: sum m (x v_y - y v_x)
    def kinetic_energy(self, s) -> Float[Array, ""]: ...
class WCSPH(AbstractSPHModel): ...           # final: continuity + pressure + artificial (alpha) + Morris (nu) + gravity, wall injected (or None)
class DeltaWCSPH(AbstractSPHModel): ...      # final: WCSPH plus delta-SPH density diffusion (delta)
class TransportVelocitySPH(AbstractSPHModel): ...  # final: Adami et al. 2013, background pressure p_b, summation density, periodic only
```

Fields of `WCSPH` / `DeltaWCSPH`: `kernel`, `eos`, `spec`, `h`, `alpha`, `nu`, `eta`, `wall: AbstractSPHWall | None`,
`delta` (Delta only), `ops_pair` (static int). `explicit_rhs(s)` builds the neighbour list from the positions,
evaluates the wall values, and returns `(dx, dv, drho) = (v, a, drho_dt)` with `a = pressure_acceleration +
artificial_viscosity + morris_viscosity + g` (`params["g"]`, default 0) and `drho_dt = continuity_rate (+
delta_sph_rate)`; wall slots get zero. `implicit_rhs = 0`. `conserved_totals(s) = (sum m v_x, sum m v_y)` over fluid
slots (empty-wall periodic cases only: the rows). `max_stable_dt = min(0.25 h / (c0 + max|v|), 0.125 h^2 / nu,
0.25 sqrt(h / |g|))` (Morris, Fox and Zhu 1997 conditions; the `nu` and `g` terms drop when zero). TVF (Adami, Hu and Adams 2013): particles
are advected with the transport velocity `v~_i = v_i - (dt p_b / m_i) sum_j (V_i^2 + V_j^2) gradW_ij`, and
the momentum equation gains `(1 / m_i) sum_j (V_i^2 + V_j^2) (A_i + A_j)/2 . gradW_ij` with `A = rho v (v~ - v)^T`; the extra
term is antisymmetric but not central (linear momentum only); summation density `rho_i = sum_j m_j W_ij`, so the state has no density rate. TVF is shipped with
unit tests (momentum to round-off, uniform-state preservation) and the P09-C04 time-integrated test.

Revision 5 (step B defects 1 and 2). Pair search of TVF: `TransportVelocitySPH.spec: CellListSpec | None`; `None`
selects `dense_pair_geometry(x, active, kernel, h, box)` (in sph/operators.py: all pairs with the minimum image,
`k = cap`, the same masked `r^2 < (2h)^2` test, so it equals the neighbour-list sum term by term). It is required
when a periodic axis is shorter than `3 x 2h` (where `CellListSpec` raises: the 16 x 16 smoke box has `h = 3 dx =
0.1875`, `3 x 2h = 1.125 > 1`), and ValueError for `spec = None` with `cap > 1024` (dense cost). The TVF time step is
its own final stepper, because the drift uses the transport velocity and the force evaluation needs `dt`:

```python
class TVFState(eqx.Module):  # final
    a: Float[Array, "cap ndim"]  # momentum acceleration at the current state
    a_bg: Float[Array, "cap ndim"]  # background-pressure acceleration -(p_b / m_i) sum_j (V_i^2 + V_j^2) gradW_ij


class TVFKDK(
    AbstractTimeStepper[SPHState, TVFState]
):  # final, order 2 (TypeError unless the model is TransportVelocitySPH)
    order: ClassVar[int] = 2

    def init(self, model, s, t0, dt, params) -> TVFState: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[SPHState, TVFState]: ...
```

`TransportVelocitySPH.forces(s, v, v_tilde) -> (rho, a, a_bg)` (summation density at the positions of `s`, the
momentum acceleration with the `A = rho v (v~ - v)^T` term, the background term). Step: `v_half = v + dt/2 a_n`;
`v~ = v_half + dt/2 a_bg,n`; `x_{n+1} = x_n + dt v~` (the drift uses the transport velocity); `(rho_{n+1}, a_{n+1},
a_bg,n+1) = forces(s(x_{n+1}, v_half), v_half, v~)`; `v_{n+1} = v_half + dt/2 a_{n+1}`; flags merged as in section
3.2. This is the step the revision 2 prototype used (transport increment `dt/2 a_bg` at the half step) and the one
spike S-TVF may re-derive. `explicit_rhs` returns `(v, a, 0)` at `v~ = v` (diagnostic only).

### 3.7 `sph/isph.py`

```python
class ISPHState(eqx.Module):  # plain, final
    particles: ParticleContainer
    nl_overflow: Bool[Array, ""]


class ProjectionResult(eqx.Module):  # plain, final
    v: Float[Array, "cap ndim"]
    phi: Float[Array, " cap"]
    solve: LinearSolution


class ISPH(AbstractModel[ISPHState]):  # final
    kernel: AbstractSPHKernel
    spec: CellListSpec
    h: float
    nu: float
    eta: float  # Morris regularization (revision 5, step B defect 6); ValueError if eta < 0; rows use 0.0
    rho0: float
    solver: AbstractLinearSolver  # injected; contract: CG(rtol, atol > 0) of Phase 02

    def project(self, s: ISPHState, v_star: Float[Array, "cap ndim"], dt: ScalarLike) -> ProjectionResult: ...


class ISPHStepper(AbstractTimeStepper[ISPHState, None]):  # final, order 1
    def init(self, model, s, t0, dt, params) -> None: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[ISPHState, None]: ...
```

The stepper ORs the overflow of the neighbour list it builds into `nl_overflow` (section 3.2 rule).

Projection (Cummins and Rudman 1999 structure, exact discrete form): with `V_i = m_i / rho0`, solve
`(G^T V G) phi = (G^T V v*) / dt` by the injected solver (matrix-free `lineax.FunctionLinearOperator`, tagged
symmetric positive semi-definite; the right-hand side is in the range of `G^T`, so CG converges on the singular
system), then `v = v* - dt G phi`. Then `D v = -V^{-1} G^T V v = -dt V^{-1} (b - A phi)`, i.e. the divergence equals
`dt` times the solver residual over `V`: the P09-C04 identity. Step: `v* = v + dt (morris_viscosity + g)`, project,
`x_{n+1} = x_n + dt v_{n+1}` (first order in time). Solver setting: `CG(rtol = 1e-10, atol = 1e-10 s_b)` with
`s_b = ||(|G|^T V |v*|) / dt||_2` (the summed-magnitude scale of the right-hand side). With `atol = 0` the
prototype's first step never converged: the Taylor-Green right-hand side on a lattice is 2.1e-16 (section 10 item 9).
Model fields carry the solver settings; `explicit_rhs` returns the viscous tendency only (the projection is the
stepper's), `conserved_totals = sum m v` (the sum-form gradient is antisymmetric). AD: `vjp_implicit` through
`lineax.linear_solve` is the intended mechanism, but no ISPH Taylor test was prototyped, so ISPH declares `none`
(open question 5).

### 3.8 `sph/cases.py`

```python
def perturbed_lattice(n: int, ndim: int, *, amplitude: float, key: PRNGKeyArray) -> Float[Array, "m ndim"]: ...
def periodic_box_state(n: int, *, h_ratio: float, key, mean_flow: tuple[float, ...]) -> SPHState: ...
def droplet_state(n: int, *, omega: float, key) -> SPHState: ...  # square patch, rigid rotation + noise, no walls
def hydrostatic_tank_state(nx: int, *, n_layers: int = 3, g: float = 1.0) -> tuple[SPHState, dict]: ...
def dam_break_state(
    nx: int, *, n_layers: int = 3, g: float = 1.0
) -> tuple[SPHState, dict]: ...  # column a x 2a in a tank 4a x 2.5a
def taylor_green_state(n: int, *, h_ratio: float) -> tuple[SPHState | ISPHState, Float[Array, "m ndim"]]: ...
def front_position(
    s: SPHState, *, floor_y: float, dx: float
) -> Float[Array, ""]: ...  # max x of fluid particles with y < floor_y + 2 dx, plus dx / 2
def sph_objective(s: SPHState) -> Scalar: ...  # mean |v|^2 of fluid slots


SPH_ROWS: tuple[SolverEntry, ...]  # WCSPH and DeltaWCSPH rows (step 6)
TVF_ROW: SolverEntry  # step 7, in sph/tvf.py
ISPH_ROW: SolverEntry  # step 8, in sph/isph.py
```

### 3.9 `vortex/blobs.py`, `vortex/pse.py`, `vortex/vic.py`, `vortex/cases.py` (P09-C06)

```python
class BlobState(eqx.Module):  # plain, final
    particles: ParticleContainer  # positions (blob centres), velocities unused (zero), volumes = quadrature weights
    gamma: Float[Array, " cap"]  # circulations Gamma_i
    sigma2: Float[Array, " cap"]  # squared core sizes (core spreading evolves them)


def blob_velocity(x: Float[Array, "m 2"], s: BlobState) -> Float[Array, "m 2"]: ...  # at arbitrary points


class GaussianBlobs(AbstractModel[BlobState]): ...  # final; nu = 0 inviscid, nu > 0 core spreading d sigma2/dt = 2 nu


class PSE(
    AbstractModel[BlobState]
): ...  # final; blob convection + d Gamma_i/dt = (nu/eps^2) sum_j (V_i Gamma_j - V_j Gamma_i) eta_eps


def total_circulation(s: BlobState) -> Float[Array, ""]: ...
def linear_impulse(s: BlobState) -> Float[Array, " 2"]: ...  # (sum Gamma y, -sum Gamma x)
def angular_impulse(s: BlobState) -> Float[Array, ""]: ...  # sum Gamma (|x|^2 + 2 sigma2)
def second_moments(s: BlobState) -> Float[Array, "2 2"]: ...  # J = sum Gamma x x^T
def moment_rotation_rate(s: BlobState) -> Float[Array, ""]: ...  # (dJ_xy/dt) / (J_xx - J_yy) from blob_velocity


class M4Prime(AbstractDeltaKernel): ...  # final (Phase 05 interface reused), support 4, Monaghan 1985


class VortexInCell(AbstractModel[BlobState]): ...  # final; periodic 2D StaggeredGrid, M4' P2M/M2P, FFT Poisson


def remesh(s: BlobState, grid: StaggeredGrid, kernel: AbstractDeltaKernel) -> BlobState: ...
```

Blob kernel (Gaussian, Leonard 1980): vorticity `zeta_sigma(x) = exp(-|x|^2 / (2 sigma^2)) / (2 pi sigma^2)`,
velocity `K_sigma(x) = (-x_2, x_1) (1 - exp(-|x|^2 / (2 sigma_j^2))) / (2 pi |x|^2)` (the source's core),
`u_i = sum_{j != i} Gamma_j K_{sigma_j}(x_i - x_j)`, dense `O(cap^2)` sums (`cap <= 16384`, chunked rows under
`lax.map`; `# PHASE2:` fast multipole). `|x|^2 = 0` is guarded by `jnp.where`. State tendencies: `(u, 0, 0)` inviscid,
`d sigma2 / dt = 2 nu` for core spreading (Leonard 1980; Lamb-Oseen is exactly one blob with `sigma^2 = 2 nu t`), PSE
(Degond and Mas-Gallic 1989) with `eta(x) = (4 / pi) exp(-|x|^2)` (second moment `int x_1^2 eta = 2`, derived in the
test) and `eta_eps = eta(x / eps) / eps^2`, `V_i` the quadrature weight; the exchange is antisymmetric, so `sum Gamma`
is conserved by construction. Steppers: `FloatRK4` below, the Phase 02 classical RK4 tableau (linear invariants `sum Gamma` and `linear_impulse` are
exact for every Runge-Kutta method; `angular_impulse` is quadratic and drifts at `O(dt^4)`). Since the blob
velocity of the pair is antisymmetric and perpendicular to `x_ij`, `d/dt sum Gamma x = 0` and `d/dt angular_impulse
= 4 nu sum Gamma` hold semi-discretely. `conserved_totals`: `(sum Gamma, impulse_x, impulse_y)` for blobs, `(sum
Gamma,)` for PSE (the exchange preserves the impulse only on symmetric lattices) and VIC (exact by the M4'
partition of unity in `remesh`). `max_stable_dt`:
blobs `0.1 sigma_min / max|u|`, PSE adds `0.25 eps^2 / nu`, VIC `0.5 h / max|u|`. VIC: P2M `omega = S(Gamma)` on
cell centres with `M4Prime` through Phase 05 `cfdlab.ibm.transfer.spread` (the kernel class implements
`AbstractDeltaKernel`, so the transfer code is reused unchanged), `-Lap psi = omega` by Phase 02
`linalg.fft_poisson` (periodic), `u = (psi_y, -psi_x)` by second-order central differences, M2P by
`interpolate`; remeshing every `remesh_every` steps (0 = never). M4' reproduces polynomials of degree 2 (moment
conditions tested in the unit file), so remeshing conserves `sum Gamma`, the impulse and the second moments to
round-off.

Revision 5 (step B defects 3 and 4). Phase 02 `RK4` cannot step a `BlobState`: its `lincomb` forms linear
combinations of every leaf, which turns the `ParticleContainer` bool leaves (`active`, `overflow`) into floats and
fails the `lax.scan` carry check (measured in step B). New module `vortex/stepping.py`:

```python
class FloatRK4(AbstractTimeStepper[PyTree, None]):  # final, order 4
    order: ClassVar[int] = 4

    def init(self, model, s, t0, dt, params) -> None: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[PyTree, None]: ...


class VICRemeshState(eqx.Module):  # final
    count: Int[Array, ""]  # steps taken since the last remesh


class VICRemeshStepper(AbstractTimeStepper[BlobState, VICRemeshState]):  # final, order 4 between remeshes
    inner: FloatRK4  # composition, not inheritance (abstract/final rule)
    order: ClassVar[int] = 4

    def init(self, model, s, t0, dt, params) -> VICRemeshState: ...
    def step(self, model, s, ss, t, dt, params) -> tuple[BlobState, VICRemeshState]: ...
```

`FloatRK4.step`: `(f, rest) = eqx.partition(s, eqx.is_inexact_array)`; the classical tableau on `f` with stage
tendencies `partition(explicit_rhs + implicit_rhs)[0]` evaluated at `combine(f_stage, rest)`; returns
`combine(f_new, rest)` (bool and integer leaves carried unchanged; any flag a model must update goes through a
model method, as in section 3.2). It equals Phase 02 `RK4` bitwise on float-only states (unit test). The blob and PSE
rows use `FloatRK4`. `VICRemeshStepper.step`: `inner.step`, then `remesh(s, model.grid, model.kernel)` under
`lax.cond(count + 1 == model.remesh_every)` (count reset); `TypeError` unless the model is a `VortexInCell`.
`remesh` writes one particle at every cell centre with `Gamma = omega h^2`, so `VortexInCell` requires `cap >=
grid cells` (ValueError naming both; the 16 x 16 row has `cap = 256`, 64 active slots initially), and slots beyond
the cell count stay inactive.

`vortex/cases.py`: `counter_rotating_pair(d, sigma, gamma)`, `corotating_pair(d, sigma, gamma)`,
`kirchhoff_ellipse(a, b, omega, n_rho, *, core_ratio=1.0)` (elliptical-polar midpoint lattice `x = a rho cos theta,
y = b rho sin theta`, `n_theta = 4 n_rho`, `Gamma = omega a b rho d_rho d_theta`, `sigma = core_ratio a / n_rho`),
`lamb_oseen_lattice(h, c0, L)` (lattice `[-L, L]^2` of spacing `h`, `Gamma_i = h^2 omega_LO(x_i; c0)` with the exact
Lamb-Oseen vorticity `omega_LO = Gamma exp(-r^2 / c) / (pi c)`, slots with `Gamma_i < 1e-16 max Gamma` dropped, cores
`sigma0 = h`, so the blob sum represents the variance `c0 / 2 + h^2`: an `O(h^2)` smoothing error), `pse_lattice(h, eps_ratio, c)`, `VORTEX_ROWS`.

### 3.10 `dem/contact.py` (P09-C07, C08)

```python
class DEMSpheres(eqx.Module):     # plain, final: the DEM state
    particles: ParticleContainer  # positions, velocities, volumes = pi d^3 / 6, active
    omega: Float[Array, "cap 3"]
    radius: Float[Array, " cap"]; mass: Float[Array, " cap"]; inertia: Float[Array, " cap"]   # I = 2/5 m R^2
    xi: Float[Array, "cap cap 3"]       # tangential spring of each pair (antisymmetric: xi_ji = -xi_ij)
    xi_wall: Float[Array, "cap n_walls 3"]
    theta_r: Float[Array, "cap cap 3"]  # rolling spring angle of each pair (antisymmetric)
    theta_r_wall: Float[Array, "cap n_walls 3"]
class PlaneWall(eqx.Module):  # plain, final; static point and unit normal (pointing into the domain)
class AbstractNormalLaw(eqx.Module):
    @abc.abstractmethod
    def force(self, delta, delta_dot, r_eff, m_eff) -> Float[Array, "..."]: ...   # signed, not clipped
    @abc.abstractmethod
    def potential(self, delta, r_eff) -> Float[Array, "..."]: ...                  # elastic energy
    @abc.abstractmethod
    def tangential_stiffness(self, delta, r_eff) -> Float[Array, "..."]: ...
class LinearSpringDashpot(AbstractNormalLaw): ...   # final: k_n delta + eta_n delta_dot, eta_n from e (below)
class HertzMindlin(AbstractNormalLaw): ...          # final: (4/3) E* sqrt(R* delta) delta + alpha_T sqrt(m* k_H) delta^{1/4} delta_dot, k_t = 8 G* sqrt(R* delta)
class ContactModel(eqx.Module):  # plain, final
    normal: AbstractNormalLaw; mu: float; gamma_t: float; mu_r: float; k_t_linear: float | None
    walls: tuple[PlaneWall, ...]
def contact_forces(s: DEMSpheres, v: Float[Array, "cap 3"], omega: Float[Array, "cap 3"], cm: ContactModel, dt: ScalarLike) -> ContactResult: ...
class ContactResult(eqx.Module):  # plain, final
    force: Float[Array, "cap 3"]; torque: Float[Array, "cap 3"]; xi: ...; xi_wall: ...; theta_r: ...; theta_r_wall: ...
    normal_force: Float[Array, "cap cap"]; tangential_force: Float[Array, "cap cap 3"]; sliding: Bool[Array, "cap cap"]
    wall_normal_force: Float[Array, "cap n_walls"]; wall_tangential_force: Float[Array, "cap n_walls 3"]
def damping_from_restitution(e: float, k_n: float, m_eff: float) -> float: ...   # eta_n = -2 ln e sqrt(m* k_n) / sqrt(pi^2 + ln^2 e)
def potential_energy(s: DEMSpheres, cm: ContactModel) -> Float[Array, ""]: ...
def total_momentum(s: DEMSpheres) -> Float[Array, " 3"]: ...
def total_angular_momentum(s: DEMSpheres) -> Float[Array, " 3"]: ...      # sum m x x v + I omega
```

Pair geometry: `n_ij = (x_j - x_i) / |x_j - x_i|`, overlap `delta = R_i + R_j - |x_j - x_i|`, contact where
`delta > 0`, lever arms `a_i = R_i - delta/2`, `a_j = R_j - delta/2` (so `a_i + a_j = |x_j - x_i|`), relative
contact velocity `v_c = v_i - v_j + (a_i omega_i + a_j omega_j) x n`, normal rate `delta_dot = v_c . n`, tangential
`v_t = v_c - delta_dot n`. Effective radius and mass `R* = R_i R_j / (R_i + R_j)`, `m* = m_i m_j / (m_i + m_j)`;
`E* = E / (2 (1 - nu_p^2))` for equal materials, `G* = E / (4 (2 - nu_p)(1 + nu_p))`; walls use `R* = R_i`,
`m* = m_i`. Normal force on `i`: `-F_n n` with `F_n = normal.force(...)` (signed: the dashpot may pull, decision 5).
Tangential (Cundall and Strack 1979 with the Luding 2008 cap update): `xi <- xi - (xi . n) n` (projection on the
current tangent plane), `xi <- xi + v_t dt`, trial `F_t = -k_t xi - gamma_t v_t`; where `|F_t| > mu max(F_n, 0)`
(the `sliding` flag): `F_t <- mu max(F_n, 0) F_t / |F_t|` and `xi <- -(F_t + gamma_t v_t) / k_t`; outside contact
`xi = 0`. The division by `|F_t|` uses `jnp.where(|F_t| > 0, |F_t|, 1)`. Rolling resistance (elastic-plastic
spring-dashpot, Ai, Chen, Rotter and Ooi 2011 model type C, without its damper): relative rolling rate
`omega_r = omega_i - omega_j` (tangential part), `theta_r <- theta_r + omega_r dt`, `M_r = -k_r theta_r` with
`k_r = k_t R*^2`, capped at `mu_r R* max(F_n, 0)` the same way; equal and opposite on `i` and `j`. Torques
`a_i n x F_t` on `i` and `a_j n x F_t` on `j` (with `-F_t` on `j`). Every pair term enters `i` and `j` with opposite
signs and the torques sum to `(a_i + a_j) n x F_t = -(x_i - x_j) x F_t`, so `total_momentum` and
`total_angular_momentum` are conserved to round-off by construction. Hertz damping (Tsuji, Tanaka and Ishida
1992): `alpha_T` is a required field (the restitution it gives is not closed-form; the test checks velocity
independence instead, P09-C08). Linear restitution: `e = exp(-pi zeta / sqrt(1 - zeta^2))`, `zeta = eta_n /
(2 sqrt(m* k_n))`, exact for the unclipped law with contact ending at `delta = 0` (derived in the test).
`c_pair` (ops per pair) is stated in the module docstring and counted from the implementation.

### 3.11 `dem/integrators.py`, `dem/models.py`, `dem/cases.py`

```python
class AbstractDEMModel(AbstractModel[DEMSpheres]):  # abstract; concrete methods shared, never overridden
    contact: AbstractVar[ContactModel]

    def forces(
        self, s: DEMSpheres, v, omega, dt: ScalarLike, params
    ) -> ContactResult: ...  # contact_forces + m g (params["g"], default 0)


class LinearDEM(AbstractDEMModel): ...  # final; ValueError unless contact.normal is LinearSpringDashpot


class HertzMindlinDEM(AbstractDEMModel): ...  # final; ValueError unless contact.normal is HertzMindlin


class DEMKDK(AbstractTimeStepper[DEMSpheres, DEMKDKState]):  # final, order 2 (conservative contacts)
    order: ClassVar[int] = 2


class DEMKDKState(eqx.Module):  # final: cached linear and angular accelerations
    a: Float[Array, "cap 3"]
    alpha: Float[Array, "cap 3"]
```

`DEMKDK.step` is `PredictorKDK` for translation and rotation together (`omega` kicked with `alpha = T / I`), with
the contact history updated inside `model.forces(x_{n+1}, v*, omega*, dt)` (the history update needs `dt`, which
`explicit_rhs` does not receive; `DEMKDK` raises `TypeError` for a non-`AbstractDEMModel`). `explicit_rhs` returns
`(v, F/m, ...)` from the forces at the current history with `dt = 0` (diagnostic; the history leaves get zero
tendencies). `implicit_rhs = 0`. `conserved_totals = (total_momentum, total_angular_momentum)` (6 entries; walls and
gravity break them, so the rows have neither). `max_stable_dt = 0.1 min(pi sqrt(m* / k_eff))` with the linear
`k_n`, or the Hertz `k_eff` at the overlap reached by the largest relative velocity (the contact time formula
of section 8, P09-C07, divided by 20). `dem/cases.py`: `two_sphere_collision`, `sphere_wall_impact`,
`sliding_sphere`, `frictional_cluster(n, key)`, `elastic_box_gas(n, key)`, `DEM_ROWS`.

### 3.12 `dem/cfd_dem/drag.py`, `dem/cfd_dem/voidage.py` (P09-C10, C11)

```python
class AbstractDragLaw(eqx.Module):
    @abc.abstractmethod
    def beta(
        self, slip: Float[Array, "cap 3"], eps: Float[Array, " cap"], d: Float[Array, " cap"]
    ) -> Float[Array, " cap"]: ...

    # force on particle F_p = beta (u_f@p - v_p); beta >= 0


class StokesDrag(AbstractDragLaw): ...  # final: 3 pi mu d


class SchillerNaumann(
    AbstractDragLaw
): ...  # final: 3 pi mu d (1 + c1 Re^c2), Re = rho_f |slip| d / mu; c1, c2 required


class DiFelice(
    AbstractDragLaw
): ...  # final: C_D = (a + b / sqrt(Re))^2 with Re = eps rho_f |slip| d / mu, voidage eps^(-chi), chi = c - e exp(-(f - log10 Re)^2 / 2); a, b, c, e, f required


class ErgunWenYu(
    AbstractDragLaw
): ...  # final: Ergun (eps < eps_switch, constants k1, k2 required) / Wen-Yu (exponent n_wy required), Gidaspow switch


class VoidageStokes(
    AbstractDragLaw
): ...  # final: 3 pi mu d eps^(-n), n required (the Stokes limit of a voidage-corrected law)


class VoidFraction(eqx.Module):  # plain, final; kernel: AbstractDeltaKernel (Phase 05), eps_min: float
    def cells(
        self, particles: ParticleContainer, grid: StaggeredGrid
    ) -> Float[Array, "nx ny nz"]: ...  # 1 - S(V_p) at cell centres
    def faces(self, particles, grid) -> tuple[Float[Array, "..."], ...]: ...  # 1 - S(V_p) at each face set
    def underflow(self, eps_cells) -> Bool[Array, ""]: ...  # any eps < eps_min
```

Every closure coefficient is a required static field with no default: the coefficients are tabulated in the
cited sources (Schiller and Naumann 1933, Di Felice 1994, Ergun 1952, Wen and Yu 1966, the last without a DOI), and this contract states none
of them. Library smoke cases use `StokesDrag` (no coefficient). Tests build the closures from `reference(...)`
(P09-C11) or from test-local constants (unit tests; open question 10). `VoidFraction` uses
Phase 05 `spread` with `values = V_p`, unit marker weights and a `LagrangianBody` wrapping the particle container
(the weights are `active`), so `sum_cells (1 - eps) h^3 = sum_p V_p` (partition of unity) and `eps <= 1` (nonnegative
kernels) hold exactly; `eps > 0` is not guaranteed and `underflow` is OR-ed into a sticky state flag (checked
outside `jit` by `check_void_fraction`, RuntimeError naming the cell). `ErgunWenYu` switches with `jnp.where` on
`eps` (no AD claim across the switch).

### 3.13 `dem/cfd_dem/unresolved.py` (P09-C10, C11)

```python
class CFDDEMState(eqx.Module):   # plain, final
    u: tuple[Float[Array, "..."], Float[Array, "..."], Float[Array, "..."]]   # MAC face velocities
    eps_faces: tuple[...]; eps_cells: Float[Array, "nx ny nz"]                # void fraction of the current positions
    spheres: DEMSpheres; flags: Bool[Array, " 3"]                            # overflow, void underflow, solver failure
class UnresolvedCFDDEM(AbstractModel[CFDDEMState]):   # final
    grid: StaggeredGrid; dem: AbstractDEMModel; drag: AbstractDragLaw; voidage: VoidFraction
    rho_f: float; mu: float; solver: AbstractLinearSolver
    frozen_particles: bool  # static; particles never move (fixed beds)
    two_way: bool           # static; False: the fluid gets no drag source and no particle pressure impulse
    def coupling_forces(self, s, params) -> tuple[Float[Array, "cap 3"], tuple[...]]: ...    # (F_p drag on particles, -S F_p on faces)
    def momentum(self, s) -> Float[Array, " 3"]: ...       # rho_f sum_faces eps_f u h^3 + sum_p m_p v_p
class CFDDEMStepper(AbstractTimeStepper[CFDDEMState, None]):   # final, order 1
```

Modes: `two_way = True` is the coupled step below; `two_way = False` (one-way) drops the fluid's drag source
`-S F_p` and the particles' pressure impulse (the fluid evolves on its own, the particles feel drag from `J u` and
the buoyancy `V_p f_mean`); `frozen_particles = True` skips the particle update (fixed beds, `eps` constant). Both
are static fields, so each mode is its own compiled program; AD is `none` in every mode (section 6).

Model: volume-averaged incompressible flow in the Stokes regime (Anderson and Jackson 1967, "model A" force
partition; Zhou, Kuang, Chu and Yu 2010), fluid convection omitted (`# PHASE2:`, open question 7). One step from
`(u^n, x^n, v^n, eps^n)`:

1. Drag `F_p = beta (J u^n - v^n)` with `J` the Phase 05 `interpolate` per face set; fluid source `f = -S F_p`
   (Phase 05 `spread`, unit marker weights) on the faces.
2. Fluid momentum `rho_f eps^n_f u~ = rho_f eps^n_f u^n + dt (f + mu L u^n + rho_f eps^n_f g + eps^n_f f_mean)` with
   `L` the Phase 05 MAC Laplacian (`cfdlab.incompressible.convection.mac_viscous`) and `f_mean = params["f_mean"]`
   (imposed driving force per unit volume, minus the mean pressure gradient; default 0).
3. Particles (DEM contacts included): `v* = v^n + dt (F_p + F_contact + m g + V_p f_mean) / m`, `x^{n+1} = x^n + dt
   v*` (symplectic Euler; `omega` likewise), then `eps^{n+1}` from `x^{n+1}`.
4. Projection: solve `D(eps^{n+1}_f G phi) = (rho_f / dt) [D(eps^n_f u~) + (eps^{n+1}_c - eps^n_c) / dt]` (MAC `D`, `G`
   of Phase 01 `cfdlab.fd.mac`; operator symmetric negative semi-definite with the constants as null space, solved
   as `-A + c mean` deflation (Phase 05 amendment 12) by the injected CG with `atol > 0`); then
   `u^{n+1} = (eps^n_f u~) / eps^{n+1}_f - dt G phi / rho_f` and `v^{n+1} = v* - dt V_p J(G phi) / m`.

Every exchange is a pair of equal and opposite contributions: drag through `sum S F h^3 = sum F`, the pressure
impulse through `sum_f eps^{n+1}_f G phi h^3 + sum_p V_p J(G phi) = sum_f G phi h^3 = 0` (adjointness of `J` and `S`
at the new positions plus periodic telescoping), the viscous term through `sum_f L u h^3 = 0`. Hence
`momentum(s^{n+1}) - momentum(s^n) = dt (g (rho_f sum eps_f h^3 + sum m_p) + f_mean (sum eps_f h^3 + sum V_p))`
to round-off, and the continuity residual `D(eps^{n+1} u^{n+1}) + (eps^{n+1} - eps^n) / dt` equals the solver
residual times `dt / rho_f` (P09-C10). The right-hand side sums to zero (volume consistency), so the singular
system is consistent. `conserved_totals = momentum` (rows with `g = 0`, `f_mean = 0`). `max_stable_dt =
min(0.25 h^2 rho_f / mu, 0.5 m_p / beta_max, DEM limit)` (explicit viscous, explicit drag relaxation, contacts).
AD: not declared (`none`; open question 5).

### 3.14 `dem/cfd_dem/resolved.py` (P09-C10)

```python
def sphere_markers(
    particles: ParticleContainer, radius, h, capacity: int
) -> LagrangianBody: ...  # equal-area markers on each sphere
def rigid_marker_velocity(body: LagrangianBody, owner: Int[Array, " m"], v, omega, x) -> Float[Array, "m 3"]: ...
def particle_load(
    marker_force: Float[Array, "m 3"], body: LagrangianBody, owner, x, n_particles: int
) -> tuple[Float[Array, "cap 3"], Float[Array, "cap 3"]]:
    ...
    # force -sum_k F_k dV_k and torque -sum_k (X_k - x_p) x F_k dV_k per particle
```

Resolved coupling (Uhlmann 2005) reuses Phase 05 `DirectForcingSSPRK3.marker_force` and the transfer operators:
marker velocities from the rigid-body motion of each sphere, the force on each particle the negative of the
marker forces. Phase 09 ships the operators and their exact balance (the force spread to the fluid plus the particle
load is zero to round-off, torques likewise about each particle centre); a moving-particle resolved simulation and
its settling validation are `# PHASE2:` (open question 8). Limitation (conductor ruling 2026-11-24, reported to the
human at the gate): for P09-C10 resolved CFD-DEM ships its exchange operators only.

## 4. Registry rows and smoke cases

Each family's `cases.py` defines its rows; `registry/entries.py` gets one appended splat line per family
(`*SPH_ROWS,`, `TVF_ROW,`, `ISPH_ROW,`, `*VORTEX_ROWS,`, `*DEM_ROWS,`, `*CFD_DEM_ROWS,`) and its import at the sorted position, each in the
commit that lands the family's final models (section 15). Identity rule `entry.metadata is ModelClass.metadata`
(one class per row, as Phase 07). Every row: `dtypes_verified = {"float64"}`, `gpl_oracles = ()`, `space_order =
None` (meshless; no design order is claimed), objective `mean(|v|^2)` (SPH, DEM), `mean(|x|^2) + 100 mean(Gamma^2)`
(vortex), `mean(|u|^2)` (CFD-DEM) of the final state through `integrate(..., checkpoint_inner=True)`.

| Key | Model | family / equations | time_order | AD modes | Invariants | Smoke case |
| --- | --- | --- | --- | --- | --- | --- |
| `sph.deltawcsph.wendland2.kdk` | `DeltaWCSPH` (alpha 0, nu 0, delta 0.1) | sph / `wcsph2d` | 2 | jvp, vjp_unrolled, vjp_checkpointed | conservation | periodic unit box, 16 x 16 lattice perturbed by `0.1 dx` normal noise (`key(0)`), `h = 1.3 dx`, `c0 = 10`, `rho = 1 + 0.01` noise (`key(0)` split in two: positions, densities), `v = (sin 2 pi y, 0.3 cos 2 pi x) + (0.5, 0.2)`, periodic `CellListSpec(cutoff = 2h, max_per_cell = 16, max_neighbours = 32)`, `eta = 0.01`, `ops_pair = 120`, `PredictorKDK`, `dt = 0.25 h / 13`, 100 steps |
| `sph.wcsph.av.wendland2.kdk` | `WCSPH` (alpha 0.1, nu 0) | sph / `wcsph2d` | 2 | none | conservation | as above |
| `sph.tvf.wendland2.kdk` | `TransportVelocitySPH` (`p_b = rho0 c0^2`, `nu = 0.01`) | sph / `wcsph2d` | 2 | none | conservation | periodic Taylor-Green plus mean flow `(0.5, 0.2)` on a 16 x 16 lattice, unperturbed lattice, `h = 3 dx`, `c0 = 10`, `eta = 0`, `spec = None` (dense pairs, section 3.6), `ops_pair = 160`, `TVFKDK`, `dt = min(0.25 h / (c0 + 1), 0.125 h^2 / nu)`, 20 steps |
| `sph.isph.wendland2.projection` | `ISPH` with `ISPHStepper` | sph / `ins2d` | 1 | none | conservation | periodic Taylor-Green plus mean flow `(0.5, 0.2)` on a 16 x 16 lattice perturbed by `0.1 dx` (`default_rng(0)`), `h = 2 dx`, `nu = 0.01`, `eta = 0`, `CellListSpec(cutoff = 2h, max_per_cell = 32, max_neighbours = 64)`, `dt = 0.01`, 10 steps, `CG(rtol = 1e-10, atol = 1e-10 s_b)` with `s_b = ||V sum_j V_j (|v_j| + |v_i|) . |gradW_ij|||_2 / dt` evaluated on the initial state |
| `vortex.blobs.gaussian.rk4` | `GaussianBlobs` (nu 1e-3, core spreading) | vortex / `euler2d_vorticity` | 4 | jvp, vjp_unrolled, vjp_checkpointed | conservation | 8 x 8 lattice spacing 0.075 from 0.2, `0.01` noise (`key(0)` via NumPy `default_rng(0)`), `Gamma = 0.02 (1 + 0.5 N(0,1))`, `sigma = 0.1` (`sigma2 = 0.01`), `cap = 64`, `FloatRK4`, `dt = 0.01`, 20 steps |
| `vortex.pse.gaussian.rk4` | `PSE` (nu 1e-3, eps 0.15) | vortex / `ns2d_vorticity` | 4 | jvp, vjp_unrolled, vjp_checkpointed | conservation | as above |
| `vortex.vic.m4.rk4` | `VortexInCell` (remesh every step) | vortex / `euler2d_vorticity` | 4 | none | conservation | 16 x 16 periodic grid on the unit square (halo 1), `M4Prime`, the blob lattice above in the first 64 of `cap = 256` slots, `VICRemeshStepper` with `remesh_every = 1`, `dt = 0.01`, 10 steps |
| `dem.linear.kdk` | `LinearDEM` (`LinearSpringDashpot`) | dem / `dem3d` | 2 | none | conservation | 8 spheres `R = 0.1`, `m = 1` (density `1 / (pi 0.2^3 / 6)`), centres `x = 0.5 + 0.35 (x0 - 0.5)` for `x0` in `{0.25, 0.75}^3` (the lattice scaled by 0.35 about the box centre, no position noise), velocity `-4 (x - 0.5) + 0.5 N(0, 1)`, spin `N(0, 1)` per component (`default_rng(1)`, drawn in that order), `cap = 8`, `k_n = 1e3`, `e = 0.5`, `mu = 0.5`, `k_t = 200`, `gamma_t = 2`, `mu_r = 0.1`, no walls, no gravity, `dt = t_c / 40` with the linear `t_c = pi / sqrt(k_n / m* - (eta_n / (2 m*))^2)`, `m* = 0.5`, 100 steps |
| `dem.hertz_mindlin.kdk` | `HertzMindlinDEM` (`HertzMindlin`) | dem / `dem3d` | 2 | none | conservation | as above with `nu_p = 0.3`, `E = 2e3 (1 - nu_p^2)` (so `E* = 1e3`), `alpha_T = 0.3`, `dt = t_c / 40` with the derived Hertz `t_c` (section 8, P09-C07) at `m* = 0.5`, `R* = 0.05` and the largest pair approach speed of the initial state |
| `cfd_dem.unresolved.stokes.peskin4` | `UnresolvedCFDDEM` with `StokesDrag` | cfd_dem / `vans3d` | 1 | none | conservation | 8^3 periodic grid on the unit cube, grid halo 1; with one `default_rng(0)` stream in this order: 16 sphere centres uniform in `[0.1, 0.9]^3`, velocities `0.1 N(0, 1)`, no spin, `d = 0.06`, `rho_p = 2`; per face component two Fourier modes `0.1 a_i sin(2 pi k_i . x + phi_i)` with `a_i ~ N(0, 1)`, integer `k_i` in `{1, 2}^3`, `phi_i ~ U(0, 2 pi)`; `rho_f = 1`, `mu = 0.05`, `StokesDrag(mu = 0.05)`, `VoidFraction(Peskin4, eps_min = 0.05)`, `LinearDEM` with `LinearSpringDashpot(k_n = 1, e = 0.5)`, `mu = 0.5`, `gamma_t = 0`, `mu_r = 0`, `k_t = 0.5`, no walls, `CG(rtol = 1e-10, atol = 1e-10, max_steps = 2000)` (non-throwing; failure goes to the solver flag), `two_way = True`, `dt = max_stable_dt(state0)`, `g = 0`, 10 steps |

Totals and non-vacuity (prototype values, section 10): SPH momentum `(0.500, 0.200)` with drift 5.6e-17 (scale
`sum m |v|` 0.835; prototype with alpha 0.1 and delta 0.1 together, 500 steps); blob totals `(1.22, 0.56, -0.56)` with drifts 0.0, 0.0, 1.1e-16 (core spreading) and PSE
circulation drift 4.4e-16 (`sum |Gamma|` 1.24); DEM cluster `|P| = 1.91`, `|L| = 1.35` with drifts 8.9e-16 and
2.9e-15 (JAX, 100 steps, 33 percent of pair-steps in contact at 400 steps in NumPy, 35 percent of contacts sliding);
TVF momentum drift 1.7e-16 with the row's mean flow (`P = (0.5, 0.2)`, 16 x 16, 12 steps) and 3.9e-17 to 5.5e-17
without it (118 to 470 steps); ISPH (sum-form gradient, perturbed lattice, mean flow, 10 steps) drift 1.1e-16 against `P(0) = (0.501, 0.200)`,
`sum m |v|` 0.934. The VIC row's lattice carries net circulation 1.22 on a periodic domain; `fft_poisson` solves
`-Lap psi = omega - mean(omega)`, so the VIC velocity is that of the particles plus a uniform background vorticity
`-sum Gamma / |Omega|` (documented in the `VortexInCell` docstring; the conserved total `sum Gamma` of the particles
stays 1.22, so the claim is not vacuous, and the background is exactly what a periodic Biot-Savart sum implies). The
VIC and CFD-DEM rows were not prototyped as rows (their exchange identities were, section 10 items 7 and 10) and are
covered by the budget proof (section 14). The AV row claims no AD mode: its Taylor slopes `p1` were 2.30, 1.89,
3.22 at `h0 = 1e-2, 1e-3, 1e-4` (the switch `v_ij . x_ij < 0` flips inside the step range).

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| particles/cell_list.py | particles.container |
| particles/kdk.py | core.interfaces, time._pytree |
| sph/kernels.py | none |
| sph/eos.py, sph/operators.py | sph.kernels, particles.cell_list |
| sph/walls.py | particles.container, sph.eos, sph.operators |
| sph/wcsph.py, sph/delta_sph.py, sph/tvf.py, sph/isph.py | core.interfaces, particles.*, sph.* |
| sph/cases.py | sph.*, particles.*, time.integrate |
| vortex/blobs.py, vortex/pse.py | core.interfaces, particles.container |
| vortex/vic.py | core.interfaces, grids.staggered, ibm.kernels, ibm.transfer, linalg.fft_poisson, vortex.blobs |
| vortex/cases.py | vortex.*, time.explicit (RK4), time.integrate |
| dem/contact.py | particles.container |
| dem/integrators.py, dem/models.py | core.interfaces, dem.contact |
| dem/cases.py | dem.*, time.integrate |
| dem/cfd_dem/drag.py | none |
| dem/cfd_dem/voidage.py | grids.staggered, ibm.kernels, ibm.transfer, particles.container |
| dem/cfd_dem/unresolved.py | core.interfaces, grids.staggered, fd.mac, incompressible.convection, ibm.transfer, dem.*, dem.cfd_dem.* |
| dem/cfd_dem/resolved.py | ibm.transfer, ibm.direct_forcing, particles.container |
| dem/cfd_dem/cases.py | dem.cfd_dem.*, linalg.krylov, time.integrate |
| registry/entries.py | sph.cases, vortex.cases, dem.cases, dem.cfd_dem.cases (plus every other phase's rows) |

No Phase 09 library module imports `cfdlab.registry` or `cfdlab.testing`. Phase 01, 02 and 05 modules are imported
read-only; none is edited. Conductor exports at merge: `cfdlab.particles` gains the cell-list and KDK names,
`cfdlab.sph`, `cfdlab.vortex`, `cfdlab.dem`, `cfdlab.dem.cfd_dem` (every public name of section 3 except `cases`).

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| `sph.deltawcsph.wendland2.kdk`, `vortex.blobs.*`, `vortex.pse.*` | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure `jnp`; neighbour indices are integer gathers (no tangent); kernels `C^1` or smoother | tests/ad/test_particle_ad.py |
| `sph.wcsph.av.*`, `sph.tvf.*`, `sph.isph.*`, VIC, DEM, CFD-DEM rows | not declared | not declared | switches: artificial viscosity sign test, contact onset, Coulomb and rolling caps, Ergun/Wen-Yu switch, VIC stencil index changes; ISPH and CFD-DEM solves not prototyped | `test_undeclared_modes_raise` |
| kernels (`W`, `dWdr`, `grad`), `pair_geometry`, operators of section 3.4, `blob_velocity`, drag laws away from switches, `contact_forces` inside one contact regime | yes | yes | pure `jnp` | `check_grads(order=1, modes=["fwd", "rev"])` in each unit file, at points away from breakpoints (`q` not in `{1, 2}`, `delta > 0`, not at the cap) |
| cell and neighbour lists, `lattice_moments`, event interpolation | not claimed | not claimed | integer outputs or NumPy setup | none |

Registry AD tests (tests/ad/test_particle_ad.py, parametrized over `registry.select(family=f, ad_mode=mode)` for
`f in ("sph", "vortex", "dem", "cfd_dem")`, keys starting with the family prefix) start with `case =
require_ad_mode(entry, mode)` and reach the model only through that case. `J(s0) = case.objective` evaluated on the
state after `integrate(case.model, case.stepper, s0', ...)` with the perturbation applied to the velocity leaf
(SPH) or the blob positions (vortex), direction `jax.random.normal(jax.random.key(0), shape)` for every row:

- `test_jvp_taylor[entry]`: `dJ = jax.jvp(J, (z0,), (dz,))[1]`, `hs = 1e-3 2^-k`, `k = 0..4`,
  `assert_taylor_slopes(hs, r0, r1, scale=|J(z0)|)`, and the start condition `h0 |dJ| / r1(h0) >= 10` asserted per row
  (`assert_positive([h0 |dJ| / r1(h0) - 10], scale=10)`).
- `test_vjp_unrolled_taylor[entry]`: `dJ = vdot(jax.grad(J)(z0), dz)`, same slopes, and
  `assert_roundoff(|jvp - vjp|, scale=|dJ|, n_ops=2 n_steps ops_per_step)`.
- `test_vjp_checkpointed[entry]`: gradients with `checkpoint_inner=True` against `False`:
  `assert_array_roundoff(g_ckpt, g_plain, n_ops=n_steps 4 ops_per_step)`.
- `test_undeclared_modes_raise[entry][mode]` for every mode not declared, `pytest.raises(ValueError, match=mode)`
  around `require_ad_mode(entry, mode)` (including all five modes for the `none` rows except `"none"` itself).

Measured (JAX prototypes of the rows of section 4, raw `lax.scan` of the same step formulas, `jax.random.key(0)`):

| Row | h0 | J0 | p0 | p1 | r1 range | h0 dJ / r1 | jvp vs vjp | ckpt vs plain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delta-WCSPH (alpha 0, delta 0.1) | 1e-3 | 0.830494 | 0.9995 | 1.9960 | 3.65e-7 .. 1.44e-9 | 721 | 3.3e-16 | 6.9e-18 (`max|g|` 0.0120) |
| blobs, core spreading | 1e-3 | 0.534333 | 0.9962 | 2.0003 | 2.20e-6 .. 8.57e-9 | 84.9 | 8.3e-17 | 0.0 |
| PSE | 1e-3 | 0.533893 | 0.9962 | 2.0003 | 2.20e-6 .. 8.58e-9 | 85.3 | 5.6e-17 | 0.0 |
| delta-WCSPH with alpha 0.1 (not declared) | 1e-2 / 1e-3 / 1e-4 | 0.799913 | 1.002 / 1.000 / 1.000 | 2.30 / 1.89 / 3.22 | | 180 / 3499 / 31099 | 5.6e-17 | 5.2e-18 |

The WCSPH prototype used dense all-pairs sums (same pair formulas, no cell list): the neighbour list does not change
the sum (P09-C02 equality), but the implementation's sum order differs, so the worker reproduces the table within
the factor-2 rule. The vortex objective is `mean |x_final|^2 + 100 mean Gamma_final^2`; at `h0 = 1e-1` the blob
ratio is 0.86 (fails the start condition), at `1e-2` 8.4, so `h0 = 1e-3` is fixed for every row.

## 7. Invariants

CATALOG claims: `conservation` on all ten rows (section 4). CATALOG is unchanged; no deferred name is claimed; no
new Protocol is needed. Not claimed, with reason: `translation`, `free_stream`, `rotation_reflection` (the CATALOG
checks roll or average array axes, which are slot indices, not space, for particle states); `steady_state` (no
row has an exact steady state); `dt_independence` (runtime budget, five runs per case; the time orders are gated
directly by P09-C07 and C09); `energy_budget` (the KDK modified energy is not the discrete `E` of the CATALOG
closure); `galilean` (minimum-image periodic SPH is Galilean invariant, but `boost` would need a refinement family
and the SPH rows have no design order); `positivity`, `entropy`, `similarity`, `limits` (no such structure or
deferred).

Properties claimed in docstrings and gated directly (not CATALOG names): kernel normalization, support, symmetry,
lattice consistency (C01); neighbour-list equality with brute force and overflow detection (C02); linear and
angular momentum of central pairwise forces under KDK (C03); exact discrete ISPH projection (C04); circulation and
linear impulse under RK4, uniform pair translation, Kirchhoff rotation, core-spreading and PSE moment identities
(C06); Hertz exponent and the self-similarity of Tsuji damping (C07, C08); Coulomb cap and angular momentum about the
contact point (C09); exact exchange, volume consistency and continuity of the coupled CFD-DEM step (C10).

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions go through `cfdlab.testing.tolerances`;
docstrings name the law or theorem and the reference key. "Ratio" is the measured defect over the tolerance.
Implementations must reproduce the measured magnitudes within a factor of 2 (Phase 02 rule); a change of level,
problem or parameter needs a recorded measurement in docs/decisions/phase09-contract-amendments.md. Prototypes:
NumPy float64 (kernels, DEM, vortex moments, PSE, Morris operator, ISPH) and JAX x64 (SPH dynamics, AD, DEM timing,
CFD-DEM exchange through the repository's `cfdlab.ibm.transfer`), with the formulas of section 3 (section 10).

### P09-C01 tests/unit/sph/test_kernels.py (unit)

- `test_normalization_derived[kernel][d]`: SymPy integrates the shape over `R^d` (`2 int_0^2 w`, `2 pi int_0^2 w q`,
  `4 pi int_0^2 w q^2` per branch) and the test asserts `kernel.sigma() == float(1 / integral)` by
  `assert_roundoff(|sigma - sigma_sym|, scale=sigma_sym, n_ops=4)` (derived exactly: `2/3`, `10/(7 pi)`, `1/pi`,
  `7/(4 pi)`, `21/(16 pi)`). Then the implemented `W` is integrated numerically by Gauss-Legendre with 6 points per
  branch in `r` (exact for the polynomial integrands of degree at most 7): `assert_roundoff(|Q - 1|, scale=sum_q
  w_q |W r^{d-1}| S_d, n_ops=12)`.
- `test_compact_support[kernel][d]`: `W` and `grad` are exactly 0 (`jnp.array_equal`) on `q` in `[2, 3]` (101
  points) and `assert_positive(W(q))` on `q` in `(0, 2)` (201 interior points). Smoothness at the support edge
  (derived from the closed forms): with `q = 2 - s`, `s` in `{0.2, 0.1, 0.05, 0.025}`, `W` and `dWdr` vanish at
  orders 3 and 2 (cubic, `(s)^3 / 4`) and 4 and 3 (Wendland, `5 (s/2)^4` to leading order):
  `assert_convergence_order(hs = s, errs = |W(2 - s)|, expected = 3 or 4, reference_abs = sigma)` and likewise for
  `dWdr`. Measured fits (NumPy, shapes without `sigma`): cubic 3.000 and 2.000; Wendland 3.965 (local 3.94, 3.97,
  3.99) and 2.956 (local 2.92, 2.96, 2.98).
- `test_symmetry[kernel][d]`: `W(x) == W(-x)` and `grad(-x) == -grad(x)` bitwise on 1000 random `x`
  (`default_rng(0)`), `grad(0) == 0`; `dw` against `jax.grad(w)` on `q` in `(0, 2)` minus a `1e-3` neighbourhood of
  the breakpoint `q = 1` (cubic): `assert_roundoff(scale=|dw|, n_ops=8)`.
- `test_lattice_zeroth_moment_order[d]` (lattice consistency, Wendland C2): `lattice_moments` on the square or cubic
  lattice with `h / dx` in `{2, 2.5, 3, 4, 5}`, `hs = dx / h`, error `|m0 - 1|`, `assert_convergence_order(hs, errs,
  expected = d + 3, reference_abs = 1, n_ops_hint = n_points)`. Expected order derived: the lattice sum is a
  Poisson-summation sample of `W^` at `2 pi h k / dx`, and the Fourier transform of the Wendland function
  `psi_{d,k}` decays like `|w|^{-(d + 2k + 1)}` (Wendland 1998, Theorem 2.1 of the cited paper; `k = 1` for C2), so the
  error is `O((dx/h)^{d+3})`. Measured: 2D errors 1.206e-3, 3.987e-4, 1.624e-4, 3.870e-5, 1.267e-5, fit 4.971 (local
  4.96, 4.93, 4.99, 5.00); 3D 5.486e-4, 1.379e-4, 5.159e-5, 8.731e-6, 2.216e-6, fit 5.992 (local 6.19, 5.39, 6.17,
  6.15). Floors (`100 roundoff_atol(n_points, 1)`, 305 and 4139 points) 3.4e-11 and 4.6e-10, at least 4800 times
  below the finest error.
- `test_lattice_first_moment[kernel][d]`: `|m1|` at round-off, `scale = sum dx^d |x_j| W`, `n_ops = n_points`.
  Measured at most 4.7e-17 against scales 0.78 to 1.24 (ratios below 1e-3).
- `test_cubic_partition_of_unity_1d[kappa][offset]`: the 1D cubic spline is the cubic B-spline of knot spacing `h`,
  so for integer `h / dx` the lattice sum is exactly 1 at every offset (derived: each of the `h / dx` cosets of the
  shifts is a B-spline partition of unity). `kappa` in `{1, 2, 3, 4}`, offsets `{0, 0.37 dx}`:
  `assert_roundoff(|m0 - 1|, scale=1, n_ops=n_points)`; measured at most 2.2e-16. Negative control `kappa = 1.5`:
  4.1e-3 (offset 0) and 2.7e-3 (offset 0.37 dx) raise `ToleranceError`.
- Not claimed: convergence of the gradient matrix `mg -> I` at fixed `h / dx` (measured non-monotone: 2D Wendland
  2.8e-5 at `h/dx = 2.5`, 9.2e-5 at 3) and any lattice order of the 2D/3D cubic spline (oscillating, 4.2e-5 to
  3.4e-3).

### P09-C02 tests/unit/particles/test_neighbours.py (unit)

- `test_equals_brute_force[ndim][periodic]` (Hypothesis, `ci` profile, 200 examples per parametrization;
  `particle_configurations(cap=64, ndim)` from `cfdlab.testing.strategies`, box `[0, 1)^d`, cutoff drawn from
  `{0.1, 0.17, 0.25, 0.33}` subject to the 3-cell rule, `max_neighbours = 64`, `max_per_cell = 64`): the sets
  `{(i, j): mask[i, k], idx[i, k] = j}` of `neighbour_list` and `brute_force_neighbours` are equal (Python set
  equality), each row is strictly increasing, inactive slots have empty rows and appear in no row, `overflow` is
  false; periodic and bounded boxes in 1, 2 and 3 dimensions (6 parametrizations).
- `test_symmetric`: `j` in the list of `i` iff `i` in the list of `j`.
- `test_neighbour_overflow`: a configuration whose densest particle has `n` neighbours: `max_neighbours = n` gives
  `overflow == False` and the exact set; `n - 1` gives `overflow == True`, and `check_overflow` raises RuntimeError
  naming `max_neighbours`. `test_cell_overflow`: `max_per_cell = c - 1` for a cell holding `c` particles sets the
  flag (also on `NeighbourList.overflow`); `c` does not.
- `test_cutoff_tie`: a pair at distance exactly `cutoff` along an axis (exactly representable values) is excluded
  by both lists.
- `test_jit_eager_agree`, `test_no_retrace` (`eqx.debug.assert_max_traces(max_traces=1)` over 3 calls),
  `test_unwrapped_positions` (positions shifted by whole periods give the same lists), `test_bounded_outside_raises`.
No tolerance is involved (integer sets).

### P09-C03 tests/invariants/test_conservation.py -k sph (invariants; shared file, appended)

Appended functions, every name containing `sph`, selecting `SPH = tuple(e for e in registry.select(family="sph")
if e.metadata.key.startswith("sph."))` (key-scoped, Phase 03 amendments 16, 17, 19). No existing line of the file
changes.

- `test_sph_linear_momentum_periodic[entry]` (both rows): the smoke state run for 500 steps (5 times the smoke
  length; same `dt`): `assert_roundoff(max_d |P_d(T) - P_d(0)|, scale = max_d max(sum m |v_d|) over both states,
  n_ops = 500 ops_per_step)`. Measured (dense prototype, alpha 0.1, delta 0.1): 5.6e-17 against scale 0.835 and a
  tolerance of order 1e-7 (`ops_per_step` about `60 x 256 x 30`); `P(0) = (0.500, 0.200)`, so the total is not
  vacuous. With the symmetric Morris term (`nu = 0.01`) added: 9.7e-17 (not a row; unit test of `morris_viscosity`).
- `test_sph_angular_momentum_droplet[model]` (`WCSPH` alpha 0.1; `DeltaWCSPH` alpha 0.1, delta 0.1; no walls, not
  periodic): `droplet_state(16, omega=2)` (square patch of side 1 centred at (0.5, 0.5), rigid rotation
  `2 (-(y - 0.5), x - 0.5)` plus `(0.3, 0.1)` plus `0.2` normal noise, `default_rng(0)`), `PredictorKDK`, 500 steps:
  `assert_roundoff(|L(T) - L(0)|, scale = max(sum m |x x v|), n_ops = 500 ops_per_step)` and the same for both
  momentum components. Measured: `L(0) = 0.2295`, drift 0.0 (bitwise), `|dP|` 1.1e-16 (`sum m |v|` 1.03); the drop
  expands freely to `[-0.22, 1.68] x [-0.55, 1.61]`, so the neighbour lists change during the run.
- `test_sph_angular_momentum_negative_control`: the same droplet with Morris viscosity `nu = 0.01` (non-central):
  `pytest.raises(ToleranceError)` around the same assertion. Measured drift 1.74e-2 (relative 7.6e-2), while the
  linear momentum still holds (9.7e-17).
- Hydrostatic tank (conductor ruling OQ2, 2026-11-24). `hydrostatic_tank_state(nx)`: fluid `[0, 1] x [0, H]`,
  `H = 0.5`, `dx = 1/nx`, 3 layers of `DummyWall` particles on the bottom and both sides, `g = (0, -1)`, `h = 1.3 dx`,
  `c0 = 10 sqrt(g H)` (so `Ma = sqrt(g H) / c0 = 0.1`), `DeltaWCSPH` with `alpha = 0.1`, `delta = 0.1`, initial density
  `eos.density(rho0 g (H - y))`, `PredictorKDK`, `dt = 0.25 h / c0`, run to `t = 20 sqrt(H / g)` with `max_i |v_i|`
  recorded at every step. Prototype (JAX, dense pairs, the section 3 formulas; per window of `sqrt(H/g)`):

  | nx | particles | steps | max over windows 1-10 | max over windows 11-20 | overall | p rms error / (rho0 g H), last two windows |
  | --- | --- | --- | --- | --- | --- | --- |
  | 10 | 50 + 90 | 3080 | 1.56e-2 | 5.42e-3 | 1.56e-2 | 0.1327, 0.1367 |
  | 20 | 200 + 168 | 6160 | 1.25e-2 | 6.20e-3 | 1.25e-2 | 0.0710, 0.0762 |
  | 40 | 800 + 318 | 12300 | 2.04e-2 | 3.22e-2 | 3.22e-2 | 0.0355, 0.0485 |
  | 20, Adami wall without its `g` term (negative control) | 368 | 6160 | 6.87e-1 | 6.57e-1 | 6.87e-1 | 0.371, 0.078 |

  The ruling's band form is: `assert_within_band(max_n max_i |v_i| / sqrt(g H), ref = 0, band =
  TANK_BAND_MA_FACTOR x Ma, band_kind = "proposed")` with the named constant `TANK_BAND_MA_FACTOR = 1` (the acoustic
  velocity of an `O(Ma^2)` density error is `c0 Ma^2 = Ma sqrt(g H)`; recorded in docs/decisions/references.md by
  step 0). The prototype meets the band at every level (margins 6.4, 8.0, 3.1) and the negative control fails it
  (6.9 times the band), but it does NOT meet the ruling's "bounded or decaying" condition at `nx = 40`: the maximum
  over the second half (3.22e-2) exceeds the first half's (2.04e-2). As the ruling directs, the band is therefore
  not gated, and the gate is the pressure-convergence form:
- `test_sph_hydrostatic_pressure_order` (`nx = 10, 20` fast, `nx = 40` slow): the root-mean-square deviation of the
  fluid pressure from `rho0 g (H - y)` over the fluid particles, divided by `rho0 g H`, averaged over every step of
  the last two windows (`t in [18, 20] sqrt(H/g)`), `assert_convergence_order(hs = dx, errs, expected = 1,
  reference_abs = 1)`. Expected order 1 (derived: the free surface sits half a spacing above the top particle row
  and the kernel is truncated within `2 h = 2.6 dx` of it, an `O(dx)` layer; the interior hydrostatic gradient is
  reproduced to `O(h^2)`). Measured with two snapshots per level (not every-step averages): 0.135, 0.0736, 0.0420
  (local 0.87, 0.81; fit 0.84, outside the 0.15 slack). Pre-registered spike S-TANK (before step 9, scratch): the
  same three runs with the every-step average the test prescribes, plus the negative control at the same three
  levels; pass condition fixed now, all of: (i) monotone errors and a fit within 0.15 of 1 for the correct wall;
  (ii) the no-`g`-term wall raises `ToleranceError` on the same `assert_convergence_order` over `nx = 10, 20, 40`.
  The missing `g . rho_f x_wf` term is `O(dx)`, so the control might itself converge at order 1; if it does, (ii)
  fails and S-TANK fails (a kind-`other` block, not a pass). No level, averaging window or expected order changes.
  The control was measured at `nx = 20` only, as two snapshots (0.371, 0.078). `gate.py --block` acts on a whole
  criterion: a failed S-TANK blocks all of P09-C03 with kind `other` (its other tests, linear and angular momentum,
  must still pass and are still run). "At rest" is no longer asserted on velocity at any level; the measured `nx =
  40` velocity growth (second-half maximum 3.22e-2 against 2.04e-2 in the first half) is reported to the human
  whatever S-TANK finds.

### P09-C04 tests/verification/sph (verification)

`tests/verification/sph/test_taylor_green_sph.py`:

- `test_morris_decay_rate_order`: periodic unit square, regular lattice `n x n`, `h = 3 dx`, Wendland C2, `rho = 1`,
  `m = dx^2`, `eta = 0`, `nu = 0.01`, Taylor-Green field `u = -cos 2 pi x sin 2 pi y`, `v = sin 2 pi x cos 2 pi y`.
  The semi-discrete decay rate `lambda_h = (sum m v . a_visc) / KE` against the exact `-16 pi^2 nu` (derived from
  `nu Lap u = -8 pi^2 nu u`): `assert_convergence_order(hs = dx, errs = |lambda_h / (-16 pi^2 nu) - 1|, expected = 2,
  reference_abs = 1, n_ops_hint = 2 max_neighbours)` over `n = 32, 64, 128`. Measured: relative errors 4.691e-2,
  1.205e-2, 3.099e-3 (and 1.719e-1 at `n = 16`, local orders 1.87, 1.96, 1.96); fit over the three levels 1.96.
  Floors far below (1e-12 against 3.1e-3). The negative controls are the measured plateaus at fixed `h = 1.3 dx`
  (2.83e-2, 2.66e-2 at `n = 64, 128`) and `h = 2 dx` with `eta = 0.01` (2.04e-2, 1.64e-2): the test asserts that the
  `h = 1.3 dx` sequence fails `assert_convergence_order` (`pytest.raises(ToleranceError)`), which documents why `h =
  3 dx` is fixed. The prototype used the lattice stencil form (rolls of the periodic array), which is the same sum
  as the neighbour-list form on a lattice.
- `test_wcsph_and_isph_share_the_operator`: one `DeltaWCSPH` and one `ISPH` evaluation of the viscous acceleration
  on the `n = 32` lattice agree with `morris_viscosity` at round-off (`scale = sum_j |terms|`, `n_ops = 8
  max_neighbours`).

`tests/verification/sph/test_tvf_taylor_green.py` (conductor ruling OQ3):

- `test_tvf_taylor_green_decay_order` (slow): `TransportVelocitySPH` on the periodic Taylor-Green flow (`U = 1`,
  `nu = 0.01`, `Re = 100`), regular `n x n` lattice, `h = 3 dx`, Wendland C2, `c0 = 10`, `p_b = rho0 c0^2`,
  summation density, the TVF kick-drift-kick, `dt = T / ceil(T / min(0.25 h / (c0 + 1), 0.125 h^2 / nu))`, `T = 0.5`.
  Decay rate `lambda_h` = least-squares slope of `log KE(t)` over `t in [0.05, 0.5]` (every step), error
  `|lambda_h / (-16 pi^2 nu) - 1|`; `assert_convergence_order(hs = 1/n, errs, expected = 2, reference_abs = 1)` over
  `n = 32, 48, 64`, and the linear momentum at round-off at every level (`scale = sum m |v|`). Measured with the
  prototype (JAX, dense pairs, the section 3.6 formulas with the transport increment `dt/2 x background
  acceleration` at the half step): relative errors 8.55e-2, 1.002e-1, 9.32e-2, 2.99e-2, 8.50e-3 for `n = 16, 24, 32,
  48, 64` (momentum drift at most 5.5e-17). These are not monotone and their fit over `n = 32, 48, 64` is 3.46 (local
  2.80, 4.37), so the test as specified FAILS on the prototype. Variants measured: transport increment `dt` instead
  of `dt/2`: 1.03e-1, 1.99e-1, 1.57e-1 (`n = 16, 24, 32`); `c0 = 20`: 2.08e-1, 1.99e-1, 1.27e-1; `p_b = 0` (no
  transport velocity): -6.4e-2, +6.2e-2, +1.05e-1 (tensile-instability regime). The error grows with `c0`, which
  points at the transport-velocity coupling (the `A` term or the time level of `v~`) rather than at the kernel
  smoothing (the operator check above is clean).
- Pre-registered spike S-TVF (before step 10, conductor's debugger, scratch only): re-derive the TVF update from
  Adami, Hu and Adams 2013 (time levels of `v~`, `A` and the background term; initial pressure of the Taylor-Green
  field), then rerun the three levels above. Pass condition, fixed now: monotone errors and a fit within 0.15 of 2
  over `n = 32, 48, 64` at `h = 3 dx`, `c0 = 10`. Up to 3 debug cycles may change `src` (the TVF formulation), never
  the test, the levels, `h / dx`, `c0` or the expected order. If the condition is not met, `gate.py --block 09
  P09-C04 --kind other` blocks the whole criterion (blocks are per criterion) and the human is asked (outside rules 1
  to 3); the operator and ISPH tests of C04 must still pass and are still run.

`tests/verification/sph/test_isph_divergence.py`:

- `test_projection_divergence_below_tolerance[n]` (`n = 16`, `h = 2 dx`; `n = 32` slow): Taylor-Green initial
  field, `nu = 0.01`, `dt = T / ceil(32 nu T / h^2)` with `T = 0.1` (`32 nu T / h^2` = 2.05 and 8.19, so 3 and 9
  steps), `CG(rtol = 1e-10, atol = 1e-10 s_b)` (section 3.7). After every projection, with `r = b - A phi`
  recomputed in the test: the identity `D v = -dt r / V` by `assert_roundoff(max_i |D v_i + dt r_i / V_i|, scale =
  s_D, n_ops = 4 n max_neighbours)`, `s_D` the summed magnitudes `max_i dt ((|A| |phi|)_i + |b_i|) / V_i`; and the
  bound `max_i |D v_i| <= dt max_i |r_i| / min_i V_i`, asserted as `assert_positive([dt max|r| / min V +
  roundoff_atol(4 n max_neighbours, s_D) - max|D v|], scale = s_D)` (the only slack is that round-off allowance;
  no literal factor). Both calls are made through the test-local helper `_assert_divergence_matches_residual(Dv,
  r, V, dt, s_D, n_ops, label)`; P09-C10 defines the same helper for the CFD-DEM continuity residual (section 8,
  P09-C10) because test modules cannot import each other under `--import-mode=importlib`. Measured: `max |D v|`
  1.67e-9 (`n = 16`) and 6.23e-9 (`n = 32`) after projection against 1.60 and 0.780 before; residuals at most
  2.0e-10 and 5.5e-10 against `s_b` 16.2 and 48.6; on the perturbed lattice with the sum-form gradient (the ISPH row)
  `max |D v + dt r / V|` 3.2e-14 against `max |D v|` 3.4e-9.
- `test_projection_idempotent_and_conservative`: projecting `v` twice changes it by at most round-off
  (`scale = max|v|`, `n_ops = n_cg_steps n max_neighbours`), and `sum V v` is unchanged by the projection to
  round-off (sum-form gradient).
- `test_atol_zero_does_not_converge` (documentation of the solver rule): with `atol = 0` the first solve on the
  lattice Taylor-Green field reports `converged = False` (measured: right-hand side 2.1e-16, residual 1.6e-6 after
  the step limit).
- Not claimed: the time-integrated ISPH Taylor-Green energy decay. Measured relative errors at `T = 0.1` (`h = 3 dx`)
  +2.3e-2, -3.1e-2, -2.9e-2, -8.9e-2 for `n = 16, 24, 32, 48`: not monotone (lattice distortion and the
  `dt ~ h^2` step), so no order or band is asserted (open question 3).

### P09-C05 tests/validation/sph/test_dam_break.py (validation, slow)

`dam_break_state(na)`: water column of width `a = 1` and height `2a` (Martin and Moyce's `n^2 = 2` column) in the
corner of a tank `[0, 4a] x [0, 2.5a]` (open top), 3 layers of `DummyWall` particles on the bottom and both sides,
`dx = a / na`, `h = 1.3 dx`, `g = 1`, `c0 = 10 sqrt(2 g a)`, `DeltaWCSPH` with `alpha = 0.1`, `delta = 0.1`,
hydrostatic initial density, `PredictorKDK` with `dt = 0.25 h / c0`. Front position `Z = front_position / a` (the
largest `x` of fluid particles within `2 dx` of the floor, plus `dx / 2`, as `front_position` of section 3.8 defines it) at the dimensionless times
`T = t sqrt(2 g / a)` of the reference table. The test reads `ref = reference("martin_moyce1952")` (a CSV table of
`(T, Z)` pairs and its band; section 11) and asserts, for every tabulated `T` within the simulated range,
`assert_within_band(Z_h(T), ref=Z_ref(T), band=ref.band, label=f"martin_moyce1952:T={T}", band_kind=ref.band_kind)`
with `Z_h(T)` linearly interpolated between the two neighbouring samples (samples every `0.25 sqrt(a / (2g))`).
Resolution `na = 20` (800 fluid particles); `na = 40` is a second parametrization (slow, the gate runs it).
Until `martin_moyce1952` is VERIFIED the test raises `UnverifiedReference` and P09-C05 is reference-blocked
(rule 2, section 17). Prototype measurements (section 10 item 12) record the simulated `Z(T)` and runtime only; no
comparison with experimental values was made in this contract (none is remembered).

### P09-C06 tests/verification/vortex (verification)

`tests/verification/vortex/test_vortex_invariants.py`:

- `test_circulation_and_impulse[entry]` over `registry.select(family="vortex")` (keys starting `vortex.`):
  smoke case run 5 times its length, each entry of `conserved_totals` drifts at round-off,
  `scale = max(sum |Gamma|, sum |Gamma| |x|)` per entry, `n_ops = n_steps ops_per_step`. Measured (blob rows, 20
  RK4 steps): drifts 0.0, 0.0, 1.1e-16 against totals `(1.22, 0.56, -0.56)`, `sum |Gamma| = 1.24`; PSE circulation
  4.4e-16. Negative control: the PSE impulse is not conserved off a symmetric lattice (measured 6.7e-5 and 3.7e-5;
  `pytest.raises(ToleranceError)` on the impulse with the same assertion).
- `test_angular_impulse_rate`: semi-discrete identity `d/dt angular_impulse = 4 nu sum Gamma` for the core-spreading
  model, evaluated from `explicit_rhs` (`sum 2 Gamma x . u + 2 Gamma dsigma2/dt`): `assert_roundoff(|rate - 4 nu
  sum Gamma|, scale = sum 2 |Gamma| |x| |u| + 4 nu sum |Gamma|, n_ops = 20 cap)`.

`tests/verification/vortex/test_pair_speed.py`:

- `test_counter_rotating_pair_translates`: blobs `Gamma = +-1` at `(0.3, +-0.5)` (`d = 1`), `sigma = 0.1`, `RK4`,
  `dt = 0.05`, 200 steps. Derived speed `U = Gamma / (2 pi d) (1 - exp(-d^2 / (2 sigma^2)))` (the velocity each blob
  induces at the other; equal for both, so the motion is uniform translation and RK4 integrates it exactly). Assert
  `assert_array_roundoff(x(T), x(0) + (U T, 0), n_ops = 200 x 4 x 40)`; measured 7.1e-15 after a travel of 1.59
  (`U = 0.159155`), and the opposite direction misses by 3.18 (sign check).
- `test_corotating_pair_rotation_order`: equal blobs `Gamma = 1` at `(+-0.5, 0)`, angular velocity derived
  `Omega = Gamma (1 - exp(-d^2/(2 sigma^2))) / (pi d^2)`, one revolution with `dt = T / N`, `N = 32, 64, 128, 256`:
  `sigma = 0.1`, position error `max |x(T) - x(0)|` after one revolution `T = 2 pi / Omega`, `assert_convergence_order(hs = 1/N,
  expected = 4, reference_abs = 0.5)`. Measured `Omega = 0.318310`, errors 1.574e-4, 9.145e-6, 5.516e-7, 3.386e-8
  (local 4.11, 4.05, 4.03; fit 4.06).

`tests/verification/vortex/test_kirchhoff.py` (reference key `lamb_kirchhoff_ellipse`, derived):

- `test_kirchhoff_rotation_rate_order`: `kirchhoff_ellipse(a = 1, b = 0.5, omega = 1, n_rho)`, `n_rho` in
  `{32, 48, 64, 96}` (4096 to 36864 blobs, `sigma = a / n_rho`), semi-discrete rate `moment_rotation_rate` against
  `Omega = omega a b / (a + b)^2` (derived in the test with SymPy from Lamb's elliptic-vortex solution, section 11):
  `assert_convergence_order(hs = 1 / n_rho, errs = |Omega_h - Omega|, expected = 2, reference_abs = Omega,
  n_ops_hint = 20 n_blobs)`. Measured errors 9.186e-5, 4.328e-5, 2.504e-5, 1.144e-5 (local 1.86, 1.90, 1.93; fit
  1.897; coarser levels 6.87e-4 at 8, 3.02e-4 at 16, 1.54e-4 at 24 are pre-asymptotic, local 1.19, 1.66, 1.79, and
  excluded). The circulation of the discretization equals `pi a b omega` to round-off (asserted). Runtime: the
  `n_rho = 96` velocity evaluation is `1.4e9` pair terms, so the test is slow.

`tests/verification/vortex/test_lamb_oseen.py`:

- `test_core_spreading_lamb_oseen_order` (time-integrated; `h = 0.05` slow): `lamb_oseen_lattice(h, c0 = 1, L =
  3.5)` (`Gamma = 1`, `nu = 1`, `t0 = c0 / (4 nu) = 0.25`), `GaussianBlobs` with core spreading, `RK4` with 10 steps
  from `t0` to `t1 = 1.5 t0`; azimuthal velocity at 32 probe radii `r` in `[0.2, 2]` (angle 0.37) against the exact
  Lamb-Oseen `u_theta = Gamma (1 - exp(-r^2 / (4 nu t1))) / (2 pi r)`. Expected order 2 (derived: the blob sum is the
  Lamb-Oseen vortex of variance `c(t) / 2 + h^2` up to lattice quadrature errors of order `exp(-2 pi^2 sigma^2 /
  h^2)`, and core spreading keeps the offset `h^2`, so the velocity error is `2 h^2 du/dc + O(h^4)`):
  `assert_convergence_order(hs = h, errs = max |u_theta,h - u_theta|, expected = 2, reference_abs = max u_theta =
  0.0829, n_ops_hint = 40 n_blobs)` over `h = 0.2, 0.1, 0.05`. Measured (JAX, the section 3.9 formulas, chunked
  dense sums): errors 2.857e-3, 7.350e-4, 1.851e-4 (local 1.96, 1.99; `h = 0.4` gives 1.026e-2, local 1.84, excluded);
  radial velocity at most 6.4e-9 (axisymmetry kept); `sum Gamma` between `1 - 1.2e-6` and `1 - 6.5e-7` (domain truncation at `L =
  3.5`, which does not change the velocity inside `r = 2` of an axisymmetric field). Floors near 1e-13, four orders
  below the finest error. Runtime: 2, 2, 16 and 719 s per level on the loaded laptop (the `h = 0.05` level, 19881
  blobs, is slow-marked).
- `test_pse_rate_order`: PSE right-hand side on the lattice `h` (`eps = 2h`) for the Lamb-Oseen vorticity
  `omega = exp(-r^2 / c) / (pi c)`, `c = 1`, `nu = 1`, against `nu Lap omega = nu omega (4 r^2 / c^2 - 4 / c)` (derived)
  on `r < 3`: `assert_convergence_order(hs = h, errs = max |rate - exact|, expected = 2, reference_abs = max
  |exact| = 1.2732)`, `h = 0.1, 0.05, 0.025`. Measured 4.897e-2, 1.261e-2, 3.175e-3 (local 1.96, 1.99; with `h = 0.2`
  1.756e-1, local 1.84, excluded); `sum rate h^2` at round-off (at most 9.2e-16, asserted with `scale = sum |rate|
  h^2`). The PSE moment condition `int x_1^2 eta = 2` is derived with SymPy in `test_pse_kernel_moments`.

`tests/verification/vortex/test_vic.py`: `test_remesh_moments` (M4' remeshing conserves `sum Gamma`, the impulse and
the second moments to round-off, scale the summed magnitudes, `n_ops = 16 cap`); the VIC row's circulation is in
`test_circulation_and_impulse`. No VIC accuracy order is claimed in Phase 09 (open question 6).

### P09-C07 tests/verification/dem/test_hertz.py (verification; reference key `johnson1985_hertz`, derived)

Sphere against a `PlaneWall` (so `R* = R`, `m* = m`), `R = 1`, `m = 1`, `E* = 1` (`HertzMindlin` with `alpha_T =
0`, `mu = 0`), contact starting at `t = 0` with `delta = 0`, approach speed `v0 = 1`, `DEMKDK`, `dt = t_c / n`.
Derived in the test (SymPy and mpmath, 30 digits): `k_H = (4/3) E* sqrt(R*)`, energy `m* v^2 / 2 + (2/5) k_H
delta^{5/2} = m* v0^2 / 2`, so `delta_max = (15 m* v0^2 / (16 E* sqrt(R*)))^{2/5}` and `t_c = 2 (delta_max / v0)
int_0^1 (1 - s^{5/2})^{-1/2} ds` (the integral as `Gamma(2/5) Gamma(1/2) / ((5/2) Gamma(9/10))`, checked against
mpmath quadrature). Values for these units, printed by the prototype and recomputed by the test: `delta_max =
0.974515`, `t_c = 2.868266`, integral 1.471638.

- `test_peak_overlap_and_contact_time_order`: `n = 50, 100, 200, 400` steps per contact; `delta_max` from the
  Hermite peak and `t_c` from the Hermite root of the last bracket (section 2.2); `assert_convergence_order(hs =
  1/n, errs = |delta_max,h - delta_max|, expected = 2, reference_abs = delta_max)` and the same for `t_c`. Measured
  (NumPy prototype of the same KDK and law): `delta_max` errors 1.969e-4, 4.767e-5, 1.165e-5, 2.863e-6 (local 2.05,
  2.03, 2.02); `t_c` errors 6.022e-4, 1.492e-4, 3.709e-5, 9.234e-6 (local 2.01, 2.01, 2.01). Floors below 1e-12.
- `test_force_exponent`: `HertzMindlin.force(delta, 0, R*, m*)` at `delta = 1e-3, 1e-2, 1e-1` and at the recorded
  `delta` samples of one simulated contact: the least-squares slope of `log F` on `log delta` is 1.5,
  `assert_roundoff(|p - 1.5|, scale = 1.5, n_ops = 64)` (measured `|p - 1.5| = 1.1e-15` for the law); the linear law
  gives slope 1 (negative control raises).
- `test_two_sphere_collision`: two equal spheres head-on (`R* = R / 2`, `m* = m / 2`, `n = 100, 200, 400`): the
  same order assertions against the derived formulas with the reduced quantities, and the total momentum at
  round-off (`scale = sum m |v|`, `n_ops = n c_contact`).

### P09-C08 tests/invariants/test_dem.py (invariants)

Scoped exception to the `registry.select(...)` parametrize rule for the contact-law tests (they test contact laws,
not rows), recorded in docs/decisions/invariants.md by step 0 (Phase 02 and Phase 03 precedents); the momentum test
parametrizes over `registry.select(family="dem")` (keys starting `dem.`).

- `test_restitution_linear_order`: `LinearSpringDashpot(k_n = 1, e = 0.5)` sphere-wall impact (`m = 1`, `v0 = 1`),
  `eta_n = damping_from_restitution(0.5, 1, 1)`, `dt = t_c,lin / n` with `t_c,lin = pi / sqrt(k/m - (eta/2m)^2)`;
  `e_h = -v_out / v0` at the Hermite root; `assert_convergence_order(hs = 1/n, errs = |e_h - e|, expected = 1,
  reference_abs = e)` over `n = 50, 100, 200, 400`. Measured errors 6.154e-3, 3.271e-3, 1.684e-3, 8.543e-4 (local
  0.91, 0.96, 0.98; fit 0.95). Expected order 1 is derived: the dashpot force jumps from 0 to `eta v0` at the onset
  and from `-eta v_out` to 0 at release, and a force jump inside a step costs `O(dt)` in the impulse (the contact
  time still converges at about 2: 1.77e-4, 5.11e-5, 1.37e-5, 3.52e-6). With the normal force clipped at zero the
  error stalls (0.0640, 0.0573, 0.0540, 0.0522, 0.0512 for `n = 25 .. 400`, decision 5): negative control,
  `pytest.raises(ToleranceError)` on the same assertion with a test-local clipped law.
- `test_tsuji_restitution_velocity_independent`: `HertzMindlin(alpha_T = 0.5)`, impacts at `v0 = 1` and `0.1` with
  `dt = t_c(v0) / n` (the Hertz contact time scales as `v0^{-1/5}`): the discrete runs are exactly self-similar, so
  `assert_roundoff(|e(1) - e(0.1)|, scale = e(1), n_ops = n c_contact)` at `n = 25, 50, 100, 200, 400`. Measured
  differences 1.1e-16, 1.1e-16, 1.0e-15, 1.4e-15, 1.4e-14 with `e` between 0.5433 and 0.5396.
- `test_frictionless_energy_bounded`: `elastic_box_gas(8)`: 8 spheres `R = 0.1`, `m = 1` on the 2 x 2 x 2 lattice
  `{0.25, 0.75}^3` of the unit box perturbed by `0.03` normal noise, normal velocities (`default_rng(0)`), 6
  `PlaneWall`s, `HertzMindlin` `E* = 1e3`, `alpha_T = 0`, `mu = 0`, run to `T = 3` with `dt = t_c / n`, `t_c = 0.2002`
  (the derived contact time at relative speed 3), `E = KE + rotational KE + potential_energy`. (a)
  `assert_convergence_order(hs = 1/n, errs = max_t |E(t) - E(0)|, expected = 2, reference_abs = E(0))` over
  `n = 20, 40, 80, 160`; measured 1.407e-2, 3.180e-3, 7.737e-4, 1.902e-4 (local 2.15, 2.04, 2.02) with `E(0) =
  9.882`. (b) Boundedness: the maximum over the second half of the run does not exceed the maximum over the first
  half: `assert_positive([max_first - max_second + roundoff_atol(n_ops, E(0))], scale = E(0))`; measured second
  halves 1.055e-2, 2.031e-3, 6.452e-4, 1.355e-4 against the first halves above.
- `test_momentum_roundoff[entry]` (both DEM rows): smoke case run 4 times its length:
  `assert_roundoff(max |P(T) - P(0)|, scale = max(sum m |v|), n_ops = n_steps ops_per_step)` and the same for the
  angular momentum `sum m x x v + I omega` (scale `sum (m |x| |v| + I |omega|)`). Measured (JAX, Hertz, 100 steps)
  8.9e-16 (`|P|` 1.91) and 2.9e-15 (`|L|` 1.35); NumPy, 400 steps: 6.7e-16 and 1.4e-14, with 651 pair-contact steps,
  231 of them sliding, kinetic energy 2.015 to 1.084 (friction and damping active, so the totals are not vacuous).
  Rolling resistance was off in the prototype; its torques are equal and opposite by construction, and the rows
  run with `mu_r = 0.1` (risk R5).
- `test_coulomb_limit`: at every step of the frictional cluster and of the sliding sphere, `|F_t| <= mu max(F_n,
  0)`: `assert_positive([mu max(F_n, 0) - |F_t| + roundoff_atol(8, mu |F_n|)], scale = mu max |F_n|)` over all
  contacts, and `|F_t| = mu F_n` at round-off on the contacts flagged `sliding` (`assert_roundoff(scale = mu F_n,
  n_ops = 16)`); the rolling torque obeys `|M_r| <= mu_r R* max(F_n, 0)` likewise.

### P09-C09 tests/verification/dem/test_rolling.py (verification; derived)

`sliding_sphere()`: `R = 0.01`, density 2500 (`m = rho 4 pi R^3 / 3`), `g = 9.81`, `mu = 0.3`, `v0 = 1`, no initial
spin, floor `PlaneWall`, `LinearSpringDashpot(k_n = 1e3 m g / R, e = 1)` started at the equilibrium overlap
`delta_eq = m g / k_n` with zero normal velocity (so `F_n = m g` at every step; measured height drift at most
6.9e-18), `k_t = (2/7) k_n`, `gamma_t = 2 x 0.5 sqrt(k_t (2/7) m)` (half-critical tangential damping),
`dt = 2 pi sqrt(m / k_n) / 50`, run to `3 t*` (2290 steps). Derived in the test (SymPy): with the lever arm `a = R -
delta_eq / 2` and `I = (2/5) m R^2`, the sliding phase has constant `F_t = -mu m g` and slip rate
`-mu g (1 + m a^2 / I)`, so `t* = v0 / (mu g (1 + m a^2 / I))`; `m v a + I omega` is conserved about the contact
point, so the rolling velocity is `v* = v0 / (1 + I / (m a^2))`. Both reduce to `2 v0 / (7 mu g)` and `5 v0 / 7` at
`a = R` (asserted symbolically). With `delta_eq = 1e-3 R` the arm correction is 7.1e-4 relative in `t*` and 2.04e-4 `v0` in
`v*` (2.86e-4 relative to `5 v0 / 7`; measured), far above round-off, so the test uses the exact arm.

- `test_transition_time`: the slip `v_x - a omega_y` on the steps whose friction is capped (`sliding` flag) is
  linear in `t`; its least-squares zero crossing equals `t*`: `assert_roundoff(|t_fit - t*|, scale = t*, n_ops =
  n_steps c_contact)`. Measured relative errors 2.7e-15 (`/50`); the `/100` and `/200` variants 1.2e-13 and 1.5e-13;
  linear-fit residual at most 3.0e-14.
- `test_final_velocity`: `assert_roundoff(|v_x(3 t*) - v*|, scale = v0, n_ops = n_steps c_contact)`; measured
  3.1e-15 (`/50`), 6.6e-14, 8.9e-14.
- `test_contact_angular_momentum`: `m v_x a + I omega_y` drifts at round-off over the whole run (`scale = m v0 a`):
  measured 9.6e-15 relative (`/50`), 1.3e-13 (`/200`). Negative control: without tangential damping the slip
  oscillates after the transition and `v_x(3 t*)` misses `v*` by 5.1e-6, 8.2e-5, 3.4e-4 (`/50`, `/100`, `/200`,
  measured), so `test_final_velocity` raises.
- Rolling resistance is unit-tested only (cap, equal and opposite torques); no rolling-resistance deceleration law
  is claimed (not prototyped).

### P09-C10 tests/invariants/test_cfd_dem.py (invariants)

Scoped exception to the `registry.select(...)` rule for the operator identities (configurations, not rows),
recorded by step 0 as for P09-C08; `test_coupled_momentum[entry]` parametrizes over `registry.select(family=
"cfd_dem")` (keys starting `cfd_dem.`). Configuration `C`: 8^3 periodic `StaggeredGrid` on the unit cube, 40
spheres `d = 0.08` at uniform random positions (`default_rng(0)`), capacity 48, kernels `Peskin4` and `Roma3`.

- `test_volume_consistency[kernel]`: `assert_roundoff(|sum_cells (1 - eps_c) h^3 - sum_p V_p|, scale = sum V_p,
  n_ops = 64 cap)` and the same for each face set. Measured (cell centres, through `cfdlab.ibm.transfer.spread`):
  3.5e-18 (Peskin4) and 6.9e-18 (Roma3) against `sum V_p = 1.0723e-2`.
- `test_void_fraction_bounds[kernel]`: `eps <= 1` exactly (`jnp.all(eps <= 1)`; nonnegative kernels) and
  `assert_positive(eps)` on configuration `C`; measured ranges `[0.9464, 1.0000]` (Peskin4), `[0.9261, 1.0000]`
  (Roma3). `test_void_underflow_flag`: 30 spheres of `d = 0.3` stacked in one cell drive `eps` below `eps_min = 0.05`;
  the flag is set and `check_void_fraction` raises RuntimeError.
- `test_drag_action_reaction[kernel]`: random particle forces `F` (`default_rng(0)` normals): per axis
  `assert_roundoff(|sum_faces S F h^3 - sum_p F_p|, scale = sum_p |F_p|, n_ops = 64 cap)`; measured at most 1.8e-15
  (Peskin4, scale 98.5) and 1.8e-15 (Roma3, scale 72.6).
- `test_pressure_exchange_adjoint[kernel]`: `<J q, V>_particles = <q, S V>_cells` for a random cell field `q`,
  `assert_roundoff(scale = sum_p V_p |J q| + sum_x h^3 |q| |S V|, n_ops = 64 cap)`; measured 2.7e-19 and 1.1e-19
  against products 4.2e-4 and 6.8e-4 (the identity that makes the buoyancy impulse cancel the fluid's
  `(1 - eps) G phi`).
- `test_coupled_momentum[entry]` (the CFD-DEM row, gravity `g = (0, 0, -1)` and `f_mean = (0.3, 0, 0)` added): one
  `CFDDEMStepper` step, `assert_roundoff(max_d |dP_d - dt (g_d (rho_f sum eps_f h^3 + sum m_p) + f_d (sum eps_f h^3
  + sum V_p))|, scale = sum of the magnitudes of every exchanged term (fluid and particle sides of drag, pressure
  impulse, gravity, driving force), n_ops = ops_per_step)`, and with `g = f = 0` the momentum of 10 steps at round-off
  (the generated `conservation` case). Not prototyped as a full step (the three identities above, which are its only
  cancellations, were measured; risk R6).
- `test_continuity_residual[entry]`: after the projection the continuity residual `c = D(eps^{n+1} u^{n+1}) +
  (eps^{n+1}_c - eps^n_c) / dt` equals `-(dt / rho_f) r` with `r` the recomputed residual of the deflated pressure
  system (derived from step 4 of section 3.13); `_assert_divergence_matches_residual(c, r, rho_f, dt, s_c, n_ops,
  label)` (same helper as P09-C04: `assert_roundoff` on the identity and `assert_positive` on the bound with only a
  `roundoff_atol` slack; here the "volume" argument is `rho_f` per cell), and `sum_c (eps^{n+1}_c - eps^n_c) = 0` at
  round-off (solvability, `scale = sum_c |eps^{n+1}_c - eps^n_c| + sum V_p / h^3`). Measured by step 24 and recorded
  in the amendments file before the test is committed (R6, conductor ruling OQ12).
- `test_resolved_exchange`: `sphere_markers` on two spheres, random marker forces: the force spread to the faces
  (`spread` per component) plus `particle_load` force is zero to round-off per axis (`scale = sum_k |F_k| dV_k`), and
  the torque about each particle centre likewise; marker velocities from `rigid_marker_velocity` of a rigid motion
  are interpolated back exactly on markers (definition check).

### P09-C11 tests/validation/cfd_dem (validation)

`tests/validation/cfd_dem/test_settling_and_beds.py`. All three use homogeneous configurations in which the void
fraction is uniform: particles on a lattice of spacing `h / 2` (8 per cell), so the Peskin4 deposit is uniform at
every offset (each of the two cosets per axis is a partition of unity), and every field stays uniform. The
prototype measurements are of the exact 0D reduction of the coupled step on uniform fields (same update formulas,
NumPy), with placeholder closure constants: the claims are fixed-point identities, independent of the constant
values.

- `test_stokes_settling` (derived; no key): one-way coupling (`two_way = False`, fluid at rest, `f_mean = -rho_f g`
  so the particle sees the hydrostatic buoyancy), `StokesDrag`, `rho_p = 2`, `rho_f = 1`, `mu = 0.05`, `d = 0.06`,
  `g = -9.81`, `dt = tau_p / n`, `tau_p = m / (3 pi mu d)`. (a) The discrete solution is `v_n = u_t (1 - (1 - dt /
  tau_p)^n)` with `u_t = (rho_p - rho_f) g d^2 / (18 mu)` (derived): `assert_roundoff(max_n |v_n - discrete|, scale =
  |u_t|, n_ops = 10 n_steps)`; measured 2.8e-17, 6.9e-17, 1.4e-16 for `n = 10, 20, 40` (`u_t = -0.039240`). (b) After
  `60 tau_p`: `|v - u_t| / |u_t|` at round-off; measured 7.1e-16, 1.8e-15, 3.5e-15. (c) Against the continuous
  `u_t (1 - exp(-t / tau_p))`: `assert_convergence_order(expected = 1)`; measured 7.53e-4, 3.69e-4, 1.82e-4 (local
  1.03, 1.02).
- `test_ergun_pressure_drop` (key `ergun1952`): frozen bed (`frozen_particles = True`), `ErgunWenYu` built from
  `k1 = reference("ergun1952.viscous").value`, `k2 = reference("ergun1952.inertial").value` with `eps_switch`
  above the bed's `eps` (Ergun branch), `eps` in `{0.4, 0.6}` (lattice spheres sized to the target `eps`), driving
  force `f_mean` set to the Ergun pressure gradient of the superficial velocity `U = 0.01`, `k1 mu (1 - eps)^2 U /
  (eps^3 d^2) + k2 rho_f (1 - eps) U^2 / (eps^3 d)` computed in the test from the same registry constants; run to
  steady state (3000 steps of `dt = 0.2 eps rho_f / beta_vol`): `assert_roundoff(|eps u - U|, scale = U, n_ops =
  n_steps ops_per_step)`. Measured relative 3.5e-16 at both `eps` (placeholder constants). The content is the
  force partition (model A, superficial against interstitial velocity, `beta` per particle against per volume): a
  wrong factor of `eps` gives an `O(1)` miss.
- `test_hindered_settling_consistency` (consistency test, not the gate value; conductor ruling OQ9): settling
  suspension (`two_way = True`, `f_mean = -rho_mix g`), `VoidageStokes(n_v)` with `n_v = n_RZ - 2`, `n_RZ =
  reference("richardson_zaki1954.n_low_re").value`. Derived (model A, uniform suspension): the particle-fluid slip is
  `eps^{n_v + 1} u_t` and the settling velocity relative to the zero-volume-flux frame `v - j` (`j = eps u + (1 - eps)
  v`) is `eps^{n_v + 2} u_t`. `eps` in `{0.5, 0.7, 0.9}`, run to steady state (20000 steps of `dt = 0.2 min(m / beta,
  eps rho_f / (n beta))`): `assert_roundoff(|(v - j) / u_t - eps^{n_RZ}|, scale = 1, n_ops)`. Measured differences
  1.4e-17, 5.6e-17, 1.1e-16 (placeholder `n_v = 1.3`); total momentum at round-off (at most 3.8e-14).
- `test_richardson_zaki_wen_yu_closure` (the C11 hindered-settling gate; revision 5 after the human ruling on OQ15'
  of 2026-11-25): the same suspension with the low-Reynolds-number Wen-Yu closure `VoidageStokes(a)` (per-particle
  `beta = 3 pi mu d eps^{-a}`), `a` read from the `wen_yu1966` leaf the auditor defines (for example
  `reference("wen_yu1966.<exponent leaf>")`), `eps` in `{0.5, 0.7, 0.9}`, particle Reynolds number 0.047.
  Derived (model A, uniform suspension): `n_eff = a + 2` at every `eps`; the solver reproduces it to round-off
  (placeholder `a`, differences 1.4e-17 to 1.1e-16 in `(v - j) / u_t`). Assertion per `eps`:
  `assert_within_band(n_eff, ref = n_RZ, band = ref.band, label, band_kind = ref.band_kind)` with `ref =
  reference("richardson_zaki1954.n_low_re")` (a published band if the source states one, else a band proposed by
  amendment before any comparison runs). Mutant shifts of `n_eff` (0D, placeholder `n_v = 1.3`; `eps = 0.5, 0.7,
  0.9`): superficial slip -0.59, -0.42, -0.18; no buoyancy -1.00, -1.94, -6.58; model B -1.74, -2.07, -2.59. Whether
  each mutant falls outside the band depends on the band the auditor records (the superficial mutant at `eps = 0.9`
  needs a band below 0.18); this is measured when the keys are VERIFIED and reported, with no band or level change.
  The Ergun-closure form of revision 3 (no separating band) is withdrawn as the gate; `test_ergun_pressure_drop`
  stays.
- Negative controls (test-local mutants of the coupled step, each `pytest.raises(ToleranceError)` around the
  consistency assertions above, measured with the 0D reduction): (a) superficial instead of interstitial slip in the
  drag (`eps u - v`): Ergun misses by +1.50 and +0.667 (relative, `eps = 0.4, 0.6`), hindered settling 0.1523 vs 0.1015,
  0.3577 vs 0.3082, 0.7194 vs 0.7063; (b) model-B partition (fluid feels the full driving force, particle buoyancy from
  `rho_f g` only): Ergun +1.48 and +0.659, settling 0.3384, 0.6435, 0.9275; (c) no particle buoyancy: settling 0.2031,
  0.6164, 1.4126 (`eps = 0.5, 0.7, 0.9`); Stokes settling without buoyancy misses `u_t` by the factor
  `rho_p / (rho_p - rho_f) = 2`.
- Docstrings of `test_ergun_pressure_drop` and both hindered-settling tests state that their consistency assertions
  hold to round-off for any positive constants (the measured identities used placeholder constants), so the keyed
  values enter only through the test's own computation of the expected law; only
  `test_richardson_zaki_wen_yu_closure` compares two reference values with each other.
- The three keyed tests (`test_ergun_pressure_drop`, `test_hindered_settling_consistency`,
  `test_richardson_zaki_wen_yu_closure`) raise `UnverifiedReference` until the keys are VERIFIED (rule 2); the Stokes
  test needs no key.

## 9. Unit tests without a gate criterion (fast tier, coverage, hierarchy)

One unit file per module, mirroring the source path, each with the Phase 07 checklist (hand-computable value,
shapes and dtypes including `vmap`, jit/eager agreement, float32 stays float32, `test_invalid_config_raises[rule]`
per row of section 2.2, `test_int_config_accepted`, `check_grads` where section 6 claims it, no retrace):
tests/unit/particles/test_kdk.py (velocity Verlet equivalence on a harmonic oscillator with position-only force,
bitwise against Phase 02 `VelocityVerlet`; angular momentum of a central-force pair at round-off), tests/unit/sph/
test_eos.py (inverse at round-off), test_operators.py (antisymmetry of every pair term; `gradient_sum` and
`divergence_difference` adjoint at round-off; symmetric Morris term), test_walls.py (dummy-wall pressure of a
hydrostatic column equals `rho g (H - y)` extrapolated to the wall within the kernel-truncation error, asserted only
as exact reproduction of the section 3.5 formula; mirror ghosts mirror positions exactly), test_wcsph.py,
test_tvf.py (TVF linear momentum at round-off, uniform state preserved), test_isph.py; tests/unit/vortex/
test_blobs.py (`blob_velocity` of one blob against the closed form), test_pse.py (kernel moments by SymPy),
test_vic.py (M4' moments 0 to 2 exact, support 4); tests/unit/dem/test_contact.py (law values, `damping_from_
restitution` inverse, lever arms, antisymmetric history, cap), test_integrators.py, test_models.py; tests/unit/dem/
cfd_dem/test_drag.py (each closure at hand-computed points with test constants), test_voidage.py,
test_unresolved.py, test_resolved.py; tests/unit/registry/test_particle_rows.py (counts only
`family in {"sph", "vortex", "dem", "cfd_dem"}` rows: 4, 3, 2, 1; identity rule). The class-hierarchy test picks up
every new abstract and final class unchanged. Runtime rule: 60 s per file, measured by the writing step on its
branch; a file above 60 s marks its heaviest parametrization slow (the level set and assertions do not change) and
records the durations in the amendments file.

## 10. Prototype measurements (design evidence)

Prototypes ran in the worktree's `.scratch/` (deleted before this commit) with the pinned stack (jax 0.12.0.1, NumPy
2.5.5, SciPy 1.18.1, SymPy 1.14.0, x64) on the shared laptop (load above 90 percent from other agents; runtimes are
orders of magnitude only). Findings that fixed the design:

1. Kernels: SymPy normalizations `2/3`, `10/(7 pi)`, `1/pi`, `7/(4 pi)`, `21/(16 pi)`; Wendland lattice zeroth
   moment orders 4.971 (2D) and 5.992 (3D) as derived from the Fourier decay; cubic-spline lattice errors oscillate
   in 2D and 3D, the 1D integer-ratio partition of unity is exact (2.2e-16), `h/dx = 1.5` misses by 4.1e-3.
2. Neighbour lists: not prototyped numerically (the claim is integer equality with brute force, checked by the gate
   test itself).
3. SPH conservation (JAX, dense pairs, 256 particles, 500 KDK steps, 3.0 to 3.4 s each with compile): periodic
   momentum drift 5.6e-17 (`P = (0.500, 0.200)`); droplet angular momentum drift 0.0 and momentum 1.1e-16; the
   symmetric Morris term keeps momentum (9.7e-17) and breaks angular momentum (1.74e-2); the non-symmetric Morris
   variant breaks momentum (1.85e-5).
4. Hertz impact (NumPy KDK with Hermite events): peak overlap and contact time converge at 2.02 to 2.05 local
   order; force exponent 1.5 to 1.1e-15.
5. Restitution: linear law first order (fit 0.95) as derived; a clipped normal force stalls at 0.051; Tsuji damping
   gives velocity-independent restitution to round-off when `dt` scales with `t_c(v0)`.
6. DEM systems: frictional cluster momentum 6.7e-16 to 8.9e-16 and angular momentum 1.4e-14 to 2.9e-15 (NumPy 400
   steps, JAX 100 steps; JAX row 3.2 s first call including compile, 1 ms per 100 steps after); elastic gas energy
   error order 2.04 and no growth; sliding sphere exact to 1.5e-13 with the lever-arm formulas, while the `a = R`
   formulas are off by 7.1e-4 (`t*`, relative) and 2.04e-4 `v0` (`v*`, 2.86e-4 relative).
7. CFD-DEM exchange through the repository's Phase 05 `spread` and `interpolate` on an 8^3 periodic grid (40
   particles): volume consistency 3.5e-18, drag balance at most 1.8e-15 (scale 98.5), adjointness 2.7e-19.
8. Taylor-Green: the Morris decay rate converges at 1.96 only with `h = 3 dx` and `eta = 0`; `h = 1.3 dx` stalls at
   2.7e-2, `h = 2 dx` with `eta = 0.01` at 1.6e-2; time-integrated ISPH errors at `T = 0.1` are not monotone in `n`.
9. ISPH projection (NumPy dense, CG): divergence after projection 1.7e-9 and 6.2e-9 against 1.6 and 0.78 before; with
   `atol = 0` the first solve hit the 20000-step limit with residual 1.6e-6 against a right-hand side of 2.1e-16 and
   the run diverged (two sign defects of the first prototype were also found and fixed before these numbers: the
   viscous step and the projection right-hand side).
10. CFD-DEM 0D reductions (uniform fields): Stokes settling fixed point 7.1e-16 to 3.5e-15 and the discrete
    solution to 1.4e-16; Ergun bed 3.5e-16; hindered settling 1.4e-17 to 1.1e-16 against `eps^{n_v + 2}`.
11. Vortex: counter-rotating pair exact to 7.1e-15; co-rotating pair order 4.06; Kirchhoff rate order 1.90 over
    `n_rho = 32..96` (1.66 to 1.79 local below 32); PSE rate order 1.98; PSE impulse drift 6.7e-5 (not conserved);
    blob and PSE Taylor tests clean at `h0 = 1e-3`.
12. Dam break (JAX, dense pairs, `na = 20`, 1358 particles, 3696 steps to `T = 3`, 198 s on the loaded laptop): `Z`
    = 1.041, 1.131, 1.271, 1.464, 1.688, 1.945, 2.215, 2.500, 2.787, 3.091, 3.408, 3.736 at `T` = 0.25, 0.50, ..., 3.0.
    These are this model's values only; they were not compared with any experimental number. Hydrostatic tank: the
    maxima of section 8 (P09-C03); `alpha = 0.02` lets the `nx = 40` tank's spurious velocity grow to 3.6e-2.
13. Revision 2 prototypes: (a) ISPH with the sum-form gradient on a perturbed lattice with mean flow, 10 steps:
    momentum drift 1.1e-16, `max |D v|` 3.4e-9, identity defect `|D v + dt r / V|` 3.2e-14; (b) TVF Taylor-Green:
    the non-convergent table of P09-C04 (risk R7); (c) multi-blob Lamb-Oseen with core spreading: order 1.97 over
    `h = 0.2, 0.1, 0.05`; (d) the tank over `20 sqrt(H/g)` sampled every step, its no-`g`-term negative control and
    the pressure errors of P09-C03; (e) C11 mutants (superficial slip, model B, no buoyancy) miss by 1.9 to 150
    percent; (f) TVF momentum drift 1.7e-16 with mean flow `(0.5, 0.2)`, 3.9e-17 to 5.5e-17 without.
14. AD: delta-WCSPH without artificial viscosity clean (`p1 = 1.996`, ratio 721); with it the Taylor slopes break
    (2.30, 1.89, 3.22).

## 11. Reference keys

| Key | Criterion | Status now | Route | Plan (step P) |
| --- | --- | --- | --- | --- |
| `johnson1985_hertz` | P09-C07 | UNVERIFIED (seed: "Johnson, Contact Mechanics, CUP 1985", "Hertz contact time and overlap") | rule 1 (derived) | leaf stays a single key; `method = "derived"` |
| `lamb_kirchhoff_ellipse` | P09-C06 | UNVERIFIED (seed: "Lamb, Hydrodynamics", "Kirchhoff ellipse rotation rate (derive and check)") | rule 1 (derived) | `method = "derived"` |
| `martin_moyce1952` | P09-C05 | UNVERIFIED (seed) | rule 2 (tabulated experimental data) | CSV data file or UNVERIFIED and blocked |
| `ergun1952` | P09-C11 | UNVERIFIED (seed: "correlation constants") | rule 2 (tabulated constants) | split into `ergun1952.viscous`, `ergun1952.inertial` |
| `richardson_zaki1954` | P09-C11 | UNVERIFIED (seed: "exponent correlation") | rule 2 (tabulated correlation) | split into `richardson_zaki1954.n_low_re` |
| `wen_yu1966` | P09-C11 (added to `reference_keys` by the human ruling of 2026-11-25 on OQ15', `gate.py --add-key`) | per `gate.py --add-key` | rule 2 (tabulated closure constants) | leaves defined by the auditor from the source (the low-Reynolds-number voidage exponent at least); ADDED_KEYS |

Step P outcome (docs/decisions/phase09-contract-amendments.md item 2): `johnson1985_hertz`, `lamb_kirchhoff_ellipse`,
`ergun1952.viscous`, `ergun1952.inertial` and `martin_moyce1952` VERIFIED; `richardson_zaki1954.n_low_re` UNVERIFIED
(C11 reference-blocked); `wen_yu1966` pending its own step P. The table above is the contract-time state.

Derived keys (human standing rule 1; the tests derive the values and never read the stored number):

- `johnson1985_hertz`: `source` = Hertz 1882, J. reine angew. Math. 92, 156-171 (doi:10.1515/crll.1882.92.156; the
  force-overlap law `F proportional to delta^{3/2}` for spheres; open copy at the Gottingen digitization centre) and
  Johnson 1985, Contact Mechanics (doi:10.1017/CBO9781139171731; impact of elastic spheres, the energy integral for
  `delta_max` and `t_c`); `locator` = the section and equation the auditor reads (the auditor records the exact
  numbers; this contract cites none it has not read); `quote` = the derivation of section 8 (P09-C07) as text
  (energy balance, `delta_max = (15 m* v0^2 / (16 E* sqrt(R*)))^{2/5}`, `t_c = 2 (delta_max / v0) int_0^1 (1 -
  s^{5/2})^{-1/2} ds` in closed Gamma form); `value` = `t_c = 2.868266` for `m* = R* = E* = v0 = 1` (printed by the
  30-digit computation). If neither source can be read, the force law is still derivable from the elastic
  half-space solution only by quoting it, so rule 2 applies: UNVERIFIED, BLOCKERS.md, `gate.py --block 09 P09-C07
  --kind reference`; the test still derives its values and passes.
- `lamb_kirchhoff_ellipse`: `source` = Lamb, Hydrodynamics (the 3rd edition of 1906 is openly readable on
  archive.org, identifier `hydrodynamics00lambuoft`; the article on Kirchhoff's elliptic vortex), `locator` = the
  article number and equation the auditor reads; `quote` = the SymPy derivation of `Omega = omega a b / (a + b)^2`
  from the stream function of a uniform elliptic patch (the test's derivation); `value` = 2/9 (`a = 1, b = 0.5,
  omega = 1`).

Tabulated keys (rule 2): the auditor tries open primary sources in this order and records what was tried in
`notes`.

- `martin_moyce1952`: Martin and Moyce 1952, Phil. Trans. R. Soc. A 244, 312-324 ("Part IV. An experimental study
  of the collapse of liquid columns on a rigid horizontal plane", doi:10.1098/rsta.1952.0006, Crossref title and
  authors checked). The Royal Society site answered HTTP 403 to a scripted request (2026-11-24); the auditor tries the
  publisher page interactively (the journal's historical archive) and JSTOR's free early content. If a table of front
  positions for the `n^2 = 2` column is readable: `data = "data/martin_moyce1952.csv"` (columns `T, Z`, provenance
  header, sha256 in the entry), `band` and `band_kind`: the source's stated scatter is `"published"`; if it states
  none, the conductor proposes a band in docs/decisions/phase09-contract-amendments.md before any comparison runs
  (`band_kind = "proposed"`, Phase 06 amendment 10 precedent). Figure-only data are not digitized by the auditor
  (that would be a secondary reading); the key then stays UNVERIFIED.
- `ergun1952`: Ergun 1952, Chem. Eng. Prog. 48 (2), 89-94 (no DOI found; not openly readable as far as known). If
  unreadable: UNVERIFIED, P09-C11 reference-blocked. Secondary textbook reprints do not verify (provenance rule).
- `richardson_zaki1954`: Richardson and Zaki 1954, Trans. Inst. Chem. Eng. 32, 35-53, reprinted in Chem. Eng. Res.
  Des. 75 (1997) S82-S100 (doi:10.1016/S0263-8762(97)80006-8, Crossref "Sedimentation and fluidisation: Part I",
  Richardson and Zaki). The reprint is the authors' text; if readable, `n_low_re` with its stated Reynolds-number
  range as `notes` and the band the source gives (or a proposed band by amendment).

- `wen_yu1966` (revision 5, human ruling 2026-11-25): Wen and Yu 1966, Chem. Eng. Prog. Symp. Ser. 62 (no DOI
  found). The auditor defines the leaves from the text it reads (the voidage exponent of the drag at low Reynolds
  number is the one P09-C11 needs; this contract states no value), records them in ADDED_KEYS, and if the source
  cannot be read the key stays UNVERIFIED and C11 is reference-blocked under rule 2 (it is now one of C11's keys).

Seed-test bookkeeping in the step P commit (tests/harness/test_provenance.py): `VERIFIED_KEYS` gains
`"johnson1985_hertz": "derived"`, `"lamb_kirchhoff_ellipse": "derived"` and each tabulated leaf that is verified with
`"tabulated"`; `ADDED_KEYS` gains `ergun1952.viscous`, `ergun1952.inertial`, `richardson_zaki1954.n_low_re`;
`SPLIT_KEYS` gains `ergun1952`, `richardson_zaki1954` (the split happens even if the leaves stay UNVERIFIED, so the
leaf set matches exactly). `phase_gates.json` keeps the key names `ergun1952` and `richardson_zaki1954`, which count
as VERIFIED only when every leaf is (gate.py split-key rule). Step P runs serially with any other phase's step P and
runs `uv run pytest tests/harness/test_provenance.py tests/harness/test_guard_selftest.py tests/harness/
test_gate_script.py -q` and `uv run python scripts/guard_tests.py` before committing.

No other key: every other expected value is derived inside its test (kernel normalizations and lattice orders,
Taylor-Green decay rate, ISPH divergence bound, pair speeds, PSE and core-spreading identities, restitution, Tsuji
self-similarity, Coulomb cap, rolling transition, Stokes settling, the exchange identities).

## 12. Algorithm references (DOIs checked 2026-11-24)

Each DOI below returned `responseCode 1` from `https://doi.org/api/handles/<doi>`, and its Crossref record shows the
cited title and authors (four DOIs from memory resolved to other works and were replaced by Crossref bibliographic
search: Leonard 1980, Degond and Mas-Gallic 1989, Greengard 1985, Christiansen 1973; Anderson and Jackson 1967
likewise):

- SPH: Monaghan 1992 (doi:10.1146/annurev.aa.30.090192.002551); Monaghan 2005 (doi:10.1088/0034-4885/68/8/R01);
  Monaghan 1994, free surface and Tait (doi:10.1006/jcph.1994.1034); Morris, Fox and Zhu 1997
  (doi:10.1006/jcph.1997.5776); Adami, Hu and Adams 2012, wall boundary (doi:10.1016/j.jcp.2012.05.005); Adami, Hu
  and Adams 2013, transport velocity (doi:10.1016/j.jcp.2013.01.043); Molteni and Colagrossi 2009
  (doi:10.1016/j.cpc.2008.12.004); Antuono, Colagrossi, Marrone and Molteni 2010 (doi:10.1016/j.cpc.2009.11.002);
  Cummins and Rudman 1999 (doi:10.1006/jcph.1999.6246); Shao and Lo 2003 (doi:10.1016/S0309-1708(03)00030-7);
  Dehnen and Aly 2012, Wendland kernels in SPH (doi:10.1111/j.1365-2966.2012.21439.x).
- Kernels: Wendland 1995 (doi:10.1007/BF02123482); Wendland 1998, Fourier decay (doi:10.1006/jath.1997.3137).
- Neighbour lists and integrators: Verlet 1967 (doi:10.1103/PhysRev.159.98); Phase 02 references for velocity
  Verlet (Swope et al. 1982, Hairer, Lubich and Wanner 2006).
- Vortex methods: Leonard 1980 (doi:10.1016/0021-9991(80)90040-6); Degond and Mas-Gallic 1989, Part 1
  (doi:10.2307/2008716); Greengard 1985, core spreading (doi:10.1016/0021-9991(85)90091-9); Christiansen 1973, VIC
  (doi:10.1016/0021-9991(73)90042-9); Cottet and Koumoutsakos 2000 (doi:10.1017/CBO9780511526442); Koumoutsakos and
  Leonard 1995 (doi:10.1017/S0022112095002059); Lamb, Hydrodynamics (no DOI; archive.org copy above).
- DEM: Cundall and Strack 1979 (doi:10.1680/geot.1979.29.1.47); Hertz 1882 (doi:10.1515/crll.1882.92.156); Mindlin
  1949 (doi:10.1115/1.4009973); Johnson 1985 (doi:10.1017/CBO9781139171731); Tsuji, Tanaka and Ishida 1992
  (doi:10.1016/0032-5910(92)88030-L); Ai, Chen, Rotter and Ooi 2011 (doi:10.1016/j.powtec.2010.09.030); Luding 2008
  (doi:10.1007/s10035-008-0099-x).
- CFD-DEM: Anderson and Jackson 1967 (doi:10.1021/i160024a007); Zhou, Kuang, Chu and Yu 2010
  (doi:10.1017/S002211201000306X); Di Felice 1994 (doi:10.1016/0301-9322(94)90011-6); Richardson and Zaki 1954/1997
  (doi:10.1016/S0263-8762(97)80006-8); Kloss, Goniva, Hager, Amberger and Pirker 2012 (doi:10.1504/pcfd.2012.047457,
  background, GPL code not read); Ergun 1952, Schiller and Naumann 1933, Wen and Yu 1966 (no DOI).
- Reused: Peskin 2002 (doi:10.1017/S0962492902000077), Uhlmann 2005 (doi:10.1016/j.jcp.2005.03.017), Shu and Osher
  1988 (doi:10.1016/0021-9991(88)90177-5), Higham 2002 (Phase 07 list).

GPL: no code from LIGGGHTS, CFDEMcoupling, DualSPHysics (LGPL), SPHinXsys, PySPH (BSD, not read either), JAX-MD or
any other particle code was read or copied; algorithms are implemented from the papers above. No external oracle
(`gpl_oracles = ()` on every row).

## 13. Interface proposals and dependencies

Core interfaces: none. Fits as they are: `ParticleContainer` (Phase 01) is held by every particle state;
`PredictorKDK`, `DEMKDK`, `ISPHStepper`, `CFDDEMStepper` implement `AbstractTimeStepper`; every model implements
`AbstractModel`; `M4Prime` implements Phase 05 `AbstractDeltaKernel` (so `cfdlab.ibm.transfer` is reused unchanged);
the CG solves use Phase 02 `CG` through `AbstractLinearSolver`. New abstract classes live in their packages:
`AbstractSPHKernel`, `AbstractSPHWall`, `AbstractSPHModel`, `AbstractNormalLaw`, `AbstractDragLaw`. The structural
`KDKModel` Protocol lives in `cfdlab.particles.kdk` (not `cfdlab.testing`). Dependencies: none added (SymPy and
mpmath are locked; no neighbour-search or SPH library).

## 14. Generated-invariants budget (IC-1 runner, pre-registered fallback)

The ten rows add ten generated `conservation` cases to tests/invariants/test_generated_invariants.py. Rules
(docs/decisions/invariants.md, 2026-11-23): each case at most 10 s including compile, and this phase's rows add at
most 15 s to the file, both measured on an idle machine against a same-session baseline. Every case runs through the
compiled runner of Phase 04 IC-1 (`run_case` is `eqx.filter_jit(_run_body)` over model, stepper, state and params;
`dt` and `n_steps` static), so each case pays exactly one compile of its model structure. Particle states are
static-shaped (fixed `cap`, `max_neighbours`, dense DEM history), so no retrace occurs inside a case.

Measured (prototypes, loaded laptop, compile included, one call each): delta-WCSPH-like 256-particle dense step,
500 steps, 3.0 to 3.4 s; blob row, 20 RK4 steps, 1.9 to 3.7 s (PSE 1.4 s); DEM cluster, 100 steps, 3.2 s (1 ms
after compile). TVF 16 x 16 dense, 118 steps, 1 s; ISPH 16 x 16 NumPy dense CG, 10 steps, under 1 s (no JAX compile measured).
VIC and CFD-DEM rows were not measured (no prototype of their full step). The rows use 100 SPH
steps and neighbour lists instead of dense sums, which changes the program, so these numbers are orders of magnitude
only. Estimate under load: about 3 s per case, 30 s for ten, which exceeds +15 s; idle runs have been 1.5 to 2
times faster in Phases 03, 05 and 07 (15 to 20 s), so the bound is at risk.

Budget proof (build step B, before the first row lands): the worker builds throwaway versions of the ten smoke
programs from the section 3 formulas in `.scratch/` (not committed) and measures each case cold, idle, against a
same-session baseline of the file on main. Each family's row step re-measures its own cases and the cumulative
delta; a case above 10 s or a cumulative delta above 15 s stops the step before committing.

Step B outcome (scratchpad `p9b_stepb`, loaded machine, informational): the ten new cases took about 20 s cold
(separate processes) and 16 s in one process, above the +15 s allowance, so the fallback below applies at the
final idle re-time window before the gate (steps 1, then 2 in order, only as far as needed). Step B also found the
seven contract defects closed by revision 5 (sections 3.2, 3.6, 3.7, 3.9, 4).

Pre-registered fallback (applied in this order, each only as far as needed, with a verifier-reviewed amendment):

1. Halve the smoke length of every row (SPH 100 to 50 steps, TVF 20 to 10, ISPH 10 to 5, blobs and PSE 20 to 10,
   VIC 10 to 5, DEM 100 to 50, CFD-DEM 10 to 5) with the same claims. Compile dominates most cases, so the saving is
   largest for the rows whose run time is a visible part of the case (CFD-DEM, VIC, ISPH with their per-step solves).
2. Drop the generated `conservation` claim of rows whose conservation is also gated by a direct test of this
   phase, in this order: `vortex.vic.m4.rk4` (direct: P09-C06 `test_circulation_and_impulse`),
   `sph.wcsph.av.wendland2.kdk` (P09-C03), `dem.linear.kdk` (P09-C08), `vortex.pse.gaussian.rk4` (P09-C06),
   `cfd_dem.unresolved.stokes.peskin4` (P09-C10 `test_coupled_momentum`), `sph.isph.wendland2.projection` (P09-C04
   `test_projection_idempotent_and_conservative`), `sph.tvf.wendland2.kdk` (tests/unit/sph/test_tvf.py momentum test
   and P09-C04 `test_tvf_taylor_green_decay_order`, which also asserts the momentum).
3. Rows that keep their generated claims in every case: `sph.deltawcsph.wendland2.kdk`,
   `vortex.blobs.gaussian.rk4`, `dem.hertz_mindlin.kdk` (one per family whose AD claims or contact law are the
   phase's headline).

A row without a CATALOG claim keeps `invariants = frozenset()`, stays registered (AD tests and smoke case), and the
direct gate test still covers its conservation; no assertion changes.

## 15. Merge coordination for shared files

| Shared file | Phase 09 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | six appended lines `*SPH_ROWS,`, `TVF_ROW,`, `ISPH_ROW,`, `*VORTEX_ROWS,`, `*DEM_ROWS,`, `*CFD_DEM_ROWS,` and their imports at sorted positions, one per row step (6, 7, 8, 14, 17, 22) | multi-writer, append-only (docs/decisions/interfaces.md ruling); keys `sph.*`, `vortex.*`, `dem.*`, `cfd_dem.*` are disjoint from every other family; the conductor merges serially and runs the fast tier after each merge |
| tests/invariants/test_conservation.py | appended functions whose names contain `sph`, key-scoped selection `sph.` | append-only; no existing line edited (Phase 03 and 04 sections untouched) |
| tests/invariants/test_generated_invariants.py | none (picks up the new cases) | budget and fallback of section 14 |
| tests/unit/registry/test_particle_rows.py | created by the first family row step, extended by later ones (counts only its family's rows) | Phase 09 writers serialized by the build order (one row step per wave) |
| tests/ad/test_particle_ad.py | created by step 30 | Phase 09 single writer; Phase 03 `test_taylor.py` and Phase 07 `test_dg_ad.py` select their own keys only |
| src/cfdlab/references/registry.toml, src/cfdlab/references/data/, tests/harness/test_provenance.py | step P: the section 11 key set (two derived keys, the `ergun1952` and `richardson_zaki1954` splits, no added key), the CSV if readable, seed-test sets in the same commit | step Ps of different phases run one after another under the conductor |
| docs/decisions/index.md | `phase09-contract-amendments` appended to the toctree (step 0) | append-only |
| docs/decisions/invariants.md | one appended entry "Phase 09 particle claims" (step 0): the claim set of section 4, the scoped exceptions (tests/invariants/test_dem.py contact-law tests, test_cfd_dem.py operator identities, test_conservation.py SPH droplet and tank), the budget fallback of section 14 | append-only, dated heading |
| docs/decisions/references.md | one appended entry (step 0) recording `TANK_BAND_MA_FACTOR = 1` and its weakly compressible justification as a proposed band (diagnostic only after ruling OQ2, section 8 P09-C03), and the S-TVF and S-TANK pass conditions | append-only; tolerances.py is not changed |
| src/cfdlab/particles/ | new cell_list.py, kdk.py; container.py untouched | exports by the conductor in `particles/__init__.py` |
| src/cfdlab/ibm/, src/cfdlab/fd/, src/cfdlab/incompressible/, src/cfdlab/linalg/, src/cfdlab/time/ | none (imported read-only) | Phases 01, 02, 05 own them |
| src/cfdlab/testing/ (invariants.py, strategies.py, fixtures.py), tests/unit/testing/ | none | CATALOG unchanged; `particle_configurations` reused as is |
| NOTICE, docs/api/index.md, package `__init__` files, PROGRESS.md | references and exports returned by workers | conductor only |
| pyproject.toml, uv.lock, scripts/vast/queue.txt | none | no dependency, no gpu criterion |

## 16. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `09/<module>: ...`. Tests are written first and seen to fail for the right
reason. Steps run in parallel worktrees from main, at most 3 at a time; within a wave no two steps edit the same file.
A final model and its registry row land in the same commit (steps 6, 7, 8, 14, 17, 22).

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: stub docs/decisions/phase09-contract-amendments.md (title only) and its toctree line in docs/decisions/index.md; the docs/decisions/invariants.md and references.md entries (section 15). Check `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: section 11 (derived `johnson1985_hertz`, `lamb_kirchhoff_ellipse`; splits `ergun1952` into `.viscous`, `.inertial` and `richardson_zaki1954` into `.n_low_re`; the `martin_moyce1952` attempt; no other key), seed-test sets | contract OK; no other step P running |
| B | budget proof (section 14), scratch only, no commit; result recorded in the amendments file by the conductor | 2, 4, 16 merged |
| 1 | particles/cell_list.py, tests/unit/particles/test_neighbours.py (P09-C02) | none |
| 2 | particles/kdk.py, tests/unit/particles/test_kdk.py | none |
| 3 | sph/kernels.py, tests/unit/sph/test_kernels.py (P09-C01) | none |
| 4 | sph/eos.py, sph/operators.py, test_eos.py, test_operators.py | 1, 3 |
| 5 | sph/walls.py, test_walls.py | 4 |
| 6 | one commit: sph/wcsph.py, sph/delta_sph.py, sph/cases.py, `*SPH_ROWS,` in registry/entries.py, test_wcsph.py, tests/unit/registry/test_particle_rows.py (created; SPH part); measures its generated cases (section 14) | 2, 5, B |
| 7 | one commit: sph/tvf.py, `TVF_ROW,` in registry/entries.py, test_tvf.py, test_particle_rows.py TVF part; measures its case | 4, 6 merged |
| 8 | one commit: sph/isph.py, `ISPH_ROW,` in registry/entries.py, test_isph.py, test_particle_rows.py ISPH part; measures its case | 2, 4, 7 merged |
| ST | spike S-TANK (section 8, P09-C03), scratch, conductor's debugger; outcome recorded in the amendments file | 6 merged |
| S | spike S-TVF (section 8, P09-C04), scratch, conductor's debugger; outcome recorded in the amendments file | 7 merged |
| 9 | tests/invariants/test_conservation.py SPH functions (P09-C03) | 6, ST |
| 10 | tests/verification/sph/test_taylor_green_sph.py, test_tvf_taylor_green.py, test_isph_divergence.py (P09-C04) | 6, 7, 8, S |
| 11 | tests/validation/sph/test_dam_break.py (P09-C05) | 6 |
| 14 | one commit (the vortex models land with their rows; former steps 12 and 13 merged): vortex/blobs.py, vortex/pse.py, vortex/vic.py (`M4Prime`, `VortexInCell`, `remesh`), vortex/cases.py, `*VORTEX_ROWS,`, test_blobs.py, test_pse.py, test_vic.py, test_particle_rows.py vortex part; measures its cases | B, 8 merged |
| 15 | tests/verification/vortex/* (P09-C06) | 14 |
| 16 | dem/contact.py, tests/unit/dem/test_contact.py | none |
| 17 | one commit: dem/integrators.py, dem/models.py, dem/cases.py, `*DEM_ROWS,`, test_integrators.py, test_models.py, test_particle_rows.py DEM part; measures its cases | 16, B, 14 merged |
| 18 | tests/verification/dem/test_hertz.py (P09-C07) | 17 |
| 19 | tests/invariants/test_dem.py (P09-C08) | 17 |
| 20 | tests/verification/dem/test_rolling.py (P09-C09) | 17 |
| 21 | dem/cfd_dem/drag.py, dem/cfd_dem/voidage.py, test_drag.py, test_voidage.py | none |
| 22 | one commit: dem/cfd_dem/unresolved.py, dem/cfd_dem/cases.py, `*CFD_DEM_ROWS,`, test_unresolved.py, test_particle_rows.py CFD-DEM part; measures its cases | 17, 21, B |
| 23 | dem/cfd_dem/resolved.py, test_resolved.py | none |
| 24 | tests/invariants/test_cfd_dem.py (P09-C10) | 22, 23 |
| 25 | tests/validation/cfd_dem/test_settling_and_beds.py (P09-C11) | 22 |
| 26 | tests/ad/test_particle_ad.py | 6, 14 |

Waves (at most 3 workers, every dependency in an earlier wave, `registry/entries.py` and test_particle_rows.py
edited by at most one step per wave): A = {1, 3, 16}; B = {2, 4, 21}; C = {5, 23}, then step B (budget proof, the
conductor's worker, alone); D = {6}; E = {7, ST, 11}; F = {8, S, 9}; G = {14, 10}; H = {17, 15}; I = {22, 18, 19};
J = {20, 24, 25}; K = {26}. The six row commits (6, 7, 8, 14, 17, 22) fall in six different waves. Step 0 precedes wave A; step P runs beside the waves and gates nothing (every keyed test derives its
values or raises `UnverifiedReference`; the block route of section 11 applies to the unverifiable keys). Then the
reviewer pass, `gate.py --check 09`, the verifier.

## 17. How the phase closes

- `gate.py --check 09` must show C01 to C04 and C06 to C10 passing on CPU, and C05 and C11 passing or
  reference-blocked. Slow-marked tests (C03 `nx = 40` tank, C04 `n = 32` ISPH, C05, C06 Kirchhoff, C11 none) run in
  the gate because `gate.py --check` applies no marker filter.
- Expected keys: `johnson1985_hertz` and `lamb_kirchhoff_ellipse` VERIFIED by derivation at step P (C06, C07
  `passed`); `martin_moyce1952` (C05), `ergun1952` and `richardson_zaki1954` (C11) likely stay UNVERIFIED (closed or
  scripted-access-refused primary sources): each blocked with `gate.py --block 09 CID --kind reference` and a
  BLOCKERS.md entry naming the library read needed. `gate.py --mark 09` then gives `passed_with_blocks`, green for
  dependants under human standing rule 3. C05 and C11 tests stay in the gate: they fail only through
  `UnverifiedReference` while blocked (the C11 Stokes test needs no key and must pass).
- P09-C11 after the human ruling on OQ15' (2026-11-25). `test_stokes_settling` and the mutant negative controls run
  and must pass. The keyed tests (`test_ergun_pressure_drop`, `test_hindered_settling_consistency`,
  `test_richardson_zaki_wen_yu_closure`) raise `UnverifiedReference` while any of their keys is UNVERIFIED
  (`richardson_zaki1954.n_low_re` is UNVERIFIED after step P; `wen_yu1966` is audited by a later step P): C11 is then
  reference-blocked (`gate.py --block 09 P09-C11 --kind reference`, BLOCKERS.md; every unverified key is one of C11's
  `reference_keys`), and the phase can close `passed_with_blocks`. Once all keys are VERIFIED the Wen-Yu comparison
  runs against the Richardson-Zaki band; a failure is a failing criterion (kind `other`), reported with the mutant
  separation, never a band change. The revision 4 "OQ15' pending" route is withdrawn.
- A kind-`other` block (a failed S-TANK blocks all of P09-C03; a failed S-TVF all of P09-C04) leaves Phase 09 not
  done: `gate.py --mark 09` refuses it, so the phase is neither `passed` nor `passed_with_blocks` (gates.md rule 3)
  until the human rules. Reported to the human at the gate in every case: the `nx = 40` tank velocity growth
  (3.22e-2 against 2.04e-2), the spike outcomes, the Wen-Yu comparison outcome, and the resolved CFD-DEM limitation.
- No gpu, openfoam or other pending criterion; nothing is queued.

### 17.1 Conductor rulings of contract review 1 (recorded as "conductor ruling 2026-11-24")

- OQ2, hydrostatic tank (conductor ruling 2026-11-24): a band chosen after measurement is not acceptable. Gated as
  a proposed band only with a scale tied to the model (`Ma = sqrt(g H) / c0`, the band `TANK_BAND_MA_FACTOR x Ma`
  justified from the weakly compressible error), `max |v|` sampled at every step, a long run to `20 sqrt(H / g)`, a
  negative control that must fail the band, and a pressure-convergence assertion (section 8, P09-C03). Outcome:
  the band and the negative control behave as required, the `nx = 40` run is not bounded or decaying, so the gate
  is the pressure-convergence form, conditional on spike S-TANK.
- OQ3, Taylor-Green (conductor ruling 2026-11-24): a time-integrated TVF Taylor-Green run with the decay-rate error
  against the exact rate over at least 3 levels and an order, in addition to the operator check (section 8,
  P09-C04). Outcome: the prototype did not converge (fit 3.46); the test is kept with spike S-TVF and a fixed pass
  condition, else all of P09-C04 is blocked with kind `other` (blocks are per criterion) and reported.
- OQ9, Richardson-Zaki (conductor ruling 2026-11-24, revised in review 2): the circular check stays as a consistency
  test only; the C11 hindered-settling gate uses an independent closure built only from P09-C11's listed keys (the
  Ergun branch with `ergun1952.viscous`, `ergun1952.inertial`) against `reference("richardson_zaki1954.n_low_re")`
  within a proposed band derived before measuring. No `wen_yu1966` key, literal or library default is used. Outcome:
  no defensible pre-derived band separates it from the negative controls (section 8, P09-C11), so open question 15'
  went to the human. Human ruling 2026-11-25 (OQ15' option (a)): `wen_yu1966` added to P09-C11's `reference_keys`;
  the gate is `test_richardson_zaki_wen_yu_closure` (revision 5).
- OQ8, resolved CFD-DEM (conductor ruling 2026-11-24): exchange operators only for this gate; a limitation stated in
  section 1 (decision 10) and reported to the human at the gate.
- Accepted as recommended (conductor ruling 2026-11-24): OQ1 (the budget fallback extended to the TVF and ISPH rows,
  section 14), OQ4, OQ5, OQ6, OQ7, OQ10, OQ11 (Kirchhoff levels 32, 48, 64, 96 fixed), OQ12 (R6: the full CFD-DEM
  step's coupled momentum and continuity identities are measured by step 22 before step 24 commits its tests),
  OQ13, OQ14.
- Limitation reported at the gate: resolved CFD-DEM ships its exchange operators only. Also reported: the outcomes of
  S-TANK and S-TVF, and the C11 Wen-Yu comparison (OQ15' ruled by the human on 2026-11-25, option (a)).

## 18. Risks and open questions (with recommended rulings; rulings of review 1 in section 17.1)

1. [Ruled, 17.1: accepted, fallback extended.] Generated-invariants budget (section 14). Estimate 30 s under load for
   ten cases against +15 s idle. Recommendation: accept the ten claims subject to step B and the pre-registered
   fallback (halve smoke lengths, then drop the seven duplicated claims in the stated order; three rows keep their
   claims in every case).
2. Superseded (revision 1's `0.05 sqrt(g H)` band and `t = 5 sqrt(H/g)` run are withdrawn). Ruled in 17.1; outcome:
   the Mach-scaled band met every level, but the `nx = 40` velocity is not bounded or decaying (second-half maximum
   3.22e-2 against 2.04e-2), so no velocity assertion is made at any level; the gate is the pressure-convergence form
   with spike S-TANK, whose fixed pass condition includes the negative control failing at `nx = 10, 20, 40`
   (section 8, P09-C03). The velocity growth is reported to the human in every case.
3. [Ruled, 17.1. Outcome: the TVF prototype did not converge at a definite order; the test is specified with
   spike S-TVF and a fixed pass condition, else blocked kind `other` (section 8, P09-C04), risk R7.] Taylor-Green decay is claimed semi-discretely (operator decay rate, order 2 at `h = 3 dx`); the time-integrated
   ISPH decay was not monotone in resolution. Recommendation: accept; a time-integrated SPH Taylor-Green study
   (TVF, remeshing or particle shifting) is `# PHASE2:`.
4. TVF ships without a gate claim (unit tests only). Recommendation: accept; Appendix F's inventory is met, and no
   criterion names TVF.
5. AD not declared for ISPH, VIC, DEM and CFD-DEM rows (switches or unprototyped implicit solves). Recommendation:
   accept for Phase 09; Phase 11 (adjoint) measures `vjp_implicit` for ISPH and CFD-DEM through `lineax.linear_solve`
   and may upgrade by amendment.
6. VIC: no accuracy order is claimed, only circulation and remeshing moments. Recommendation: accept; the VIC row is
   the first entry dropped under the budget fallback.
7. Unresolved CFD-DEM omits fluid convection (Stokes regime) and runs only on fully periodic grids. The C11 tests are
   creeping-flow problems. Recommendation: accept with `# PHASE2:` tags (convection, walls, inflow).
8. [Ruled, 17.1: accepted as a reported limitation.] Resolved CFD-DEM ships its exchange operators and their exact balance, not a moving-particle simulation (the
   Phase 05 direct forcing missed its own validation band in spike S1, Phase 05 amendment 22, so a resolved
   settling validation would inherit an open defect). Recommendation: accept; revisit after P05-C08 is resolved.
9. [Ruled, 17.1: the gate uses an independent closure from C11's keys (Ergun branch); outcome: open question 15'.] C11 closures are calibrated to the correlations they validate (Ergun with the Ergun constants, hindered settling
   with `n_v = n_RZ - 2`), so the tests check the coupling (force partition, buoyancy, zero-flux frame, void
   fraction), not the closures. Recommendation: accept; an independent check (Di Felice against Richardson-Zaki
   within a published band) needs a band the sources state and is deferred to an amendment once the keys are
   readable.
10. Closure coefficients (Schiller-Naumann, Di Felice, Wen-Yu) are not in the registry; the classes take them as
    required fields, and no gate test uses them. Recommendation: accept; if a later phase gates on them, add keys
    by a step P (ADDED_KEYS).
11. Kirchhoff order margin: fit 1.897 against the 1.85 lower edge (slack 0.15), local orders rising (1.86, 1.90,
    1.93). Recommendation: accept the levels 32, 48, 64, 96 as fixed; any change is an amendment with measurements,
    never a retry.
12. Prototype-only evidence for the neighbour-list rows: the SPH prototypes used dense pair sums, so the row runtimes
    and the AD table are reproduced by the worker within the factor-2 rule with neighbour lists (P09-C02 makes the
    sums equal). Risk R5: rolling resistance was not in the DEM prototype (structural antisymmetry only). Risk R6:
    the full CFD-DEM step was not prototyped; its three cancellation identities were measured, the coupled
    round-off assertion of P09-C10 is measured by step 24 and recorded in the amendments file.
13. Martin-Moyce access: the publisher page refused a scripted request (HTTP 403). Recommendation: rule 2 (block
    C05 with kind reference if the auditor cannot read the table); never digitize a figure.
14. Phase 05 code reuse (`cfdlab.ibm.kernels`, `cfdlab.ibm.transfer`, `cfdlab.incompressible.convection.mac_viscous`)
    while `phase_gates.json` lists only `02` as a dependency. Recommendation (Phase 07 precedent): code on main, not
    a gate dependency; the reused functions are covered by Phase 05's own passing unit tests (P05-C13 adjointness).
15'. [Ruled by the human, 2026-11-25: option (a); `wen_yu1966` is in P09-C11's `reference_keys`; the C11 gate is
    `test_richardson_zaki_wen_yu_closure`.] Human decision (conductor ruling 2026-11-24; the conductor and architect do not choose): the Ergun-closure
    hindered-settling gate has no band that is both pre-derivable and separating (section 8, P09-C11). Options:
    (a) add `wen_yu1966` to P09-C11's `reference_keys` (the human edits `phase_gates.json` through `gate.py`), so the
    Wen-Yu voidage exponent can be audited under rule 2 and used as the independent closure; (b) accept an unaudited
    closure constant, with section 3.12 (required coefficient fields) and decision 9 (no unverified constant in
    library code) amended accordingly. Until the human rules, C11's hindered-settling test is the Ergun form above.
16. Risk R7: two gate parts rest on spikes whose prototypes did not pass (S-TVF: fit 3.46, non-monotone; S-TANK:
    fit 0.84 from two snapshots per level). Recommendation: run both spikes before their gate steps; if either fails
    its fixed pass condition after 3 debug cycles, block the whole criterion (C03 or C04) with kind `other` and
    report it to the human (phase 09 is then not done until the human rules),
    who decides between a reformulation and a criterion change (the conductor cannot loosen either).
