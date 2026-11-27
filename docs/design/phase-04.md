# Phase 04: Multi-D compressible Euler and Navier-Stokes

Contract for criteria P04-C01 to P04-C10 (`phase_gates.json`, phase `04`, depends on `03`) and KICKOFF_FULL.md
Appendix F row 04 ("Unsplit 2D/3D Euler and compressible NS FV; ideal-gas EOS; viscous fluxes; Zhang-Shu
positivity limiter; characteristic and periodic BCs"). Status: revision 4 (closes contract review 3, 3 gaps: C08 row by key, translation test over all five keys, C03 and
C04 selections without an invariant filter); revision 3 closed contract review 2 ( 7 gaps: pre-registered budget remedy, misquoted timings removed, IC-1
migration scope, Sedov `theta = 0` degeneracy, C08 evidence wording, HLLC committed test, C09 threshold derived);
revision 2 closed contract review 1 ( 10 gaps: generated-invariants budget with a compiled runner, Phase 03
`family="fv"` selections, P04-C09 criterion, jvp Taylor `h0`, P04-C02 norms, per-column golden tolerances, step 2
bitwise evidence, Sedov limiter activity, free-stream wording and DOI, acoustic margins), awaiting CONTRACT-OK. Format and depth
follow docs/design/phase-03.md; the lessons of docs/decisions/phase03-, phase05- and phase06-contract-amendments.md
are applied up front: an explicit numeric scale (summed term magnitudes) and `n_ops` for every round-off assertion,
levels, expected order and floor margin for every order test, measured prototype evidence for every numeric claim
(reproduced with the formulas written here), DOIs resolved on doi.org and checked against Crossref, no remembered
reference value, nonzero-mean smoke data, family- and key-scoped row selections, and a final model class landing
in the same commit as its registry row.

## 1. Scope and summary

Phase 04 extends the Phase 03 finite-volume stack (`cfdlab.fv`: laws, reconstructions, Riemann fluxes,
`FiniteVolume1D`, registry rows) to two and three space dimensions, dimension by dimension:

- an ideal-gas equation of state and the conservative/primitive maps for any dimension (`compressible/eos.py`);
- "sweep" laws: the Euler equations written in a face-normal frame with passive transverse momenta, as
  `AbstractConservationLaw` subclasses, so that every Phase 03 reconstruction and numerical flux applies to a
  multi-D face unchanged (`compressible/laws.py`, plus a small abstract mixin in `fv/laws.py` and a transverse
  generalization of `HLLC` in `fv/riemann/fluxes.py`);
- a ghost-cell boundary condition for gas dynamics with periodic, transmissive, slip-wall, no-slip
  (isothermal or adiabatic) wall, prescribed-state, split and characteristic far-field sides
  (`compressible/bc.py`);
- second-order viscous and heat fluxes with constant viscosity, Stokes' hypothesis and a constant Prandtl
  number (`compressible/viscous.py`);
- the Zhang-Shu positivity-preserving scaling limiter for MUSCL in conservative variables
  (`compressible/positivity.py`);
- an unsplit semi-discrete engine `FiniteVolumeND` on `UniformGrid` and `StretchedGrid` in 2D and 3D
  (`compressible/semidiscrete.py`), advanced by the Phase 02 `SSPRK3` through `cfdlab.time.integrate`;
- five registry rows (section 9), the exact and initial data of the test problems (`compressible/problems.py`),
  case builders (`compressible/cases.py`), and the CATALOG invariant `rotation_reflection`, deferred to Phase 04
  since Phase 01 (docs/decisions/invariants.md, 2026-11-18).

Decisions that shape everything else:

1. Dimension by dimension, reusing Phase 03 as is. For a sweep along axis `d` the engine moves axis `d` first,
   permutes the components with the involution `P_d` that swaps slot 1 (the normal momentum of the sweep law) and
   slot `1 + d`, reshapes the padded array to `(m, L ncomp)`, calls the injected Phase 03 reconstruction
   (component-wise and variable-agnostic, Phase 03 amendment 7), reshapes back, evaluates the injected Phase 03
   numerical flux with the sweep law, applies `P_d` again and differences along `d`. "Unsplit": the contributions
   of all axes are summed into one right-hand side evaluated at the same stage state (no Strang or Lie splitting),
   and `SSPRK3` advances it. No reconstruction or flux is rewritten.
2. The rows declare `space_order = 2` and use MUSCL with the van Leer limiter. A dimension-by-dimension finite
   volume scheme that evaluates one numerical flux at each face midpoint is second-order accurate on smooth
   multi-D nonlinear problems whatever the order of the 1D reconstruction, because the midpoint rule approximates
   the face-averaged flux to `O(h^2)` (Zhang, Zhang and Shu 2011, doi:10.4208/cicp.291109.080410s). Measured on the
   P04-C02 isentropic vortex (section 15 finding 2): WENO-Z gives the max-norm density order 1.937 (local 1.850,
   1.965, 1.988), the same order as MUSCL van Leer (1.997). Higher order needs the Buchmuller-Helzel
   average-to-point corrections (doi:10.1007/s10915-014-9825-1); out of scope, open question Q4.
3. Primitive-variable reconstruction `(rho, v, p)` for the Euler and Navier-Stokes rows (Phase 03 decision (i)),
   conservative-variable reconstruction for the positivity row. The Zhang-Shu limiter needs the convex
   decomposition `u_bar = (u_{i-1/2}^+ + u_{i+1/2}^-)/2` of the cell average into its face values per axis, which
   holds exactly (to round-off) only for a linear reconstruction of the conservative variables. Measured on a
   near-vacuum double rarefaction (section 15 finding 8, `|v| = 5`): conservative MUSCL without the limiter is
   non-finite after step 1; with the limiter the minimum of `rho` and `p` over the run is 1.825e-3.
4. `rotation_reflection` is implemented through a runtime-checkable Protocol `SymmetricModel` in
   `cfdlab.testing.invariants` (method `symmetry_actions()`), as Phase 03 did for `positivity` and `entropy`, not
   through the `Case.symmetries` field suggested in docs/decisions/invariants.md: the symmetry group and its action
   on the state depend on the model's grid, boundary condition and state layout, which the model owns (section 10
   and section 17). No change to `src/cfdlab/core/interfaces.py`.
5. Reference keys. No CPU criterion of Phase 04 lists a reference key or needs one: every expected value is
   derived in the test (vortex, acoustic wave and Couette exact solutions, normal-shock relations of the double
   Mach reflection), or is a self reference. In particular no Phase 04 test reads `toro2009_table4_1` or
   `toro2009_table4_2` (UNVERIFIED, Phase 03 BLOCKERS.md): the near-vacuum problem of P04-C08 is a configuration
   chosen here (section 12 P04-C08), not Toro's test 2. The only key is `tgv_compressible_reference` of the gpu
   criterion P04-C10, routed under gates rule 2 (section 16).
6. Families and keys. Rows are `family = "fv"` with keys `fv2d.compressible.*` and `fv3d.compressible.*` and
   equations tags `euler2d`, `euler3d`, `cns2d`, `cns3d`. Every gate file selects `-k compressible`, so every
   Phase 04 test id contains `compressible`. One Phase 03 selection is not key-scoped and would pick up the new
   rows (`tests/invariants/test_conservation.py`, `registry.select(family="fv", invariant="conservation")`); it is
   key-scoped by build step S (section 18), the precedent of Phase 03 amendments 16 and 17.

Gate prerequisite: Phase 03 is `passed_with_blocks` (P03-C01 and P03-C07 reference-blocked, kind `reference`),
which counts as green for dependents under gates rule 3, so Phase 04 may start.

## 2. Conventions used in every module

### 2.1 Inherited (docs/design/phase-01.md section 2, phase-02.md section 2, phase-03.md section 2, all binding)

- `AbstractVar` by an `eqx.field(static=True)` of exactly the declared type, `AbstractClassVar` by a `ClassVar`;
  no `from __future__ import annotations` in a module that declares or implements them; new abstract classes
  outside core import `AbstractClassVar` with the `TYPE_CHECKING` pattern of core/interfaces.py.
- Static float configuration is annotated `float` and coerced with `float()` in a custom `__init__` (beartype
  rejects `int` for `float`); objects with a custom `__init__` are updated with `eqx.tree_at`.
- Library code is dtype-generic; coefficients are Python floats; small positive constants are applied as
  `max(eps, finfo(dtype).tiny)` at trace time; divide before multiplying wherever a product of small factors can
  become subnormal (XLA on CPU flushes subnormals; Phase 03 amendment 15).
- Branches use `jnp.where` with a safe denominator in the untaken branch (double-`where`). No `jnp.clip` and no
  `jnp.minimum`/`jnp.maximum` at a point where a derivative is claimed: ties split the gradient (Phase 05
  amendment 15). Clamps in this phase are written as `jnp.where(x < a, a, jnp.where(x > b, b, x))`.
- ValueError policy of phase-02.md section 2.2: each value-range rule on correctly typed input is raised in
  `__check_init__` or at trace time and has one `test_invalid_config_raises[rule]` case (section 2.3).
  `Literal`-typed options reject unknown values with the beartype hook's `TypeCheckError` first (Phase 03
  amendment 8); the `__check_init__` ValueError remains for runs without the hook.
- `eqx.filter_jit` only at public API boundaries; workers never edit package `__init__.py`, NOTICE,
  docs/api/index.md or PROGRESS.md, and return exports, references and automodule lines instead.
- Module docstrings state discretization, design order, AD modes, claimed invariants and known limitations.

### 2.2 New in Phase 04

- State layout. A model state is one array `u` of shape `(n_0, ..., n_{D-1}, D + 2)`, `D = 2` or `3`, of cell
  averages of the conserved variables `(rho, m_1, ..., m_D, E)` (momenta in axis order). It is a valid stepper
  state (one array leaf) and satisfies the `free_stream` state convention (trailing component axis, `ndim >= 3`).
  It is wrapped in `Field(data=u, domain=grid, location="cell", names=...)` only to call the boundary condition.
  Primitive variables are `(rho, v_1, ..., v_D, p)`.
- Sweep frame. The sweep law of axis `d` sees `u[..., P_d]` with `P_d` the permutation of `range(D + 2)` that
  swaps entries 1 and `1 + d` (`P_0` is the identity); `P_d` is its own inverse, and component permutation is
  exact in floating point.
- Faces and update. Along axis `d` the padded array has `n_d + 2 g` cells (`g` = reconstruction halo); face `k`
  (`k = 0..n_d`) lies between padded cells `g - 1 + k` and `g + k` (Phase 03 convention). With per-axis cell widths
  `dx_d` (node differences of the grid along `d`), `du/dt = - sum_d (G^d_{k+1} - G^d_k) / dx_d` with
  `G^d = P_d(F(law_sweep, u^-, u^+)) - F_v^d` the inviscid minus the viscous face flux, one evaluation per face.
  The update is conservative by construction: `sum_cells vol (du/dt) = 0` on a periodic grid (telescoping), with
  `vol = prod_d dx_d` (tensor-product cells of `UniformGrid` and `StretchedGrid`).
- Corners. The boundary condition pads every axis by `g` ghost layers, axis by axis in the order 0, 1, 2 (each
  later axis pads the already padded extent, as `GhostBC` does), so corner ghosts exist. Inviscid sweeps read only
  their own axis; the viscous transverse derivatives read one ghost layer of the transverse axes at faces next to a
  boundary (section 6), never a corner beyond that layer.
- Time step. Every row uses `SSPRK3`. Case builders fix `dt` a priori from the initial state:
  `dt = cfl / max_cells(sum_d (|v_d| + c) / dx_d + 2 nu_eff sum_d dx_d^-2)` with `nu_eff = max(4/3, gamma/Pr) mu /
  rho` (0 for Euler) and `cfl = 0.4` for every row and case of this contract unless a test states otherwise; then
  `n_steps = ceil(T / dt)` and `dt = T / n_steps`, stored as a Python float. `max_stable_dt(s, params)` returns
  `1 / max_cells(...)` of the same expression (the `cfl = 1` step).
- Operation counts. `OPS_PER_FACE = 100` (imported from `cfdlab.fv.semidiscrete`) and a new
  `VISCOUS_OPS_PER_FACE = 100` in `compressible/semidiscrete.py`. `ops_per_step = 3 x n_faces x (D + 2) x
  (OPS_PER_FACE + VISCOUS_OPS_PER_FACE [NS rows only])` with `n_faces = sum_d (n_d + 1) prod_{e != d} n_e`. Smoke
  cases (section 9.3, one step each): 2D Euler `(16, 16)`, `n_faces = 544`, `ops_per_step = n_ops = 652800`,
  `gamma(n_ops) = 7.25e-11`, so `roundoff_atol = 7.25e-10 x scale`; 3D Euler `(4, 4, 4)`, `n_faces = 240`,
  `ops_per_step = n_ops = 360000`, `roundoff_atol = 4.0e-10 x scale`; NS rows twice these.
- Smoke data are generic (no symmetry, no exact tie at a limiter or flux switch, nonzero means; Phase 03 section
  6.3 and amendment 12), section 9.3.

### 2.3 ValueError rules (each tested by one `test_invalid_config_raises[rule]` case)

| Object | ValueError rules |
| --- | --- |
| `IdealGas` | `gamma <= 1`; `gas_constant <= 0` |
| `conserved_to_primitive`, `primitive_to_conserved` | trailing axis length not in `(3, 4, 5)` |
| `EulerSweep2D`, `EulerSweep3D` | none beyond the injected `IdealGas` |
| `HLLC.__call__` (extended) | law is not an `AbstractGasDynamicsLaw` (trace time, static type) |
| `CompressibleBC` | number of rule pairs differs from the grid dimension (at `pad`); `Periodic` on one side of an axis only; `NoSlipWall.velocity` length differs from the grid dimension; `NoSlipWall.temperature <= 0`; `FarField` state with `rho <= 0` or `p <= 0`; `Split.axis` equal to the axis it is used on or outside the grid; periodic axis shorter than `g` cells |
| `ViscousFlux` | `mu < 0`; `prandtl <= 0` |
| `ZhangShuLimiter` | `eps <= 0` or `eps > 1e-6` |
| `FiniteVolumeND` | `grid.ndim not in (2, 3)`; grid neither `UniformGrid` nor `StretchedGrid`; `grid.halo != reconstruction.halo`; sweep law `ncomp != grid.ndim + 2`; `bc` not a `CompressibleBC`; `positivity` set with `variables == "primitive"` or with a reconstruction other than `PiecewiseConstant` or `MUSCL` |
| `AbstractCompressibleModel.__check_init__` | scheme components differ from the row's `components` (law, reconstruction and limiter class, flux, variables, viscous on/off, positivity on/off, dimension) |
| case builders (`smoke_case`, `make_model`, problem builders) | any `n_d < 2 g`; `t_end <= 0`; `cfl <= 0` or `cfl > 1`; `mu > 0` for an Euler row or `mu == 0` for an NS row |

## 3. Equation of state (`src/cfdlab/compressible/eos.py`)

```python
class AbstractEOS(eqx.Module):
    @abc.abstractmethod
    def pressure(
        self, rho: Float[Array, "*pts"], e: Float[Array, "*pts"]
    ) -> Float[Array, "*pts"]: ...  # e specific internal energy
    @abc.abstractmethod
    def internal_energy(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...
    @abc.abstractmethod
    def sound_speed_sq(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...
    @abc.abstractmethod
    def temperature(self, rho: Float[Array, "*pts"], p: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...


class IdealGas(AbstractEOS):  # final
    gamma: float = eqx.field(static=True)  # > 1
    gas_constant: float = eqx.field(static=True)  # R > 0

    def __init__(self, gamma: float | int, gas_constant: float | int) -> None: ...
    @property
    def cv(self) -> float: ...  # R / (gamma - 1)
    @property
    def cp(self) -> float: ...  # gamma R / (gamma - 1)


def conserved_to_primitive(eos: AbstractEOS, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
def primitive_to_conserved(eos: AbstractEOS, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
```

Formulas (Toro 2009, chapters 1 and 3, doi:10.1007/b79761): `p = (gamma - 1) rho e`, `e = p / ((gamma - 1) rho)`,
`c^2 = gamma p / rho`, `T = p / (rho R)`. `conserved_to_primitive`: `v = m / rho`, `e = (E - 0.5 sum_d m_d v_d) /
rho`, `p = eos.pressure(rho, e)`; `primitive_to_conserved`: `m = rho v`, `E = rho eos.internal_energy(rho, p) +
0.5 rho sum_d v_d^2`. Both act on any trailing length `D + 2` with `D` in 1..3 and are the only conversions the
Phase 04 modules use. `IdealGas` is always injected (no default `gamma`); rows and tests pass `gamma = 1.4`,
`gas_constant = 1.0`.

The thermodynamic identity behind P04-C01: at constant specific entropy `de = (p / rho^2) drho` (Gibbs relation
`T ds = de - (p / rho^2) drho`), so for any `p(rho, e)`, `c^2 = (dp/drho)_s = (dp/drho)_e + (p / rho^2)(dp/de)_rho`.
The test evaluates the right-hand side with `jax.grad` of `IdealGas.pressure` and compares it with
`sound_speed_sq` and with `gamma p / rho` written in the test (section 12, P04-C01). This checks the closed form
against the definition of the sound speed, not against itself.

Unit tests (tests/unit/compressible/test_eos_unit.py, besides the gate file): hand values (`gamma = 1.4`, `R = 1`,
`rho = 2`, `p = 3`: `e = 3.75`, `c^2 = 2.1`, `T = 1.5`); `cv`, `cp` and `cp - cv = R`; `D = 1` conversions equal
`Euler1D.to_primitive` and `from_primitive` at round-off (scales of section 12 P04-C01, `n_ops = 20`); shape
contract for `D = 1, 2, 3` and a vmapped batch; jit/eager agreement; float32 in, float32 out; the ValueError rules
of section 2.3.

## 4. Sweep laws and the Phase 03 extensions

### 4.1 `src/cfdlab/fv/laws.py` (additive edit, build step 2)

```python
class AbstractGasDynamicsLaw(AbstractConservationLaw):
    """Abstract. State (rho, m_n, m_t..., E): density, normal momentum, transverse momenta, total energy."""

    @abc.abstractmethod
    def pressure(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]: ...


class Euler1D(AbstractGasDynamicsLaw): ...  # re-parented; body unchanged
```

`Euler1D` already implements `pressure`, so re-parenting adds no method and overrides nothing concrete (hierarchy
rules (a) and (b) hold). Every Phase 03 test under tests/unit/fv and every Phase 03 gate file stays green unchanged
(build step 2 runs them).

### 4.2 `src/cfdlab/fv/riemann/fluxes.py`: transverse momenta in `HLLC` (edit, build step 2)

`HLLC.__call__` accepts any `AbstractGasDynamicsLaw`; otherwise it raises a `ValueError` whose message still
contains `Euler1D` ("HLLC requires an Euler1D or sweep gas-dynamics law (AbstractGasDynamicsLaw), got ..."), as
tests/unit/fv/test_fluxes.py::test_hllc_rejects_scalar_law matches `Euler1D`. The star state carries the transverse
velocities unchanged across the contact (Toro 2009, chapter 10, HLLC in multiple dimensions; Batten et al. 1997):

`U_*K = rho_K (s_K - v_K) / (s_K - s_*) (1, s_*, v_t,K, E_K / rho_K + (s_* - v_K)(s_* + p_K / (rho_K (s_K - v_K))))`

assembled as `jnp.concatenate([ones, s_star, u[..., 2:-1] / u[..., :1], e], axis=-1)` after broadcasting the
scalars to a trailing axis of length 1. For `Euler1D` the transverse slice is empty and the expression has the
Phase 03 operations in the Phase 03 order. Measured before the contract (section 15 finding 13): on 20000 fixed draws
(`numpy.random.default_rng(0)`, `rho` and `p` log-uniform in `[1e-2, 1e2]`, `v` in `[-10, 10]`, `Euler1D(1.4)`), the
extended `HLLC` equals the main-branch `HLLC` bitwise, eager and under `jax.jit`; with the extension patched in, the
smoke-case final states of the two Phase 03 HLLC rows (`fv1d.euler.hllc.muscl_superbee.ssprk3`,
`fv1d.euler.hllc.weno5z.ssprk3`) equal the main-branch states bitwise. Step 2 repeats both bitwise checks as
step evidence (a scratch script run before and after the edit, outputs pasted in its PROGRESS entry and commit
message), not as committed bitwise data. The committed tests are round-off tests:
tests/unit/fv/test_fluxes.py `test_hllc_extension_matches_reference_formula` (the same draw set against a test-local
copy of the main-branch `HLLC.__call__`, commit noted in the docstring, eager and jit, `assert_array_roundoff` with
the P03-C04 scale `S_F`, `n_ops = 100`), and the Phase 03 HLLC rows stay covered by their existing gate and unit tests
(P03-C04, C05, C06, C10, generated invariants), which step 2 reruns. No `.npz` of states is stored outside
tests/regression/_golden/ and scripts/regen_golden.py. `Rusanov`, `HLL`, `Roe` and `einfeldt_speeds` need no change (they use
only `flux`, `eigenvalues` and `roe`). New cases appended to tests/unit/fv/test_fluxes.py: `HLLC` on `EulerSweep2D`
and `EulerSweep3D` states with zero transverse velocity equals `HLLC` on the `Euler1D` reduction (components
`0, 1, -1`) bitwise, with zero transverse momentum flux; with nonzero transverse velocity the transverse momentum
flux equals the mass flux times the upwind transverse velocity (`v_t,L` if the mass flux is positive, else
`v_t,R`) at round-off (`scale = |F_rho| (|v_t,L| + |v_t,R|)`, `n_ops = 100`); consistency `F(u, u) = f(u)` and
mirror symmetry for both sweep laws and every Phase 03 flux (the P03-C04 scale `S_F`, `n_ops = 100`).

### 4.3 `src/cfdlab/compressible/laws.py`

```python
class AbstractEulerSweep(AbstractGasDynamicsLaw):  # abstract: ncomp, names, genuinely_nonlinear and eos stay abstract
    eos: AbstractVar[IdealGas]

    def pressure(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]: ...
    def sound_speed(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]: ...
    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem: ...
    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts 2"]: ...
    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]: ...


class EulerSweep2D(AbstractEulerSweep):  # final
    ncomp: ClassVar[int] = 4
    names: ClassVar[tuple[str, ...]] = ("rho", "m_n", "m_t", "E")
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True, False, False, True)
    eos: IdealGas


class EulerSweep3D(AbstractEulerSweep):  # final
    ncomp: ClassVar[int] = 5
    names: ClassVar[tuple[str, ...]] = ("rho", "m_n", "m_t1", "m_t2", "E")
    genuinely_nonlinear: ClassVar[tuple[bool, ...]] = (True, False, False, False, True)
    eos: IdealGas
```

Definitions (Toro 2009, chapters 3 and 11; Roe 1981, doi:10.1016/0021-9991(81)90128-5): `v_n = m_n / rho`,
`v_t = m_t / rho`, `p` from `conserved_to_primitive`; `f = (m_n, m_n v_n + p, m_t v_n, (E + p) v_n)`; eigenvalues
ascending `(v_n - c, v_n, v_n [D - 1 times], v_n + c)` (the entropy wave first among the `v_n` waves, then the shear
waves); Roe averages with `s_K = sqrt(rho_K)` of every velocity component and of `H = (E + p) / rho`,
`c~^2 = (gamma - 1)(H~ - |v~|^2 / 2)`; eigenvectors `r_1 = (1, v_n - c, v_t, H - v_n c)`, `r_2 = (1, v_n, v_t,
|v|^2 / 2)`, shear `r_{2+k} = (0, 0, e_k, v_t,k)`, `r_last = (1, v_n + c, v_t, H + v_n c)`; wave strengths with
`d = u_R - u_L`: `alpha_{2+k} = d_{m_t,k} - v_t,k d_rho`, `d_E' = d_E - sum_k alpha_{2+k} v_t,k`,
`alpha_2 = (gamma - 1) / c^2 (d_rho (H - v_n^2) + v_n d_{m_n} - d_E')`, `alpha_1 = (d_rho (v_n + c) - d_{m_n} -
c alpha_2) / (2 c)`, `alpha_last = d_rho - alpha_1 - alpha_2` (tilde quantities throughout). Positive parts
`(rho, p)`; entropy `eta = -rho s / (gamma - 1)`, `s = log p - gamma log rho` (Tadmor 1987,
doi:10.1090/S0025-5718-1987-0890255-3). Primitive variables `(rho, v_n, v_t, p)`.

Unit tests (tests/unit/compressible/test_laws.py): flux-Jacobian eigenvalues (`jax.jacfwd`, NumPy float64
`eig`) equal `eigenvalues` with the Bauer-Fike scale `cond(V) ||A||_2` (Phase 03 amendment 1), `n_ops = 200`; Roe
property `sum_k alpha_k r_k = u_R - u_L` and `A~ d = f(u_R) - f(u_L)` with `A~ d` formed as `R (lam alpha)`
(Phase 03 amendment 2), Hypothesis over `gas_riemann_problems(ndim)`, 200 examples, `scale = |f(u_L)| + |f(u_R)| +
max|lam| (|u_L| + |u_R|)` maxed over components, `n_ops = 100`; with zero transverse velocity every method equals
`Euler1D` on components `(0, 1, -1)` at round-off; `eta` convex (Hessian positive definite on 200 admissible
states); jit/eager/vmap agreement and float32 preservation.

`admissible_gas_states(ndim, gamma = 1.4)` and `gas_riemann_problems(ndim, gamma = 1.4)` (new in
`cfdlab.testing.strategies`, build step 5): primitive arrays `(rho, v_1..v_ndim, p)` with `rho` and `p` in
`[1e-2, 1e2]` and `v_d` in `[-10, 10]` (the Phase 0 ranges of `admissible_euler_states`), and pairs of them. Unit
test: every draw is admissible and has the declared shape.

## 5. Boundary conditions (`src/cfdlab/compressible/bc.py`)

`cfdlab.bc.ghost.GhostBC` fills each component with its own polynomial, which cannot express a wall (the normal
momentum is odd, density and energy even) or a characteristic condition (the ghost state depends on the
characteristic speeds of the interior state). Phase 04 adds a gas-dynamics ghost-cell condition that reuses the
`Periodic` and `Extrapolate` side rules of `cfdlab.bc.ghost` and adds five rules:

```python
class SlipWall(eqx.Module): ...  # final; no fields. Mirror image with the wall-normal momentum negated.


class NoSlipWall(eqx.Module):  # final
    velocity: tuple[float, ...] = eqx.field(static=True)  # wall velocity, length D
    temperature: float | None = eqx.field(static=True)  # isothermal wall temperature (> 0), None: adiabatic


class StateGhost(eqx.Module):  # final; prescribed exterior state (inflow, exact data)
    state: Callable[[Float[Array, "*face ndim"], ScalarLike, Params], Float[Array, "*face ncomp"]] = eqx.field(
        static=True
    )


class FarField(eqx.Module):  # final; characteristic (Riemann-invariant) far field
    state: tuple[float, ...] = eqx.field(static=True)  # primitive far-field state (rho, v_1..v_D, p)


class Split(eqx.Module):  # final; two rules on one side, chosen by a coordinate along another axis
    axis: int = eqx.field(static=True)  # tangential axis whose cell-centre coordinate selects the rule
    at: float = eqx.field(static=True)
    below: "GasSideRule"
    above: "GasSideRule"


GasSideRule: TypeAlias = Periodic | Extrapolate | SlipWall | NoSlipWall | StateGhost | FarField | Split


class CompressibleBC(AbstractBoundaryCondition):  # final
    kind: ClassVar[Literal["ghost", "weak", "particle"]] = "ghost"
    rules: tuple[tuple[GasSideRule, GasSideRule], ...]
    eos: IdealGas

    def pad(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, "..."]: ...
    def residual(self, f: Field, t: ScalarLike, params: Params) -> Float[Array, " ndof"]: ...  # NotImplementedError
```

`pad` extends every axis by `g = grid.halo` ghost layers, axes in order 0, 1, 2, each later axis spanning the
already padded extent. On side `low` of axis `d`, ghost `j` (`j = 0` adjacent to the wall) is built from interior
cell `j` (mirror rules) or from the boundary cell (copy rules); `high` mirrors it. Rules, in primitive variables
through `conserved_to_primitive` / `primitive_to_conserved`:

- `Periodic`: wrap (as `GhostBC`). `Extrapolate`: every ghost copies the boundary cell (transmissive, Toro 2009
  chapter 6).
- `SlipWall`: ghost `j` = interior `j` with `m_d -> -m_d` (reflection; zero mass and energy flux through the wall
  for any consistent flux that is mirror symmetric).
- `NoSlipWall(velocity, temperature)`: ghost `j` from interior `j`: `v_g = 2 v_w - v_j`, `p_g = p_j`,
  `T_g = 2 T_w - T_j` (isothermal) or `T_g = T_j` (adiabatic), `rho_g = p_g / (R T_g)`. The face average of the
  velocity and the temperature equals the wall value to round-off, and the normal momentum flux of mass is zero,
  so the wall is second-order accurate for the viscous face gradients of section 6.
- `StateGhost(state)`: every ghost layer holds `state(x_ghost, t, params)` (primitive), evaluated at the ghost
  cell centres (uniform spacing of the boundary cell continued outward).
- `FarField(state)`: locally one-dimensional characteristic condition from the Riemann invariants
  `R_pm = v_n pm 2 c / (gamma - 1)` along the outward normal (Thompson 1987, doi:10.1016/0021-9991(87)90041-6,
  characteristic decomposition; invariants of Toro 2009, chapter 3): with the boundary cell `i` and the far state
  `inf`, `R_out = v_n,i + 2 c_i / (gamma - 1)`, `R_in = v_n,inf - 2 c_inf / (gamma - 1)`, `v_n,b = (R_out + R_in) / 2`,
  `c_b = (gamma - 1)(R_out - R_in) / 4`; entropy `p / rho^gamma` and tangential velocity from `i` if `v_n,b > 0`
  (outflow), else from `inf`; `rho_b = (c_b^2 / (gamma s_b))^{1 / (gamma - 1)}`, `p_b = s_b rho_b^gamma`.
  Supersonic outflow (`v_n,i >= c_i`) copies `i`; supersonic inflow (`v_n,inf <= -c_inf`) uses `inf`. Every ghost
  layer holds the boundary state. For `u_i = u_inf` the boundary state equals `inf` up to round-off, which P04-C03
  checks. Not claimed: non-reflection of oblique waves (the condition is locally one-dimensional).
- `Split(axis, at, below, above)`: on this side, cells whose centre coordinate along `axis` is `< at` take
  `below`, the others `above` (the double Mach reflection bottom wall, section 12 P04-C09).

Unit tests (tests/unit/compressible/test_bc.py): the interior of `pad` is the input bitwise; periodic padding
commutes with `jnp.roll`; `SlipWall` ghosts are the mirror image with the sign flip bitwise; `NoSlipWall` face
averages `(v_g + v_0) / 2 = v_w` and `(T_g + T_0) / 2 = T_w` at round-off (`scale = |v_w| + |v_0|`, `n_ops = 4`);
`FarField` with interior equal to the far state returns it at round-off (`scale = max |u_inf|`, `n_ops = 60`), the
four sub/supersonic branches against hand-computed states (NumPy in the test from the formulas above); `Split`
selects by coordinate; `StateGhost` receives ghost-centre coordinates; corner ghosts are filled; float32 preserved;
the ValueError rules of section 2.3.

## 6. Viscous fluxes (`src/cfdlab/compressible/viscous.py`)

```python
class ViscousFlux(eqx.Module):  # final
    eos: IdealGas
    mu: float = eqx.field(static=True)  # dynamic viscosity, >= 0 (constant)
    prandtl: float = eqx.field(static=True)  # > 0

    def conductivity(self) -> float: ...  # k = mu cp / Pr
    def face_flux(
        self, w: Float[Array, "*padded ncomp"], widths: tuple[Float[Array, " _"], ...], axis: int, halo: int
    ) -> Float[Array, "*faces ncomp"]: ...  # unpermuted layout (rho, m_1..m_D, E); faces along `axis`
    def diffusivity(
        self, rho: Float[Array, "*pts"]
    ) -> Float[Array, "*pts"]: ...  # nu_eff = max(4/3, gamma/Pr) mu / rho
```

Navier-Stokes fluxes with Stokes' hypothesis: `tau_ij = mu (d_i v_j + d_j v_i) - (2/3) mu (div v) delta_ij`,
`q = -k grad T`, `T = p / (rho R)`, `F_v^d = (0, tau_d1, ..., tau_dD, sum_j tau_dj v_j - q_d)` (Schlichting and
Gersten 2017, chapter 3, doi:10.1007/978-3-662-52919-5). Discretization at the face `k` of axis `d` between padded
cells `a = g - 1 + k` and `b = g + k` (transverse axes restricted to the interior): `q_f = (q_a + q_b) / 2` for
`q = (v, T)`; normal derivative `(q_b - q_a) / (x_b - x_a)` with the cell-centre distance along `d`; tangential
derivative along `e != d` the average of the central differences `(q_{+e} - q_{-e}) / (x_{+e} - x_{-e})` in cells
`a` and `b`, which reads one ghost layer of axis `e` at faces next to a boundary of axis `e`. Second order on
uniform and smoothly stretched grids. `diffusivity` enters the time-step rule of section 2.2. `mu = 0` returns
zeros (the Euler rows carry `viscous = None` instead, section 8).

Unit tests (tests/unit/compressible/test_viscous.py): for linear velocity and temperature fields the face
gradients are exact at round-off (`scale = max |grad q| (1 + max|x| / min h)`, `n_ops = 10`); a uniform state
gives zero flux bitwise; the stress tensor is symmetric and trace-free with `mu (d_i v_j + d_j v_i)` for a
divergence-free linear field; the flux is linear in `mu`; the second-order truncation of the discrete divergence of
`F_v` on a smooth periodic field (order 2 over 16, 32, 64 cells, `reference_abs = max |div F_v|`); float32
preserved; ValueError rules.

## 7. Zhang-Shu positivity limiter (`src/cfdlab/compressible/positivity.py`)

```python
class ZhangShuLimiter(eqx.Module):  # final
    eps: float = eqx.field(static=True)  # positivity floor scale, 0 < eps <= 1e-6; rows use 1e-13

    def __call__(
        self,
        law: AbstractGasDynamicsLaw,
        w_cells: Float[Array, "n2 ncomp"],
        w_minus: Float[Array, "nf ncomp"],
        w_plus: Float[Array, "nf ncomp"],
    ) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"], Bool[Array, " n2"]]: ...  # limited faces, active
```

Zhang and Shu 2010 (doi:10.1016/j.jcp.2010.08.016) and the review Zhang and Shu 2011
(doi:10.1098/rspa.2011.0153), for a reconstruction whose two face values of cell `i` average to the cell value,
`u_bar_i = (u^+_{i-1/2} + u^-_{i+1/2}) / 2` (the two-point Gauss-Lobatto decomposition, exact for MUSCL or piecewise
constant data in conservative variables). `w_cells` are the `n + 2` padded cells `g - 1 .. g + n` next to faces
(Phase 03 `cells(w, g, 0)` layout); cell `c` owns the faces `w_plus[c - g]` (left, if it exists) and
`w_minus[c - g + 1]` (right, if it exists). Per cell, with `eps_c = min(eps, rho_bar, p(u_bar))`:

1. density: `theta_rho = (rho_bar - eps_c) / (rho_bar - min_faces rho)` if `min_faces rho < eps_c`, else 1; the
   density component of each face value becomes `rho_bar + theta_rho (rho_face - rho_bar)`;
2. pressure: for each (density-limited) face value `q` with `p(q) < eps_c`, `t_q = (p(u_bar) - eps_c) / (p(u_bar) -
   p(q))`, else 1; `theta_p = min_q t_q`; every face value becomes `u_bar + theta_p (q - u_bar)`. Because `p` is
   concave in the conservative variables for `rho > 0`, `p(u_bar + t (q - u_bar)) >= (1 - t) p(u_bar) + t p(q)`, so
   the limited face pressure is at least `eps_c`.

Each step applies `jnp.where(theta < 1, limited, original)`, so a cell with `theta == 1` keeps its face values
bitwise ("inactive on smooth flow", P04-C08), and `active = (theta_rho < 1) | (theta_p < 1)`. Denominators use the
double-`where` pattern; no `jnp.clip` (section 2.1). Theory: with these face states, a positively conservative flux
(HLLC with Einfeldt speeds, Batten et al. 1997; Einfeldt, Munz, Roe and Sjogreen 1991) and a forward-Euler step with
`dt sum_d alpha_d / dx_d <= 1/2`, the cell averages stay admissible, and SSPRK3 inherits it as a convex
combination (Zhang and Shu 2010, section 3; Gottlieb, Shu and Tadmor 2001). The case builders' `dt` uses cell wave
speeds `|v_d| + c` from the initial state, not a bound `alpha` valid at every stage, so positivity is measured for
the configurations of P04-C08, not proven (Phase 03 risk 5 precedent).

Limitation (degenerate floor): when `p(u_bar) < eps` or `rho_bar < eps` (`eps = 1e-13` in the row), `eps_c` equals
that cell value, the numerator `p(u_bar) - eps_c` (or `rho_bar - eps_c`) is 0, and any face value below `eps_c` gives
`theta = 0`: the cell's face values collapse to the cell average, so the scheme is first order in that cell. A
uniform state with `p < eps` triggers this on round-off differences of the face pressures, and
`positivity_activity` counts these degenerate firings as active. Inputs with ambient values below `eps` are
therefore outside the accuracy claim of the row (positivity still holds), and every gate configuration keeps
ambient values above `eps` (P04-C08 Sedov uses `p = 1e-10`).

Unit tests (tests/unit/compressible/test_positivity_limiter.py): a uniform state with `p = 1e-14 < eps` returns
`theta = 0` faces equal to the average (the degenerate case above); hand case (one cell whose face pressure is
negative) limited to `p_face >= eps_c`; the cell average is unchanged by limiting, `(u^+ + u^-)/2 = u_bar` at
round-off (`scale = max |u_bar|`, `n_ops = 10`); smooth admissible data give `active == False` and bitwise
unchanged faces; limited faces are admissible for 200 Hypothesis draws of the new strategy
`gas_face_triples(ndim)` (an admissible average and two face values `u_bar pm s` with arbitrary `s`); `theta` in
`[0, 1]`; float32 preserved; ValueError rules.

## 8. Semi-discrete engine (`src/cfdlab/compressible/semidiscrete.py`)

```python
VISCOUS_OPS_PER_FACE: int = 100


class FiniteVolumeND(eqx.Module):  # final; not an AbstractModel
    law: AbstractEulerSweep  # EulerSweep2D (grid.ndim 2) or EulerSweep3D (grid.ndim 3)
    reconstruction: AbstractReconstruction  # any Phase 03 reconstruction; halo == grid.halo
    flux: AbstractNumericalFlux  # any Phase 03 flux
    grid: UniformGrid | StretchedGrid
    bc: CompressibleBC
    variables: Literal["conservative", "primitive"] = eqx.field(static=True)
    viscous: ViscousFlux | None
    positivity: ZhangShuLimiter | None

    def widths(self) -> tuple[Float[Array, " _"], ...]: ...  # node differences per axis
    def volumes(self) -> Float[Array, "*n"]: ...  # prod_d dx_d
    def sweep_fluxes(self, padded: Float[Array, "*m ncomp"], axis: int) -> Float[Array, "*f ncomp"]: ...  # G^d
    def rhs(self, u: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "*n ncomp"]: ...
    def rate(self, u: Float[Array, "*n ncomp"]) -> Float[Array, ""]: ...  # time-step rate of section 2.2
    def totals(self, u: Float[Array, "*n ncomp"]) -> Float[Array, " ncomp"]: ...  # sum_cells vol u
    def ops_per_step(self) -> int: ...
    def positivity_activity(self, u: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Int[Array, ""]: ...
```

`rhs(u, t, params)`: `W = bc.pad(Field(u, grid, "cell", names), t, params)`; for `d = 0..D-1`: take `W` restricted
to the interior along every axis `e != d` (full padded extent along `d`), move axis `d` first, apply `P_d`, map to
primitive variables with `law.to_primitive` if `variables == "primitive"`, reshape to `(m, L ncomp)`, call
`reconstruction`, reshape back to `(n_d + 1, ..., ncomp)`, map back with `law.from_primitive`; with `positivity`,
call the limiter on `(cells(W_d), w_minus, w_plus)` (conservative variables only, section 2.3); `F = flux(law,
w_minus, w_plus)`, apply `P_d`, move the axis back, subtract `viscous.face_flux(prim(W), widths, d, g)` if
`viscous` is set, and accumulate `-(G[k+1] - G[k]) / dx_d` along `d`. The axis contributions are summed in axis
order 0, 1, 2. `widths`: `UniformGrid` gives `spacing[d]` repeated, `StretchedGrid` the differences of
`grid.map(i / n_d, d)`, `i = 0..n_d`; ghost-centre distances (viscous normal derivatives at boundary faces) are
the boundary cell width. `positivity_activity` counts the `(cell, axis)` pairs whose limiter is active for the
state `u` (a diagnostic for P04-C08; not used by `rhs`).

Design order: 2 on smooth data (section 1 decision 2). AD: `jvp` and `vjp` through the composition, piecewise
smooth where the reconstruction, the flux or the limiter switches. Invariants: conservation by construction
(`sum vol rhs = 0` on a periodic grid; with walls the mass and energy totals are conserved for `SlipWall` and
adiabatic, motionless `NoSlipWall` sides); free-stream preservation (`rhs(const) = 0` up to round-off on any
tensor-product grid, because every face flux of a uniform state is the same `f(u)` and the viscous flux of a
uniform state is exactly zero); equivariance under the grid symmetries of section 10.

Unit tests (tests/unit/compressible/test_semidiscrete.py): `rhs` equals an independent NumPy evaluation of the
same formulas (loops over faces, written in the test) at round-off on random periodic data for every
reconstruction of `cfdlab.fv.reconstruction` with `HLLC` (`scale` summed magnitudes `2 max|G| / min dx`,
`n_ops = OPS_PER_FACE`); a 2D state constant along axis 1 evolves like `FiniteVolume1D` with `Euler1D` on the
reduced components at round-off (the 1D/2D consistency the dimension-by-dimension design promises); the
telescoping identity `|sum vol rhs| <= roundoff` on periodic random data (`scale = sum vol |rhs contributions|`,
`n_ops = 2 n_cells`); `ops_per_step` and `rate` against the formulas of section 2.2; `positivity_activity == 0` on
smooth data; ValueError rules; jit/eager agreement, no retracing (`eqx.debug.assert_max_traces`), float32
preserved.

## 9. Models, rows, problems and cases

### 9.1 `src/cfdlab/compressible/models.py`

```python
@dataclasses.dataclass(frozen=True, slots=True)
class CompressibleComponents:  # final; plain data
    ndim: int
    reconstruction: type[AbstractReconstruction]
    limiter: type[AbstractLimiter] | None
    flux: type[AbstractNumericalFlux]
    variables: Literal["conservative", "primitive"]
    viscous: bool
    positivity: bool


class AbstractCompressibleModel(AbstractModel[Float[Array, "*n ncomp"]]):
    scheme: AbstractVar[FiniteVolumeND]
    components: AbstractClassVar[CompressibleComponents]

    def __check_init__(self) -> None: ...  # scheme matches components (section 2.3)
    def explicit_rhs(self, s: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "*n ncomp"]: ...
    def implicit_rhs(self, s: Float[Array, "*n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "*n ncomp"]: ...
    def max_stable_dt(self, s: Float[Array, "*n ncomp"], params: Params) -> Scalar: ...  # 1 / scheme.rate(s)
    def conserved_totals(self, s: Float[Array, "*n ncomp"]) -> Float[Array, " n_cons"]: ...  # scheme.totals
    def ops_per_step(self) -> int: ...
    def positive_parts(self, s: Float[Array, "*n ncomp"]) -> Float[Array, "*n 2"]: ...  # (rho, p)
    def primitive(self, s: Float[Array, "*n ncomp"]) -> Float[Array, "*n ncomp"]: ...
    def symmetry_actions(
        self,
    ) -> tuple[tuple[str, Callable[[Float[Array, "*n ncomp"]], Float[Array, "*n ncomp"]]], ...]: ...
```

`AbstractCompressibleModel` is abstract (it leaves `metadata`, `components` and `scheme` abstract) and implements
every `AbstractModel` method concretely; the five final classes add no method and override nothing (hierarchy rules
(a) and (b)); `implicit_rhs` returns `jnp.zeros_like(s)`. `COMPRESSIBLE_MODELS: tuple[type[AbstractCompressibleModel],
...]` lists the finals in registry order. IC-2 of Phase 03 (metadata as an instance field, Phase 03 Q5) is not
adopted: five one-line final classes cost less than migrating every existing model (section 17).

`symmetry_actions()` returns the grid symmetries the scheme commutes with, decided from the scheme only:
`UniformGrid` models offer `reflect{d}` for each axis whose two sides carry the same mirror-invariant rule
(`Periodic`, `Extrapolate`, `SlipWall`, a `NoSlipWall` with zero wall velocity and equal temperature, the same
`FarField` state with zero normal velocity), and `rotate{a}{b}` and `swap{a}{b}` for axis pairs with equal cell
counts, equal extents and equal rule pairs (2D: `(0, 1)`; 3D: `rotate01`, `rotate12`, `swap02`, which with the
reflections generate the symmetry group of the cube); `StretchedGrid` models return `()`. Actions on the state:
`reflect{d}`: `flip(u, axis=d)` with `m_d -> -m_d`; `rotate{a}{b}`: `jnp.rot90(u, k=1, axes=(a, b))` with
`(m_a, m_b) -> (-m_b, m_a)`; `swap{a}{b}`: `swapaxes(u, a, b)` with `m_a` and `m_b` exchanged. All are exact
(index permutations and sign flips).

### 9.2 Registry rows (`src/cfdlab/registry/entries.py`, one appended splat line `*COMPRESSIBLE_ROWS,`)

Common metadata: `family = "fv"`, `time_order = 3`, `space_order = 2`, `dtypes_verified = {"float64"}`, `ad_modes =
{"jvp"}` (section 11), reconstruction `MUSCL(VanLeer())`, flux `HLLC()`, gas
`IdealGas(1.4, 1.0)`; references: Toro 2009 (doi:10.1007/b79761), van Leer 1979 (doi:10.1016/0021-9991(79)90145-1),
Toro, Spruce and Speares 1994 (doi:10.1007/BF01414629), Batten et al. 1997 (doi:10.1137/S1064827593260140), Shu
and Osher 1988 (doi:10.1016/0021-9991(88)90177-5), plus Zhang and Shu 2010 (positivity row) and Schlichting and
Gersten 2017 (NS rows). Every row claims `conservation`, `translation`, `free_stream` and `rotation_reflection` (unless step B triggers the
pre-registered reduction of section 14.4);
the positivity row also claims `positivity`. No row claims `entropy` (MUSCL rows do not, Phase 03 finding 8),
`galilean`, `steady_state` or `dt_independence`.

| Class | Key | Equations | Variables | Viscous | Positivity | Extra invariant |
| --- | --- | --- | --- | --- | --- | --- |
| `Euler2DHLLCMUSCLVanLeer` | `fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3` | `euler2d` | primitive | no | no | |
| `Euler2DHLLCMUSCLVanLeerZS` | `fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3` | `euler2d` | conservative | no | `ZhangShuLimiter(1e-13)` | positivity |
| `Euler3DHLLCMUSCLVanLeer` | `fv3d.compressible.euler.hllc.muscl_vanleer.ssprk3` | `euler3d` | primitive | no | no | |
| `NS2DHLLCMUSCLVanLeer` | `fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3` | `cns2d` | primitive | `mu`, `Pr` | no | |
| `NS3DHLLCMUSCLVanLeer` | `fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3` | `cns3d` | primitive | `mu`, `Pr` | no | |

`tests/invariants/test_generated_invariants.py` picks the rows up unchanged: 21 generated cases (5 conservation,
5 translation, 5 free_stream, 5 rotation_reflection, 1 positivity), within the budget of section 14 (proved by step B
before step 9).

### 9.3 `src/cfdlab/compressible/cases.py` and `src/cfdlab/compressible/problems.py`

```python
def make_model(
    cls: type[AbstractCompressibleModel],
    *,
    shape: tuple[int, ...],
    lower: tuple[float, ...],
    upper: tuple[float, ...],
    rules: tuple[tuple[GasSideRule, GasSideRule], ...],
    maps: tuple[StretchMap, ...] | None = None,  # None: UniformGrid; else StretchedGrid with these maps
    betas: tuple[float, ...] | None = None,
    gamma: float,
    gas_constant: float,
    mu: float = 0.0,
    prandtl: float = 0.72,
) -> AbstractCompressibleModel: ...
def smoke_case(cls: type[AbstractCompressibleModel]) -> Case: ...
def fixed_dt_case(
    model: AbstractCompressibleModel, state0: Float[Array, "*n ncomp"], *, t_end: float, cfl: float
) -> Case: ...
def compressible_objective(
    model: AbstractCompressibleModel,
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_steps: int,
    params: Params,
    *,
    checkpoint_inner: bool,
) -> Callable[[PyTree], Scalar]: ...
def unrolled_objective(case: Case) -> Callable[[PyTree], Scalar]: ...
```

`make_model` is the registry factory (`functools.partial(make_model, C)`); it builds the law, reconstruction, flux,
grid (`halo = 2`), `CompressibleBC` and, from `C.components`, the `ViscousFlux` and `ZhangShuLimiter`.
`fixed_dt_case` applies the time-step rule of section 2.2 (`n_steps = ceil(t_end / dt)`, `dt = t_end / n_steps`,
stored as a float) with an objective from `compressible_objective(..., checkpoint_inner = True)`.

`smoke_case(cls)`: periodic unit square `(16, 16)` (2D rows) or unit cube `(4, 4, 4)` (3D rows), exactly one
step (section 14.2), `cfl = 0.4` with `dt` from the rule of section 2.2 computed once, `mu = 0.01`, `prandtl = 0.72` for NS rows;
point values at the cell centres `x_d = (i_d + 1/2) / n_d` of the generic data

- `rho = 1 + 0.2 sin(2 pi x_0 + 0.3) + 0.1 cos(2 pi (x_{D-1} + 2 x_0) + 1.1)`,
- `v_d = 0.4 + 0.15 sin(2 pi (x_d + 2 x_{(d+1) mod D}) + 0.7 d + 0.2)`,
- `p = 1 + 0.1 cos(2 pi (x_0 - x_{D-1}) + 2.0) + 0.05 sin(4 pi x_{D // 2})`,

converted with `primitive_to_conserved` (no symmetry of the group of section 9.1 maps the data to themselves, so
`rotation_reflection` is not vacuous; every total is nonzero: the mean momenta are about 0.4). Objective:
`J(u0) = (1/N) sum_i w_i rho_i(dt)^2`, `w_i = 1 + i / N` over the flattened cell index, through `integrate` with 1
snapshot of 1 step and `checkpoint_inner = True`; `unrolled_objective` is the same with
`checkpoint_inner = False` (Phase 03 `fv_objective` pattern; `fv_objective` itself is typed for
`AbstractFV1DModel` and is not reused).

`problems.py` (pure functions, NumPy-free, dtype-generic) holds the data of the gate tests, each documented with
its derivation: `isentropic_vortex(eos, x, t, *, beta, center, velocity, period)` (primitive point values) and
`vortex_cell_averages(eos, grid, t, *, n_gauss)`; `acoustic_plane_wave(eos, grid, *, k, amplitude, rho0, c0)` (cell
averages of the linear simple wave); `couette_temperature(y, *, t_low, t_high, mu, k, u_wall, height)`;
`normal_shock_state(eos, mach, rho1, p1)` (Rankine-Hugoniot, returns `rho2, p2, u2` with `u2` the post-shock gas
speed in the frame where the pre-shock gas is at rest); `double_mach_data(eos)` (initial state function, the
`StateGhost` functions of the left, bottom and top sides); `sedov_state(eos, grid, *, energy, ambient_pressure)`;
`double_rarefaction_state(eos, grid, *, axis, speed, rho, p)`.

## 10. Invariant implemented in Phase 04: `rotation_reflection` (`src/cfdlab/testing/invariants.py`)

```python
@runtime_checkable
class SymmetricModel(Protocol):
    def symmetry_actions(self) -> tuple[tuple[str, Callable[[PyTree], PyTree]], ...]: ...
```

`CATALOG["rotation_reflection"](entry, case)`: `ValueError` unless `case.model` is a `SymmetricModel` with at least
one action. `s1 = run_case(case)`; for every `(name, g)`: `ValueError` if `max |g(s0) - s0| <=
roundoff_atol(n_ops, max |s0|)` (the action does not move the initial state, so the check would prove nothing; the
`free_stream` zero-state precedent), else `assert_array_roundoff(run_case(case, state0 = g(s0)), g(s1), n_ops =
case.n_steps x ops_per_step, label = f"{key}:rotation_reflection:{name}")` per leaf (scale `max |g(s1)|`). The
model, not the case, owns the actions, because the symmetry group depends on its grid, boundary condition and
state layout; the case only supplies the initial state, which must not be invariant. Models whose parameters
transform under the symmetry (a body force, a wind) must return only the actions under which the parameters are
invariant; no Phase 04 model has such parameters.

`CATALOG` keeps its twelve names; `rotation_reflection` leaves the deferred set, which becomes `similarity: 13`,
`limits: 10`. Removed test case: `test_deferred_invariants_raise[rotation_reflection]` (3 cases to 2; computed
parametrization), compensated by four appended tests in tests/unit/testing/test_invariants.py with test-local models
(outside hierarchy rule (c), the Phase 03 precedent): `test_rotation_reflection_passes_local_model` (isotropic
periodic diffusion `u_t = Laplacian u` on a 12 x 12 grid, one component, the four actions of the square without
sign flips); `test_rotation_reflection_detects_asymmetric_model` (first-order upwind advection with wind `(1, 0)`
declaring `rotate01`: `ToleranceError`); `test_rotation_reflection_requires_protocol`;
`test_rotation_reflection_vacuous_action_raises` (an initial state invariant under the action). The pinned sets
`IMPLEMENTED` and `DEFERRED_PHASES` of that file change in the same commit (build step 13). Recorded in
docs/decisions/invariants.md by build step 0.

## 11. AD modes

| Component | jvp | reverse | Mechanism |
| --- | --- | --- | --- |
| eos, sweep laws, viscous flux | yes | yes | pure jnp, smooth on admissible states |
| `CompressibleBC` | yes | yes | index copies, sign flips, `where` on characteristic branches (kinks) |
| `ZhangShuLimiter` | yes | yes, piecewise | `where(theta < 1, ...)`: identity branch where inactive, a kink at activation |
| `FiniteVolumeND`, the five models | yes (declared) | computed but not declared (Q9) | Phase 02 `SSPRK3` inside `integrate`, two-level checkpointing |
| problem builders (`problems.py`) | not claimed | not claimed | reference data |

Every row declares `{"jvp"}` only. Reverse mode is not declared because of its compile cost: the reverse program of
the revision-1 8-step 2D Euler smoke objective took 1334 s to compile on the loaded machine, and the other rows'
reverse compiles were stopped after more than 20 minutes each, which no fast-tier or nightly budget can hold.
Reverse mode itself was correct: gradient and `jvp` agreed to 2.2e-16 (`|<g, n> - jvp|` at `sum |g n| = 9.6`). The
revision-1 Taylor slope miss (fit 2.172) came from the step choice, `h0 |dJ| / r1(h0) = 3.8 < 10` at `h0 = 1e-4`, not
from reverse mode (open question Q9). A raw `jax.grad` on these rows is not blocked (the Phase 03 known limitation of
`require_ad_mode`), only undeclared. Tests (tests/ad/test_compressible_ad.py, not a gate file; every case starts
with `cfdlab.registry.admodes.require_ad_mode(entry, mode)`; rows selected by `family = "fv"` and keys containing
`.compressible.`, with a row-count test of 5), forward mode only, the Phase 03 `jvp`-only pattern:

- `test_jvp_taylor_remainders_compressible[entry]`: `r0(h) = |J(u0 + h d) - J(u0)|` and `r1(h) = |J(u0 + h d) -
  J(u0) - h jvp(J)(u0; d)|` with the smooth direction `d_c(x) = sum_{m=1..3} (a_{cm} sin(2 pi m (x_0 + ... +
  x_{D-1})) + b_{cm} cos(2 pi m (x_0 - 2 x_{D-1})))`, `(a, b) = jax.random.normal(jax.random.key(0), (2, 3, D + 2))`,
  `hs = h0 / 2^k`, `k = 0..4`, `h0 = 1e-4` chosen by the rule `h0 |dJ| / r1(h0) >= 10`, which the test asserts
  first (`STEP_RATIO_MIN = 10`); then `assert_convergence_order(hs, r0, expected = 1, reference_abs = |J(u0)|,
  n_ops_hint = 1)` and `p1 - p0 >= MIN_REMAINDER_GAP = 0.5`. Prototype on the one-step smoke objectives (section
  14.2), all five rows:

  | Row | `J0` | `dJ` | `h0 |dJ| / r1(h0)` | `p0` | `p1` | gap | smallest `r1` (floor `1000 u |J0|`) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 2D Euler | 1.4722 | -2.234e-3 | 55.5 | 0.994 | 2.000 | 1.006 | 1.57e-11 (1.6e-13) |
  | 2D positivity | 1.4722 | -2.425e-3 | 61.0 | 0.995 | 2.006 | 1.011 | 1.52e-11 (1.6e-13) |
  | 2D NS | 1.4726 | -2.174e-3 | 54.6 | 0.994 | 2.012 | 1.017 | 1.49e-11 (1.6e-13) |
  | 3D Euler (4^3) | 1.4583 | -2.362e-3 | 15.6 | 0.979 | 1.885 | 0.906 | 8.26e-11 (1.6e-13) |
  | 3D NS (4^3) | 1.4584 | -2.203e-3 | 15.2 | 0.979 | 1.889 | 0.911 | 7.75e-11 (1.6e-13) |

  Smallest step ratio 15.2 (margin 1.5 over the rule). For the 3D rows smaller `h0` crosses a kink of the coarse
  `4^3` data (`h0 = 1e-5`: `p1` 1.475, gap 0.477), recorded and not used; the 2D rows stay clean at `h0 = 1e-5` and
  `1e-6` (`p1` 1.896 to 2.000).
- `test_undeclared_ad_modes_raise_compressible[entry][mode]`: `require_ad_mode` raises `ValueError` matching the
  key and "not declared" for `vjp_unrolled`, `vjp_checkpointed` and `vjp_implicit` (15 cases).

All cases are `slow` if measured above 10 s.

## 12. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions use `cfdlab.testing.tolerances`; each
docstring names the law and states that no reference key is used (C01 to C09) or names the key (C10). Round-off
assertions state `scale` (summed term magnitudes) and `n_ops`; order tests state levels, `reference_abs`,
`n_ops_hint` (the step count of the finest level, the Phase 03 C09 and C10 precedent), the floor
`PLATEAU_FACTOR x C_ROUNDOFF x gamma(n_ops_hint) x reference_abs = 1000 gamma(n_ops_hint) reference_abs` and the
margin (finest error / floor). `NEGATIVE_CONTROL_FACTOR = 1000` (a negative control exceeds its own round-off
tolerance by this factor). Row selections are `registry.select(family = "fv", ...)` filtered to keys containing
`.compressible.` (helper `compressible_rows(**filters)` in each file), so every id contains `compressible`.
Fast-tier budget: about 60 s per file and 10 s per case; a case measured above 10 s carries `@pytest.mark.slow`
with its time in the PROGRESS entry. The gate runs without marker filters.

### P04-C01 tests/unit/compressible/test_eos.py (unit)

- `test_round_trip_primitive_compressible[D]`, `D in (1, 2, 3)`: Hypothesis over `admissible_gas_states(D)`,
  200 examples: `w' = conserved_to_primitive(eos, primitive_to_conserved(eos, w))`, per component
  `assert_roundoff(|w'_c - w_c|, scale_c, n_ops = 20)` with `scale = rho` (density), `|v_d|` (velocities),
  `p + (gamma - 1) rho |v|^2` (pressure: the summed magnitudes of `E` and `sum_d m_d v_d / 2` inside
  `p = (gamma - 1)(E - sum_d m_d v_d / 2)`).
- `test_round_trip_conserved_compressible[D]`: `u' = primitive_to_conserved(eos, conserved_to_primitive(eos, u))`
  for `u = primitive_to_conserved(w)`, `scale = rho`, `|m_d|`, `E + rho |v|^2`, `n_ops = 20`.
- `test_sound_speed_identity_compressible`: on 200 Hypothesis `(rho, p)` pairs, `c2_def = dp/drho|_e + (p /
  rho^2) dp/de|_rho` from `jax.grad(eos.pressure, argnums = (0, 1))` at `e = eos.internal_energy(rho, p)`;
  `assert_roundoff(|c2_def - eos.sound_speed_sq(rho, p)|, ...)` and `assert_roundoff(|c2_def - gamma p / rho|,
  ...)` with `scale = |dp/drho| + (p / rho^2)|dp/de| + gamma p / rho`, `n_ops = 10`; also the sweep-law flux
  Jacobian at `v = 0` has the eigenvalues `pm sqrt(gamma p / rho)` and 0 (Bauer-Fike scale, `n_ops = 200`).
- `test_round_trip_float32_compressible`: the round trips in float32 (`dtype = float32` tolerances) on 50 fixed
  draws; outputs stay float32.

Prototype (JAX float64, the formulas of section 3, 20000 draws with `rho, p` log-uniform in `[1e-3, 1e3]` and
`v_d` in `[-10, 10]`, wider than the strategy): largest defect over tolerance 1.81e-2 (primitive round trip),
1.44e-2 (conserved round trip) over `D = 1, 2, 3`, and 1.85e-2 for the sound-speed identity.

### P04-C02 tests/verification/compressible/test_isentropic_vortex.py (verification, slow)

Isentropic vortex (Shu 1998, doi:10.1007/BFb0096355; Yee, Sandham and Djomehri 1999, doi:10.1006/jcph.1998.6177),
an exact translating solution of the 2D Euler equations: periodic `[0, 10]^2`, `gamma = 1.4`, strength
`beta = 5`, centre `(5, 5)`, mean flow `(1, 1)`, `rho = 1` and `p = 1` at infinity, with `r^2` the squared
minimum-image distance to the centre `(5, 5) + t (1, 1)`: `T = 1 - (gamma - 1) beta^2 / (8 gamma pi^2)
exp(1 - r^2)`, `rho = T^{1/(gamma - 1)}`, `p = rho^gamma`, `(u, v) = (1, 1) + beta / (2 pi) exp((1 - r^2)/2)
(-dy, dx)`. The test checks with SymPy that this field satisfies `dp/dr = rho v_theta^2 / r` and is isentropic (a
derivation in the test, gates rule 1 style; no registry key). Initial data and the exact solution at `T = 2` are
4 x 4 Gauss-Legendre cell averages of the conservative variables. `cfl = 0.4`, `dt` from section 2.2.
Error `E_N = max_cells |rho - rho_exact|`.

- `test_vortex_order_compressible[entry]` for the two `euler2d` rows: levels N = 32, 64, 128, 256 (steps 87, 173,
  345, 691), `assert_convergence_order(hs, errs, expected = 2, reference_abs = 1.0, n_ops_hint = 691)` (floor
  `1000 gamma(691) = 7.7e-11`). Norm per row, fixed here (open question Q5): the primitive-variable row uses the
  max norm `E_N` above; prototype (JAX, primitive MUSCL van Leer, HLLC) 6.740e-2, 1.746e-2, 4.251e-3, 1.070e-3, fit
  1.997 (local 1.949, 2.038, 1.990), margin 1.4e7. The positivity row (conservative MUSCL, limiter inactive) uses
  the L1 norm `h^2 sum |rho - rho_exact| / 100`; prototype 3.578e-3, 9.721e-4, 2.565e-4, 6.137e-5, fit 1.952
  (local 1.880, 1.922, 2.064), margin 8.0e5. The other norm is logged for both rows: positivity row max norm
  7.587e-2, 2.657e-2, 1.784e-2, 6.511e-3 (local 1.514, 0.575, 1.454; risk R3); primitive row L1 3.052e-3,
  6.573e-4, 1.309e-4, 2.826e-5 (local 2.215, 2.328, 2.212, pre-asymptotic above order 2).
- Single-norm alternative, measured for review 1 and rejected: L1 for every row over N = 64, 128, 256, 512. The
  primitive row gives 6.5725e-4, 1.3088e-4, 2.8257e-5, 6.6804e-6 (steps 173 to 1381), fit 2.207 (local 2.328,
  2.211, 2.081): still above order 2 and outside the 0.15 band at N = 512, so L1 cannot gate it; its max norm over
  the same levels is 1.746e-2, 4.251e-3, 1.070e-3, 2.737e-4, fit 1.997 (local 2.038, 1.990, 1.967). The max norm
  cannot gate the positivity row (risk R3). The mixed norms therefore stay, with the fixed rationale recorded by
  step 0 in docs/decisions/compressible.md: each row is gated in the norm in which its levels are asymptotic,
  max norm for primitive-variable rows (the order of the face values in the smooth core, where the limiter is
  inactive) and L1 for the conservative-variable positivity row (component-wise limiting of the momenta clips
  their extrema near the vortex core, an `O(h)` error on `O(h)` of the area, which the L1 norm sees as `O(h^2)` and
  the max norm does not). The positivity row's docstring states the limitation: max-norm density order on smooth
  vortex data is not claimed. Cost of the N = 512 level: 2002 s on the loaded machine, so the gated levels stay
  32 to 256.
- `test_vortex_order_3d_compressible`: the `euler3d` row on `(N, N, 4)` cells over `[0, 10]^2 x [0, 4 h]` (the
  vortex in the `(x_0, x_1)` plane, uniform along `x_2`), levels N = 32, 64, 128 (steps 105, 209, 419; the time-step
  rule includes the `x_2` term, so the steps differ from 2D), max norm, `n_ops_hint = 419` (floor 4.7e-11).
  Prototype: 6.738e-2, 1.7455e-2, 4.2523e-3, fit 1.993 (local 1.949, 2.037), margin 9.0e7; the state stays uniform
  along `x_2` bitwise (asserted: `max |u - u[:, :, :1]| == 0`, an index-permutation property of identical columns).
- Not gated, recorded for decision 2: WENO-Z (`eps = 1e-40, q = 1`, halo 3) on the same problem gives 1.154e-2,
  3.201e-3, 8.198e-4, 2.067e-4 (max norm, fit 1.937, local 1.850, 1.965, 1.988), second order like MUSCL.

### P04-C03 tests/invariants/test_free_stream.py -k compressible (invariants)

What this criterion checks: free-stream preservation of a tensor-product finite-volume update is structural. Every
face flux of a uniform state is the same `f(u)` and the viscous flux of a uniform state is exactly zero, so the
telescoping difference vanishes whatever the cell widths; the tests confirm that the implementation keeps this
property (reconstruction, boundary rules and primitive maps included) on strongly stretched grids, to round-off. The
metric geometric conservation law of curvilinear or moving meshes (face normals and areas, Thomas and Lombard 1979)
is not exercised here; it belongs to P7F-C06 (step 0 records the same statement in docs/decisions/invariants.md).

New file (Phase 04). Grids: 2D `StretchedGrid((24, 20), lower (0, 0), upper (1, 1.5), maps ("tanh", "sinh"),
betas (2, 2))`; 3D `StretchedGrid((12, 10, 8), upper (1, 1.5, 2), maps ("tanh", "sinh", "tanh"), betas (2, 2, 2))`
(cell widths 7.2e-3 to 0.142 in 2D, 1.7e-2 to 0.479 in 3D). Free stream `w_inf = (1.2, 0.3, -0.2, 0.9)` (2D) and
`(1.2, 0.3, -0.2, 0.1, 0.9)` (3D), subsonic and oblique to every axis. `fixed_dt_case` with 20 steps (2D) or 10
steps (3D) at `cfl = 0.4`; NS rows `mu = 0.01`.

- `test_free_stream_compressible_farfield[entry]` (5 rows; every `test_free_stream_compressible_*` selection is
  `compressible_rows()` with no invariant filter, so section 14.4 can never remove a case): `FarField(w_inf)` on every side;
  `CATALOG["free_stream"](entry, case)` (`scale = max |u_inf| = 2.328` (2D), `2.334` (3D); `n_ops = n_steps x
  ops_per_step`: 2D Euler tolerance `10 gamma(20 x 1204800) x 2.328 = 6.2e-8`, 3D Euler `1.2e-7`).
  Prototype defects: 5.0e-16 (2D Euler), 4.4e-16 (2D NS), 3.7e-16 (3D Euler), 2.1e-16 (3D NS); margins above 1e8.
- `test_free_stream_compressible_transmissive[entry]` (5 rows): `Extrapolate` on every side. Prototype 2.8e-17
  (2D Euler).
- `test_inconsistent_metric_breaks_free_stream_compressible` (negative control): a test-local model on the same 2D
  grid that differences `G / J_f` with `J_f` the centred node-difference Jacobian at the faces
  (`numpy.gradient(x_nodes, xi)`) and divides by `1 / n_d` instead of using the cell widths (the metric inside the
  difference, the GCL error of Thomas and Lombard 1979, doi:10.2514/3.61273): `CATALOG["free_stream"]` raises
  `ToleranceError`, and its defect (prototype 1.595) is at least `NEGATIVE_CONTROL_FACTOR` times the tolerance; on
  the uniform grid of the same shape the same model passes (prototype 7.6e-15), so the stretching is what the test
  exercises.

### P04-C04 tests/invariants/test_symmetry.py -k compressible (invariants)

New file (Phase 04). Discontinuous data `riemann_data(shape, seed = 0)` (helper in the test file): a table of 8
admissible primitive states drawn with `numpy.random.default_rng(0)` (`rho` in `[0.5, 2]`, `v_d` in `[-0.5,
0.5]`, `p` in `[0.3, 2]`), cell `i` taking row `(sum_d (d + 1) [x_d > 0.3 + 0.1 d]) mod 8` (planar jumps at
different positions per axis, so no group action maps the data to themselves).

- `test_symmetry_compressible_smoke[entry]` (5 rows; every `test_symmetry_compressible_*` selection is
  `compressible_rows()` with no invariant filter, the discontinuous case further restricted by key to the Euler rows): `CATALOG["rotation_reflection"](entry,
  entry.smoke_case())` over the actions of section 9.1 (2D: `reflect0`, `reflect1`, `rotate01`, `swap01`; 3D:
  `reflect0..2`, `rotate01`, `rotate12`, `swap02`). One-step smoke cases (section 14.2); tolerances (section 2.2): `7.25e-10 x scale`
  (2D Euler, `scale = 3.152`, so 2.3e-9), `4.0e-10 x scale` (3D Euler `(4, 4, 4)`, `scale = 3.207`, so 1.3e-9), twice
  the operation count for NS. Prototype largest defects over all actions: 4.4e-16 for each of the five rows (margins
  above 2.9e6); every action moves the initial state (`min max |g(s0) - s0|` = 0.725 in 2D, 0.676 in 3D), so no
  action is vacuous. (Revision 1's 8-step and `8^3` smoke cases gave at most 1.33e-15.)
- `test_symmetry_compressible_discontinuous[entry]` (the three Euler rows): `riemann_data` on the periodic
  `(32, 32)` square, 40 steps (2D), and the periodic `(16, 16, 16)` cube, 20 steps (3D), `cfl = 0.4`, through
  `fixed_dt_case`; plus, for the two 2D rows, a `SlipWall` box. Tolerances `10 gamma(40 x 2534400) x 5.085 =
  5.7e-7` (2D) and `10 gamma(20 x 19584000) x 5.081 = 2.2e-6` (3D). Prototype largest defects: 3.5e-14 (2D
  periodic, `swap01` 0.0), 2.1e-14 (2D slip walls), 1.3e-14 (positivity row, periodic), 8.9e-15 (3D).
- `test_biased_scheme_breaks_symmetry_compressible` (negative control): a test-local model whose axis-0 sweep uses
  `HLLC` and axis-1 sweep `Rusanov` (same reconstruction, smoke data of the 2D Euler row, 8 steps as measured): `rotate01` and `swap01`
  raise `ToleranceError`, each defect at least `NEGATIVE_CONTROL_FACTOR` times its tolerance, while `reflect0`
  still passes. Prototype: `rotate01` and `swap01` 1.977e-2 (scale 3.251; 1.1e6 times the tolerance 1.8e-8),
  `reflect0` 1.8e-15.
- `test_symmetry_actions_compressible`: the action names per row are exactly those listed above; a
  `StretchedGrid` model returns `()`; an `(16, 12)` grid offers reflections only.

### P04-C05 tests/invariants/test_conservation.py -k compressible (invariants; shared file, appended)

Appended after build step S has key-scoped the Phase 03 selection (section 18). Rows: the five `.compressible.` keys
(`compressible_rows()`, by key, not by claimed invariant, so section 14.4 cannot remove a case).

- `test_conservation_compressible_smoke[entry]`: `CATALOG["conservation"](entry, entry.smoke_case())`
  (one step; `scale = max |totals| = 2.671` (2D), `2.758` (3D), tolerance `7.25e-10 x scale` and `4.0e-10 x scale`;
  NS twice the operation count). Prototype drift: 5.6e-17 (all three 2D rows), 8.9e-16 (3D Euler), 1.1e-16 (3D NS).
- `test_conservation_compressible_discontinuous[entry]`: `riemann_data` (section above) on the periodic `(32, 32)`
  square (2D rows, 40 steps) and `(16, 16, 16)` cube (3D rows, 20 steps). Per component `c`:
  `assert_roundoff(|T_c(final) - T_c(0)|, scale = max over steps of sum_cells vol |u_c|, n_ops = n_steps x
  ops_per_step)` (summed magnitudes, because the mean momenta are small). Prototype drift (Euler): 2D at most
  7.1e-15 (energy, scale 4.12; momenta 2.8e-16 at scales 0.17 and 0.32); 3D at most 1.8e-15 (energy, scale 3.43);
  NS rows (`mu = 0.01`): 2D at most 7.1e-15 (energy), 3D at most 1.8e-15 (energy), the same as Euler to two digits. Tolerances 2D `10 gamma(1.01e8) x scale = 1.1e-7 x scale`, 3D `4.3e-7 x scale`.
- `test_conservation_compressible_slip_walls[entry]` (the two `euler2d` rows): `riemann_data` in a `SlipWall` box,
  40 steps: mass and energy totals conserved with the same assertion (momentum is not: the walls exert pressure,
  prototype momentum change 3.9e-2 and 1.9e-2); prototype mass 1.3e-15, energy 6.2e-15.

### P04-C06 tests/verification/compressible/test_acoustic.py (verification, slow)

Linear acoustics of the row `fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3` around `rho0 = 1`, `c0 = 1`,
`p0 = rho0 c0^2 / gamma`, `gamma = 1.4`, periodic. A right-going plane simple wave `p' = eps sin(2 pi k . x)`,
`rho' = p' / c0^2`, `v' = p' / (rho0 c0) k / |k|`, `eps = 1e-6` (linear regime; the nonlinear phase shift is
`O(eps^2)`), initial cell averages from the exact cell average of the sinusoid, `sin(2 pi k . x_c) prod_d
sinc(k_d h_d)` (NumPy `sinc`), applied to the primitive perturbations. Final time `T = 1 / |k|` (one period).
Measured speed from the phase of the fundamental Fourier coefficient `a(t) = sum_i p'_i exp(-2 pi i k . x_i)`:
`c_num = c0 - arg(a(T) / a(0)) / (2 pi |k| T)`; error `E = |c_num - c0|`, the dispersion error of the scheme
(Tam and Webb 1993, doi:10.1006/jcph.1993.1142, modified-wavenumber view), which must vanish at the design order.

- `test_acoustic_speed_x_compressible`: `k = (1, 0)` on the strip `[0, 1] x [0, 4 / N]` with `(N, 4)` square cells,
  levels N = 64, 128, 256, 512 (steps 321, 641, 1281, 2561): `assert_convergence_order(hs, errs, expected = 2,
  reference_abs = 1.0, n_ops_hint = 2561)` (floor 2.8e-10). Prototype: 6.534e-4, 1.776e-4, 4.654e-5, 1.197e-5, fit
  1.924 (local 1.879, 1.932, 1.959), margin 4.2e4; `c_num > c0` at every level; amplitude ratio 0.99820 to
  0.999997.
- `test_acoustic_speed_diagonal_compressible`: `k = (1, 1)` on the unit square with `(N, N)` cells, levels N = 64,
  128, 256 (steps 227, 453, 906), `n_ops_hint = 906` (floor 1.0e-10). Prototype: 6.558e-4, 1.779e-4, 4.657e-5,
  fit 1.908 (local 1.882, 1.933), margin 4.6e5. The diagonal and axis errors agree to 0.4 percent at equal N (the
  dimension-by-dimension scheme is nearly isotropic for this mode); logged, not asserted.
- N = 32 is excluded from both: pre-asymptotic (2.186e-3 and 2.207e-3, local orders 1.742 and 1.751), because the
  van Leer limiter clips the slope at the extrema of the sinusoid in a fixed number of cells per wavelength.

### P04-C07 tests/verification/compressible/test_couette_heating.py (verification, slow)

Row `fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3`. Plane Couette flow between an isothermal wall at rest
(`y = 0`, `T_0 = 1.0`) and an isothermal wall moving with `U = 1` (`y = H = 1`, `T_1 = 1.1`): `x` periodic with 4
cells on `[0, 1]`, `N` cells in `y`, `NoSlipWall((0, 0), 1.0)` and `NoSlipWall((1, 0), 1.1)`; `gamma = 1.4`,
`R = 1`, `mu = 0.05`, `Pr = 0.72` (so `k = mu cp / Pr = 0.2431`, `Re = rho U H / mu = 20`, Mach about 0.85 at the
moving wall). Exact steady solution with constant `mu` and `k` (derived in the test docstring from the
`x`-momentum and energy equations: `(mu u')' = 0`, `(k T' + mu u u')' = 0`, `p` uniform): `u = U y / H`,
`T(y) = T_0 + (T_1 - T_0) y / H + (mu U^2 / (2 k)) (y / H)(1 - y / H)` (Schlichting and Gersten 2017, chapter 3,
Couette flow with dissipation). Initial state: the exact profiles at the cell centres with `p = 1`, `rho = p / (R
T)`; `t_end = 5`, `cfl = 0.4` (viscous limit); error `E_N = max_cells |T_num - T(y_c)|`, `T_num = p / (rho R)`.

- `test_couette_temperature_compressible`: levels N = 8, 16, 32, 64 (steps 447, 1086, 3389, 12099):
  `assert_convergence_order(hs, errs, expected = 2, reference_abs = 1.1, n_ops_hint = 12099)` (floor 1.5e-9).
  Prototype: 4.0104e-4, 1.0035e-4, 2.5100e-5, 6.2765e-6, fit 1.999 (local 1.9986, 1.9993, 1.9997), margin 4.2e3.
  The viscous-heating rise `mu U^2 / (8 k) = 2.571e-2` is 64 to 4100 times the error, so the test resolves the
  heating term. Steady state: at N = 16 the error at `t = 5` and `t = 10` differs by 1.0e-7 (1.0035e-4 and
  1.0045e-4), 0.1 percent of the error; the transient starts at `O(h^2)` (exact initial profile) and decays
  exponentially, so the same holds at every level.
- Logged (not asserted): the velocity error (6.717e-7, 1.726e-7, 4.331e-8, 1.083e-8, local 1.96, 1.99, 2.00; its
  finest margin over the floor is only 8) and the mean-pressure shift (3.8e-4 to 6e-6, `O(h^2)`).

### P04-C08 tests/invariants/test_positivity.py -k compressible (invariants; shared file, appended)

Row `fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3` (selected by key, `registry.get(ZS_KEY)` with the module constant
`ZS_KEY = "fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3"`, as C05 selects by key, never by the claimed
invariant, so C08 is never empty when section 14.4 drops the positivity claim; every test calls `CATALOG["positivity"]`
directly). `test_positivity_rows_compressible_are_the_expected_set` pins the key set of the file's parametrization,
`{ZS_KEY}`, not the claim set. Configurations are chosen here
(problem definitions, not reference values); no Toro table is read (section 1 decision 5).

- `test_positivity_compressible_near_vacuum[axis]`, `axis in (0, 1)`: double rarefaction on `[0, 1]^2` with 100
  cells along `axis` and 8 across, `Extrapolate` sides, `rho = 1`, `p = 1`, `v_axis = -5` for `x_axis < 1/2` and
  `+5` otherwise, transverse velocity 0, `t_end = 0.15`, `cfl = 0.4` (`fixed_dt_case`). The test computes and
  asserts the no-vacuum condition `10 < 2 (c_L + c_R) / (gamma - 1) = 11.83` (the pressure positivity condition of
  Toro 2009, chapter 4), so the exact solution has a positive but small star state, and runs
  `CATALOG["positivity"](entry, case)` (`assert_positive` on the minimum of `(rho, p)` over cells at every step,
  `scale = max |positive_parts(state0)| = 1`), and records `positivity_activity` at every step and asserts it is
  positive at some step (the limiter is exercised). Prototype minimum over the run: 1.825e-3 (`axis = 0`, 236
  steps) and 1.825e-3 (`axis = 1`); measured along `axis = 1`, the limiter is active at the start of 4 of the 236
  steps, in at most 16 cell-axis pairs.
- `test_positivity_compressible_sedov`: Sedov-Taylor point blast (Taylor 1950, doi:10.1098/rspa.1950.0049;
  Sedov 1959, no DOI): `[-1.5, 1.5]^2`, `(64, 64)` cells, `Extrapolate` sides, `rho = 1`, `v = 0`, ambient
  `p = 1e-10`, total energy `E_0 = 1` in the four centre cells (`E = E_0 / (4 h^2)` each), `t_end = 0.5`,
  `cfl = 0.4` (426 steps): `CATALOG["positivity"]` passes; limiter activity is logged, not asserted (open question
Q10). Search for a Sedov configuration that activates the limiter and breaks the unlimited conservative scheme
(review 1 gap 8), unlimited conservative MUSCL van Leer with HLLC, `cfl = 0.4`, ambient `p = 1e-14`: (A) energy 1 in
one centre cell, N = 64, `[-1.5, 1.5]^2`, 852 steps; (B) energy 0.25 in the corner cell of `[0, 1.2]^2` with
`SlipWall` at `x = 0` and `y = 0` and `Extrapolate` at the far sides, N = 64, `t = 1`, 5322 steps; (C) energy 1 in
the four centre cells, N = 128, 1703 steps; (D) as B with N = 128, 21286 steps: the unlimited scheme stays positive
in all four (minimum 1.0e-14, the ambient pressure). With the limiter, A and B report activity in 851 of 852 and
5321 of 5322 steps, and that activity is the degenerate floor of section 7, not need: `eps_c = min(1e-13, rho_bar,
p(u_bar))` equals the ambient pressure, a face pressure of the uniform ambient state that falls below it in the last
bit makes `theta = 0` (the numerator `p(u_bar) - eps_c` is 0), and those cells drop to first order;
`positivity_activity` counts them. The gated Sedov case therefore keeps the ambient `p = 1e-10`, above the floor,
where activity is 0. Prototype: minimum of `(rho, p)` over the run 1.0e-10 (the
  ambient pressure), and `positivity_activity` is 0 at every step: on this configuration the limiter is
  never needed (the unlimited conservative and primitive schemes stay positive as well). The test therefore asserts
  positivity only and logs the activity. Stated in the test docstring, the gate evidence and the PROGRESS entry of step
20: on Sedov the limited row stays positive, but not because of the limiter (activity 0; the unlimited scheme stays
positive too); the near-vacuum cases are what show the limiter is needed (activity asserted, unlimited scheme
non-finite after step 1).
- `test_unlimited_scheme_loses_positivity_compressible` (negative control for the check and for the limiter): the
  same scheme with `positivity = None` (`eqx.tree_at`, a test-local model class wrapping it) on the near-vacuum case
  `axis = 0`: `CATALOG["positivity"]` raises `ToleranceError`, and an eager step-by-step run shows a non-finite
  entry or a non-positive `rho` or `p` within the first 2 steps (`MAX_STEPS_TO_FAILURE = 2`). Prototype: non-finite
  after step 1 for `|v| = 3` and `5`. For context (logged): the primitive-variable row stays positive on this case
  (minimum 1.72e-3), the Phase 03 finding that primitive reconstruction is more robust; positivity is claimed only
  for the limited row.
- `test_limiter_inactive_on_smooth_flow_compressible`: the isentropic vortex of P04-C02 at N = 64, `T = 2` (173
  steps): `positivity_activity == 0` at every step (recorder observable), and the final state equals the run with
  `positivity = None` at round-off (`assert_array_roundoff`, `n_ops = 173 x ops_per_step`; not bitwise, because the
  two programs are compiled separately, section 15 finding 11). Prototype: activity 0 at every stage of all 173 steps (also 0 over the 87 steps at
  N = 32); the limited and unlimited final states agree bitwise at N = 64 and 128 and differ by 8.9e-15 at N = 32
  (tolerance `10 gamma(87 x 2534400) x scale = 2.4e-7 x scale`). Also on the smoke case (1 step).

### P04-C09 tests/regression/test_double_mach.py (regression, slow)

Double Mach reflection (Woodward and Colella 1984, doi:10.1016/0021-9991(84)90142-6), row
`fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3`. Problem definition: `[0, 4] x [0, 1]`, `gamma = 1.4`, a Mach
10 shock meeting the bottom wall at `x_0 = 1/6` at 60 degrees to the `x` axis, pre-shock state `(rho, u, v, p) =
(1.4, 0, 0, 1)` (sound speed 1). The post-shock state is derived in the test from the normal-shock relations
(`problems.normal_shock_state`, no registry key): `rho_2 = rho_1 (gamma + 1) M^2 / ((gamma - 1) M^2 + 2) = 8`,
`p_2 = p_1 (2 gamma M^2 - (gamma - 1)) / (gamma + 1) = 116.5`, gas speed `M c_1 (1 - rho_1 / rho_2) = 8.25` along
`(cos 30, -sin 30)`, i.e. `(7.1447, -4.125)`; shock position `x_s(y, t) = x_0 + y / sqrt(3) + 20 t / sqrt(3)`.
Sides: left `StateGhost(post)`, right `Extrapolate`, bottom `Split(axis = 0, at = 1/6, below = StateGhost(post),
above = SlipWall())`, top `StateGhost(exact)` (post-shock where `x < x_s(y_ghost, t)`). `t_end = 0.2`, `cfl = 0.4`,
grids `(4 n_y, n_y)`.

- `test_double_mach_self_convergence_compressible`: levels `n_y = 15, 30, 60, 120` (steps 153, 305, 610, 1219), all
  computed in the test. Successive differences `D_k = h_k^2 sum |rho_{n_k} - R rho_{n_{k+1}}|` (`h_k = 1 / n_k`, `R`
  the conservative block average over `2 x 2` cells of the next finer grid): `D_15`, `D_30`, `D_60`. Assertions:
  every run finite with `rho >= 1.4 - roundoff` and `p >= 1 - roundoff` (no undershoot below the pre-shock state;
  `assert_positive` on `rho - 1.4 + atol` is not used, the bound is checked with `assert_roundoff(max(0, 1.4 -
  min rho), scale = 1.4, n_ops = n_steps x ops_per_step)` and the same for `p`); the differences decrease
  monotonically with each ratio `D_k / D_{k+1} >= MIN_SELF_CONVERGENCE_RATIO = 2^(2/3 - 0.15) = 1.431`, derived, not
  chosen: the slowest feature of the solution is the slip line, a contact, whose L1 error for a non-compressive
  second-order scheme decays like `h^{p/(p+1)} = h^{2/3}` (the Phase 03 P03-C10 argument), so successive
  differences contract by at least `2^(2/3) = 1.587` per halving asymptotically (shocks contract by 2); the
  exponent is lowered by the order slack `ORDER_SLACK = 0.15` of the tolerance policy, the same allowance an order
  test grants. Measured: `D` = 0.8931, 0.4378, 0.2763, ratios 2.040 and 1.585 (smallest margin 1.585 / 1.431 = 1.108;
  the finest ratio sits at the slip-line rate); masses 31.751, 31.451, 31.427, 31.418; minima `rho = 1.4`, `p = 1.0` at every
  level. No order is asserted: the successive-difference local orders are 1.03 and 0.66, the expected mix of
  `O(h)` shocks and an `O(h^{2/3})` slip line for a non-compressive limiter is not yet asymptotic at these levels,
  and the revision-1 fit against the fixed `n_y = 120` reference (1.098) was biased upward by the reference's own
  error (review 1). Runtime (loaded laptop): 38.6 s, 18.5 s, 55.3 s, 198.1 s.
- `test_double_mach_golden_compressible`: the `n_y = 30` run; `num_regression.check` with one column per quantity and
  `tolerances = golden_tolerances({column: scale}, n_ops = 305 x ops_per_step, dtype = float64)` (proposal T1,
  section 17; `ops_per_step = 3 x 7350 x 4 x 100 = 8.82e6`, `n_ops = 2.69e9`, `10 gamma(n_ops) = 2.99e-6`), each
  column with its own field scale computed in the test from the run and recorded in the golden's sidecar
  docstring:

  | Column | Content | Measured scale (prototype) | atol = 2.99e-6 x scale |
  | --- | --- | --- | --- |
  | `rho_blocks` | block-averaged density on the `(20, 5)` grid of `6 x 6` blocks (100 values) | 17.09 | 5.1e-5 |
  | `mass` | `sum vol rho` | 31.45 | 9.4e-5 |
  | `momentum_x`, `momentum_y` | `sum vol m_d` | 213.0, 67.78 | 6.4e-4, 2.0e-4 |
  | `energy` | `sum vol E` | 2208.5 | 6.6e-3 |
  | `min_rho`, `min_p` | minima over cells | 1.4, 1.0 | 4.2e-6, 3.0e-6 |

  A single scale (the revision-1 `max |values|` = 2208.5) would have let `min_p` move by 6.6e-3 unnoticed. The
  test computes each scale as the column's maximum absolute value in its own run (so the tolerances follow the
  data, not the golden). The golden is created by the conductor with
  `scripts/regen_golden.py <node id> --reason "Phase 04: first DMR golden"` (build step G), never by hand.

### P04-C10 tests/validation/compressible/test_tgv.py (validation, gpu, slow)

Compressible Taylor-Green vortex at `Re = 1600`, `M_0 = 0.1`, `Pr = 0.71` (Brachet et al. 1983,
doi:10.1017/S0022112083001159; DeBonis 2013, doi:10.2514/6.2013-382), row
`fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3` on `[0, 2 pi)^3` periodic. The initial data and the
non-dimensionalization are taken from the source that verifies the key (the auditor quotes them in the entry
notes; they are not written here from memory). Quantity: the kinetic-energy history `E_k(t)` over `t in [0, 20]`,
compared with `reference("tgv_compressible_reference")` (series and band of the entry; `band_kind` as the auditor
records it, "published" if the source states an uncertainty, else "proposed" with an amendment entry) by
`assert_within_band` on the max-norm deviation of the interpolated series. Resolution: `N = 256` (a second-order
scheme; no CPU prototype, as for P06-C09). Env gpu: deselected locally; the queue line `04 P04-C10
tests/validation/compressible/test_tgv.py` is already in scripts/vast/queue.txt. If the key stays UNVERIFIED, the
test raises `UnverifiedReference` and the criterion is also reference-blocked (section 20).

### Unit tests without a gate criterion

tests/unit/compressible/{test_eos_unit.py, test_laws.py, test_bc.py, test_viscous.py, test_positivity_limiter.py,
test_semidiscrete.py, test_models.py, test_problems.py, test_cases.py}, the appended cases of
tests/unit/fv/test_fluxes.py (section 4.2), tests/unit/testing/test_strategies.py (`admissible_gas_states`,
`gas_riemann_problems`, `gas_face_triples`), tests/unit/testing/test_invariants.py (section 10),
tests/unit/testing/test_tolerances.py (proposal T1 cases), tests/unit/registry/test_compressible_rows.py (5 keys,
unique, factories build, every smoke case finite and under 10 s including compile (section 14), counts only keys containing `.compressible.`), and
tests/ad/test_compressible_ad.py (section 11). Each follows the D4 checklist. Highlights: `test_problems.py` checks
with SymPy that the vortex is a steady solution of the Euler equations in its co-moving frame and isentropic,
that the acoustic data satisfy the linearized equations, that `couette_temperature` solves `(k T' + mu u u')' = 0`
with the wall values, and that `normal_shock_state` satisfies the three Rankine-Hugoniot relations at round-off;
`test_models.py` checks `__check_init__` rejects a mismatched component, `max_stable_dt` equals `1 / rate`, and
`symmetry_actions` names per grid; `test_cases.py` checks the smoke data formulas, `fixed_dt_case` rounding and
that `compressible_objective` with and without checkpointing return the same value.

## 13. Import graph and package exports

| Module | cfdlab imports |
| --- | --- |
| fv/laws.py (edit) | none (unchanged) |
| fv/riemann/fluxes.py (edit) | fv.laws (unchanged) |
| compressible/eos.py | none |
| compressible/laws.py | fv.laws, compressible.eos |
| compressible/bc.py | core.interfaces, bc.ghost (`Periodic`, `Extrapolate`), grids.uniform, grids.stretched, compressible.eos |
| compressible/viscous.py | compressible.eos |
| compressible/positivity.py | fv.laws |
| compressible/semidiscrete.py | core.interfaces, grids.*, fv.reconstruction.constant, fv.riemann.fluxes, fv.semidiscrete (`OPS_PER_FACE`), compressible.{eos, laws, bc, viscous, positivity} |
| compressible/models.py | core.interfaces, fv.reconstruction.*, fv.riemann.fluxes, compressible.semidiscrete, compressible.laws |
| compressible/problems.py | compressible.eos |
| compressible/cases.py | core.interfaces, grids.*, time.ssp, time.integrate, fv.reconstruction.*, fv.riemann.fluxes, compressible.* |
| registry/entries.py (one line + one import) | compressible.cases (`COMPRESSIBLE_ROWS`) |
| testing/invariants.py (edit) | unchanged imports (Protocol only) |
| testing/tolerances.py (T1, conductor) | none new |

`cfdlab.compressible` never imports `cfdlab.testing` or `cfdlab.registry`; `cfdlab.fv` never imports
`cfdlab.compressible` (the HLLC extension uses the mixin in fv/laws.py, which is why it lives there). No cycle:
tests/unit/test_import_order.py walks every module unchanged. Conductor exports at merge: `cfdlab.compressible`
re-exports `IdealGas`, `conserved_to_primitive`, `primitive_to_conserved`, `EulerSweep2D`, `EulerSweep3D`,
`CompressibleBC` and its rules, `ViscousFlux`, `ZhangShuLimiter`, `FiniteVolumeND`, `COMPRESSIBLE_MODELS`,
`make_model`, `smoke_case`, `fixed_dt_case`; `cfdlab.fv` adds `AbstractGasDynamicsLaw`.

## 14. Generated-invariants budget: compiled runner (interface change) and one-step smoke programs

Binding rule: docs/decisions/invariants.md, "Runtime budget of tests/invariants/test_generated_invariants.py
(conductor ruling, all later phases)", 2026-11-23: every generated case at most 10 s including compile, and Phase
04's new rows add at most 15 s to the file, both measured idle against a baseline from the same session. Marking
generated cases `slow` is not allowed (conductor ruling on review 1).

Why the revision-1 design could not meet it: `run_case` calls `integrate` outside `jit`, so every run recompiles
(conservation 1 run, translation 2, free_stream 1, rotation_reflection `1 + |actions|`), and the revision-1 smoke
programs were 8-step (2D) and 4-step (3D) scans. Prototype compile per program 7.6 to 26 s (section 15 finding 12).

### 14.1 Interface change IC-1 (harness): compile `run_case` once per model structure

Owner: build step H (conductor, with verifier review, because src/cfdlab/testing/invariants.py is a shared Phase 0
module). Signature unchanged, semantics unchanged, implementation compiled:

```python
def run_case(
    case: Case, *, state0: PyTree | None = None, dt: float | None = None, n_steps: int | None = None
) -> PyTree: ...  # unchanged signature; body calls _run_compiled


@eqx.filter_jit
def _run_compiled(
    model: AbstractModel[Any],
    stepper: AbstractTimeStepper[Any, Any],
    state0: PyTree,
    params: Params,
    dt: float,
    n_steps: int,
) -> PyTree: ...  # integrate(..., n_snapshots=1, recorder=SnapshotRecorder((), every=n_steps), checkpoint_inner=False)
```

`model`, `stepper`, `state0` and `params` are pytree arguments (array leaves traced, static fields hashed), `dt` and
`n_steps` Python scalars (static under `eqx.filter_jit`). Two calls with models of the same structure (a fresh
`entry.smoke_case()` builds an equal treedef with equal static fields) and the same `dt`, `n_steps` reuse one
compiled program, so the translation, free_stream and rotation_reflection re-runs with new initial states cost one
execution each. `_record` (positivity, entropy) gets the same treatment (`_record_compiled`, one compile per model
structure and probe set). `dt_independence` still compiles once per `dt` level (5 levels; unchanged cost).
`energy_budget` and `galilean` already use their own jitted rollouts (Phase 05 amendment 16) and are untouched.

Migration plan (step H, one commit): (1) before the change, run `uv run pytest tests/invariants/test_generated_invariants.py
-q --durations=0` on main and keep artifacts/test_metrics.jsonl; (2) apply the change; (3) rerun; every one of the 47
existing cases passes, and for each logged record (label, `abs`) the new `abs` equals the old bitwise or differs by at
most the record's own `tol` (the same round-off bound the check asserts; a compiled `integrate` may fuse and round
differently, section 15 finding 11); the step reports the number of bitwise-equal records and the largest
difference over `tol`; (4) the same before/after record comparison (bitwise, or within each record's own `tol`) for
every caller of `run_case`, `_record` or `CATALOG`: the full fast tier, the slow invariants
(`-m "slow" tests/invariants`), and the gate files of Phases 03, 05 and 06; the callers found by `grep -rln
"run_case\|_record\|CATALOG\[" tests` on main are tests/invariants/{test_conservation.py, test_energy_budget.py,
test_galilean.py, test_generated_invariants.py, test_positivity.py, test_steady_state.py}, tests/unit/fv/test_cases.py,
tests/unit/incompressible/{test_boussinesq.py, test_fractional_step.py, test_mac_model.py},
tests/unit/spectral/{test_cases.py, test_ns2d.py}, tests/unit/testing/{test_invariants.py, test_tolerances.py},
tests/verification/ibm/test_brinkman.py, tests/verification/incompressible/{test_exact.py, test_taylor_green.py};
(5) idle re-time of the generated file against the 50.79 s baseline of Phase 03 amendment 18 (and a baseline run in
the same session), with the per-case durations; (6) every generated case, existing and new, run alone and cold in a
fresh process (`uv run pytest tests/invariants/test_generated_invariants.py -k "<case id>"`) takes at most 10 s. Unit tests appended to
tests/unit/testing/test_invariants.py: `run_case` on a fixture model equals an uncompiled `integrate` at round-off;
a second `run_case` of an equal-structure case does not retrace (`eqx.debug.assert_max_traces(max_traces=1)` on the
traced body). Recorded as an interface decision in docs/decisions/interfaces.md by step H.

### 14.2 One-step smoke programs

Every Phase 04 smoke case takes exactly 1 SSPRK3 step (`n_steps = 1`, `n_snapshots = 1`, `every = 1`): XLA removes a
single-trip loop, and the program is one step of the right-hand side. Grids: 2D `(16, 16)` (unchanged), 3D
`(4, 4, 4)` (was `(8, 8, 8)`; periodic with halo 2 needs `n_d >= 2`, and the cube keeps the rotations). The
objective is `J(u0) = (1/N) sum_i w_i rho_i(dt)^2`.

### 14.3 Budget proof, build step B (before step 9)

Step B (worker, after steps 8 and H, before step 9) measures on an idle machine (no other agent running, the conductor
schedules it) with the built `FiniteVolumeND` and test-local copies of the five final classes (not yet registered)
through the step-H `run_case`: for each row, every claimed CATALOG check on its one-step smoke case, timed cold in a
fresh process (compile included) and in the order pytest would run them, plus the baseline file run in the same
session. Acceptance: every case at most 10 s and the sum over the 21 new cases at most 15 s. The step commits nothing
but a PROGRESS entry with the table; step 9 starts only on acceptance.

Prototype evidence (loaded: 6 other Python processes of other agents on the machine; HLLC MUSCL van Leer, one jitted
1-step SSPRK3 program per row reused for every re-run): compile plus first run 5.62 s (2D Euler), 6.00 s (positivity
row), 7.99 s (2D NS), 7.17 s (3D Euler, 4^3), 8.91 s (3D NS, 4^3); the 7 (2D) or 9 (3D) re-runs of the compiled
program 0.016 to 0.97 s; the positivity row's recorder program 5.86 s. Every case is under 10 s, and the sum is
about 47 s, three times the +15 s bound. These are loaded-machine figures; step B on the idle machine is the only
evidence that counts. Levers measured and rejected: the three SSPRK3 stages as a `lax.scan` over stage coefficients
(7.97 s against 5.06 s unrolled, same result to 8.9e-16); the right-hand side alone compiles in 3.0 s and one HLLC
evaluation in 0.9 s, so the program size, not the step count, sets the cost.

### 14.4 Pre-registered remedy if step B fails

If step B's idle sum exceeds 15 s, step 9 registers all five rows unchanged except their generated claims, which are
reduced to the pre-registered set below, chosen now by the measured compile cost (cheapest programs kept; the
positivity recorder counted because the positivity claim needs it):

| Keep order | Row | Claims kept in metadata | Loaded compile (s) | Cumulative (s) |
| --- | --- | --- | --- | --- |
| 1 | `fv2d.compressible.euler.hllc.muscl_vanleer.ssprk3` | conservation, translation, free_stream, rotation_reflection | 5.62 | 5.62 |
| 2 | `fv2d.compressible.euler.hllc.muscl_vanleer_zs.ssprk3` | positivity only (recorder program) | 5.86 | 11.48 |
| - | `fv2d.compressible.ns.hllc.muscl_vanleer.ssprk3` | none generated | 7.99 | |
| - | `fv3d.compressible.euler.hllc.muscl_vanleer.ssprk3` | none generated | 7.17 | |
| - | `fv3d.compressible.ns.hllc.muscl_vanleer.ssprk3` | none generated | 8.91 | |

Rule: step B measures each row's cold idle compile; rows are kept in the order of this table while the cumulative
idle sum (including the recorder for row 2) stays at most 15 s, so the kept set is a prefix of the table: both rows,
row 1 only, or none. Every dropped claim stays gated by its gate test, which selects rows by key (the five
`.compressible.` keys) rather than by claimed invariant, so dropping a claim never removes a gate case:

| Dropped claim | Gate test that keeps it | Rows covered |
| --- | --- | --- |
| conservation | P04-C05 tests/invariants/test_conservation.py `test_conservation_compressible_smoke` and `_discontinuous` | all five |
| free_stream | P04-C03 tests/invariants/test_free_stream.py `_farfield` and `_transmissive` | all five |
| rotation_reflection | P04-C04 tests/invariants/test_symmetry.py `_smoke` (and `_discontinuous` for the Euler rows) | all five |
| translation | no Phase 04 criterion; tests/unit/compressible/test_models.py `test_translation_compressible[entry]`, parametrized by key over all five `.compressible.` keys (`compressible_rows()`, no invariant filter), runs `CATALOG["translation"]` on each row's smoke case whatever step B decides (slow if above 10 s) | all five |
| positivity (row 2) | P04-C08 tests/invariants/test_positivity.py, which calls `CATALOG["positivity"]` directly | row 2 |

The metadata of a row records only the claims it keeps (no row claims an invariant whose generated case is absent),
and the dropped claims are listed in its docstring with the gate test that checks them. Step B's outcome and the
resulting claim sets are recorded by the conductor as a Phase 04 contract amendment and reviewed by the verifier
before step 9 starts.

## 15. Prototype measurements (design evidence)

A JAX prototype of the formulas of sections 3 to 9 (float64, jax 0.12.0.1): the sweep laws, the extended HLLC, the
Phase 03 `MUSCL(VanLeer())`, `WENO5Z` and `PiecewiseConstant` classes imported from `cfdlab.fv.reconstruction` and
called on the reshaped `(m, L ncomp)` arrays, the boundary rules of section 5 (including `FarField`), the viscous
flux of section 6, the Zhang-Shu limiter of section 7 and SSPRK3 in the Shu-Osher form, in the worktree's
`.scratch/` (deleted before this commit). The machine was shared with other agents' jobs during every run, so
times are upper bounds. No reference value was entered anywhere; problem definitions are those of section 12.

1. EOS (P04-C01): round-trip defects at most 1.81e-2 of the tolerance (`10 gamma(20) x scale`), sound-speed
   identity 1.85e-2, over 20000 draws each for `D = 1, 2, 3`.
2. Isentropic vortex (P04-C02, max-norm density, T = 2): primitive MUSCL van Leer 6.740e-2, 1.746e-2, 4.251e-3,
   1.070e-3 (fit 1.997); WENO-Z 1.154e-2, 3.201e-3, 8.198e-4, 2.067e-4 (fit 1.937, second order: decision 2);
   conservative MUSCL van Leer (the positivity row, limiter inactive) L1 fit 1.952 but max norm erratic (local
   1.514, 0.575, 1.454): risk R3 and Q5; 3D row on `(N, N, 4)` 6.738e-2, 1.7455e-2, 4.2523e-3 (fit 1.993).
3. Free stream (P04-C03): defects 2.8e-17 to 5.0e-16 on the stretched 2D and 3D grids for Euler and NS with
   `FarField` and `Extrapolate` sides; the metric-inside-the-difference negative control 1.595 on the stretched
   grid and 7.6e-15 on the uniform grid of the same shape.
4. Symmetry (P04-C04): smoke data 0.0 to 1.33e-15 (2D and 3D, Euler and NS); discontinuous data 3.5e-14 (2D
   periodic), 2.1e-14 (2D slip walls), 1.3e-14 (positivity row), 8.9e-15 (3D); `swap01` is bitwise in 2D because
   the transposed computation performs the same operations; the biased negative control (HLLC along axis 0,
   Rusanov along axis 1) 1.977e-2 for `rotate01` and `swap01` (1.1e6 times the 1.8e-8 tolerance) and 1.8e-15 for
   `reflect0`.
5. Conservation (P04-C05): smoke drift at most 8.9e-16; discontinuous data at most 7.1e-15 (2D), 1.8e-15 (3D);
   slip-wall box mass 1.3e-15 and energy 6.2e-15; NS rows the same to two digits (7.1e-15 in 2D, 1.8e-15 in 3D).
6. Acoustic wave (P04-C06): axis direction fit 1.924 over N = 64..512, diagonal 1.908 over N = 64..256, N = 32
   pre-asymptotic (local 1.74, 1.75).
7. Couette with heating (P04-C07): temperature error fit 1.999 over N = 8..64 at `t = 5`; `t = 10` changes the
   N = 16 error by 0.1 percent.
8. Positivity (P04-C08), Sedov search (four configurations, unlimited scheme positive in all; spurious activity
   below the `eps` floor): section 12 P04-C08. Near-vacuum `|v| = 5`: limited minimum 1.825e-3 along both axes (the limiter is active in
   4 of 236 steps, at most 16 cell-axis pairs), unlimited conservative MUSCL non-finite after step 1; `|v| = 3`:
   5.25e-3 limited, non-finite unlimited. Sedov (`p_ambient = 1e-10` and `1e-14`, N = 64): positive with and without
   the limiter, and the limiter is never active (activity 0 at all 426 steps); the Sedov test therefore checks positivity, not
   limiter activity, and the near-vacuum case is the negative control.
9. Double Mach reflection (P04-C09): successive differences 0.8931, 0.4378, 0.2763 (ratios 2.040, 1.585); against
   the fixed `n_y = 120` reference 1.2660, 0.5944, 0.2763 (fit 1.098, biased, no longer used); every run finite,
   `rho >= 1.4`, `p >= 1`; `n_y = 30` golden column scales of section 12 P04-C09.
10. AD (section 11): 2D Euler smoke objective, `|<g, d> - jvp| = 5.5e-17`, white noise `|<g, n> - jvp| = 2.2e-16`
    (scale 9.6), Taylor `p0 = 1.079`, `p1 = 2.172` (local 1.972, 2.756, 1.845, 1.985), `h0 |dJ| / r1 = 3.8`; reverse
    compile 1334 s. The probes of the other rows were stopped after more than 20 minutes of compile each.
    Revision 2, forward only on the one-step smoke objectives, all five rows at `h0 = 1e-4`: step ratios 15.2 to
    61.0, `p0` 0.979 to 0.995, gaps 0.906 to 1.017 (table in section 11).
11. Inactive limiter is not bitwise: on the vortex at N = 32 the limited (inactive) and unlimited programs differ
    by 8.9e-15 after 87 steps, although the limiter is inactive in every cell at every stage (activity measured 0); at N = 64
    and 128 they agree bitwise. The two programs are compiled separately, and XLA may fuse and round them
    differently (the Phase 03 amendment 15 observation about the periodic wrap face). P04-C08 therefore asserts
    zero activity plus round-off equality, not bitwise equality.
12. Cost (section 14): compile 2.2 to 26.1 s per smoke program, execution 7 to 62 ms; gate-size runs (loaded
    laptop): vortex N = 256 84 s (MUSCL), DMR `n_y = 120` 198 s, Couette N = 64 64 s, acoustic N = 512 46 s.
13. Step 2 (section 4.2): extended `HLLC` against main on 20000 fixed draws bitwise, eager and jit (largest
    difference 0.0); smoke final states of `fv1d.euler.hllc.muscl_superbee.ssprk3` and
    `fv1d.euler.hllc.weno5z.ssprk3` bitwise equal with the extension patched in (a patched zero flux changed them,
    so the patch took effect).
14. One-step smoke cases (section 14.2): symmetry defects 4.4e-16 and conservation drifts 5.6e-17 to 8.9e-16 for
    all five rows; jvp Taylor probes of section 11 (step ratios 15.2 to 61.0).

## 16. Reference keys and algorithm references

| Key | Status (2026-11-23) | Used by | Route |
| --- | --- | --- | --- |
| `tgv_compressible_reference` | UNVERIFIED (seed, value nan; source "to be selected by the auditor (DeBonis NASA TM or HiOCFD)") | P04-C10 (gpu) | gates rule 2 |

No other key. Every CPU criterion derives its expected values in the test (gates rule 1 in spirit, but no registry
entry is created because nothing is stored: the vortex, the acoustic simple wave, the Couette profile and the
normal-shock relations are evaluated by the test from their formulas, and SymPy checks them in
tests/unit/compressible/test_problems.py), or compares against a self reference (P04-C09). Problem definitions
(the vortex strength, the DMR Mach number and pre-shock state, the Sedov energy, the near-vacuum speeds) are run
configuration, not reference values (the Phase 03 Sod precedent, P03-C10). `toro2009_table4_1` and
`toro2009_table4_2` are not read by any Phase 04 test; no Phase 04 criterion is reference-blocked through them.

Route for `tgv_compressible_reference` (step P, provenance-auditor; docs/decisions/gates.md):

- Rule 1 does not apply: the kinetic-energy history of a turbulent Taylor-Green vortex is a computed or measured
  series, not a closed-form value.
- Rule 2: the auditor tries, in this order, and records each attempt in the entry notes: (1) the NASA Technical
  Reports Server copy of DeBonis 2013 (NASA/TM, the AIAA paper doi:10.2514/6.2013-382 resolves and is the
  conference version) for tabulated or downloadable `E_k(t)` data; (2) the official pages of the International
  Workshop on High-Order CFD Methods (case C3.5 or the compressible TGV case) for reference data files with a
  stated resolution and method; (3) arXiv copies of papers that publish the same reference data with a stated
  source. The entry becomes a table key (CSV `t, E_k`, sha256, verbatim quote of the case definition including the
  initial data, `Re`, `M_0`, `Pr`, `gamma`), `status = "VERIFIED"`, `method = "tabulated"`.
- Seed-test bookkeeping: the commit that changes the entry adds the key to `VERIFIED_KEYS` (method "tabulated"),
  or a split into `.series` and scalars to `SPLIT_KEYS`, in tests/harness/test_provenance.py, in the same commit.
  Phase 04's step P runs after any other phase's step P, never in parallel (the seed test's leaf set must match
  exactly after each).
- Failure branch: if the key stays UNVERIFIED, the conductor writes a BLOCKERS.md entry and runs `uv run python
  scripts/gate.py --block 04 P04-C10 --kind reference --reason "tgv_compressible_reference UNVERIFIED: <sources
  tried>"`. P04-C10 is gpu, so it is outside `gate.py --check 04` either way.

Algorithm and problem references (each resolved on doi.org with `responseCode 1` and its Crossref title and authors
checked on 2026-11-23): Toro 2009 doi:10.1007/b79761; Roe 1981 doi:10.1016/0021-9991(81)90128-5; van Leer 1979
doi:10.1016/0021-9991(79)90145-1; Toro, Spruce and Speares 1994 doi:10.1007/BF01414629; Batten, Clarke, Lambert and
Causon 1997 doi:10.1137/S1064827593260140; Einfeldt, Munz, Roe and Sjogreen 1991 doi:10.1016/0021-9991(91)90211-3;
Shu and Osher 1988 doi:10.1016/0021-9991(88)90177-5; Gottlieb, Shu and Tadmor 2001 doi:10.1137/S003614450036757X;
Tadmor 1987 doi:10.1090/S0025-5718-1987-0890255-3; Zhang and Shu 2010 doi:10.1016/j.jcp.2010.08.016 ("On
positivity-preserving high order discontinuous Galerkin schemes for compressible Euler equations on rectangular
meshes"); Zhang and Shu 2011 doi:10.1098/rspa.2011.0153 (review); Zhang, Zhang and Shu 2011
doi:10.4208/cicp.291109.080410s ("On the order of accuracy and numerical performance of two classes of finite
volume WENO schemes"); Buchmuller and Helzel 2014 doi:10.1007/s10915-014-9825-1; Shu 1998 doi:10.1007/BFb0096355;
Yee, Sandham and Djomehri 1999 doi:10.1006/jcph.1998.6177; Thompson 1987 doi:10.1016/0021-9991(87)90041-6 ("Time
dependent boundary conditions for hyperbolic systems"); Poinsot and Lele 1992 doi:10.1016/0021-9991(92)90046-2;
Thomas and Lombard 1979 doi:10.2514/3.61273; Visbal and Gaitonde 2002 doi:10.1006/jcph.2002.7117; Tam and Webb 1993
doi:10.1006/jcph.1993.1142; Schlichting and Gersten 2017 doi:10.1007/978-3-662-52919-5; Woodward and Colella 1984
doi:10.1016/0021-9991(84)90142-6; Taylor 1950 doi:10.1098/rspa.1950.0049; Brachet, Meiron, Orszag, Nickel, Morf and
Frisch 1983 doi:10.1017/S0022112083001159; DeBonis 2013 doi:10.2514/6.2013-382. Rejected during the check:
10.4208/cicp.031109.080410s (Hu, Li and Tang, a different CiCP paper), 10.1016/0021-9991(87)90085-4 (Liu and
Ortiz, not Thompson). Found while checking: docs/decisions/invariants.md (2026-11-18 entries) and the
`_free_stream` docstring in src/cfdlab/testing/invariants.py cite Visbal and Gaitonde 2002 as
doi:10.1006/jcph.2002.7089, which resolves to Wan, Patnaik and Wei 2002 (a different paper); the correct DOI is
10.1006/jcph.2002.7117 (open question Q7).

## 17. Interface proposals

No change to `src/cfdlab/core/interfaces.py`. Additive changes outside core, each with its build step:

- `AbstractGasDynamicsLaw` in fv/laws.py and the `HLLC` transverse extension (section 4; step 1). Alternative
  rejected: a separate `HLLCND` flux in `cfdlab.compressible` (duplicates the Phase 03 flux and its tests);
  importing `cfdlab.compressible` from `cfdlab.fv` (an import cycle risk through the package `__init__`).
- `SymmetricModel` Protocol and `CATALOG["rotation_reflection"]` (section 10; step 13). Alternative rejected: the
  defaulted trailing field `Case.symmetries` suggested by docs/decisions/invariants.md (2026-11-18). A field on
  `Case` would put the symmetry action next to the initial state, but the action (which axes may be rotated, which
  momentum components flip, whether the boundary rules are mirror invariant) is a property of the model's grid,
  boundary condition and state layout; every case of a model would have to repeat it, and a case builder could
  declare an action the model does not commute with. The Protocol keeps it with the model, needs no core change,
  and follows the Phase 03 `PositivityModel` precedent.
- Phase 03 Q5, IC-2 "metadata as an instance field": not adopted. Phase 04 has five rows; the one-class-per-row
  pattern costs five one-line classes, while IC-2 would migrate every existing model and hierarchy rule (c).
  Revisit when a phase needs more than about 20 combinations.

Proposal T1 (conductor step T, the protected Phase 03 step-T procedure: spec text, verifier approval of the text,
APPROVED-BY-VERIFIER line, helper and tests, verifier re-check of the diff, one commit): a new additive helper, no
existing constant or helper changed.

```python
def golden_tolerances(scales: dict[str, float], *, n_ops: int, dtype: DType) -> dict[str, dict[str, float]]: ...
```

Semantics: one entry per golden column, `{column: {"atol": roundoff_atol(n_ops, scales[column], dtype), "rtol":
0.0}}`, for `num_regression.check(data, tolerances=...)`; `ValueError` for an empty `scales` or a non-finite or
negative scale; logs one record per column `{"kind": "golden_tol", "label": column, "atol", "n_ops", "ref_abs":
scale, "dtype"}` through `_log`. Each column's scale is the measured magnitude of that field (its maximum absolute
value in the run, computed by the test), so a small field (a minimum pressure of 1) is not compared with the
tolerance of a large one (a total energy of several hundred). Draft entry for docs/decisions/tolerances.md (step T
writes it verbatim; the verifier appends APPROVED-BY-VERIFIER):

```text
## <date> Phase 04: golden_tolerances (additive helper, no existing helper or constant changed)

| Helper | Returns | Basis |
| --- | --- | --- |
| golden_tolerances(scales, *, n_ops, dtype) | per column {"atol": C_ROUNDOFF gamma(n_ops) scale_column, "rtol": 0} for
  pytest-regressions | a golden records a deterministic computation; rerunning it with the same code and pinned
  stack reproduces each field up to the forward error bound of n_ops floating-point operations on values of that
  field's size (Higham 2002, Lemma 3.1; the round-off policy of TESTING_STANDARDS); any algorithmic change moves
  the values by far more and goes through scripts/regen_golden.py with a reason |

The helper adds no assertion of its own; num_regression compares and reports. It logs every tolerance it hands
out, so the magnitudes reach artifacts/test_metrics.jsonl. Tests: tests/unit/testing/test_tolerances.py (each atol
equals roundoff_atol of its own scale, rtol is 0, one record per column, ValueError cases).
```

## 18. Merge coordination for shared files

| Shared file | Phase 04 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | one appended line `*COMPRESSIBLE_ROWS,` in `ALL` and its import `from cfdlab.compressible.cases import COMPRESSIBLE_ROWS` at the sorted position (step 9) | multi-writer, append-only (docs/decisions/interfaces.md, 2026-11-19): no existing line edited or reordered; the conductor merges serially and runs the fast tier after the merge |
| tests/invariants/test_conservation.py | step S (conductor): the Phase 03 line `ENTRIES = registry.select(family="fv", invariant="conservation")` becomes `ENTRIES = tuple(e for e in registry.select(family="fv", invariant="conservation") if e.metadata.key.startswith("fv1d."))` (the selected Phase 03 set is unchanged: 12 rows); tests/unit/registry/test_admodes.py likewise (`FV = registry.select(family="fv")` becomes the same `fv1d.`-scoped tuple, so `len(JVP_ONLY) == 5` and the 12-row `vjp_implicit` cases keep their meaning); step 17 appends the `*_compressible_*` tests and their helpers below the Phase 03 tests | step S lands before step 9 (otherwise the Phase 03 tests would select the new rows and fail with a `KeyError` in `LAW_PARAMS`); the edit is the only non-append change Phase 04 makes to a Phase 03 file, recorded as Phase 03 amendment 19 by the conductor (precedent: amendments 16 and 17) |
| tests/invariants/test_positivity.py | step 20 appends the `*_compressible_*` tests; the Phase 03 selection `equations="euler1d"` already excludes the new rows | append-only; a missing import goes into the top block |
| tests/invariants/test_free_stream.py, tests/invariants/test_symmetry.py | created by steps 15 and 16 (do not exist on main) | single writer each (Phase 04); a later phase appends its own `-k` functions |
| tests/unit/fv/test_fluxes.py | appended HLLC sweep-law cases (step 3) | append-only; Phase 03 cases untouched |
| src/cfdlab/fv/laws.py, src/cfdlab/fv/riemann/fluxes.py | the mixin and the HLLC extension (step 2) | Phase 03 owns the files; the edit is additive except the `Euler1D` base class and the HLLC star-state line; step 2 runs tests/unit/fv, tests/verification/fv, tests/verification/euler1d, tests/invariants/test_tvd.py, test_conservation.py and test_positivity.py (slow included) before committing |
| src/cfdlab/testing/invariants.py, tests/unit/testing/test_invariants.py | `rotation_reflection` and the Protocol; the four appended tests and the pinned `IMPLEMENTED` / `DEFERRED_PHASES` sets (step 13) | the pinned sets have been edited by Phases 03 and 05; the conductor merges step 13 serially and checks the sets against CATALOG |
| src/cfdlab/testing/strategies.py, tests/unit/testing/test_strategies.py | three appended strategies and their tests (step 5) | append-only |
| src/cfdlab/testing/tolerances.py, docs/decisions/tolerances.md, tests/unit/testing/test_tolerances.py | proposal T1 (step T) | conductor only, with the APPROVED-BY-VERIFIER line in the same commit |
| tests/regression/_golden/test_double_mach/ | created by step G (`scripts/regen_golden.py`) | protected path; never edited by hand; docs/decisions/goldens.md gets the generated entry |
| src/cfdlab/references/registry.toml, references/data, tests/harness/test_provenance.py | step P | provenance-auditor; Phase 04's step P runs after every other phase's step P, never in parallel |
| docs/decisions/index.md | toctree entries `compressible` and `phase04-contract-amendments` (step 0) | append-only; earlier entries kept |
| docs/decisions/invariants.md | one appended entry "Phase 04 rotation_reflection" (step 0) | append-only, dated heading |
| tests/invariants/test_generated_invariants.py | none (picks up 21 new cases in step 9) | the 2026-11-23 runtime ruling: at most 10 s per case including compile, at most +15 s for Phase 04's rows, idle; proved by step B before step 9; no `slow` marks |
| src/cfdlab/testing/invariants.py, tests/unit/testing/test_invariants.py (IC-1, compiled runner) | step H: `run_case` and `_record` compiled once per model structure (section 14.1), with its migration evidence | conductor-owned shared module; step H lands before steps 13 and B; the verifier reviews the migration record |
| scripts/vast/queue.txt | none (the P04-C10 line exists) | |
| NOTICE, docs/api/index.md, package `__init__` files, PROGRESS.md | returned by workers | conductor only |

## 19. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `04/<module>: ... | tests: <n> passed | evidence: ...`. At most 3
parallel worktrees branched from main; within a wave no two steps edit the same file. A step starts when every
step in "Depends on" is merged. Workers never edit package `__init__` files, NOTICE, docs/api/index.md,
PROGRESS.md, phase_gates*.json, tolerances.py, goldens or docs/decisions/phase04-contract-amendments.md.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: corrections first, each a dated append or a docstring fix: (i) the `_free_stream` docstring of src/cfdlab/testing/invariants.py and a dated correction appended to docs/decisions/invariants.md state that free-stream preservation of a tensor-product finite-volume update is structural (every face flux of a uniform state is the same `f(u)`, so the telescoping difference vanishes whatever the cell widths), and that the metric geometric conservation law (curvilinear or moving meshes, face normals and areas) belongs to P7F-C06, not to P04-C03; (ii) the Visbal and Gaitonde 2002 DOI in both places becomes doi:10.1006/jcph.2002.7117 (was 10.1006/jcph.2002.7089, Wan, Patnaik and Wei); then new docs/decisions/compressible.md with the decisions of section 1 (dimension by dimension and the `P_d` sweep, `space_order = 2` and the midpoint-rule order limit, primitive versus conservative variables, Zhang-Shu with the two-point decomposition, the `SymmetricModel` Protocol instead of `Case.symmetries`, IC-2 not adopted, family and key scheme, golden policy of T1, the mixed C02 norms with their rationale (section 12 P04-C02)); appended invariants.md entry "Phase 04 rotation_reflection" (section 10, removed deferred case and its compensation); stub docs/decisions/phase04-contract-amendments.md (title only); toctree entries `compressible` and `phase04-contract-amendments` in docs/decisions/index.md. Check: `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| S | conductor: key-scope the two unscoped Phase 03 `family="fv"` selections (section 18): tests/invariants/test_conservation.py and tests/unit/registry/test_admodes.py, each restricted to keys starting `fv1d.`; record Phase 03 amendment 19. Audit of every `family="fv"` selection in the repo after the merge of main (`grep -rn 'family="fv"' tests src`): test_conservation.py line 38 (unscoped: fixed here); test_admodes.py line 18 (unscoped, pins `len(JVP_ONLY) == 5` and 12 `vjp_implicit` cases: fixed here); tests/ad/test_taylor.py lines 58-59 (scoped to `_FV1D_KEYS`, Phase 03 amendment 17: safe); tests/unit/registry/test_entries.py line 40 (`fv1d.` prefix: safe); tests/verification/fv/test_burgers_shock.py line 43 (`equations="burgers1d"`: safe); `family="fv"` in `SolverMetadata(...)` of test-local models (test_tvd.py 106, test_contact_entropy.py 92, test_invariants.py 273, test_sod_convergence.py 71, test_burgers_shock.py 200, test_von_neumann.py 61: metadata, not selections). Check: `uv run pytest tests/invariants/test_conservation.py tests/unit/registry/test_admodes.py -q` (Phase 03 case counts unchanged) | contract OK |
| H | conductor: IC-1, the compiled `run_case` and `_record` in src/cfdlab/testing/invariants.py with the migration plan of section 14.1 (47 existing generated cases pass, records bitwise or within their own `tol`, idle re-time against 50.79 s), plus the appended unit tests and the docs/decisions/interfaces.md entry | contract OK |
| T | conductor: proposal T1 (`golden_tolerances`), in the Phase 03 step-T order: spec text in docs/decisions/tolerances.md, verifier approval of the text, APPROVED-BY-VERIFIER line, helper and its unit tests, verifier re-check of the diff, one commit | contract OK |
| P | provenance-auditor: `tgv_compressible_reference` (section 16) with the seed-test bookkeeping in the same commit; BLOCKERS.md and `gate.py --block 04 P04-C10 --kind reference` if it stays UNVERIFIED | contract OK; every other phase's step P finished |
| 1 | compressible/eos.py, tests/unit/compressible/test_eos_unit.py | none |
| 2 | fv/laws.py `AbstractGasDynamicsLaw` and `Euler1D` re-parented; fv/riemann/fluxes.py HLLC extension; the Phase 03 suites of section 18 rerun | none |
| 5 | testing/strategies.py `admissible_gas_states`, `gas_riemann_problems`, `gas_face_triples`; tests/unit/testing/test_strategies.py (appended) | none |
| 3 | compressible/laws.py, tests/unit/compressible/test_laws.py, appended HLLC cases in tests/unit/fv/test_fluxes.py | 1, 2, 5 |
| 4 | compressible/bc.py, tests/unit/compressible/test_bc.py | 1 |
| 6 | compressible/viscous.py, tests/unit/compressible/test_viscous.py | 1 |
| 7 | compressible/positivity.py, tests/unit/compressible/test_positivity_limiter.py | 3, 5 |
| 10 | compressible/problems.py, tests/unit/compressible/test_problems.py | 1 |
| 12 | (tests only) tests/unit/compressible/test_eos.py (P04-C01) | 1, 3, 5 |
| 8 | compressible/semidiscrete.py, tests/unit/compressible/test_semidiscrete.py | 3, 4, 6, 7 |
| 13 | testing/invariants.py `SymmetricModel` and `rotation_reflection`; appended tests and pinned sets in tests/unit/testing/test_invariants.py (section 10) | 0 |
| B | worker (idle machine, scheduled by the conductor): the budget proof of section 14.3 with the built scheme and test-local copies of the five final classes in a scratch script; commits only a PROGRESS entry with the per-case cold timings; acceptance at most 10 s per case and at most 15 s summed over the 21 cases, else the pre-registered remedy of section 14.4; the outcome is a conductor amendment reviewed by the verifier | 8, H, 13 |
| 9 | one commit, one worker: compressible/models.py (five finals, `COMPRESSIBLE_MODELS`), compressible/cases.py (`make_model`, `smoke_case`, `fixed_dt_case`, `compressible_objective`, `unrolled_objective`, `COMPRESSIBLE_ROWS`), the two lines of registry/entries.py, tests/unit/compressible/{test_models.py, test_cases.py}, tests/unit/registry/test_compressible_rows.py. Merged as one unit so that no commit adds a final model without its row (test_class_hierarchy.py) and no row claims `rotation_reflection` before step 13. Budget: the worker logs `uv run pytest tests/invariants/test_generated_invariants.py -q --durations=0` on the idle machine; a case above 10 s or a Phase 04 total above the step-B baseline plus 15 s stops the step before committing (the 2026-11-23 runtime ruling) and the conductor applies the next prefix of section 14.4 by amendment; the worker never shrinks smoke cases, marks cases slow or drops claims on its own | 8, 10, 13, S, H, B |
| 14 | (tests only) tests/verification/compressible/test_isentropic_vortex.py (P04-C02) | 9, 10 |
| 15 | (tests only) tests/invariants/test_free_stream.py (P04-C03) | 9 |
| 16 | (tests only) tests/invariants/test_symmetry.py (P04-C04) | 9, 13 |
| 17 | (tests only) appended P04-C05 tests in tests/invariants/test_conservation.py | 9, S |
| 18 | (tests only) tests/verification/compressible/test_acoustic.py (P04-C06) | 9, 10 |
| 19 | (tests only) tests/verification/compressible/test_couette_heating.py (P04-C07) | 9, 10 |
| 20 | (tests only) appended P04-C08 tests in tests/invariants/test_positivity.py | 9, 10 |
| 21 | (tests only) tests/regression/test_double_mach.py (P04-C09) | 9, 10, T |
| G | conductor: `uv run python scripts/regen_golden.py tests/regression/test_double_mach.py::test_double_mach_golden_compressible --reason "Phase 04: first DMR golden"`, then the test passes without `--force-regen` | 21 |
| 22 | (tests only) tests/ad/test_compressible_ad.py (section 11) | 9 |
| 23 | (tests only) tests/validation/compressible/test_tgv.py (P04-C10, gpu) | 9, P |

Waves (at most 3 workers each; every dependency in an earlier wave; 0, S, T, P are conductor or auditor steps
beside the waves; H before 13): A = {1, 2, 5}; W2 = {3, 4, 6}; C = {7, 10, 12}; D = {8, 13}; then step B; E = {9};
F = {14, 15, 16};
G1 = {17, 18, 19}; H = {20, 21, 22}; I = {23} and step G after 21. Phase 04 files with two writers: none except
tests/invariants/test_conservation.py (S, then 17, sequential). After all steps: the reviewer pass, `gate.py
--check 04`, the verifier, `gate.py --mark 04`.

Commit-level invariant: after every merged commit the fast tier is green, because (a) a final model class and its
row land together (step 9), (b) `rotation_reflection` is implemented (step 13) before any row claims it (step 9),
(c) the two unscoped Phase 03 selections are key-scoped (step S) before the rows exist, (c') the compiled runner
(step H) and the budget proof (step B) precede the rows, (d) `golden_tolerances`
exists (step T) before step 21 uses it, and (e) every test that would fail without a golden or a VERIFIED key is
`slow` (C09 golden test until step G; C10 is gpu).

## 20. How Phase 04 closes

- `gate.py --check 04` must show P04-C01 to P04-C09 passing (no Phase 04 CPU criterion depends on a reference key,
  so none can be reference-blocked).
- P04-C10 is `env = "gpu"`: pending with its queue line, outside `--check` on CPU. If `tgv_compressible_reference`
  stays UNVERIFIED after step P, P04-C10 is also blocked with `--kind reference` and a BLOCKERS.md entry.
- `gate.py --mark 04` after a verifier PASS sets `passed`, or `passed_with_blocks` if P04-C10 carries a reference
  block (gates rule 3 counts any reference-blocked criterion); either is green for dependents. No block of kind
  `other` is planned.

## 21. Risks and open questions (with recommended rulings)

Risks:

1. R1, test cost dominated by XLA compile time (section 14). The loaded prototype puts the 21 generated cases at about
   47 s against the +15 s bound. Step B on the idle machine is the only evidence; if it fails, the pre-registered
   remedy of section 14.4 applies (at worst rows 1 and 2 keep generated claims, cumulative loaded compile 11.48 s).
2. R2, thin order margins, recorded and accepted (review 1 gap 10): acoustic fits 1.924 (axis) and 1.908 (diagonal)
   against the lower bound 1.85, margins 0.074 and 0.058, larger than the 0.02 reproduction band but small; the
   DMR test no longer fits an order; its smallest ratio 1.585 is 1.108 over the derived threshold 1.431 (section 12
   P04-C09), also a thin margin. Mitigation: levels and configurations are fixed here from the prototype; the JAX build must
   reproduce every tabulated error within a factor of 2 and every fit within 0.02 (the Phase 03 reproduction
   rule); a larger deviation is investigated (hypotheses recorded) before any change, and a change of level,
   norm or problem is an amendment, never a retry.
3. R3, conservative-variable MUSCL loses max-norm order on the vortex. The positivity row's max-norm density errors
   are 7.587e-2, 2.657e-2, 1.784e-2, 6.511e-3 (local 1.514, 0.575, 1.454, fit 1.120) while its L1 errors converge
   at 1.952 (local 1.880, 1.922, 2.064). Component-wise limiting of the momenta clips their extrema near the vortex
   core differently at each level. The primitive rows do not show this (max-norm fit 1.997).
4. R4, the DMR order is measured against a finite self reference (`n_y = 120`), which biases the observed order
   upward when the finest compared level is close to the reference (successive-level differences 0.893, 0.438,
   0.276 give local orders 1.03 and 0.66). The slip line, a contact, converges like `h^{2/3}` for a
   non-compressive limiter. If the build's fit leaves `[0.85, 1.15]`, the contract is amended (for example a
   finer reference), not the tolerance. Revision 2 replaces the order fit by the successive-difference ratio test.
5. R5, positivity is measured, not proven (section 7), and no Sedov configuration among the four searched activates
   the limiter for a reason other than round-off or breaks the unlimited scheme; the limiter's need and activity are
   exercised and asserted by the near-vacuum cases only (Q10).
6. R6, AD compile cost. Reverse mode through the 2D smoke objective triggered XLA's "very slow compile" alarm on the
   loaded machine (more than 10 minutes before the probe was stopped); section 15 finding 10 records what finished.
   Revision 1 therefore declares `jvp` only (section 11, Q9).
7. R7, rounding differs between separately compiled programs (section 15 finding 11): no Phase 04 test asserts
   bitwise equality between two different programs; bitwise claims are limited to index permutations of one array
   (`P_d`, symmetry actions), ghost copies and the `HLLC` reduction test of section 4.2 (same program shape).
8. R8, the Phase 03 HLLC and `Euler1D` edits (step 2) touch gated Phase 03 code. Mitigation: step 2 reruns every
   Phase 03 suite including slow tests; the Euler1D star-state expression keeps its operations and their order.

Open questions (recommended ruling first):

- Q1. Generated-invariant budget. Ruled (reviews 1 and 2): 10 s per case including compile, no `slow` marks, IC-1
  (step H) plus one-step smoke programs, proved by step B; if step B fails, the pre-registered remedy of section 14.4
  applies, recorded as a conductor amendment and reviewed by the verifier.
- Q2. Key-scoping the Phase 03 selections in tests/invariants/test_conservation.py and
  tests/unit/registry/test_admodes.py (step S, Phase 03 amendment 19).
  Recommended: accept; the selected Phase 03 rows are unchanged and the alternative (a family other than `fv`)
  misstates the method family.
- Q3. Proposal T1 `golden_tolerances` for the first regression golden. Recommended: approve (section 17); without
  it P04-C09 has no policy tolerance for `num_regression`.
- Q4. Higher spatial order in multi-D (Buchmuller and Helzel 2014 corrections or a finite-difference WENO
  formulation). Recommended: out of Phase 04 scope; record in docs/decisions/compressible.md; no row claims more
  than order 2.
- Q5. Norm of P04-C02. Measured (review 1 gap 5): L1 for every row over N = 64 to 512 fails for the primitive row
  (fit 2.207, still pre-asymptotic at N = 512), and the max norm fails for the positivity row (risk R3). Recommended:
  keep the mixed norms (max norm for the primitive rows, L1 for the positivity row, levels 32 to 256), with the
  rationale fixed in docs/decisions/compressible.md by step 0 and the limitation stated in the positivity row's
  docstring (section 12 P04-C02).
- Q6. P04-C10 is incomplete by construction (gpu, reference unread): `N = 256`, the quantity and the band follow
  from the auditor's reading. Recommended: keep it pending and revisit at queue time (the P06-C09 precedent).
- Q7. Wrong DOI for Visbal and Gaitonde 2002 (`10.1006/jcph.2002.7089` resolves to Wan, Patnaik and Wei). Ruled
  (review 1): step 0 corrects it to `10.1006/jcph.2002.7117` in docs/decisions/invariants.md (dated append) and in
  the `_free_stream` docstring, together with the free-stream statement of gap 9.
- Q9. Reverse-mode AD for the compressible rows. Recommended: declare `jvp` only now; a later amendment may add
  `vjp_checkpointed` after a Taylor probe with `h0` chosen by the 10x rule (for example `h0 = 1e-5`, about 38x by
  the measured remainder constant) passes and the reverse compile is brought within budget.
- Q10. Sedov and the limiter (review 1 gap 8). Recommended ruling: P04-C08's "keeps rho, p > 0 on Sedov" is met by
  the positivity assertion on Sedov; "the limiter is needed and active" is demonstrated on the near-vacuum cases
  (activity asserted, unlimited scheme non-finite after step 1). No Sedov configuration was found where second-order
  MUSCL van Leer with HLLC fails without the limiter (section 12 P04-C08, four configurations); a higher-order
  reconstruction (the Zhang and Shu 2010 setting) is out of Phase 04 scope (Q4).
- Q8. Scope of the 3D and NS gate coverage: C02 covers the 3D Euler row on a thin `(N, N, 4)` grid, C06 only the 2D
  primitive Euler row, C07 only the 2D NS row; the criteria name no dimension for these. Recommended: accept;
  C04 and C05 cover all five rows in 2D or 3D as the criteria require, and P04-C10 exercises the 3D NS row.
