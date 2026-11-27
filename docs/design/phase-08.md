# Phase 08: lattice Boltzmann methods

Contract for criteria P08-C01 to P08-C08 (`phase_gates.json`, phase `08`, depends on `02`) and KICKOFF_FULL.md
Appendix F row 08 ("D2Q9, D3Q19, D3Q27; BGK, MRT, TRT, KBC entropic; streaming; halfway bounce-back, Zou-He, Guo
forcing"). Status: revision 4, CONTRACT-OK after verifier review 4.

Revision 4 closes review 3 (1 gap): the Ghia comparison of P08-C08 runs on the same D2Q9 TRT row (`magic = 3/16`)
as its Mach-gap test, so the measured gap is that of the compared model; step S fixes TRT step counts.

Revision 3 closes contract review 2 (2 gaps): (1) the Prony prediction residual of the P08-C03 sound-speed test is
logged as a diagnostic, not asserted; (2) the P08-C08 Mach gap is a reference-free self-comparison at fixed `Lambda
= 3/16` (TRT row, `u_lid = 0.1, 0.05, 0.025`, `n = 64`) in its own slow test without `reference()`, measured ratio
4.007 at Re 100 and 3.999 at Re 1000.

Revision 2 closes contract review 1 (6 gaps), after merging main (docs/decisions/references.md: the "benchmark-defined
references" standing rule and the P04-C10 ruling): (1) P08-C07 asserts a finite 0/1 divergence indicator, not
non-finite values; (2) sound speed is measured in the time domain for every row (KBC has no linearization at
equilibrium; `mode_block` removed), and the KBC unit test asserts `gamma = 2` only for `<dh|dh> == 0` exactly; (3)
the budget remedy is a smoke-case reduction with the same claims (measured), the claim prefix only a proposed
exception, and step B precedes step 8; (4) the cavity band keeps `u_num` and `u_ref`, the Mach gap is a measured
ratio test in [3, 5] reported separately; (5) P08-C04 gains the level `H = 4` (measured), so the fast tier keeps three
levels; (6) the C03 floors include `C_ROUNDOFF` and `PLATEAU_FACTOR`, the sound-speed cost is measured, and section 15
states the two sequential writers of lbm/models.py and test_models.py. Rulings of review 1 are recorded in section 17. Every criterion has `env = "cpu"`; there is no gpu or
openfoam criterion in this phase.

Lessons applied up front (contract and build reviews of Phases 03 to 07, their amendment files, and the 2026-11-23
rulings in docs/decisions/invariants.md and interfaces.md): every round-off assertion states its scale (summed
magnitudes of the cancelling terms, or the forward-error scale of a solve) and `n_ops`; every order test states
levels, expected order and the floor margin; every number below was measured by a scratch prototype that uses the
formulas of section 3 (section 10); the generated rows meet the IC-1 budget with a pre-registered fallback
(section 4); AD modes go through `require_ad_mode` with jvp-only rows checked by jvp itself and the Taylor start
condition `h0 |dJ| / r1(h0) >= 10` asserted; claimed CATALOG names are implemented and not vacuous (nonzero mass
and momentum totals); the registered final class and its row land in one commit.

## 1. Scope and summary

Phase 08 builds a lattice Boltzmann (LB) package `cfdlab.lbm` in lattice units (`dx = dt = 1`):

- `cfdlab.lbm.lattices`: the D2Q9, D3Q19 and D3Q27 velocity sets with exact rational weights, the second-order
  polynomial equilibrium, macroscopic moments (with the Guo half-force velocity shift) and exact moment tensors;
- `cfdlab.lbm.collision`: BGK (single relaxation time), TRT (two relaxation times with the magic parameter
  `Lambda`), MRT (D2Q9, Lallemand-Luo moment basis) and KBC (entropic multi-relaxation, D2Q9 and D3Q27 natural
  moment basis), each with Guo forcing where supported;
- `cfdlab.lbm.streaming`: periodic streaming by `jnp.roll`, and its index permutation;
- `cfdlab.lbm.boundaries`: halfway bounce-back on box walls with the Ladd moving-wall term, Zou-He velocity and
  pressure boundaries on box faces (D2Q9, D3Q19, D3Q27 through the generic non-equilibrium bounce-back with a
  tangential-momentum correction);
- `cfdlab.lbm.forcing`: the Guo source term and the force field read from `params["force"]`;
- `cfdlab.lbm.models`: the abstract `AbstractLatticeBoltzmannModel` (an `AbstractModel` whose one time step is the
  collide-stream-boundary map) with nine final row classes, and the final stepper `LatticeBoltzmannStep`;
- `cfdlab.lbm.analysis`: Newton steady states of the step map, Prony fits of acoustic frequencies, Fourier
  amplitudes and the double-shear-layer and cavity drivers used by the tests;
- `cfdlab.lbm.cases`: initial data, factories, smoke cases and the nine registry rows `LBM_ROWS`.

Decisions that shape everything else:

1. An LB step is a discrete map, not a semi-discrete ODE. The model owns the map (`lattice_step(f, t, params)`), and
   the final stepper `LatticeBoltzmannStep` (order 2, Phase 05 precedent of `ChorinProjection`, which also requires
   its own model subclass) calls it; `dt` must be 1.0 and the stepper raises `ValueError` otherwise.
   `explicit_rhs(f) = lattice_step(f) - f` (so forward Euler with `dt = 1` reproduces the map to round-off),
   `implicit_rhs = 0`, `max_stable_dt = 1`. No core interface changes.
2. State: populations `f` of shape `(*grid, q)` with the population axis last (the CATALOG state convention for
   arrays with a trailing component axis, `ndim >= 3`), float64 for verification, dtype-generic code.
3. One final class per (lattice, collision) pair and one registry row per class (nine rows; Phase 03 decision (iii)
   and hierarchy rule (c)): `lbm.d2q9.{bgk,trt,mrt,kbc}`, `lbm.d3q19.{bgk,trt}`, `lbm.d3q27.{bgk,trt,kbc}`. The
   row classes share every concrete method through the abstract base and differ only in `metadata`, the expected
   lattice and the expected collision class (checked in `__check_init__`). Boundaries and forcing are injected
   (models receive their collaborators), so the tests build walled, forced and Zou-He configurations from the same
   row classes; the smoke cases are fully periodic and unforced.
4. Expected values are derived, never tabulated, except the Ghia cavity data (P08-C08): weights and isotropy are
   checked in exact rational arithmetic; viscosity, sound speed and Galilean scalings are convergence statements
   about the implemented map; the TRT magic value `Lambda = 3/16` and the bounce-back slip formula are derived from
   Ginzburg, Verhaeghe and d'Humieres 2008 eqs. 2.22 and 2.31 (rule 1, key `ginzburg_trt_magic`).
5. Measured facts that fix claims (section 10): BGK and KBC Galilean defects scale as `u^3`, while TRT and MRT with
   unequal odd and even relaxation rates have an extra `u^2` term (measured), so P08-C06 is gated on BGK and KBC
   rows and records TRT and MRT as a measured negative finding; TRT with `Lambda = 3/16` reproduces bounce-back
   Poiseuille to round-off for every `tau` tested, and every other `Lambda` gives exactly the derived uniform slip
   `u_max |16 Lambda / 3 - 1| / H^2`; BGK diverges on the double shear layer at `N = 64`, `Re = 3e4` within 1200
   steps while KBC stays bounded with positive populations.
6. P08-C08 depends on `ghia1982`, whose four leaves are UNVERIFIED (Phase 05 rule-2 outcome, BLOCKERS.md P05-C07).
   The test is fully specified, marked `slow` and `validation`, and P08-C08 closes as reference-blocked, so the
   phase can close `passed_with_blocks` (human standing rule 3).
7. No new dependency (NumPy, SciPy, SymPy and the JAX stack are locked) and no edit of `cfdlab.testing`.

## 2. Conventions

### 2.1 Inherited (docs/design/phase-01.md to phase-07.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as a `ClassVar`; no
`from __future__ import annotations` in modules that implement abstract classes; static floats annotated
`float | int` and coerced with `eqx.field(static=True, converter=float)` (the beartype hook rejects an `int` for
`float`); `eqx.tree_at` for updates; dtype-generic library code; `eqx.filter_jit` only at public API boundaries;
module docstrings state discretization, design order, AD modes, invariants and limitations; in-library imports use
full module paths; workers never edit package `__init__.py`, NOTICE, docs/api/index.md or PROGRESS.md; setup-time
NumPy in float64 (velocity sets, moment matrices, masks) cast with `jnp.asarray` at use; ValueError rules are
value-range checks with one `test_invalid_config_raises[rule]` case each and `pytest.raises(ValueError,
match=<field>)`; Literal-typed options are rejected by beartype before `__check_init__`, so they get no ValueError
test; each unit file has `test_int_config_accepted`.

### 2.2 New in Phase 08

- Units. Lattice units throughout: node spacing 1, time step 1, `c_s^2 = 1/3` (stored as `Fraction(1, 3)` and used
  as `1/3` in floating point). Kinematic viscosity `nu = c_s^2 (tau - 1/2)` for BGK, TRT (`tau` = even rate
  `tau_plus`), MRT (`tau` = `1/s_nu`) and KBC (`beta = 1/(2 tau)`). A physical problem is mapped to lattice units
  by the case builder (section 3.8), never inside the model.
- Velocity sets and ordering. `itertools.product((0, 1, -1), repeat=d)`, filtered (`|c|^2 <= 2` for D3Q19), then
  stable-sorted by `|c|^2`. D2Q9: `(0,0), (0,1), (0,-1), (1,0), (-1,0), (1,1), (1,-1), (-1,1), (-1,-1)`. Weights:
  D2Q9 and D3Q27 are tensor products of the 1D weights `(2/3, 1/6, 1/6)` (D2Q9 `4/9, 1/9, 1/36`; D3Q27 `8/27,
  2/27, 1/54, 1/216`); D3Q19 `1/3, 1/18, 1/36` by `|c|^2 = 0, 1, 2` (Qian, d'Humieres and Lallemand 1992).
  `opposite[i]` is the index of `-c_i`. Code never relies on a hand-written index: Zou-He, bounce-back and the
  symmetry actions look populations up by velocity vector.
- Grid layout. Node `x = (i_0, ..., i_{d-1})`, `i_a = 0 .. n_a - 1`, at physical position `i_a + 1/2` when a box of
  length `n_a` is meant (halfway walls at `0` and `n_a`). The population axis is last.
- Streaming. `f_i(x + c_i, t + 1) = f*_i(x, t)`: `jnp.roll(f*[..., i], shift=c_i, axis=(0, ..., d - 1))` per
  population, periodic on every axis; walls replace the wrapped populations afterwards (section 3.5).
- Equilibrium. `f_i^eq = w_i rho (1 + c_i.u / c_s^2 + (c_i.u)^2 / (2 c_s^4) - u.u / (2 c_s^2))` on every lattice
  (second-order Hermite truncation; exact moments of order 0, 1 and 2; its third moment misses `rho u u u`, the
  source of the `O(u^3)` Galilean defect of P08-C06).
- Moments. `rho = sum_i f_i`, `rho u = sum_i f_i c_i + F/2` (Guo et al. 2002; `F = 0` without forcing).
- Static configuration (`tau`, `magic`, `s_e`, `s_eps`, `s_q`, `rho_wall`, wall and boundary values) is annotated
  `float | int` and coerced with `float()`; tuples with the `_floats` converter. Array-valued fields (the force
  field) live in `params`, never in static fields, so they are traced and differentiable.
- Round-off scales (all phases since 03). Collision conservation at a node: `scale = sum_i |f_i|` at that node
  (the summed magnitudes of the populations whose sum cancels), `n_ops = ops_per_node` of the collision
  (section 3.3). Model-level checks use the CATALOG scales. A forward error of a Newton steady state: `s_fwd =
  ||A^+||_inf max_i (|J| |f| + |f|)_i` with `A` the mass-bordered fixed-point Jacobian (section 3.7), `n_ops = 2
  max_row_nnz(J)` (Phase 07 rule for solves).
- ValueError rules (one `test_invalid_config_raises[rule]` case each in the module's unit file):

  | Object | ValueError rules |
  | --- | --- |
  | `Lattice` builders | none (no arguments); `lattice(name)` with an unknown name: beartype `Literal` (no ValueError) |
  | `BGK`, `TRT`, `KBC` | `tau <= 1/2`; TRT `magic <= 0` |
  | `MRT` | `tau <= 1/2`; any of `s_e`, `s_eps`, `s_q` outside `(0, 2)`; lattice not D2Q9 (`# PHASE2:` D3Q19 MRT) |
  | `KBC` | lattice not D2Q9 or D3Q27 (the natural-moment basis needs a tensor-product velocity set; `# PHASE2:` D3Q19) |
  | collisions with `force` | KBC with a force (`# PHASE2:` forced KBC) raises at call time with a static check |
  | `HalfwayBounceBack` | `axis` out of range for the lattice; `side` not 0 or 1; `wall_velocity` length not `d`; normal wall velocity component nonzero; `rho_wall <= 0` |
  | `ZouHeVelocity`, `ZouHePressure` | `axis` or `side` invalid; velocity length not `d`; `|u_normal| >= 1`; `rho <= 0` |
  | `AbstractLatticeBoltzmannModel` | `shape` length not `lattice.d`; any `shape` entry `< 2`; two boundaries on the same (axis, side); a Zou-He face on an axis without a matching boundary on the opposite side is allowed (open channel), but a periodic axis with exactly one wall raises |
  | row classes | lattice or collision class not the row's (Phase 03 decision (iii) pattern) |
  | `LatticeBoltzmannStep` | `dt != 1` when `dt` is a concrete Python or NumPy scalar (in `init` and `step`) |
  | `steady_state` | `max_iter < 1`; state with zero total mass |
  | case builders | `n < 4`; `Re <= 0`; `u_lid` or `u_max` outside `(0, 0.3]` (Mach guard, `|u| / c_s <= 0.52`) |

## 3. Modules and typed public signatures

Python blocks are signatures only (`...` bodies). Every final class names the abstract class it implements;
classes marked "plain" implement none. `Pop = Float[Array, "*grid q"]`, `Vec = Float[Array, "*grid d"]`,
`Scal = Float[Array, "*grid"]`.

### 3.1 `lbm/lattices.py`

```python
class Lattice(eqx.Module):  # final, plain (static data only)
    name: Literal["d2q9", "d3q19", "d3q27"] = eqx.field(static=True)
    d: int = eqx.field(static=True)
    q: int = eqx.field(static=True)
    velocities: tuple[tuple[int, ...], ...] = eqx.field(static=True)  # ordering of section 2.2
    weights_exact: tuple[Fraction, ...] = eqx.field(static=True)
    opposite: tuple[int, ...] = eqx.field(static=True)
    cs2_exact: Fraction = eqx.field(static=True, default=Fraction(1, 3))

    def c(self, dtype: Any = None) -> Int[Array, "q d"] | Float[Array, "q d"]: ...  # jnp, dtype-cast copy
    def w(self, dtype: Any = None) -> Float[Array, " q"]: ...
    def index(self, velocity: tuple[int, ...]) -> int: ...  # ValueError if not in the set


def d2q9() -> Lattice: ...
def d3q19() -> Lattice: ...
def d3q27() -> Lattice: ...
def lattice(name: Literal["d2q9", "d3q19", "d3q27"]) -> Lattice: ...
def weight_moment(lat: Lattice, alphas: tuple[int, ...]) -> Fraction: ...  # sum_i w_i prod_k c_{i, alpha_k}, exact
def isotropic_tensor(d: int, alphas: tuple[int, ...]) -> Fraction: ...  # c_s^n x (sum over pairings of deltas)
def equilibrium(lat: Lattice, rho: Scal, u: Vec) -> Pop: ...
def macroscopic(lat: Lattice, f: Pop, force: Vec | None = None) -> tuple[Scal, Vec]: ...  # rho, u (Guo shift)
def moment(lat: Lattice, f: Pop, alphas: tuple[int, ...]) -> Scal: ...  # sum_i f_i prod_k c_{i, alpha_k}
```

`weight_moment` and `isotropic_tensor` work in `fractions.Fraction` (exact, P08-C01); `isotropic_tensor` returns
`c_s^n` times the number of perfect matchings of the index tuple with equal pairs (`0` for odd `n`), the isotropic
tensor `c_s^n (delta delta ... )` of rank `n`. `equilibrium` and `macroscopic` are pure `jnp`, dtype-generic
(`c` and `w` cast to `rho.dtype`).

### 3.2 `lbm/forcing.py`

```python
# S_i = w_i [ (c_i - u) / c_s^2 + (c_i.u) c_i / c_s^4 ] . F   (Guo, Zheng and Shi 2002); the prefactor is applied by
# the collision: (1 - omega/2) for BGK, per even and odd part for TRT, per moment for MRT
def guo_source(lat: Lattice, u: Vec, force: Vec) -> Pop: ...


# params.get("force"): None, a (d,) vector broadcast to the grid, or a (*shape, d) field; ValueError on other shapes
def force_field(params: Params, shape: tuple[int, ...], d: int, dtype: Any) -> Vec | None: ...
```

The zeroth moment of `S` is 0 and its first moment is `F` (exactly, from the lattice isotropy); with the
`(1 - omega/2)` prefactor and `rho u = sum f c + F/2`, a BGK collision changes the node momentum by exactly `F`
(measured at round-off, section 10 item 2).

### 3.3 `lbm/collision.py`

```python
class AbstractCollision(eqx.Module):  # abstract
    lattice: AbstractVar[Lattice]
    tau: AbstractVar[float]

    @abc.abstractmethod
    def __call__(self, f: Pop, force: Vec | None = None) -> Pop: ...  # post-collision populations f*
    @abc.abstractmethod
    def ops_per_node(self) -> int: ...
    def viscosity(self) -> float: ...  # concrete: (tau - 1/2) / 3, never overridden


class BGK(AbstractCollision):  # final (Bhatnagar, Gross and Krook 1954; Qian et al. 1992)
    lattice: Lattice
    tau: float = eqx.field(static=True, converter=float)


class TRT(AbstractCollision):  # final (Ginzburg, Verhaeghe and d'Humieres 2008a)
    lattice: Lattice
    tau: float = ...
    magic: float = eqx.field(static=True, converter=float, default=3 / 16)

    def tau_minus(self) -> float: ...  # 1/2 + magic / (tau - 1/2)


class MRT(AbstractCollision):  # final (Lallemand and Luo 2000), D2Q9 only
    lattice: Lattice
    tau: float = ...
    s_e: float = 1.19
    s_eps: float = 1.4
    s_q: float = 1.2  # tau, s_e, s_eps, s_q: static, converter=float

    def moment_matrix(self) -> Float[Array, "9 9"]: ...


class KBC(AbstractCollision):  # final (Karlin, Bosch and Chikatamarla 2014; Bosch et al. 2015), D2Q9 and D3Q27
    lattice: Lattice
    tau: float = ...

    def stabilizer(self, f: Pop) -> Scal: ...  # gamma per node


def kbc_gamma(ds: Pop, dh: Pop, e: Pop, beta: float) -> Scal: ...  # the gamma formula below; used by KBC
```

Formulas (`omega = 1/tau`, `rho, u = macroscopic(lat, f, force)`, `e = equilibrium(lat, rho, u)`, `S =
guo_source(lat, u, force)` or 0):

- BGK: `f* = f - omega (f - e) + (1 - omega/2) S`.
- TRT: even and odd parts `g^{+/-}_i = (g_i +/- g_{opposite(i)}) / 2` of `f`, `e` and `S`; `omega^+ = 1/tau`,
  `omega^- = 1/tau^-` with `tau^- = 1/2 + Lambda / (tau - 1/2)`, `Lambda = magic`;
  `f* = f - omega^+ (f^+ - e^+) - omega^- (f^- - e^-) + (1 - omega^+/2) S^+ + (1 - omega^-/2) S^-`.
  `Lambda = (tau - 1/2)^2` reduces to BGK (tested at round-off). Ginzburg et al. 2008a/b write the rates as
  eigenvalues `lambda^{+/-} = -omega^{+/-}` and `Lambda^{+/-} = -(1/2 + 1/lambda^{+/-})` (eq. 2.2 of 2008b), so
  `Lambda_eo = Lambda^+ Lambda^- = (tau - 1/2)(tau^- - 1/2) = magic`.
- MRT: rows of `M` (polynomials of `c = (c_x, c_y)`, `|c|^2 = c_x^2 + c_y^2`): `1`, `3|c|^2 - 4`,
  `(9|c|^4 - 21|c|^2 + 8)/2`, `c_x`, `(3|c|^2 - 5) c_x`, `c_y`, `(3|c|^2 - 5) c_y`, `c_x^2 - c_y^2`, `c_x c_y`
  (Lallemand and Luo 2000, the orthogonal D2Q9 basis; orthogonality `M M^T` diagonal is unit-tested exactly in
  integers); `S_diag = (0, s_e, s_eps, 0, s_q, 0, s_q, 1/tau, 1/tau)`; `f* = f - M^{-1} S_diag M (f - e) + M^{-1}
  (I - S_diag/2) M S`. The equilibrium moments are `M e` (same `e` as BGK, so all rates `1/tau` reduces to BGK,
  tested). The default rates are configuration choices of this contract (measured stable, section 10), not
  reference values.
- KBC: natural moments `M_{p q (r)} = sum_i f_i c_{ix}^p c_{iy}^q (c_{iz}^r)`, exponents in `{0, 1, 2}`, form a
  basis `B` (invertible `q x q`, D2Q9 and D3Q27). Groups: kinematic `k` = {`M_0`, first moments}; shear `s` =
  deviatoric second moments (D2Q9: `M_20 - M_02`, `M_11`; D3Q27: `M_200 - M_020`, `M_200 - M_002`, `M_110`,
  `M_101`, `M_011`); higher `h` = the trace of the second moments and every moment of total degree `>= 3`.
  Projectors `P_s = B^{-1} E_s B`, `P_h = B^{-1} E_h B` (setup NumPy, float64). With `df = f - e`, `ds = P_s df`,
  `dh = P_h df`, `beta = 1/(2 tau)` and the entropic scalar product `<X|Y> = sum_i X_i Y_i / e_i`:
  `gamma = 1/beta - (2 - 1/beta) <ds|dh> / <dh|dh>` (`gamma = 2` where `<dh|dh> = 0`, by `jnp.where` with a safe
  denominator, so gradients stay finite), and `f* = f - beta (2 ds + gamma dh)` (Dorschner et al. 2016 eqs. 9-10,
  the KBC model of Karlin et al. 2014 and Bosch et al. 2015; `gamma = 2` is BGK). The shear viscosity is
  `c_s^2 (1/(2 beta) - 1/2)` whatever `gamma` (Dorschner et al. 2016 eq. 5).
- `ops_per_node`: BGK `12 q`, TRT `16 q`, MRT `12 q + 2 q^2`, KBC `20 q + 4 q^2` (flop counts of the formulas,
  used only as round-off `n_ops`; plus `8 q` with a force).

Every collision conserves `rho` and, without force, `rho u` at every node (non-equilibrium parts have zero zeroth
and first moments: `e` shares them with `f`; the TRT, MRT and KBC projections preserve the zero moments because
odd/even splitting, `M` and `B` contain `1` and `c` as basis rows). With force the node momentum changes by
exactly `F` (P08-C02 and P08-C05 assert both).

### 3.4 `lbm/streaming.py`

```python
def stream(lat: Lattice, f: Pop) -> Pop: ...  # periodic roll per population (section 2.2)
def stream_index_map(lat: Lattice, shape: tuple[int, ...]) -> np.ndarray: ...  # int64 (*shape, q): source flat index
```

`stream_index_map` is the NumPy image of `stream` on the flat index array `arange(prod(shape) q)`; P08-C02 checks
that `stream` applied to that array equals the map, and that the map is a permutation (`np.sort` equals
`arange`), bitwise.

### 3.5 `lbm/boundaries.py`

```python
class AbstractLatticeBoundary(eqx.Module):  # abstract (package-local, Phase 07 AbstractForm precedent)
    axis: AbstractVar[int]
    side: AbstractVar[int]  # 0: lower face (inward normal +e_axis), 1: upper face

    @abc.abstractmethod
    def apply(self, lat: Lattice, f_post: Pop, f_streamed: Pop, t: ScalarLike, params: Params) -> Pop: ...
    def incoming(self, lat: Lattice) -> tuple[int, ...]: ...  # concrete: i with s c_{i,axis} > 0, s = +1 / -1
    def conserves_momentum(self) -> bool: ...  # concrete: False (walls exchange momentum)


class HalfwayBounceBack(AbstractLatticeBoundary):  # final (Ladd 1994; He, Zou, Luo and Dembo 1997)
    axis: int
    side: int  # axis, side: static int
    wall_velocity: tuple[float, ...] = ()  # static, converter _floats; () = at rest
    rho_wall: float = 1.0  # static, converter float


class ZouHeVelocity(AbstractLatticeBoundary):  # final (Zou and He 1997; Hecht and Harting 2010 for 3D)
    axis: int
    side: int
    velocity: tuple[float, ...]  # static, converter _floats


class ZouHePressure(AbstractLatticeBoundary):  # final (Zou and He 1997)
    axis: int
    side: int
    rho: float  # static, converter float
```

The model applies its boundaries in tuple order after streaming. Let `L` be the boundary layer (nodes with
`i_axis = 0` for `side = 0`, `n_axis - 1` for `side = 1`) and `I = incoming(lat)`.

- `HalfwayBounceBack` (wall halfway between `L` and the wrapped layer): for `i in I` at `L`,
  `f_i <- f*_{opposite(i)} + 2 w_i rho_wall (c_i . u_w) / c_s^2`. Implemented with a static boolean mask of shape
  `(*grid, q)` and `jnp.where`; corner and edge populations of two walls are handled by whichever wall comes last
  (both give the same value: the source node is solid for both). Mass is conserved exactly for a wall at rest and
  for tangential `u_w` (the moving-wall terms of `i` and its tangential mirror cancel); a normal `u_w` raises.
- `ZouHeVelocity` (on-node face `L`, `u` prescribed): `s = +1` for side 0, `-1` for side 1, `P` = indices with
  `c_{i,axis} = 0`, `O` = outgoing (`s c_{i,axis} < 0`). `rho = (sum_P f + 2 sum_O f) / (1 - s u_axis)`; then
  `f_i <- f_{opposite(i)} + 2 w_i rho (c_i . u) / c_s^2` for `i in I` (non-equilibrium bounce-back), then for every
  tangential axis `t`: `D_t = rho u_t - sum_j f_j c_{j,t}` and `f_i <- f_i + c_{i,t} D_t / sum_{k in I} c_{k,t}^2`
  for `i in I` with `c_{i,t} != 0`. On D2Q9 this is the closed form of Zou and He 1997; in 3D it is the
  Hecht-Harting correction pattern. Afterwards `sum f = rho` and `sum f c = rho u` hold at round-off (P08-C05).
- `ZouHePressure` (`rho` prescribed, tangential velocity 0): `u_axis = s (1 - (sum_P f + 2 sum_O f) / rho)`, then
  the velocity rule with `u = u_axis e_axis`.
- Edges and corners of two Zou-He faces are not supported (`# PHASE2:` corner treatment); a Zou-He face may meet a
  bounce-back wall (the wall populations are set first, the Zou-He rule then overwrites `I`), which is the channel
  configuration of P08-C05.

### 3.6 `lbm/models.py`

```python
class AbstractLatticeBoltzmannModel(AbstractModel[Float[Array, "*grid q"]]):  # abstract; every method concrete
    lattice: AbstractVar[Lattice]
    collision: AbstractVar[AbstractCollision]
    shape: AbstractVar[tuple[int, ...]]
    boundaries: AbstractVar[tuple[AbstractLatticeBoundary, ...]]

    def lattice_step(self, f: Pop, t: ScalarLike, params: Params) -> Pop: ...
    # F = force_field(params); f* = collision(f, F); g = stream(f*); for b in boundaries: g = b.apply(lat, f*, g, t, params)
    def explicit_rhs(self, s: Pop, t: ScalarLike, params: Params) -> Pop: ...  # lattice_step(s) - s
    def implicit_rhs(self, s: Pop, t: ScalarLike, params: Params) -> Pop: ...  # zeros_like(s)
    def max_stable_dt(self, s: Pop, params: Params) -> Scalar: ...  # 1.0 (lattice units)
    def conserved_totals(self, s: Pop) -> Float[Array, " n_cons"]: ...
    # periodic (no boundaries): (sum f, sum f c_0, ..., sum f c_{d-1}); only bounce-back walls: (sum f,);
    # any Zou-He face: empty. A force in params breaks momentum conservation; rows claim conservation only for
    # their unforced smoke cases (documented limitation).
    def ops_per_step(self) -> int: ...  # prod(shape) collision.ops_per_node() + 8 q x (boundary-layer nodes)
    def velocity(self, f: Pop, params: Params) -> Vec: ...  # macroscopic(lat, f, force_field(params))[1]
    def symmetry_actions(self) -> tuple[tuple[str, Callable[[Pop], Pop]], ...]: ...

    # SymmetricModel protocol (Phase 04): only when boundaries == () and all shape entries are equal; actions
    # transpose01 (2D) or transpose102, transpose021, transpose120 (3D), and reflect0; each permutes the grid axes
    # and the populations by the velocity map (lookup by velocity vector). Empty tuple otherwise.


class LBMD2Q9BGK(AbstractLatticeBoltzmannModel):  # final; metadata key "lbm.d2q9.bgk"
    metadata: ClassVar[SolverMetadata]
    row_lattice: ClassVar[str] = "d2q9"
    row_collision: ClassVar[type] = BGK
    lattice: Lattice
    collision: AbstractCollision
    shape: tuple[int, ...] = eqx.field(static=True)
    boundaries: tuple[AbstractLatticeBoundary, ...] = ()


class LBMD2Q9TRT(AbstractLatticeBoltzmannModel): ...  # "lbm.d2q9.trt"


class LBMD2Q9MRT(AbstractLatticeBoltzmannModel): ...  # "lbm.d2q9.mrt"


class LBMD2Q9KBC(AbstractLatticeBoltzmannModel): ...  # "lbm.d2q9.kbc"


class LBMD3Q19BGK(AbstractLatticeBoltzmannModel): ...  # "lbm.d3q19.bgk"


class LBMD3Q19TRT(AbstractLatticeBoltzmannModel): ...  # "lbm.d3q19.trt"


class LBMD3Q27BGK(AbstractLatticeBoltzmannModel): ...  # "lbm.d3q27.bgk"


class LBMD3Q27TRT(AbstractLatticeBoltzmannModel): ...  # "lbm.d3q27.trt"


class LBMD3Q27KBC(AbstractLatticeBoltzmannModel): ...  # "lbm.d3q27.kbc"


class LatticeBoltzmannStep(AbstractTimeStepper[Float[Array, "*grid q"], None]):  # final; order: ClassVar[int] = 2
    def init(
        self, model, s, t0, dt, params
    ) -> None: ...  # ValueError unless an AbstractLatticeBoltzmannModel; dt check
    def step(self, model, s, ss, t, dt, params) -> tuple[Pop, None]: ...  # (model.lattice_step(s, t, params), None)
```

`__check_init__` of the abstract base enforces the ValueError rules of section 2.2 and `collision.lattice ==
lattice`; each row class adds `lattice.name == row_lattice` and `type(collision) is row_collision`. The `row_*`
ClassVars are read only by the base's `__check_init__` (the Phase 07 `row_law` / `row_flux` precedent, amendment
12(d)), so no concrete method is overridden. The `dt` check: `dt` is a Python or NumPy scalar under `integrate`
and `run_case` (static), so `float(dt) != 1.0` raises `ValueError("LatticeBoltzmannStep: dt must be 1 ...")`; a
traced `dt` is not checked (documented).

### 3.7 `lbm/analysis.py`

```python
class SteadyState(eqx.Module):  # final, plain
    f: Pop
    residual: Float[Array, ""]
    forward_scale: float = eqx.field(static=True)
    max_row_nnz: int = eqx.field(static=True)
    iterations: int = eqx.field(static=True)


def steady_state(
    model: AbstractLatticeBoltzmannModel, f0: Pop, params: Params, *, max_iter: int = 6
) -> SteadyState: ...
def acoustic_frequency(series: Float[Array, " n_t"]) -> tuple[float, float]: ...
def fourier_coefficient(values: Float[Array, " n"], wavenumber_index: int = 1) -> complex: ...
```

- `steady_state`: Newton on `G(f) - f = 0` with `G = lattice_step`, `J = jax.jacfwd(G)` (dense, float64; ValueError
  above 4096 unknowns), each update the minimum-norm least-squares solution of the bordered system `A dx = b`, `A =
  [J - I; 1^T]`, `b = [f - G(f); m_0 - 1^T f]` (`I - J` is singular: total mass is conserved; the border fixes it
  to the initial mass `m_0`), `numpy.linalg.lstsq`, `max_iter` iterations (no early exit; the measured iterations
  converge in 3 and later ones change at most 1e-14). Returns `residual = max |G(f) - f|` and `forward_scale =
  ||pinv(A)||_inf max_i (|J| |f| + |f|)_i` and `max_row_nnz(J)` for the round-off assertions (section 2.2).
- `acoustic_frequency`: two-mode linear prediction (Prony) of a real damped standing-wave series `a_t`: the
  least-squares `(p_1, p_0)` of `a_{t+2} = p_1 a_{t+1} + p_0 a_t` (`numpy.linalg.lstsq`), the roots `z` of `z^2 -
  p_1 z - p_0`, and returns `omega = mean |arg z|` and the relative prediction residual `max |A p - a| / max |a|`
  (NumPy, forward only). Revision 1 used the Jacobian of the step at the rest equilibrium instead; review 1 showed that
  KBC has no linearization there (`gamma` is homogeneous of degree 0 in `f - e`, and at `equilibrium(1, 0)` the
  round-off mass `1 + 2.2e-16` makes `<dh|dh> > 0`, so `jacfwd` returns a round-off-chosen operator), so every row
  now uses the time-domain measurement.
- `fourier_coefficient`: `(2/n) sum_x v(x) exp(-i k x)`.

### 3.8 `lbm/cases.py`

```python
ROW_CLASSES: tuple[type[AbstractLatticeBoltzmannModel], ...]  # the nine row classes, registry order of section 4


def make_model(
    cls: type[AbstractLatticeBoltzmannModel],
    *,
    shape: tuple[int, ...],
    tau: float | int = 0.8,
    boundaries: tuple[AbstractLatticeBoundary, ...] = (),
    **collision_options: float | int,
) -> AbstractLatticeBoltzmannModel: ...
def smoke_state(lat: Lattice, shape: tuple[int, ...]) -> Pop: ...
def smoke_case(cls: type[AbstractLatticeBoltzmannModel]) -> Case: ...
def lbm_objective(
    model, stepper, params, n_steps: int, *, checkpoint_inner: bool = True
) -> Callable[[Pop], Scalar]: ...
def shear_wave_state(lat: Lattice, n: int, amplitude: float | int, boost: tuple[float, ...] | None = None) -> Pop: ...
def poiseuille_setup(
    cls, *, height: int, tau: float | int, u_max: float | int = 0.01, **opts
) -> tuple[AbstractLatticeBoltzmannModel, Params, np.ndarray]: ...
def kolmogorov_setup(
    cls, *, n: int, tau: float | int, u_max: float | int = 0.01, **opts
) -> tuple[AbstractLatticeBoltzmannModel, Params, np.ndarray]: ...
def double_shear_layer_state(
    lat: Lattice, n: int, *, u0: float | int = 0.04, kappa: float | int = 80, delta: float | int = 0.05
) -> Pop: ...
def cavity_setup(
    cls, *, n: int, reynolds: float | int, u_lid: float | int = 0.1, **opts
) -> tuple[AbstractLatticeBoltzmannModel, Pop]: ...


LBM_ROWS: tuple[SolverEntry, ...]
```

- `smoke_state`: equilibrium of `rho = 1 + 0.05 sin(2 pi x_0) cos(2 pi x_1)` (`+ 0.02 sin(2 pi x_2)` in 3D) and
  `u = (0.05 + 0.02 sin(2 pi x_1), 0.03 + 0.02 sin(2 pi x_0 + 0.3)[, -0.02 + 0.01 cos(2 pi x_2)])`, `x_a = i_a /
  n_a`, multiplied population-wise by `1 + 0.01 cos(2 pi (x_0 + 2 x_1) + i)` (a non-equilibrium part, so the
  collision is not trivial). Nonzero totals: mass 256 (2D, `16 x 16`) and 216 (3D, `6^3`), momenta of order
  `0.05 x` mass.
- `smoke_case(cls)`: `make_model(cls, shape = (16, 16) or (6, 6, 6), tau = 0.8)` (TRT `magic = 3/16`, MRT default
  rates), `LatticeBoltzmannStep()`, `smoke_state`, `params = {}`, `dt = 1.0`, `n_steps = 8`, `objective =
  lbm_objective(model, stepper, {}, 8)` = `mean(f(8)^2)` through `integrate(..., n_snapshots = 4, recorder =
  SnapshotRecorder((), 2), checkpoint_inner = True)`.
- `shear_wave_state`: grid `(n, 1[, 1])`, `rho = 1`, `u_1 = A sin(2 pi i_0 / n)` plus the optional uniform boost,
  equilibrium populations.
- `poiseuille_setup`: grid `(1, H)` (D2Q9; `(1, H, 1)` for 3D rows), `HalfwayBounceBack` on axis 1 both sides,
  `params = {"force": (g, 0[, 0])}` with `g = 8 nu u_max / H^2`; returns the model, params and the exact profile
  `u(y) = (g / (2 nu)) (y + 1/2)(H - 1/2 - y)` at `y = 0 .. H - 1` (walls at `-1/2` and `H - 1/2`).
- `kolmogorov_setup`: periodic grid `(n, 1)`, `params = {"force": F}` with `F_1(i_0) = u_max nu k^2 sin(k i_0)`,
  `k = 2 pi / n`; exact steady `u_1 = u_max sin(k i_0)`.
- `double_shear_layer_state`: Minion and Brown 1997 configuration on `[0, 1)^2` at node centres `x = (i + 1/2)/n`:
  `u_0 = u0 tanh(kappa (x_1 - 1/4))` for `x_1 <= 1/2`, `u0 tanh(kappa (3/4 - x_1))` otherwise; `u_1 = delta u0
  sin(2 pi (x_0 + 1/4))`; `rho = 1`; equilibrium populations. (Configuration parameters, not reference values.)
- `cavity_setup`: grid `(n, n)`, four `HalfwayBounceBack` walls, the upper one (axis 1, side 1) moving with
  `(u_lid, 0)`, `tau = 3 u_lid n / Re + 1/2`, rest equilibrium initial state.

## 4. Registry rows and smoke cases (`lbm/cases.py`, `registry/entries.py`)

`registry/entries.py` gets one appended line `*LBM_ROWS,` in `ALL` and `from cfdlab.lbm.cases import LBM_ROWS` at
its sorted position (append-only). Identity rule: `entry.metadata is ModelClass.metadata`, checked by
tests/unit/registry/test_lbm_rows.py (counts only `family = "lbm"` rows, 9). Every row: `family = "lbm"`,
`equations = "lbm_ns"` (weakly compressible Navier-Stokes limit), `space_order = 2`, `time_order = 2`,
`dtypes_verified = {"float64"}`, `gpl_oracles = ()`, `refine = None`, references: Qian et al. 1992, Kruger et al.
2017 and the collision's DOI (section 12).

| Key | Class | Collision | AD modes | Invariants (generated) |
| --- | --- | --- | --- | --- |
| `lbm.d2q9.bgk` | `LBMD2Q9BGK` | `BGK(tau = 0.8)` | jvp, vjp_unrolled, vjp_checkpointed | conservation, translation, rotation_reflection |
| `lbm.d2q9.trt` | `LBMD2Q9TRT` | `TRT(tau = 0.8, magic = 3/16)` | same | same |
| `lbm.d2q9.mrt` | `LBMD2Q9MRT` | `MRT(tau = 0.8)` | same | same |
| `lbm.d2q9.kbc` | `LBMD2Q9KBC` | `KBC(tau = 0.8)` | see section 6 | same |
| `lbm.d3q19.bgk` | `LBMD3Q19BGK` | `BGK(0.8)` | jvp, vjp_unrolled, vjp_checkpointed | same |
| `lbm.d3q19.trt` | `LBMD3Q19TRT` | `TRT(0.8, 3/16)` | same | same |
| `lbm.d3q27.bgk` | `LBMD3Q27BGK` | `BGK(0.8)` | same | same |
| `lbm.d3q27.trt` | `LBMD3Q27TRT` | `TRT(0.8, 3/16)` | same | same |
| `lbm.d3q27.kbc` | `LBMD3Q27KBC` | `KBC(0.8)` | see section 6 | same |

27 generated cases. `space_order = 2` is the design order of the lattice Boltzmann equation in the diffusive limit
(P08-C03 measures 2.00 on every row). `galilean`, `free_stream`, `dt_independence`, `steady_state`, `positivity`,
`entropy` and `energy_budget` are not claimed (section 7).

### 4.1 Generated-invariants budget (docs/decisions/invariants.md, 2026-11-23 ruling; IC-1 runner)

Rule: every generated case at most 10 s including compile, and the nine rows add at most 15 s to
tests/invariants/test_generated_invariants.py, both measured idle against a same-session baseline. Marking
generated cases `slow` is not allowed (Phase 04 ruling).

Prototype (prototype row classes with the formulas of section 3 and the measured smoke data, run through the
repository's `CATALOG[inv](entry, entry.smoke_case())`, i.e. the IC-1 `run_case`, in one process in registry
order; machine loaded by other agents, 27 Python processes): per-case seconds, compile included:

| Row | conservation | translation | rotation_reflection |
| --- | --- | --- | --- |
| d2q9.bgk | 4.01 (includes the first JAX compile of the process) | 0.11 | 0.96 |
| d2q9.trt | 0.96 | 0.007 | 0.08 |
| d2q9.mrt | 0.62 | 0.007 | 0.03 |
| d2q9.kbc | 0.84 | 0.03 | 0.04 |
| d3q19.bgk | 2.58 | 0.12 | 0.84 |
| d3q19.trt | 0.97 | 0.02 | 0.07 |
| d3q27.bgk | 1.77 | 0.12 | 0.81 |
| d3q27.trt | 1.27 | 0.01 | 0.06 |
| d3q27.kbc | 1.17 | 0.01 | 0.08 |

Sum 17.6 s for 27 cases, largest 4.01 s. Translation and rotation_reflection reuse the compiled program of the
row (IC-1), so each row costs about one compile; compile, not execution, sets the cost (remedy measurements
below). The 17.6 s includes the process's first JAX compile,
which the generated file has already paid when the LBM rows run (they are last in `ALL`), so the idle increment is
expected near or below 15 s but is not proven by these loaded figures.

Measured claims (same run, records of artifacts/test_metrics.jsonl): conservation drifts 1.4e-14 to 2.0e-13
against tolerances 6.3e-8 to 1.4e-6 (`scale` = mass 256 or 216, `n_ops = 8 ops_per_step`); translation defects
exactly 0.0 (rolls commute bitwise); rotation_reflection defects 1.7e-16 to 3.9e-16 against 1.1e-10 to 2.0e-9
(`scale` 0.30 to 0.45).

Step B (budget proof, before step 8; worker on an idle machine scheduled by the conductor, the Phase 04 section
14.3 pattern): with the built modules and test-local copies of the nine row classes (not registered), time every
claimed check cold in a fresh process and in pytest order after the baseline file run in the same session.
Acceptance: every case at most 10 s and the sum over the 27 new cases at most 15 s. Step B commits only a PROGRESS
entry with the table.

Pre-registered remedy if step B fails (the 2026-11-23 ruling's remedy: amend the smoke cases, fewer cells or
steps, same claims): every row keeps its three claims and its smoke case shrinks to grid `8 x 8` (2D) or `4^3` (3D)
and `n_steps = 1` (one step per program, the Phase 04 section 14.2 pattern; the smoke state formula is unchanged, so
the totals stay nonzero: mass 64 in both, momenta of order `0.05 x` mass, and every symmetry action still moves the
state because the data are not symmetric). Measured in one session on a heavily loaded machine (other agents plus
two of this contract's background cavity runs; the absolute numbers are inflated 2.3 times against the first
measurement, the ratios are the evidence):

| Smoke configuration | sum over 27 cases (s) | largest case (s) | ratio to the current configuration |
| --- | --- | --- | --- |
| current: `16 x 16`, `6^3`, 8 steps | 41.06 | 5.38 | 1.00 |
| `16 x 16`, `6^3`, 1 step | 35.02 | 4.57 | 0.85 |
| remedy: `8 x 8`, `4^3`, 1 step | 28.65 | 4.24 | 0.70 |

Scaled to the first (less loaded) measurement, the remedy is expected near `0.70 x 17.6 = 12.3 s`. If step B fails,
step B re-measures the remedy idle; if it passes, step 8 registers the remedy smoke cases, the generated-case and AD
numbers of sections 4.1 and 6 are re-measured at step 8 with the same `h0`, start condition and assertions (the AD
objective then uses `n_snapshots = 1`), and the conductor records the amendment with verifier review before step 8
commits.

Proposed exception, only if the remedy also fails idle (needs conductor and verifier approval, and is recorded in
the step 0 docs/decisions/invariants.md entry as a proposal, not as a ruling): keep the generated claims for a prefix
of the following order (cheapest compile first, one row of each collision family before the 3D duplicates) while
the cumulative idle sum stays at most 15 s, with the remedy smoke cases:

| Keep order | Row | Loaded cost of its 3 cases, current smoke (s) | Cumulative (s) |
| --- | --- | --- | --- |
| 1 | `lbm.d2q9.mrt` | 0.66 | 0.66 |
| 2 | `lbm.d2q9.kbc` | 0.91 | 1.57 |
| 3 | `lbm.d2q9.trt` | 1.05 | 2.62 |
| 4 | `lbm.d2q9.bgk` | 5.08 (first compile) | 7.70 |
| 5 | `lbm.d3q27.kbc` | 1.26 | 8.96 |
| 6 | `lbm.d3q19.trt` | 1.06 | 10.02 |
| 7 | `lbm.d3q27.trt` | 1.34 | 11.36 |
| 8 | `lbm.d3q19.bgk` | 3.54 | 14.90 |
| 9 | `lbm.d3q27.bgk` | 2.70 | 17.60 |

Under that exception a dropped claim never removes a gate case: P08-C02 (tests/invariants/test_conservation.py `-k
lbm`) runs `CATALOG["conservation"]` on every `family = "lbm"` row selected by key (not by claimed invariant), and
tests/unit/lbm/test_models.py runs `CATALOG["translation"]` and `CATALOG["rotation_reflection"]` on all nine rows by
key whatever step B decides. The metadata of a row lists only the claims it keeps, its docstring names the dropped
claims and the test that checks them, and the approval is recorded as a Phase 08 amendment before step 8 commits.

## 5. Import graph and exports

| Module | cfdlab imports |
| --- | --- |
| lbm/lattices.py | none (fractions, itertools, numpy, jax.numpy) |
| lbm/forcing.py | lbm.lattices |
| lbm/collision.py | lbm.lattices, lbm.forcing |
| lbm/streaming.py | lbm.lattices |
| lbm/boundaries.py | core.interfaces (`Params`), lbm.lattices |
| lbm/models.py | core.interfaces, lbm.lattices, lbm.collision, lbm.streaming, lbm.boundaries, lbm.forcing |
| lbm/analysis.py | lbm.models, lbm.lattices |
| lbm/cases.py | core.interfaces, lbm.*, time.integrate |
| registry/entries.py | lbm.cases (plus every other phase's rows) |

No library module imports `cfdlab.testing` or `cfdlab.registry` (the `SymmetricModel` protocol is structural).
Conductor exports at merge: `cfdlab.lbm` re-exports every public name of sections 3.1 to 3.8 except `LBM_ROWS`.

## 6. AD modes

| Component | jvp | reverse | Mechanism | Tests |
| --- | --- | --- | --- | --- |
| all nine rows | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | pure `jnp` (rolls, `where`, small matmuls); KBC `gamma` uses `jnp.where` with a safe denominator | tests/ad/test_lbm_ad.py |
| collisions, `stream`, boundaries, `guo_source`, `equilibrium`, `macroscopic` | yes | yes | pure `jnp` | `check_grads(order=1, modes=["fwd", "rev"])` in each unit file (KBC at a non-equilibrium state) |
| `steady_state`, `acoustic_frequency` | not claimed | not claimed | NumPy `lstsq`, `pinv`, `roots` (forward-only diagnostics, float64) | none |
| `vjp_implicit` | not claimed on any row | | no implicit solve inside a step | undeclared-mode test |

Registry AD tests (tests/ad/test_lbm_ad.py, parametrized over `registry.select(family="lbm", ad_mode=mode)`) start
with `case = require_ad_mode(entry, mode)` and reach the model only through that case. `J(f0) =
mean(integrate(case.model, case.stepper, f0, t0 = 0, dt = 1, n_snapshots = 4, recorder = SnapshotRecorder((), 2),
params = {}, checkpoint_inner = flag)[0]^2)`, direction `df = jax.random.normal(jax.random.key(0), f0.shape)` for
every row:

- `test_jvp_taylor[entry]`: `dJ = jax.jvp(J, (f0,), (df,))[1]`, `hs = h0 2^-k`, `k = 0..4`,
  `assert_taylor_slopes(hs, r0, r1, scale = |J(f0)|)` and the start condition
  `assert_positive([h0 |dJ| / r1(h0) - 10], scale = 10)`.
- `test_vjp_unrolled_taylor[entry]`: `dJ = vdot(jax.grad(J)(f0), df)` (`flag = False`), same slopes, and
  `assert_roundoff(|jvp - vjp|, scale = |dJ|, n_ops = 8 ops_per_step)`.
- `test_vjp_checkpointed[entry]`: `flag = True`; Taylor slopes and `assert_array_roundoff(g_ckpt, g_plain, n_ops =
  8 ops_per_step)`.
- `test_undeclared_modes_raise[entry][mode]` for `none` and `vjp_implicit`: `pytest.raises(ValueError, match=mode)`
  around `require_ad_mode(entry, mode)`.

`h0` per row (fixed here, never retried): `1e-3` for BGK, TRT and MRT rows, `1e-5` for the two KBC rows. Measured
(prototype rows, same `J`, key 0, loaded machine):

| Row | h0 | J0 | p0 | p1 | r1 range | h0 dJ / r1 | jvp vs vjp | ckpt vs plain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d2q9.bgk | 1e-3 | 0.027678 | 1.0001 | 1.9952 | 2.63e-9 .. 1.04e-11 | 2601 | 9.5e-18 | 0.0 |
| d2q9.trt | 1e-3 | 0.027678 | 1.0001 | 1.9954 | 2.64e-9 .. 1.04e-11 | 2594 | 1.7e-18 | 0.0 |
| d2q9.mrt | 1e-3 | 0.027678 | 1.0001 | 1.9957 | 2.69e-9 .. 1.06e-11 | 2543 | 1.3e-17 | 0.0 |
| d2q9.kbc | 1e-5 | 0.027677 | 1.0000 | 2.0047 | 4.84e-12 .. 1.87e-14 | 14271 | 6.9e-18 | 0.0 |
| d3q19.bgk | 1e-3 | 0.007271 | 1.0002 | 1.9997 | 5.03e-9 .. 1.97e-11 | 1456 | 8.7e-19 | 5.4e-20 |
| d3q19.trt | 1e-3 | 0.007271 | 1.0002 | 1.9998 | 5.41e-9 .. 2.11e-11 | 1353 | 8.7e-19 | 6.8e-20 |
| d3q27.bgk | 1e-3 | 0.004612 | 1.0000 | 1.9923 | 3.68e-10 .. 1.47e-12 | 16058 | 8.7e-19 | 3.4e-20 |
| d3q27.trt | 1e-3 | 0.004612 | 1.0000 | 1.9897 | 3.13e-10 .. 1.26e-12 | 18834 | 1.7e-18 | 5.4e-20 |
| d3q27.kbc | 1e-5 | 0.004612 | 1.0000 | 2.0292 | 1.57e-12 .. 5.66e-15 | 37234 | 8.7e-19 | 0.0 |

`max |g|` 2.4e-4 (2D) and 4.8e-5 to 7.6e-5 (3D). KBC needs the small step: at `h0 = 1e-3` its `p1` is 1.719 (2D)
and 1.626 (3D), at `1e-4` 2.082 and 1.758, because `gamma = 1/beta - (2 - 1/beta) <ds|dh>/<dh|dh>` has large
curvature at nodes where `<dh|dh>` is small; at `1e-5` the floor margin is `r1_min / floor` = 6.0 (2D, floor
`100 C gamma_1 |J0|` = 3.1e-15) and 11 (3D, floor 5.1e-16). At `h0 = 1e-1` the 3D rows leave the stable range
(`p0` 8 to 11), so no row uses it. Risk R3 (section 17) covers a KBC floor failure.

## 7. Invariants

CATALOG claims (section 4): `conservation`, `translation` and `rotation_reflection` on all nine rows (27 generated
cases, budget and fallback in section 4.1). CATALOG is unchanged and no deferred name is claimed. The models
satisfy the runtime-checkable `SymmetricModel` protocol structurally (no import of `cfdlab.testing`). Not claimed,
with reason:

- `galilean`: the CATALOG check boosts by one period per final time (`U = L / T`, order of 1 in lattice units),
  far outside the low-Mach range, and expects convergence in `h`; the lattice Galilean defect is a velocity
  scaling (`O(u^3)`), gated by P08-C06 with its own test (scoped exception, below).
- `free_stream`: the per-population mean of a non-uniform equilibrium state is not an equilibrium (the equilibrium
  is quadratic in `u`), so the collision moves it; the check would fail for a correct scheme.
- `dt_independence`: the lattice time step is fixed to 1 (the stepper raises for other `dt`).
- `steady_state`: the smoke data are not a steady state (one smoke case per row).
- `positivity`, `entropy`: no LB scheme here guarantees positive populations or a discrete H-theorem per step
  (KBC's `gamma` is the quadratic estimate of the entropy maximiser, not a guarantee); P08-C07 measures the minimum
  population as a diagnostic only.
- `energy_budget`, `similarity`, `limits`: no such structure, or deferred.

Properties claimed in docstrings and gated directly (not CATALOG names): weights sum to 1 and isotropy to fourth
order in exact arithmetic, fifth-order odd moments vanish, sixth-order isotropy fails (P08-C01); equilibrium
moments of order 0, 1 and 2 exact and the third moment equal to the isotropic part without `rho u u u` (P08-C01);
node-wise mass and momentum conservation of every collision and momentum change `F` with Guo forcing (P08-C02,
C05); streaming and streaming with bounce-back are permutations (P08-C02); viscosity `c_s^2 (tau - 1/2)` and sound
speed `1/sqrt(3)` in the limit `k -> 0` at order 2 (P08-C03); TRT `Lambda = 3/16` bounce-back Poiseuille exactness
and the derived slip law (P08-C04); Zou-He moment imposition (P08-C05); `O(u^3)` Galilean defect for BGK and KBC
(P08-C06); KBC stability margin over BGK (P08-C07).

Scoped exceptions to the `registry.select(...)` parametrize rule of `.claude/rules/tests.md` (recorded by step 0 in
docs/decisions/invariants.md, same precedent as tests/invariants/test_mimetic.py, test_ssp.py and
test_spectral_invariants.py):

- tests/invariants/test_conservation.py, the `*_lbm_*` functions of P08-C02: the node-wise collision tests and the
  streaming permutation tests parametrize over (lattice, collision) configurations built from
  `registry.select(family="lbm")` factories and over boundary configurations; the CATALOG part parametrizes over
  `registry.select(family="lbm")` by key.
- tests/invariants/test_galilean.py, the `*_lbm_*` functions of P08-C06: a velocity-scaling Galilean test, not
  `CATALOG["galilean"]`, parametrized over `registry.select(family="lbm")` restricted by key to the BGK and KBC rows,
  plus a TRT negative control.

Each exception applies to the named functions only. Every other test in tests/invariants keeps parametrizing over
`registry.select(...)` or `invariant_cases(...)`.

## 8. Tests per criterion

All tests run in float64 with exactly one tier marker; float assertions go through `cfdlab.testing.tolerances`;
docstrings name the law or theorem and the reference key. "Ratio" is the measured defect over the tolerance.
Implementations must reproduce the measured magnitudes within a factor of 2 (Phase 02 rule); a change of level,
problem or parameter needs a recorded measurement in docs/decisions/phase08-contract-amendments.md. Model-level
tests build models only from `registry.select(family="lbm")` entries' `factory` (key-scoped), never by importing
row classes directly, except the unit tests of `lbm/models.py`.

### P08-C01 tests/unit/lbm/test_lattices.py (unit)

- `test_weights_sum_to_one[lattice]` (3 lattices): `sum(weights_exact) == Fraction(1)` exactly, and
  `assert_roundoff(|sum w() - 1|, scale = 1, n_ops = q)`; `w()[i] == float(weights_exact[i])` bitwise.
- `test_isotropy_to_fourth_order[lattice][n]`, `n = 0 .. 5`: for every index tuple `alpha in {0..d-1}^n`,
  `weight_moment(lat, alpha) == isotropic_tensor(d, alpha)` in exact `Fraction` arithmetic (odd `n`: 0; `n = 2`:
  `c_s^2 delta`; `n = 4`: `c_s^4 (delta delta + delta delta + delta delta)`). Measured: equal for all tuples of all
  three lattices.
- `test_sixth_order_not_isotropic[lattice]` (negative control showing the check can fail): at least one rank-6 tuple
  differs. Measured failures 2 of 64 (D2Q9), 93 of 729 (D3Q19), 3 of 729 (D3Q27); for `(0,0,0,0,0,0)` the lattice
  moment is `1/3` and the isotropic value `15 c_s^6 = 5/9`.
- `test_velocity_set[lattice]`: the ordering of section 2.2, `c[opposite[i]] == -c[i]`, `index(c_i) == i`, `q`.
- `test_equilibrium_moments_exact[lattice]`: 50 nodes, `numpy.random.default_rng(0)`, `rho = 1 + 0.1 N(0,1)`, `u =
  0.1 N(0,1)` per component; zeroth, first and second moments of `equilibrium` against `rho`, `rho u`, `rho (c_s^2 I
  + u u)` with `assert_roundoff(defect, scale = max_node sum_i |f_i| |c_{i,alpha_1}| ... |c_{i,alpha_n}|, n_ops = 2 q
  + 8)` per moment. Measured defects: order 0 at most 6.7e-16, order 1 at most 8.3e-17, order 2 at most 2.2e-16
  (the step records scales and tolerances). Third moment: equals `rho c_s^2 (u_a delta_bc + u_b delta_ac + u_c
  delta_ab)` at round-off (measured 8.3e-17), and the full Maxwellian moment `+ rho u_a u_b u_c` misses by exactly
  `max |rho u u u|` (measured 1.358e-2 = 1.358e-2 in D2Q9; `pytest.raises(ToleranceError)` around the full-moment
  round-off assertion), the defect behind P08-C06.
- `test_macroscopic_guo_shift`: `macroscopic(lat, f, F)` returns `u = (sum f c + F/2) / rho` bitwise against the
  formula on the same data.

### P08-C02 tests/invariants/test_conservation.py -k lbm (invariants; shared file, appended)

Every new function name contains `lbm`; Phase 03 and 04 functions are untouched.

- `test_collision_conserves_lbm[entry]` (nine rows by key; the row's collision with `tau = 0.8`): random states
  (`rng(1)`, grid `(6, 5)` or `(4, 3, 5)`, equilibrium of `rho = 1 + 0.05 N`, `u = 0.05 N` times `1 + 0.05 N` per
  population). Per node `assert_roundoff(max |sum f* - sum f|, scale = max_node sum_i |f_i|, n_ops =
  ops_per_node)` and the same for each momentum component (`scale = max_node sum_i |f_i| |c_{ia}|`). Measured mass
  2.2e-16 to 6.7e-16, momentum 2.8e-17 to 8.3e-17 (scales 1.07 to 1.19; e.g. D2Q9 BGK tolerance 1.3e-13).
- `test_forced_collision_momentum_lbm[entry]` (BGK, TRT, MRT rows): with `F = 1e-3 N(0,1)`, mass unchanged and
  momentum changed by exactly `F` at round-off (same scales plus `|F|`); measured mass at most 8.9e-16, `|Delta(rho
  u) - F|` at most 8.1e-17.
- `test_streaming_is_permutation_lbm[lattice]`: `stream` of `arange(prod(shape) q)` equals `stream_index_map`, and
  sorting it gives `arange` (bitwise, `numpy.array_equal`). Measured: true for all three lattices.
- `test_bounce_back_streaming_is_permutation_lbm[config]`: streaming followed by `HalfwayBounceBack` at rest on
  both sides of the walled axes (D2Q9 walls on axis 1; D2Q9 on both axes; D3Q19 on axis 2; D3Q27 on all three
  axes) applied to the label array is a permutation (bitwise). Measured: true for all four configurations.
- `test_conservation_lbm[entry]`: `CATALOG["conservation"](entry, entry.smoke_case())` on all nine rows by key
  (section 4.1 table of drifts).
- `test_moving_lid_mass_lbm`: D2Q9 BGK, `16 x 16`, four walls, lid `(0.1, 0)`, 2000 steps: mass drift measured
  3.5e-11 (mass 256) against `assert_roundoff(scale = 256, n_ops = 2000 ops_per_step)`. The tolerance is loose by
  construction (2000 steps); the test exists to show no systematic mass source of the moving-wall term (a sign or
  index error leaks `O(u_lid w)` per step, about 1e-2 per step here).

### P08-C03 tests/verification/lbm/test_transport.py (verification)

Shear viscosity from shear-wave decay (all nine rows by key, `entry.factory` with grid `(N, 1[, 1])`, periodic):
`shear_wave_state(lat, N, A = 1e-3)`, run `t_1 = N^2/32` steps, record `a_1 = |fourier_coefficient(u_1)|`, run
`N^2/8` more, record `a_2`; `nu_meas = ln(a_1/a_2) / (k^2 N^2/8)`, `k = 2 pi / N`; `err = |nu_meas - c_s^2 (tau -
1/2)|`. `assert_convergence_order(hs = 1/N, err, expected = 2, reference_abs = nu, n_ops_hint = t_2(N_max)
ops_per_node)`; the floor is `PLATEAU_FACTOR x C_ROUNDOFF x gamma(n_ops_hint) x nu`, for example 3.1e-9 for D2Q9 BGK
(`n_ops_hint = 2560 x 108`, `nu = 0.1`) and 9.8e-8 for D3Q27 KBC (`2560 x 3456`), against finest errors 1.285e-5
and 1.246e-5 (margins 4100 and 127). Starting at `t_1` skips the non-hydrodynamic
transient of the equilibrium initialisation.

`test_shear_viscosity[entry]` at `tau = 0.8` (`nu = 0.1`), `N = 16, 32, 64, 128` (fast tier for the four D2Q9 rows,
`slow` for the five 3D rows):

| Row | errors (N = 16 .. 128) | local orders |
| --- | --- | --- |
| d2q9 / d3q19 / d3q27 BGK | 8.328e-4, 2.063e-4, 5.144e-5, 1.285e-5 | 2.014, 2.003, 2.001 |
| d2q9 / d3q19 / d3q27 TRT (`Lambda = 3/16`) | 1.821e-4, 4.512e-5, 1.125e-5, 2.812e-6 | 2.013, 2.003, 2.001 |
| d2q9 MRT | 7.283e-4, 1.804e-4, 4.501e-5, 1.125e-5 | 2.013, 2.003, 2.001 |
| d2q9 KBC | 2.071e-4, 5.154e-5, 1.291e-5, 3.262e-6 | 2.006, 1.998, 1.984 |
| d3q27 KBC | 6.487e-4, 1.820e-4, 4.831e-5, 1.246e-5 | 1.833, 1.914, 1.956 (fit 1.90) |

`test_shear_viscosity_low_tau[entry]` (slow) at `tau = 0.55` (`nu = 1/60`), `N = 32, 64, 128` (the `N = 16` level is
pre-asymptotic for TRT, local 4.081): measured locals BGK 2.014, 2.000; TRT 1.939, 2.000; MRT 2.018, 2.000; KBC
D2Q9 2.009, 1.958; KBC D3Q27 1.986, 1.992. Relative errors at `N = 128` are at most `2e-4` of `nu` in both families.
Runtime (loaded): 2.2 to 7.2 s per row at `tau = 0.8` (sum about 38 s for the nine rows, about 10 s for the four D2Q9
rows), up to 24 s per row at `tau = 0.55` (hence slow).

Sound speed in the time domain (`test_sound_speed[entry]`, all nine rows by key): a small-amplitude standing density
wave, equilibrium of `rho = 1 + 1e-6 cos(k i_0)`, `u = 0`, on the grid `(N, 1[, 1])`; record `a_t = Re
fourier_coefficient(rho_t)` for `t = 1 .. 3N` through `integrate` (recorder every step); fit on `t = N .. 3N`
(the first `N` steps let the non-hydrodynamic modes decay) with `acoustic_frequency`; `c(N) = omega / k`.
The check is `assert_convergence_order(1/N, |c(N) - 1/sqrt(3)|, expected = 2, reference_abs = 1/sqrt(3), n_ops_hint
= 3 N_max ops_per_node)`; the Prony relative prediction residual is logged per level as a diagnostic
(`record_property("prony_residual_N", value)` in the test, measured 1.8e-10 to 2.8e-5) and is not asserted
(revision 3, review 2 gap 1: a literal threshold is not a tolerance). Levels and measurements (prototype, loaded):

| Row | tau | levels | errors | locals | fit |
| --- | --- | --- | --- | --- | --- |
| BGK, TRT (`3/16`) | 0.8 | 16 .. 128 | 1.176e-3, 2.868e-4, 7.125e-5, 1.779e-5 | 2.036, 2.009, 2.002 | 2.015 |
| MRT | 0.8 | 16 .. 128 | 9.794e-4, 2.374e-4, 5.890e-5, 1.470e-5 | 2.044, 2.011, 2.003 | 2.019 |
| KBC D2Q9 | 0.8 | 16 .. 128 | 1.709e-4, 4.783e-5, 1.226e-5, 3.085e-6 | 1.838, 1.963, 1.991 | 1.934 |
| KBC D3Q27 | 0.8 | 16 .. 128 | 7.021e-4, 1.674e-4, 4.138e-5, 1.031e-5 | 2.068, 2.017, 2.004 | 2.028 |
| BGK, TRT | 0.55 | 16 .. 128 | 2.447e-3 .. 3.807e-5 | 2.005, 2.001, 2.000 | 2.002 |
| MRT | 0.55 | 16 .. 128 | 1.309e-3 .. 2.005e-5 | 2.023, 2.006, 2.001 | 2.009 |
| KBC D2Q9 | 0.55 | 32 .. 128 | 3.535e-5, 9.311e-6, 2.357e-6 | 1.925, 1.982 | 1.95 |
| KBC D3Q27 | 0.55 | 16 .. 128 | 1.457e-3 .. 2.198e-5 | 2.045, 2.004, 2.001 | 2.016 |

For BGK, TRT and MRT the time-domain values equal the eigenvalues of the linearized step to all printed digits
(`c(128) = 0.57733248` BGK, 0.57733557 MRT; cross-checked in the prototype), so the method is exact where a
linearization exists. KBC D2Q9 at `tau = 0.55` starts at `N = 32` (with `N = 16` the fit is 1.858, inside the slack by
only 0.008). A first time-domain variant (phase slope of a travelling wave) was rejected: it converged at order
1.1 to 1.2 because the initial left-moving component biases the phase fit. Cost (loaded, including the first compile
of each lattice): 3.3 to 21 s per row and `tau`. Fast tier: the four D2Q9 rows at `tau = 0.8` (measured 20.2 s for
BGK including the process's first compile, 4.8 to 6.4 s for the others); the 3D rows and `tau = 0.55` are slow. With
the four D2Q9 shear-viscosity cases (about 10 s) the fast part of the file is estimated at 47 s loaded; step 11
measures it, and the 60 s rule applies (stop and amend, never a level change). The criterion's "sound speed
`1/sqrt(3)`" is this limit; `c_s^2 = 1/3` is also an exact lattice identity (P08-C01, second moment).

### P08-C04 tests/verification/lbm/test_poiseuille.py (verification; key `ginzburg_trt_magic`, rule 1)

Force-driven channel (`poiseuille_setup`, D2Q9 rows by key, `u_max = 0.01`, `H = 4, 8, 16, 32, 64`), steady state by
`steady_state(model, rest equilibrium, params)` (6 Newton iterations; measured fixed-point residual 1.1e-16 to
4.4e-16). Error `e(y) = u_x(y) - u_exact(y)` at the nodes; round-off scale `s_u = q s_fwd` (`|du| <= sum_i |df_i|
|c_i| / rho`, `rho` within 1e-6 of 1), `n_ops = 2 max_row_nnz(J) = 18`.

- `test_magic_value_is_derived`: SymPy, from Ginzburg, Verhaeghe and d'Humieres 2008b eq. 2.31 for the bounce-back
  link distance `delta = 1/2`: `H_eff^2 - H^2 = -4 delta^2 + (16/3) Lambda`; solving `H_eff = H` gives `Lambda* =
  Rational(3, 16)`, which also equals eq. 2.22 `3 delta^2 / 4`. The test computes `Lambda*` and the predicted slip
  `e_pred(Lambda, H) = u_max (16 Lambda / 3 - 1) / H^2` (the uniform shift `g (H_eff^2 - H^2) / (8 nu)` of the
  parabola, with `g = 8 nu u_max / H^2`) itself and never reads the registry value.
- `test_trt_magic_exact[tau]`, `tau in (0.55, 0.6, 0.8, 1.0, 2.0)`, the TRT row with `magic = Lambda*`:
  `assert_roundoff(max |e|, scale = s_u, n_ops = 18)` at every `H`. Measured `max |e|` 1.3e-16 (`tau = 2`, `H = 8`)
  to 2.6e-13 (`tau = 0.6`, `H = 64`), `s_fwd` 36.6 to 5.64e4, worst ratio 5e-5.
- `test_slip_law[tau, Lambda]`, `(tau, Lambda) in ((0.8, 1/4), (0.6, 1/4), (0.8, 0.09), (0.55, 0.0025), (1.5,
  1.0))` (the last three are `(tau - 1/2)^2`, the BGK value): `assert_roundoff(max |e - e_pred|, scale = s_fwd, n_ops
  = 18)` and the uniformity `max e - min e` under the same bound. Measured `|e - e_pred|` 1.6e-16 to 5.1e-13 against
  9.8e-13 to 1.1e-9 (worst ratio 3.8e-4); `e_pred` 5.2083e-5 (`Lambda = 1/4`, `H = 8`) down to 8.1380e-7 (`H = 64`).
  Negative control in the same test: for `Lambda = 1/4` the magic-exactness assertion raises `ToleranceError`
  (`8.1e-7` against at most `1.1e-9`).
- `test_bgk_order_two[tau]`, `tau in (0.6, 0.8, 1.0, 1.5)`, the BGK row: `assert_convergence_order(1/H, max |e|,
  expected = 2, reference_abs = u_max, n_ops_hint = 18)`. Measured `max |e|` = `e_pred` with `Lambda = (tau -
  1/2)^2` (for example 8.125e-5, 2.031e-5, 5.078e-6, 1.270e-6 at `tau = 0.8`), local orders 2.000 to 3 decimals.
  `tau = 1/2 + sqrt(3)/4 = 0.933` (BGK at the magic value) is excluded by the level choice.
- Level `H = 4` (revision 2, review 1 gap 5; measured): TRT magic `max |e|` 6.9e-17 to 1.5e-15 against tolerances
  3.8e-12 to 3.7e-11 (`s_fwd` 21 to 205); BGK `max |e|` = `e_pred` to 1.1e-15 (5.9167e-4 at `tau = 0.6`, 3.2500e-4
  at `tau = 0.8`), and the BGK locals over `H = 4, 8, 16, 32` are 2.000, 2.000, 2.000 (the error is exactly
  `e_pred`, so `H = 4` is asymptotic). Fast tier: `H = 4, 8, 16` for every test (three levels, `MIN_LEVELS = 3`
  for the order fit); `slow` parametrizations add `H = 32, 64` (assertions unchanged). Runtime (loaded, jitted
  step, dense `jacfwd`, `lstsq`, `pinv`): 8.4 to 28 s per family of the four levels `H = 4 .. 32` (p4e prototype,
  14 families in the file); the fast levels exclude the dominant `H = 32`. If step 10 measures the fast part above
  60 s, the conductor marks whole tests `slow` (first `test_slip_law`, then `test_bgk_order_two`), never fewer
  levels, and records it in the amendments file.

### P08-C05 tests/unit/lbm/test_boundaries.py (unit)

- `test_zou_he_imposes_moments[lattice][axis][side][kind]` (`kind in ("velocity", "pressure")`; 8 cases for D2Q9,
  12 each for D3Q19 and D3Q27, 32 in total): 50 boundary nodes with populations `w (1 + 0.1 N(0,1))`
  (`rng(2)`), target velocity `(0.05, -0.03[, 0.02])` or density `1.02`. After `apply`, per node
  `assert_roundoff(|sum f - rho_target|, scale = sum_i |f_i|, n_ops = 4 q)` and per component `assert_roundoff(|sum
  f c_a - rho u_a|, scale = sum_i |f_i| |c_{ia}| + |rho u_a|, n_ops = 4 q)`, where `rho` is the boundary's own density
  (velocity kind) or the target (pressure kind, which also has `u_t = 0`). Measured worst defect over all cases and
  moments: 2.2e-16 (D2Q9), 4.4e-16 (D3Q19), 8.9e-16 (D3Q27).
- `test_zou_he_changes_only_incoming[...]`: populations outside `incoming(lat)` are bitwise unchanged.
- `test_zou_he_d2q9_closed_form`: on D2Q9 the generic rule equals the Zou and He 1997 closed form for a west
  velocity inlet, `f_(1,0) = f_(-1,0) + (2/3) rho u_x`, `f_(1,+-1) = f_(-1,-+1) -+ (1/2)(f_(0,1) - f_(0,-1)) + (1/6)
  rho u_x +- (1/2) rho u_y` (written in velocity labels), at round-off (`scale = sum |f|`, `n_ops = 4 q`).
- `test_bounce_back_wall_velocity`: the moving-wall term `2 w_i rho_wall (c_i . u_w) / c_s^2` on a uniform state,
  bitwise against the formula; a normal wall velocity raises `ValueError`.
- `test_guo_forcing_order_two[entry][tau]` (D2Q9 BGK, TRT, MRT rows by key; `tau in (0.6, 0.8)`): Kolmogorov flow
  (`kolmogorov_setup`, `u_max = 0.01`, periodic, no wall, so only the forcing is tested), `steady_state` (3 Newton
  iterations; residual 1.7e-16 to 4.4e-16), `err = max |u_1 - u_max sin(k i_0)|` with the Guo-shifted velocity,
  `assert_convergence_order(1/N, err, expected = 2, reference_abs = u_max, n_ops_hint = 18)`, `N = 16, 32, 64, 128`
  (slow; the fast tier runs `N = 16, 32, 64`, locals as below). Measured (Newton):

  | Row | tau | errors (N = 16 .. 128) | local orders |
  | --- | --- | --- | --- |
  | BGK | 0.6 | 2.4574e-4, 6.1623e-5, 1.5417e-5, 3.8551e-6 | 1.996, 1.999, 2.000 |
  | BGK | 0.8 | 1.6350e-4, 4.1061e-5, 1.0277e-5, 2.5700e-6 | 1.993, 1.998, 2.000 |
  | TRT | 0.6, 0.8 | 6.3258e-5, 1.6002e-5, 4.0121e-6, 1.0037e-6 | 1.983, 1.996, 1.999 |
  | MRT | 0.6 | 2.2176e-4, 5.5628e-5, 1.3919e-5, 3.4804e-6 | 1.995, 1.999, 2.000 |
  | MRT | 0.8 | 1.5322e-4, 3.8491e-5, 9.6345e-6, 2.4093e-6 | 1.993, 1.998, 2.000 |

  A force without the Guo half-step shift and prefactor (naive `w_i c_i . F / c_s^2` source) was also order 2 on
  this steady divergence-free flow (2.714e-4 .. 4.257e-6, locals 1.996, 1.999, 2.000 at `tau = 0.6`), so Kolmogorov
  flow does not discriminate Guo from the naive source; the discriminating checks are the exact momentum change `F`
  (P08-C02 `test_forced_collision_momentum_lbm`) and the TRT force-driven Poiseuille exactness of P08-C04, which uses
  the Guo split of section 3.3 (measured exact to 2.6e-13; open question Q5 on a stronger discriminator).
- Runtime: the Newton Kolmogorov solves took 10 to 25 s per family of four levels (loaded); `N = 128` (1152
  unknowns) dominates, hence its slow marking.

### P08-C06 tests/invariants/test_galilean.py -k lbm (invariants; shared file, appended)

Every new function name contains `lbm`; `test_galilean_incompressible*` and `test_galilean_rows_selected` are
untouched (that selection is `equations="ins2d"`, which excludes the LBM rows).

Law: a shear wave `u_1 = A sin(k x_0)` advected by a uniform `U` along `x_0` is an exact Navier-Stokes solution
whose boosted evolution is the unboosted one shifted by `U t`. On the standard lattices the equilibrium's third
moment misses `rho u u u` (P08-C01), which adds `O(U^2 A)` to the viscous stress (Qian and Orszag 1993); with all
velocities scaled together (`A = lambda / 4`, `U = lambda`) the defect is `O(lambda^3)`.

- `test_galilean_lbm[entry]` (BGK rows of all three lattices and both KBC rows, selected by key; `N = 32`, grid
  `(32, 1[, 1])`, `tau = 0.8`, `T = N^2/8 = 128` steps): `a_0 = fourier_coefficient(u_1)` after `T` steps from
  `shear_wave_state(lat, N, A)`, `a_U` the same from the boosted state, multiplied by `exp(i k U T)`; `d(lambda) = |a_U
  - a_0|`; `lambda = 0.08, 0.04, 0.02, 0.01`; `assert_convergence_order(lambda, d, expected = 3, reference_abs = |a_0|
  at lambda = 0.01 (1.52e-3), n_ops_hint = T N ops_per_node)`. Measured:

  | Row | d (lambda = 0.08 .. 0.01) | local orders | fit |
  | --- | --- | --- | --- |
  | BGK D2Q9, D3Q19, D3Q27 | 1.169e-4, 1.455e-5, 1.818e-6, 2.272e-7 | 3.005, 3.001, 3.000 | 3.00 |
  | KBC D2Q9 | 1.1678e-4, 1.4207e-5, 1.6890e-6, 2.1168e-7 | 3.039, 3.072, 2.996 | 3.040 |
  | KBC D3Q27 | 1.1694e-4, 1.4447e-5, 1.7431e-6, 1.9300e-7 | 3.017, 3.051, 3.175 | 3.078 |

- `test_galilean_transverse_lbm` (D2Q9 BGK): the boost along the wave's own velocity (`U` along `x_1`, normal to
  `k`) leaves the mode unchanged: `assert_roundoff(d, scale = |a_0|, n_ops = T N ops_per_node)`, measured `d` at most
  1.1e-16 for all four `lambda`.
- `test_galilean_trt_quadratic_lbm` (negative control and recorded finding): the D2Q9 TRT row (`Lambda = 3/16`, `tau^-
  = 1.125`) has an extra `O(lambda^2)` defect, `d` = 1.314e-4, 2.108e-5, 4.237e-6, 9.841e-7 (locals 2.640, 2.315,
  2.106, fit 2.350); `pytest.raises(ToleranceError)` around the order-3 assertion. Prototype sweep (N = 32 and 64):
  the quadratic part vanishes when `tau^- = tau^+` (`Lambda = (tau - 1/2)^2 = 0.09`: locals 3.005, 3.001, 3.000) and
  grows with `|tau^- - tau^+|` (`Lambda = 1/12`: 3.002, 2.989, 2.954; `1/6`: 2.741, 2.423, 2.160; `1/4`: 2.403,
  2.148, 2.042); MRT with `s_q != 1/tau` shows the same (2.999, 2.978, 2.913; with `s_q = 1/tau`: 3.005, 3.001,
  3.000). TRT and MRT rows therefore do not claim the `O(u^3)` scaling; the criterion is gated on BGK and KBC.

### P08-C07 tests/unit/lbm/test_kbc_stability.py (unit)

Double periodic shear layer (`double_shear_layer_state`, `u0 = 0.04`, `kappa = 80`, `delta = 0.05`) on `64 x 64`,
`Re = u0 N / nu = 3e4` (`nu = 8.53e-5`, `tau = 0.500256`), run for two convective times `2 N / u0 = 3200` steps
through `integrate` with 16 snapshots of 200 steps and a recorder of `max |u|`, `min rho`, `min f` and the total mass.
D2Q9 BGK and KBC rows by key (`entry.factory(shape = (64, 64), tau = 0.500256)`).

- `test_bgk_diverges`: per snapshot `k` the 0/1 divergence indicator `D_k = 1` if any recorded value of the
  snapshot is non-finite or `max |u| > 10 u0`, else 0, computed in NumPy from the recorded arrays (`numpy.isfinite`
  first, so no non-finite value reaches a tolerance helper); asserted `assert_positive([max_k D_k - 0.5], scale = 1)`
  (a finite sign condition: 0.5 when BGK diverged, -0.5 otherwise). Measured: `D_k = 1` from the snapshot at step
  1200 on (`max |u| = 1.8e3`, `min rho = -1.3e37`; later snapshots overflow to non-finite values). The first index
  with `D_k = 1` is logged.
- `test_kbc_stays_bounded`: with `m_k = max |u|` at snapshot `k`, `assert_positive([2 u0 - m_k for every k], scale =
  u0)`, which also fails on any non-finite entry, as wanted here (measured
  `max_k m_k = 0.0691 = 1.73 u0`), `assert_positive([min_k min f], scale = max f(0))` (measured `min f = 0.0214`
  at the end), and mass `assert_roundoff(|m(T) - m(0)|, scale = m(0) = 4096, n_ops = 3200 ops_per_step)` (measured
  0.0).
- `test_bgk_stable_at_lower_re` (control: the configuration is not pathological for BGK): same run at `Re = 1e4`
  stays finite with `max |u|` at most `2 u0` (measured 0.0684).
- Wider measured map (not gated): `N = 64`, `Re = 1e5`: BGK diverges by step 1000, KBC bounded (`max |u|` 0.0696);
  `N = 128`, `Re = 3e4` and `1e5`: BGK diverges by steps 2400 and 1800, KBC bounded (0.0755, 0.0770); MRT with the
  default rates also stays bounded in all four, and TRT with `Lambda = 3/16` diverges in all of them and already at
  `Re = 1e4` (its `tau^-` exceeds 200 when `tau -> 1/2`). Runtime (loaded): KBC 8.2 s, BGK 2.0 s for `N = 64`.

### P08-C08 tests/validation/lbm/test_cavity.py (validation, slow; key `ghia1982`, rule 2)

Lid-driven cavity (`cavity_setup`, D2Q9 TRT row by key with `magic = 3/16`, the model of the Mach-gap test below, `u_lid = 0.1`, Ma 0.17), compared with Ghia, Ghia and Shin
1982 Tables I and II through `reference("ghia1982.re100_u")` and the three other leaves (CSV columns `y, u` and `x,
v`, sha256 in the registry). The four `reference()` calls come first, so while the leaves are UNVERIFIED the test
fails in milliseconds with `UnverifiedReference` and P08-C08 is reference-blocked (section 16).

- Levels: Re 100 at `n = 32, 64, 128`; Re 1000 at `n = 64, 128` (Re 1000 at `n = 32` has `tau = 0.5096`, where the
  measured TRT run diverged; at the C08 levels `tau >= 0.5192`, and the fixed-`Lambda` TRT row was measured stable down
  to `tau = 0.5048`, `tau^- = 39.6`).
- Steady rule (the Phase 05 P05-C07 definition, in lid units): `res = max |u^{m+1} - u^m| / u_lid x n / u_lid`
  (velocity change per lid time unit, `n / u_lid` steps per unit), `STEADY_TOL = 1e-8`; the test runs fixed step
  counts pre-registered by step S (section 15) so that the measured `res <= 0.5 STEADY_TOL`, and asserts
  `assert_roundoff(max(res - STEADY_TOL, 0), scale = 1, n_ops = ops_per_step)` (zero when below the threshold).
  Measured so far: Re 100 (TRT) `res` 2.5e-8, 5.7e-9, 4.3e-9 at `n = 32, 64, 128` after `T` = 60, 60, 57 (19200,
  38400, 72960 steps; 14 s, 68 s, 472 s loaded); Re 1000 at `n = 64`: MRT 4.7e-9 after `T = 189` (120960 steps,
  213 s), BGK 5.0e-9 after `T = 196` (198 s). Re 100 at `n = 32` did not reach `0.5 STEADY_TOL` by `T = 60` with
  TRT; step S measures the TRT row (`magic = 3/16`) at every C08 level, Re 100 `n = 32` included, and fixes the counts
  with the Phase 05 S2 failure rule (more steps up to twice the budget, else an amendment). Fixed-`Lambda` TRT at
  `n = 64`, `u_lid = 0.1` measured: Re 100 `res` 4.6e-9 after 39040 steps, Re 1000 4.6e-9 after 114560 steps.
- Centerlines: `u(0.5, y)` is the mean of node columns `n/2 - 1` and `n/2` (the centre line lies between nodes),
  `v(x, 0.5)` likewise; values in lid units at the node positions `(j + 1/2)/n`, linearly interpolated to Ghia's
  tabulated coordinates (the walls, `u = 0` and `u = 1`, are the end points of the interpolation).
- Band (decision D2 of Phase 05, frozen; ASME V&V 20 without input uncertainty): per point `b_i = sqrt(u_num,i^2 +
  u_ref,i^2)` with `u_ref,i` the Ghia half-digit term (`botella_peyret1998` stays UNVERIFIED) and `u_num,i` the GCI
  of the finest level (Roache 1994: three levels for Re 100, `F_s = 1.25`, observed `p` clipped to `[1, 2]`; two
  levels for Re 1000, `F_s = 3`, `p = 2`). `assert_within_band(value, ref, band = b_i, label, band_kind =
  "proposed")`. Nothing else enters the band.
- Mach (compressibility) gap: a separate slow test function, `test_cavity_mach_gap[re]` (`re in (100, 1000)`), with
  no `reference()` call, so it runs now, independently of `ghia1982`; nothing it measures enters the band
  (docs/decisions/references.md, standing rule "benchmark-defined references", P04-C10 (b) pattern). Revision 3
  (review 2 gap 2): a reference-free self-comparison at fixed steady-state lattice parameters. TRT and MRT steady
  solutions depend on the relaxation rates only through `Lambda` (Ginzburg et al. 2008a), so the run uses the D2Q9
  TRT row with `magic = 3/16` for every `tau` (in the MRT basis: all even rates `1/tau`, odd rates `s_q` from
  `(tau - 1/2)(1/s_q - 1/2) = 3/16`; with the MRT row's fixed `s_e = 1.19`, `s_eps = 1.4` the self-comparison does
  not isolate the Mach term, measured below). At `n = 64`, `u_lid = 0.1, 0.05, 0.025` (same Re, so `tau = 3 u_lid n /
  Re + 1/2`), steady by the P08-C08 rule, centrelines `f(u_lid)` of both lines concatenated in lid units; `d_1 =
  max |f(0.1) - f(0.05)|`, `d_2 = max |f(0.05) - f(0.025)|`; assert `assert_positive([d_1/d_2 - 3, 5 - d_1/d_2],
  scale = 4)` (pure `Ma^2` gives 4); log `g = (4/3) d_1` (the measured `Ma^2` term at `u_lid = 0.1`) and the
  pointwise ratios `|f_i(0.1) - f_i(0.05)| / |f_i(0.05) - f_i(0.025)|` at the points where the denominator exceeds
  `PLATEAU_FACTOR * roundoff_atol(ops_per_step, 1, float64)` (both from `cfdlab.testing.tolerances`), as metrics
  records, not asserted.
  Measured (prototype, loaded), Re 100: steady after `T` = 61, 65, 68 (39040, 83200, 174080 steps; 61, 137, 286 s),
  `d_1` = 8.462e-4, `d_2` = 2.112e-4, ratio 4.007, `g` = 1.128e-3; pointwise ratios median 3.997, 5 to 95 percent
  3.95 to 4.03, extremes 2.83 and 4.23 (near zero crossings, hence logged only). With the MRT row's fixed even rates
  the same study gave ratio 2.71 (pointwise 0.16 to 266), and revision 2's Ghia-based proxy 2.63: the `tau`-dependent
  wall error then moves with `u_lid`. Re 1000 (stable at every lid speed although `tau^-` = 10.3, 20.0, 39.6): steady after `T` = 179, 175, 175
  (114560, 224000, 448000 steps; 177, 352, 718 s), `d_1` = 6.142e-4, `d_2` = 1.536e-4, ratio 3.999, `g` = 8.19e-4;
  pointwise median 4.000, 5 to 95 percent 3.98 to 4.02, extremes 3.42 and 4.84. Pre-registered fallback: if the fixed-`Lambda` runs are
  unstable at Re 1000, the test measures the gap at Re 100 (three lid speeds) plus Re 1000 at `n = 128`; if a ratio
  still falls outside [3, 5], that is recorded as an amendment with measurements, never a wider band.
- Runtime estimate (slow tier): the Ghia comparison, Re 100 about 9.5 minutes (measured with TRT) and Re 1000 about
  30 minutes at `n = 128` (8 times the measured `n = 64` cost; measured by step S under the S2 failure rule), runs
  only after the four leaves are VERIFIED, since `reference()` fails first. `test_cavity_mach_gap` runs now: measured
  8.1 minutes (Re 100) and 20.8 minutes (Re 1000) loaded; step S records its step counts with the others.
- A fast companion in tests/unit/lbm/test_cases.py (`test_cavity_setup_runs`, `n = 16`, 2000 steps, BGK): finite,
  mass drift at round-off (measured 3.5e-11 against `scale = 256`), lid term sign (`u_x > 0` at the top row), so the
  cavity code path is exercised while P08-C08 is blocked.

## 9. Unit tests without a gate criterion (fast tier, coverage, hierarchy)

Each file has `test_invalid_config_raises[rule]` (section 2.2 table), `test_int_config_accepted`, jit/eager
agreement, float32 in stays float32, `vmap` over a leading batch axis where the function is pointwise, and
`eqx.debug.assert_max_traces(max_traces=1)` on a repeated call.

- tests/unit/lbm/test_forcing.py: `guo_source` zeroth moment 0 and first moment `F` at round-off (`scale = sum_i
  |S_i|` and `sum_i |S_i| |c_ia|`, `n_ops = 4 q`; follows from the isotropy of P08-C01, magnitudes recorded by the
  step); `force_field` shapes and its ValueError; `check_grads` order 1 (fwd, rev).
- tests/unit/lbm/test_collision_unit.py: TRT with `magic = (tau - 1/2)^2` equals BGK, MRT with every rate `1/tau`
  equals BGK, KBC at `equilibrium(rho, u)` returns it unchanged at round-off (`scale = max |f|`; `gamma` is not
  asserted there: the round-off residual `f - e` makes `<dh|dh>` positive and `gamma` arbitrary, measured 1.6 at
  `equilibrium(1, 0)` by contract review 1), `kbc_gamma(ds, dh = zeros, e, beta)` equals 2.0 exactly (the constructed state with
  `<dh|dh> == 0` exactly, the `jnp.where` branch), `kbc_gamma` against a NumPy transcription on random
  non-equilibrium states, each at round-off (`scale = max |f|`, `n_ops =
  ops_per_node`); MRT `M M^T` diagonal in exact integers and `M` invertible; KBC basis rank `q` (measured: full rank
  9 and 27); viscosity and `tau_minus` formulas; `check_grads` order 1 for every collision at a non-equilibrium
  state.
- tests/unit/lbm/test_streaming_unit.py: `stream` against an explicit NumPy loop on a `(5, 4)` grid; dtype kept.
- tests/unit/lbm/test_boundaries_unit.py: masks of each side and lattice (incoming sets by velocity), `ValueError`
  rules, `HalfwayBounceBack` at rest equals `f*_{opposite}` on the layer bitwise, `check_grads` of `apply`.
- tests/unit/lbm/test_models.py: forward Euler with `dt = 1` on `explicit_rhs` reproduces `lattice_step` at
  round-off; `LatticeBoltzmannStep` raises for `dt = 0.5` and for a non-LB model; `conserved_totals` lengths (`d +
  1` periodic, 1 walled, 0 with Zou-He); `symmetry_actions` empty for walled or non-cubic grids; and, for all nine
  rows by key (section 4.1 fallback holder), `CATALOG["translation"]` and `CATALOG["rotation_reflection"]` on the
  smoke cases. Before step 8 the base class is tested through a test-local final subclass provided by the fixture
  `lb_model` in tests/unit/lbm/conftest.py (the Phase 07 `operator_model` precedent: pytest runs with
  `--import-mode=importlib`, so sibling helper modules are not importable).
- tests/unit/lbm/test_analysis.py: `steady_state` on the D2Q9 TRT magic channel with `H = 4` returns a fixed point
  (`max |G(f) - f|` at round-off, `scale = max |f|`, `n_ops = ops_per_step`), conserves the initial mass, has
  `forward_scale > 0`, and one further `lattice_step` moves it by at most the same bound; the bordered system has
  full column rank; `acoustic_frequency` recovers `omega` of a synthetic `exp(-0.01 t) cos(0.3 t + 0.2)` series at
  round-off (`scale = 0.3`, `n_ops = n_t`); `fourier_coefficient` of `sin` is `-i`.
- tests/unit/lbm/test_cases.py: smoke states finite with the stated totals (mass 256 / 216, nonzero momenta);
  `shear_wave_state`, `poiseuille_setup`, `kolmogorov_setup`, `double_shear_layer_state`, `cavity_setup` shapes and
  exact profiles; `test_cavity_setup_runs` (P08-C08 section).
- tests/unit/registry/test_lbm_rows.py: nine `family = "lbm"` rows, keys, metadata identity, claims, AD modes,
  `refine is None`; counts only `family = "lbm"`.
- tests/ad/test_lbm_ad.py: section 6.
- tests/unit/core/test_class_hierarchy.py: unchanged; it walks the new abstract and final classes (the row classes
  are registered exactly once).

## 10. Prototype measurements (design evidence)

Prototypes ran in the worktree's `.scratch/` (deleted before this commit) with the pinned stack (jax 0.12.0.1,
NumPy 2.5.5, SymPy 1.14.0, SciPy 1.18.1, x64), on a machine loaded by other agents (12 to 27 other Python
processes), so runtimes are orders of magnitude only. The prototype library used exactly the formulas of section 3
(velocity ordering, equilibrium, Guo moments, BGK/TRT/MRT/KBC, roll streaming, mask bounce-back, generic Zou-He);
registry-level numbers came from prototype row classes run through the repository's `CATALOG`, `run_case` and
`integrate`. Findings that fixed the design:

1. Lattices: weights sum to 1 and isotropy holds to order 5 exactly (Fraction) on all three lattices; order 6
   fails (2, 93, 3 tuples). Equilibrium moments 0 to 2 exact at round-off; the third moment equals the isotropic part
   to 8.3e-17 and misses `rho u u u` (max 1.36e-2 on the test data).
2. Collisions conserve node mass (2.2e-16 to 6.7e-16) and momentum (2.8e-17 to 8.3e-17) on every pair; with Guo
   forcing the momentum changes by `F` to 8.1e-17; streaming and streaming with bounce-back are permutations.
3. Viscosity from shear-wave decay converges at order 2.00 for every row at `tau = 0.8` (KBC D3Q27 fit 1.90);
   relative error at `N = 128` at most 1.3e-4 (`tau = 0.8`) and 2.0e-4 (`tau = 0.55`). Sound speed converges to
   `1/sqrt(3)` at order 2 (`c(128) = 0.57733248`).
4. TRT `Lambda = 3/16` bounce-back Poiseuille: exact to 1.3e-16 .. 2.6e-13 for `tau` from 0.55 to 2 and `H` up to 64;
   every other `Lambda` gives the derived uniform slip `u_max (16 Lambda / 3 - 1) / H^2` to at most 5.1e-13; BGK
   order 2.000. Time marching to this accuracy took more than 1.2 million steps at `H = 16`, so steady states are
   Newton solves (`steady_state`), 3 iterations to round-off.
5. Zou-He imposes the target moments to 2.2e-16 / 4.4e-16 / 8.9e-16 (D2Q9 / D3Q19 / D3Q27). Guo-forced Kolmogorov
   flow converges at order 2 for BGK, TRT and MRT; so does the naive source on that flow (not a discriminator).
6. Galilean defect: `O(u^3)` for BGK (3.005, 3.001, 3.000 on all lattices) and KBC (fits 3.040, 3.078); TRT and MRT
   with `tau^- != tau^+` add an `O(u^2)` part (TRT `Lambda = 3/16` fit 2.350). A boost normal to `k` is exact for
   BGK (1.1e-16).
7. Double shear layer: BGK diverges at `N = 64`, `Re = 3e4` by step 1200 and at `Re = 1e5` by step 1000; KBC stays
   bounded (`max |u| <= 1.73 u0`, `min f = 0.021`) through 3200 steps; MRT also bounded; TRT diverges.
8. Generated invariants: 27 cases, 17.6 s loaded (largest 4.0 s, first compile); drifts and defects of section 4.1.
9. AD: Taylor slopes 1 and 2 on all nine rows; KBC needs `h0 = 1e-5`; checkpointed gradients equal to plain ones
   within 6.8e-20 (`max |g|` about 5e-5 to 2.4e-4).
10. Cavity: Re 100 TRT converges to `res` 4.3e-9 at `n = 128` (73k steps, 472 s); Re 1000 at `n = 64` MRT and BGK
    reach 4.7e-9 and 5.0e-9 after about 121k to 125k steps; Re 1000 at `n = 32` diverged (TRT). Centreline extrema
    at Re 1000, `n = 64`: `min u` -0.3641 (MRT) / -0.3618 (BGK), `min v` -0.4905 / -0.4870 (not compared with any
    reference).
11. Revision 2 (review 1): time-domain sound speed (Prony on a standing wave) equals the linearized-step eigenvalues
    for BGK, TRT and MRT and gives order 1.93 to 2.03 for KBC; a travelling-wave phase fit was order 1.1 to 1.2
    (rejected); the smoke reduction `8 x 8`, `4^3`, 1 step costs 0.70 of the current smoke in the same session; the
    Poiseuille level `H = 4` is exact (TRT magic, 1.5e-15) and asymptotic (BGK); Mach ratio (reference-free) 2.63 at Re
    100, `n = 64`; MRT stable at Re 1000, `n = 64`, `u_lid = 0.05`.
12. Revision 3 (review 2): with fixed `Lambda = 3/16` (TRT row) the reference-free Mach self-comparison at `n = 64`
    gives ratios 4.007 (Re 100) and 3.999 (Re 1000), stable down to `tau = 0.5048`; with the MRT row's fixed even rates
    it gives 2.71.

## 11. Reference keys

| Key | Criterion | Status now | Route | Plan |
| --- | --- | --- | --- | --- |
| `ginzburg_trt_magic` | P08-C04 | UNVERIFIED (seed; source "Ginzburg et al. (TRT boundary accuracy papers)", locator "magic parameter for exact Poiseuille") | rule 1 (derivable): `Lambda* = 3 delta^2 / 4` at the bounce-back link distance `delta = 1/2` | provenance-auditor, step P |
| `ghia1982` (split: `re100_u`, `re100_v`, `re1000_u`, `re1000_v`, Phase 05) | P08-C08 | UNVERIFIED (Phase 05 rule-2 outcome, BLOCKERS.md P05-C07) | rule 2 (tabulated) | step P re-tries once; otherwise reference block |

Step P records for `ginzburg_trt_magic`: `status = "VERIFIED"`, `method = "derived"`; `source` = Ginzburg, Verhaeghe
and d'Humieres 2008b, "Study of Simple Hydrodynamic Solutions with the Two-Relaxation-Times Lattice Boltzmann
Scheme", Commun. Comput. Phys. 3 (2008) 519-581, doi:10.4208/cicp.2008.v3.p519 (with the companion 2008a,
doi:10.4208/cicp.2008.v3.p427, for the TRT parametrization); `locator` = 2008b section 2.4 (Poiseuille flow),
eqs. 2.21 and 2.22 (`Lambda_eo = 3 q^2 / 4` for links normal to the wall, "For the bounce-back, these solutions
apply with q = 1/2") and eq. 2.31 (`H_eff^2 - H^2 = -4 q^2 + (16/3) Lambda_eo` for the linear schemes with `q = r_q`),
eq. 2.2 for `Lambda^{+/-} = -(1/2 + 1/lambda^{+/-})`; `quote` = the SymPy derivation of P08-C04
(`solve(-4 (1/2)^2 + (16/3) L, L) = [3/16]`, `3 (1/2)^2 / 4 = 3/16`, and the uniform slip `u_max (16 L/3 - 1)/H^2`)
as text, plus the quoted sentence above; `value = 0.1875`; `band = nan`; `units = ""`; `band_kind = "published"`
(unused: the test reads nothing from the entry). Sources read for this contract (2026-11-24): the open PDFs of
2008b (pages 529 to 532, eqs. 2.13 to 2.33 and Table 5 caption) and 2008a served by the publisher's article pages
(`https://www.global-sci.com/cicp/article/view/5526` and `/5523`, galley downloads without login); eq. 2.31 with
`q = 1/2` gives `H_eff = H` exactly at `Lambda = 3/16`, which the prototype reproduced to 2.6e-13.

`ghia1982`: no open primary copy was found by the Phase 05 auditor (ScienceDirect 403, Elsevier API key needed,
OpenAlex closed, CiteSeerX 404, DTIC 403). Step P tries once more the routes not listed there (the authors'
institutional pages, an arXiv or NASA NTRS copy); if none is readable, the leaves stay UNVERIFIED, BLOCKERS.md gets
a P08-C08 entry and the conductor runs `gate.py --block 08 P08-C08 --reason ... --kind reference`. The test is
written and must collect; it fails at `reference()` while blocked.

Seed-test bookkeeping in the step P commit (tests/harness/test_provenance.py): `VERIFIED_KEYS` gains
`"ginzburg_trt_magic": "derived"`; `ADDED_KEYS` and `SPLIT_KEYS` are unchanged (no split, the ghia1982 split exists).
Step P runs serially with any other phase's step P and runs `uv run pytest tests/harness/test_provenance.py -q` and
`uv run python scripts/guard_tests.py` before committing.

No other key: every other expected value is derived inside its test (exact moments, `c_s^2 (tau - 1/2)`,
`1/sqrt(3)`, analytic Poiseuille and Kolmogorov profiles, the slip law, the scaling exponent 3).

## 12. Algorithm references (DOIs checked 2026-11-24)

Each DOI returned `responseCode 1` from `https://doi.org/api/handles/<doi>`, and its Crossref record shows the
cited title and authors:

- Bhatnagar, Gross and Krook 1954 (BGK): doi:10.1103/PhysRev.94.511; Qian, d'Humieres and Lallemand 1992 (DnQm
  lattices): doi:10.1209/0295-5075/17/6/001; Qian and Orszag 1993 (nonlinear deviation, Galilean defect):
  doi:10.1209/0295-5075/21/3/001; Shan, Yuan and Chen 2006 (Hermite expansion, lattice isotropy):
  doi:10.1017/S0022112005008153.
- Kruger, Kusumaatmaja, Kuzmin, Shardt et al. 2017, The Lattice Boltzmann Method (textbook): doi:10.1007/978-3-319-44649-3.
- Ginzburg, Verhaeghe and d'Humieres 2008a (TRT parametrization): doi:10.4208/cicp.2008.v3.p427; 2008b (simple
  hydrodynamic solutions, magic parameter): doi:10.4208/cicp.2008.v3.p519; Ginzburg and d'Humieres 2003
  (multireflection, bounce-back analysis): doi:10.1103/PhysRevE.68.066614.
- Lallemand and Luo 2000 (D2Q9 MRT, dispersion and Galilean invariance): doi:10.1103/PhysRevE.61.6546;
  d'Humieres et al. 2002 (3D MRT, background for the `# PHASE2:` tag): doi:10.1098/rsta.2001.0955; Dellar 2001
  (bulk and shear viscosities): doi:10.1103/PhysRevE.64.031203.
- Karlin, Bosch and Chikatamarla 2014 (KBC): doi:10.1103/PhysRevE.90.031302; Bosch, Chikatamarla and Karlin 2015
  (entropic multi-relaxation models): doi:10.1103/PhysRevE.92.043309; Dorschner, Frapolli, Chikatamarla and Karlin
  2016 (the KBC formulas as used here, eqs. 5 and 7 to 10; read in its arXiv version 1608.06915):
  doi:10.1103/PhysRevE.94.053311.
- Ladd 1994 (halfway bounce-back, moving walls): doi:10.1017/S0022112094001771; He, Zou, Luo and Dembo 1997
  (bounce-back slip analysis): doi:10.1007/BF02181482; Zou and He 1997 (pressure and velocity boundaries):
  doi:10.1063/1.869307; Hecht and Harting 2010 (3D on-site velocity boundaries): doi:10.1088/1742-5468/2010/01/P01018.
- Guo, Zheng and Shi 2002 (forcing): doi:10.1103/PhysRevE.65.046308.
- Minion and Brown 1997 (double shear layer): doi:10.1006/jcph.1997.5843; Ghia, Ghia and Shin 1982 (cavity):
  doi:10.1016/0021-9991(82)90058-4; Roache 1994 (GCI): doi:10.1115/1.2910291; Higham 2002 (round-off):
  doi:10.1137/1.9780898718027.

Read for this contract: Ginzburg et al. 2008b pages 529 to 532 (open PDF); Dorschner et al. 2016 arXiv 1608.06915
section II.A (eqs. 1 to 10). Not read (closed access; the formulas used are restated in the read sources): Karlin
et al. 2014, Bosch et al. 2015, Zou and He 1997, Guo et al. 2002, Lallemand and Luo 2000. The Zou-He rule is
specified by its moment constraints and verified by P08-C05 rather than copied; the MRT basis is checked for
orthogonality; the Guo source is checked by its moments. GPL: no code of any LB package (Palabos, OpenLB, waLBerla,
lettuce, XLB or others) was read or copied; no external oracle is used (`gpl_oracles = ()`).

## 13. Interface proposals and dependencies

Core interfaces: none. Fits as they are: the row classes implement `AbstractModel` through
`AbstractLatticeBoltzmannModel`; `LatticeBoltzmannStep` implements `AbstractTimeStepper`; `SymmetricModel` is
satisfied structurally. New abstract classes live in the package: `AbstractCollision`, `AbstractLatticeBoundary`,
`AbstractLatticeBoltzmannModel`. The LB boundaries are not `AbstractBoundaryCondition`s: they act on populations
after streaming, neither as ghost padding nor as weak residuals, and the core `kind` literal has no member for them;
forcing them into it would make both abstract methods raise. Dependencies: none added.

## 14. Merge coordination

| Shared file | Phase 08 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | one appended line `*LBM_ROWS,` in `ALL` and `from cfdlab.lbm.cases import LBM_ROWS` at its sorted position (step 8) | multi-writer, append-only (docs/decisions/interfaces.md ruling); keys `lbm.*` are disjoint from every other family; the conductor merges serially and runs the fast tier after each merge |
| tests/invariants/test_conservation.py | appended `*_lbm*` functions (step 9) | shared with Phases 03 and 04; append-only, names contain `lbm`, selections scoped by `family = "lbm"` and key |
| tests/invariants/test_galilean.py | appended `*_lbm*` functions (step 13) | shared with Phase 05; append-only; `test_galilean_rows_selected` unchanged (its `equations = "ins2d"` selection excludes the LBM rows) |
| tests/invariants/test_generated_invariants.py | none (picks up the 27 new cases) | budget of section 4.1, measured at step B and again at step 8 |
| src/cfdlab/references/registry.toml, tests/harness/test_provenance.py | step P: `ginzburg_trt_magic` VERIFIED (derived) and `VERIFIED_KEYS` in the same commit; `ghia1982` notes appended if re-tried | step Ps of different phases run one after another under the conductor |
| docs/decisions/index.md | `phase08-contract-amendments` appended to the toctree (step 0) | append-only |
| docs/decisions/invariants.md | one appended entry "Phase 08 LBM claims" (step 0): claims, non-claims with reasons, the two scoped exceptions of section 7, the budget table, the smoke-reduction remedy and, marked as a proposal needing conductor and verifier approval, the claim-dropping prefix of section 4.1 | append-only, dated heading |
| BLOCKERS.md | P08-C08 entry if `ghia1982` stays UNVERIFIED (step P outcome) | conductor |
| src/cfdlab/testing/*, tests/unit/testing/*, src/cfdlab/core/* | none | CATALOG and interfaces unchanged |
| tests/validation/lbm/test_cavity.py | new (basename shared with a planned Phase 05 file; accepted under `--import-mode=importlib`) | Phase 08 single writer |
| tests/ad/ | new tests/ad/test_lbm_ad.py; Phase 03's test_taylor.py selects `FV1D_MODELS` keys only | Phase 08 single writer |
| src/cfdlab/lbm/__init__.py, NOTICE, docs/api/index.md, PROGRESS.md | exports and references returned by workers | conductor only |
| pyproject.toml, uv.lock, scripts/vast/queue.txt | none | no dependency, no gpu criterion |

## 15. Build order

One module (plus its unit tests) or one gate test per worker call; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, then a commit `08/<module>: ...`. Steps run in parallel worktrees from main, at most 3
at a time; within a wave no two steps edit the same file. Two files have two writers inside Phase 08, strictly in
sequence: lbm/models.py and tests/unit/lbm/test_models.py (step 6 writes the abstract base and its tests, step 8
appends the row classes and their tests); every other file has one writer.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: stub docs/decisions/phase08-contract-amendments.md (title only), its toctree line in docs/decisions/index.md, the docs/decisions/invariants.md entry (section 14); `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: `ginzburg_trt_magic` (rule 1) and `VERIFIED_KEYS`; `ghia1982` re-try (rule 2) | contract OK; no other step P running |
| 1 | lbm/lattices.py, tests/unit/lbm/test_lattices.py (P08-C01) | none |
| 2 | lbm/forcing.py, test_forcing.py | 1 |
| 3 | lbm/streaming.py, test_streaming_unit.py | 1 |
| 4 | lbm/boundaries.py, test_boundaries_unit.py | 1 |
| 5 | lbm/collision.py, test_collision_unit.py | 1, 2 |
| 6 | lbm/models.py (abstract base and `LatticeBoltzmannStep` only), tests/unit/lbm/conftest.py (`lb_model` fixture, single writer), test_models.py (base-class part) | 3, 4, 5 |
| 7 | lbm/analysis.py, test_analysis.py | 6 |
| B | budget proof on an idle machine (section 4.1), test-local row copies, PROGRESS entry only | 6 |
| 8 | one commit, one worker: the nine row classes appended to lbm/models.py, lbm/cases.py, the two lines of registry/entries.py, tests/unit/lbm/test_cases.py, the row part of test_models.py, tests/unit/registry/test_lbm_rows.py; re-measures test_generated_invariants.py idle against a same-session baseline (stop-and-amend rule) | 7, B accepted |
| 9 | tests/invariants/test_conservation.py `*_lbm*` (P08-C02) | 8 |
| 10 | tests/verification/lbm/test_poiseuille.py (P08-C04) | 8, P not required (the test derives its values) |
| 11 | tests/verification/lbm/test_transport.py (P08-C03) | 8 |
| 12 | tests/unit/lbm/test_boundaries.py (P08-C05) | 8 |
| 13 | tests/invariants/test_galilean.py `*_lbm*` (P08-C06) | 8 |
| 14 | tests/unit/lbm/test_kbc_stability.py (P08-C07) | 8 |
| 15 | tests/ad/test_lbm_ad.py | 8 |
| S | cavity step counts (section 8 P08-C08): TRT-row (`magic = 3/16`) runs at the C08 levels and the Mach-gap lid speeds (that test measured about 29 minutes loaded, slow tier) on a machine the conductor schedules, as background processes with logs under artifacts/; records counts and residuals in the amendments file | 8 |
| 16 | tests/validation/lbm/test_cavity.py (P08-C08) | S |

Waves (at most 3 workers, every dependency in an earlier wave): W1 = {1}; W2 = {2, 3, 4}; W3 = {5}; W4 = {6};
W5 = {7, B}; W6 = {8}; W7 = {9, 10, 11}; W8 = {12, 13, 14}; W9 = {15, S}; W10 = {16}. Step 0 precedes W1; step P runs beside
the waves and gates nothing (P08-C04 derives its value; P08-C08 fails at `reference()` until the Ghia leaves are
VERIFIED). Step 6 commits the abstract base without any final model, so no final `AbstractModel` subclass exists
without its registry row (the row classes and their rows land together in step 8). Then the reviewer pass, `gate.py
--check 08`, the verifier.

## 16. How the phase closes

- `gate.py --check 08` must show C01 to C07 passing on CPU. Slow-marked tests (the low-`tau` transport family, the
  `H = 64` Poiseuille levels, the `N = 128` Kolmogorov level) run in the gate because `gate.py --check` applies no
  marker filter.
- P08-C04 lists `ginzburg_trt_magic`: expected VERIFIED by derivation at step P, so it passes outright. If step P
  cannot record the source, it is reference-blocked (`--kind reference`, BLOCKERS.md) and the test still passes.
- P08-C08 lists `ghia1982`: expected to stay UNVERIFIED (Phase 05 outcome), so P08-C08 is reference-blocked and
  `gate.py --mark 08` gives `passed_with_blocks`, which is green for Phase 13 (human standing rule 3). If the leaves
  become VERIFIED, `gate.py --unblock 08 P08-C08` and the 40-minute slow test decides.
- No gpu, openfoam or other pending criterion; nothing is queued.

## 17. Risks and open questions (rulings of contract review 1)

1. Generated-invariants budget. 27 cases measured 17.6 s loaded (first compile included) against the +15 s idle
   bound. Ruled: the pre-registered remedy is the smoke-case reduction with the same claims (section 4.1, measured
   0.70 of the current cost); the claim-dropping prefix is only a proposed exception if the reduction also fails,
   recorded in the step 0 invariants.md entry and needing conductor and verifier approval.
2. Cavity band (P08-C08). Ruled (replaces the revision-1 `u_Ma` band term): the D2 band keeps `u_num` and `u_ref`
   only; the Mach gap is measured by the P04-C10 (b) ratio `d(0.1)/d(0.05)` in [3, 5] at `n = 64` and `g` is reported
   separately (section 8).
3. Re 1000 two-grid GCI. Ruled: accepted (`F_s = 3`, `p = 2`); step S measures the `n = 128` cost under the Phase 05
   S2 failure rule.
4. Galilean scope (P08-C06). Ruled: accepted; the criterion is gated on the five BGK and KBC rows, the TRT negative
   control and the MRT finding are recorded, and no docstring claims `O(u^3)` for TRT or MRT.
5. Guo discriminator (P08-C05). Ruled: accepted; step 12 records the naive-source force-driven Poiseuille error as a
   number in the amendments file (no new assertion).
6. KBC AD. Ruled: accepted with fixed `h0 = 1e-5`; if step 15 measures a floor failure, the pre-registered fallback is
   that the two KBC rows declare no AD mode (by amendment); `h0` is never retuned.
7. Collisions not built (MRT on D3Q19 and D3Q27, KBC on D3Q19, forced KBC, Zou-He edges and corners, curved
   bounce-back, internal solids): `# PHASE2:` tags. Ruled: accepted.
8. Runtime of the fast tier (C03 fast part estimated 47 s loaded, C04 with `H = 4, 8, 16`, C05 Kolmogorov with `N = 16,
   32, 64`, C07 about 10 s). Ruled: accepted subject to gap 5 (closed by the `H = 4` level, section 8); any further
   move to slow is an amendment with idle measurements, never a change of levels or assertions.
9. `ghia1982` UNVERIFIED, P08-C08 reference-blocked, phase `passed_with_blocks`. Ruled: accepted.
10. `LatticeBoltzmannStep` checks `dt == 1` only for a concrete `dt`. Ruled: accepted.
11. `conserved_totals` cannot see a force in `params`. Ruled: accepted.
12. TRT with `Lambda = 3/16` is unstable as `tau -> 1/2` at small `n` (double shear layer; cavity Re 1000 at `n = 32`).
    Ruled: accepted; revision 4 (review 3) runs the cavity on the TRT row at `tau >= 0.5192`, measured stable to 0.5048.
13. Mach gap of P08-C08. Ruled in review 2 (replaces the revision-2 Ghia-based ratio): a reference-free
    self-comparison with the TRT row at `magic = 3/16` (fixed `Lambda`) and `u_lid = 0.1, 0.05, 0.025` at `n = 64`,
    ratio of maxima asserted in [3, 5], `g` logged, nothing in the band, its own slow test without `reference()`.
    Measured 4.007 (Re 100) and 3.999 (Re 1000); fallback pre-registered in section 8.
14. New in revision 2 (accepted in review 2): KBC sound speed is measured in the time domain (section 8 P08-C03) because KBC has no
    linearization at equilibrium; the time-domain method equals the eigenvalue method to all printed digits for BGK,
    TRT and MRT. Recommendation: accept; `mode_block` is removed from `lbm/analysis.py`.
