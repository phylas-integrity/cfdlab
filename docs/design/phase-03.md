# Phase 03: 1D hyperbolic finite volume

Contract for criteria P03-C01 to P03-C11 (`phase_gates.json`, phase `03`, depends on `01` and `02`) and
KICKOFF_FULL.md Appendix F row 03. Status: revision 6 (closes contract review 5, 2 text gaps: generated-invariant 10 s rule, amendments stub in
step 0); revision 5 closed contract review 4 (4 minor gaps: decisions toctree, step T order, rule-2 source order,
fast-tier budget of the generated invariants); revision 4 closed contract review 3 (5 gaps:
build order without unregistered models or deferred claims, step T sequence, Q7 record, margins, minor items);
revision 3 closed contract review 2 (5 gaps: seed-test key sets, `fv_objective` in fv/cases.py,
substitute-key read, revision-2 Roe values in 12.1, minor items); revision 2 closed contract review 1 (9 gaps: reference route under docs/decisions/gates.md,
`require_ad_mode` and forward-only tests for `jvp`-only rows, ENO3 measured, Roe negative-control evidence
corrected, Harten 1983 constant-`delta` fix, C01 CSV schema, C09 tolerances, minor items), awaiting CONTRACT-OK. Format and depth follow
docs/design/phase-02.md; the lessons of docs/decisions/phase01-contract-amendments.md and
phase02-contract-amendments.md are applied up front (explicit numeric scale and `n_ops` for every
round-off assertion, levels and margins for every order test, measured prototype evidence for every
numeric claim, DOIs checked on doi.org, no reference value recalled from memory).

## 1. Scope and summary

Phase 03 builds 1D finite-volume schemes for hyperbolic conservation laws `u_t + f(u)_x = 0`:

- conservation laws: linear advection, inviscid Burgers, 1D Euler for an ideal gas;
- reconstruction: piecewise constant, MUSCL with minmod, van Leer, superbee and MC limiters, ENO2 and ENO3,
  WENO5-JS, WENO-Z, and the fixed-stencil upwind-biased linear reconstructions of order 1, 3, 5 (the linear
  limit of ENO/WENO, needed as the exact subject of the von Neumann test);
- numerical fluxes: Rusanov, HLL (Einfeldt wave speeds), HLLC (Euler only), Roe with an optional
  Harten entropy fix (Harten 1983, constant `delta`);
- the exact Riemann solver for the Euler equations (Toro 2009, chapter 4), its similarity sampling and
  exact cell averages;
- a semi-discrete finite-volume model on a 1D `UniformGrid` with `GhostBC` boundary conditions, advanced by
  the Phase 02 `SSPRK3` through `cfdlab.time.integrate`;
- the first registry rows (12 rows, section 9) and the CATALOG invariants `positivity` and `entropy`, deferred
  to Phase 03 since Phase 0.

Decisions that shape everything else:

1. Dependency injection. `FiniteVolume1D` (the shared semi-discrete engine) holds an injected law,
   reconstruction, numerical flux, grid and boundary condition; it builds none of them. Steppers receive the
   model (Phase 02). No component has a hidden default collaborator.
2. One final model class per registry row (section 6.2), because `AbstractModel.metadata` is an
   `AbstractClassVar` and hierarchy rule (c) requires each final model's key in the registry exactly once.
   The rows share all behavior through one abstract intermediate class `AbstractFV1DModel` whose concrete
   methods delegate to the injected `FiniteVolume1D`; each final class only fixes `metadata` and a
   component specification. No core interface change (section 14).
3. Euler reconstruction in primitive variables `(rho, u, p)`. Measured on Toro test 2 (section 12, finding 4):
   component-wise reconstruction of conservative variables produced NaN (negative pressure at a face) for
   every limited MUSCL and both WENO variants with every flux, at N = 100 and 400; primitive reconstruction kept
   density and pressure positive for every Rusanov, HLL and HLLC combination except HLL with WENO-Z at N = 400
   (NaN at step 3). Positivity is therefore claimed only for rows with piecewise-constant or MUSCL
   reconstruction and a Rusanov, HLL or HLLC flux.
4. Roe is not positivity preserving (Einfeldt, Munz, Roe and Sjogreen 1991): measured minimum pressure
   -7.4e-3 (PC and every MUSCL limiter) to -9.6e-2 (WENO5-JS at N = 400) after one step of Toro test 2, with or
   without the entropy fix. Roe rows
   do not claim `positivity`; the C07 test uses them as the negative control.
5. The Harten entropy fix (KICKOFF Appendix F "Roe with Harten entropy fix": Harten 1983,
   doi:10.1016/0021-9991(83)90136-5, `|lam|` replaced by `(lam^2 + delta^2)/(2 delta)` for `|lam| < delta`,
   with a constant `delta`) acts only on the genuinely nonlinear fields. Measured: applying it to the contact
   field as well destroyed the stationary contact (error 0.13 to 0.17 after 100 steps), contrary to P03-C05;
   restricted to the acoustic fields the contact stays exact (4.4e-16) and, with `delta = 0.5`, the stationary
   expansion shock opens into a fan whose largest jump decays at order 1.040 (section 10, P03-C05).
6. Reverse-mode AD through limiters and flux switches is piecewise smooth. Measured (section 12.1): Taylor
   slopes are clean (1.997 to 2.000) with a smooth perturbation direction for piecewise-constant, van Leer and
   WENO rows and fail for minmod, superbee and MC rows (1.62 to 2.25). Seven rows declare `jvp`,
   `vjp_unrolled` and `vjp_checkpointed`; five declare `jvp` only (sections 8 and 9).
7. Reference keys: `toro2009_table4_1` and `toro2009_table4_2`, both UNVERIFIED today. C01 and C07 depend on
   them; every other expected value is derived (Rankine-Hugoniot speed, von Neumann factor, Sweby bounds) or
   computed by the exact Riemann solver that C01 validates. Route (section 13, docs/decisions/gates.md): gates
   rule 1 does not apply (Table 4.2 is the output of the iteration under test, so deriving it would validate the
   solver against itself); rule 2 lists the open sources the auditor tries; if a key stays UNVERIFIED, C01 (and
   C07 if it still needs the key) is blocked with `gate.py --block 03 CID --kind reference`, steps 18 and 23
   are committed anyway, and the phase closes as `passed_with_blocks` (rule 3). Tests that read these keys are
   marked `slow` so the fast tier stays green.

Gate prerequisite (section 16, Q1): `gate.py --check 03` needs phases 01 and 02 green. Phase 02 has passed
(tag gate-02, `gate.py --status`: 12/12, state `passed`), so Phase 03 dependencies are green.

## 2. Conventions used in every module

### 2.1 Inherited (docs/design/phase-01.md section 2 and phase-02.md section 2, all still binding)

- `AbstractVar` is implemented by an `eqx.field(static=True)` of exactly the declared type (or a module
  field for array or module members); `AbstractClassVar` by a `ClassVar` of exactly the declared type. No
  `from __future__ import annotations` in any module that declares or implements them. New abstract classes
  outside core (`AbstractConservationLaw`, `AbstractLimiter`, `AbstractReconstruction`, `AbstractNumericalFlux`,
  `AbstractFV1DModel`) import `AbstractClassVar` with the `TYPE_CHECKING` pattern of core/interfaces.py.
- Static float configuration is annotated `float`, int input is coerced with `float()` in a custom
  `__init__`; objects with a custom `__init__` are updated with `eqx.tree_at`.
- Library code is dtype-generic. Coefficients are Python floats (weakly typed); small constants that must
  stay positive in every dtype (WENO-Z `eps = 1e-40` underflows to 0 in float32 on XLA CPU, which flushes
  subnormals) are applied as `max(eps, finfo(dtype).tiny)` at trace time.
- ValueError policy of phase-02.md section 2.2: value-range checks on correctly typed input are
  `ValueError`s raised in `__check_init__` or at trace time; each has one case of
  `test_invalid_config_raises[rule]` in the module's unit-test file. Complete list in section 2.3.
- `eqx.filter_jit` only at public API boundaries; tests use full module paths; workers never edit package
  `__init__.py`, NOTICE, docs/api/index.md or PROGRESS.md and return exports, references and automodule
  lines instead.
- Module docstrings state discretization, design order, AD modes, claimed invariants and known limitations.

### 2.2 New in Phase 03

- State layout: a model state is one array `u` of shape `(n, ncomp)` of cell averages of the conserved
  variables (`ncomp = 1` for the scalar laws, `3` for Euler: `rho, rho u, E`). It is a valid Phase 02 stepper
  state (a single array leaf). It is not a `Field`; `FiniteVolume1D` wraps it in
  `Field(data=u, domain=grid, location="cell", names=law.names)` only to call `GhostBC.pad`.
- Face convention: a reconstruction receives the padded array `w` of shape `(n + 2 g, ncomp)` with
  `g = reconstruction.halo` ghost cells per side and returns `(w_minus, w_plus)`, each `(n + 1, ncomp)`:
  the states left and right of the faces `x_{-1/2}, ..., x_{n-1/2}`; face `k` lies between padded cells
  `g - 1 + k` and `g + k`. `w_minus` comes from the cell on the left, `w_plus` from the cell on the right.
- Update: `du_i/dt = -(F_{i+1/2} - F_{i-1/2}) / h` with `F = flux(law, u_minus, u_plus)` evaluated once per
  face, so the scheme is conservative by construction (telescoping).
- Time step: every registered row uses `SSPRK3` (SSP coefficient 1). Case builders fix `dt` a priori from the
  initial state, `dt = cfl h / max_i max_k |lambda_k(u_i)|`, then round `n_steps = ceil(T / dt)` and set
  `dt = T / n_steps`. `integrate` keeps `dt` fixed (Phase 02 section 3.7).
- `ops_per_step` of every FV model is `3 (n + 1) ncomp OPS_PER_FACE` with `OPS_PER_FACE = 100`, a module
  constant in `fv/semidiscrete.py`: 3 right-hand-side evaluations per SSPRK3 step, one flux per face and
  component, about 100 flops per face and component (WENO5 face values about 60, HLLC about 80). It is the
  `n_ops` of the CATALOG checks; for the smoke case (n = 64, Euler, 16 steps)
  `n_ops = 16 x 58500 = 936000`, `gamma = 1.04e-10`, so `roundoff_atol = 1.04e-9 x scale`.
- Positivity and entropy: the CATALOG checks find these quantities through two runtime-checkable Protocols in
  `cfdlab.testing.invariants` (section 7), not through a core interface change.

### 2.3 ValueError rules (each tested by one `test_invalid_config_raises[rule]` case)

| Object | ValueError rules |
| --- | --- |
| `LinearAdvection` | `a == 0` (the sign of `a` selects the upwind side; zero speed has no hyperbolic structure) |
| `Euler1D` | `gamma <= 1` |
| `MUSCL` | (none beyond typing: the limiter is an injected module) |
| `ENO` | `order not in (2, 3)` |
| `UpwindLinear` | `order not in (1, 3, 5)` |
| `WENO5JS`, `WENO5Z` | `eps <= 0`; `WENO5Z.q < 1` |
| `Roe` | `entropy_fix == "harten"` with `delta` None or `<= 0`; `entropy_fix == "none"` with `delta` not None |
| `HLLC.__call__` | law is not an `Euler1D` (checked at trace time on the static type) |
| `FiniteVolume1D` | `grid.ndim != 1`; `grid.halo != reconstruction.halo`; boundary condition not of kind `"ghost"`; a side rule other than `Periodic` or `Extrapolate`; `variables == "primitive"` with a scalar law |
| `AbstractFV1DModel.__check_init__` | the scheme's law, reconstruction (and limiter), flux, entropy-fix setting or variables differ from the row's `components` |
| `exact_star_state` | `gamma <= 1`; vacuum generated (`u_R - u_L >= 2 (c_L + c_R)/(gamma - 1)`, the pressure positivity condition of Toro chapter 4); raised eagerly, and through `eqx.error_if` under `jit` |
| `exact_cell_averages` | edges not strictly increasing; `t <= 0`; `n_gauss < 1` |
| `riemann_case`, `smoke_case` | `n < 8`; `t_end <= 0`; `cfl <= 0` or `cfl > 1` |
| `Extrapolate` (bc/ghost.py) | none (no fields); `boundary_face_values` and `boundary_face_normal_derivative` raise ValueError naming the rule |

## 3. Conservation laws (`src/cfdlab/fv/laws.py`)

```python
class RoeEigensystem(eqx.Module):  # final; plain data
    lam: Float[Array, "*pts ncomp"]  # Roe-averaged eigenvalues, ascending
    alpha: Float[Array, "*pts ncomp"]  # wave strengths, u_R - u_L = sum_k alpha_k r_k
    r: Float[Array, "*pts ncomp ncomp"]  # right eigenvectors r[..., k, :]


class AbstractConservationLaw(eqx.Module):
    ncomp: AbstractClassVar[int]
    names: AbstractClassVar[tuple[str, ...]]
    genuinely_nonlinear: AbstractClassVar[tuple[bool, ...]]  # per characteristic field, ascending order

    @abc.abstractmethod
    def flux(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    @abc.abstractmethod
    def eigenvalues(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...  # ascending
    @abc.abstractmethod
    def roe(self, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]) -> RoeEigensystem: ...
    @abc.abstractmethod
    def to_primitive(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    @abc.abstractmethod
    def from_primitive(self, w: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts ncomp"]: ...
    @abc.abstractmethod
    def positive_parts(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts npos"]: ...
    @abc.abstractmethod
    def entropy(self, u: Float[Array, "*pts ncomp"]) -> Float[Array, "*pts"]: ...  # convex entropy eta(u)


class LinearAdvection(AbstractConservationLaw):  # final
    a: float = eqx.field(static=True)  # nonzero


class Burgers(AbstractConservationLaw): ...  # final; f(u) = u^2 / 2, no fields


class Euler1D(AbstractConservationLaw):  # final; ideal gas
    gamma: float = eqx.field(static=True)  # > 1

    def pressure(self, u: Float[Array, "*pts 3"]) -> Float[Array, "*pts"]: ...
    def sound_speed(self, u: Float[Array, "*pts 3"]) -> Float[Array, "*pts"]: ...
```

Definitions (Toro 2009, chapters 2, 3 and 11; LeVeque 2002, chapters 11 to 15):

- `LinearAdvection`: `f = a u`, `lam = a`, Roe: `lam = a`, `alpha = u_R - u_L`, `r = 1`; not genuinely
  nonlinear; primitive = conservative; `positive_parts` has shape `(*pts, 0)`; `eta = u^2/2`.
- `Burgers`: `f = u^2/2`, `lam = u`, Roe (Murman) speed `(u_L + u_R)/2` in closed form (no division, so AD is
  safe at `u_L = u_R`); genuinely nonlinear; `eta = u^2/2`.
- `Euler1D`: `u = (rho, m, E)`, `p = (gamma - 1)(E - m^2/(2 rho))`, `f = (m, m^2/rho + p, (E + p) m/rho)`,
  eigenvalues `v - c, v, v + c`, `genuinely_nonlinear = (True, False, True)`. Roe averages
  `v~ = (sqrt(rho_L) v_L + sqrt(rho_R) v_R)/(sqrt(rho_L) + sqrt(rho_R))`, same for the enthalpy `H~`,
  `c~ = sqrt((gamma - 1)(H~ - v~^2/2))`; wave strengths and eigenvectors of Toro chapter 11 (Roe solver for the Euler
  equations). Primitive `w = (rho, v, p)`. `positive_parts = (rho, p)`. Entropy pair `eta = -rho s/(gamma - 1)`,
  `s = log(p rho^{-gamma})`, the entropy pair of Tadmor 1987 (doi:10.1090/S0025-5718-1987-0890255-3).

Unit tests (tests/unit/fv/test_laws.py): flux Jacobian from `jax.jacfwd` has the eigenvalues of
`eigenvalues` (sorted, `assert_array_roundoff`, `scale = max |lam|`, `n_ops = 200`); Roe property
`A~ (u_R - u_L) = f(u_R) - f(u_L)` with `A~ = R diag(lam) R^{-1}` built from the eigensystem, and
`sum_k alpha_k r_k = u_R - u_L` (Hypothesis over `riemann_problems()` with the `no_vacuum` filter, 200 examples, `scale = |f(u_L)| +
|f(u_R)| + max|lam| (|u_L| + |u_R|)` maxed over components, `n_ops = 100`); primitive round trip at round-off
(`scale = max |u|`, `n_ops = 10`); `eta` convex (Hessian from `jax.hessian` positive definite on 200 admissible
states); scalar laws return an empty `positive_parts`; jit/eager/vmap agreement and float32 preservation.

## 4. Reconstruction (`src/cfdlab/fv/reconstruction/`)

### 4.1 `reconstruction/limiters.py`

```python
class AbstractLimiter(eqx.Module):
    @abc.abstractmethod
    def phi(self, r: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...  # Sweby form phi(r)
    @abc.abstractmethod
    def slope(self, a: Float[Array, "*pts"], b: Float[Array, "*pts"]) -> Float[Array, "*pts"]: ...


class Minmod(AbstractLimiter): ...  # final; phi = max(0, min(1, r))


class VanLeer(AbstractLimiter): ...  # final; phi = (r + |r|) / (1 + |r|)


class Superbee(AbstractLimiter): ...  # final; phi = max(0, min(2r, 1), min(r, 2))


class MC(AbstractLimiter): ...  # final; phi = max(0, min(2r, (1 + r)/2, 2))
```

`slope(a, b)` is the division-free form used by MUSCL, with `a = u_i - u_{i-1}`, `b = u_{i+1} - u_i`:
zero unless `a b > 0`, else minmod `sign(a) min(|a|, |b|)`, van Leer `2 a b/(a + b)`, superbee
`sign(a) max(min(2|a|, |b|), min(|a|, 2|b|))`, MC `sign(a) min(2|a|, |a + b|/2, 2|b|)`. Every branch that
divides uses the double-`where` pattern (a safe denominator inside the untaken branch) so reverse-mode
cotangents stay finite at `a b = 0`. Identity tested: `slope(a, b) = phi(b/a) a` for `a != 0` (Hypothesis,
`scale = |a| + |b|`, `n_ops = 8`). References: van Leer 1974 doi:10.1016/0021-9991(74)90019-9 (van Leer),
Roe 1986 doi:10.1146/annurev.fl.18.010186.002005 (minmod, superbee), van Leer 1977
doi:10.1016/0021-9991(77)90095-X (MC), Sweby 1984 doi:10.1137/0721062 (region).

### 4.2 Reconstruction classes

```python
class AbstractReconstruction(eqx.Module):
    order: AbstractVar[int]  # design order of face values on smooth data (P03-C02)
    halo: AbstractVar[int]  # ghost cells needed per side

    @abc.abstractmethod
    def __call__(self, w: Float[Array, "m ncomp"]) -> tuple[Float[Array, "nf ncomp"], Float[Array, "nf ncomp"]]: ...


class PiecewiseConstant(AbstractReconstruction):  # final; reconstruction/constant.py
    order: int = eqx.field(static=True, init=False, default=1)
    halo: int = eqx.field(static=True, init=False, default=1)


class MUSCL(AbstractReconstruction):  # final; reconstruction/muscl.py
    limiter: AbstractLimiter
    order: int = eqx.field(static=True, init=False, default=2)
    halo: int = eqx.field(static=True, init=False, default=2)


class ENO(AbstractReconstruction):  # final; reconstruction/eno.py
    order: int = eqx.field(static=True)  # 2 or 3
    halo: int = eqx.field(static=True, init=False)  # = order, set in __init__


class UpwindLinear(AbstractReconstruction):  # final; reconstruction/linear.py
    order: int = eqx.field(static=True)  # 1, 3 or 5
    halo: int = eqx.field(static=True, init=False)  # (order + 1) // 2

    def coefficients(self) -> tuple[Fraction, ...]: ...  # c_k of w_minus_{i+1/2} = sum_k c_k w_{i+k}


class WENO5JS(AbstractReconstruction):  # final; reconstruction/weno.py
    eps: float = eqx.field(static=True)  # Jiang and Shu: 1e-6
    order: int = eqx.field(static=True, init=False, default=5)
    halo: int = eqx.field(static=True, init=False, default=3)


class WENO5Z(AbstractReconstruction):  # final; reconstruction/weno.py
    eps: float = eqx.field(static=True)  # Borges et al.: 1e-40
    q: int = eqx.field(static=True)  # Borges et al.: 1
    order: int = eqx.field(static=True, init=False, default=5)
    halo: int = eqx.field(static=True, init=False, default=3)
```

All parameters are required constructor arguments (no hidden defaults); the registry rows and tests pass
`eps = 1e-6` (JS), `eps = 1e-40, q = 1` (Z). Formulas:

- MUSCL: `w_minus_{i+1/2} = w_i + slope_i/2`, `w_plus_{i-1/2} = w_i - slope_i/2`, `slope_i = limiter.slope(w_i -
  w_{i-1}, w_{i+1} - w_i)` (van Leer 1979, doi:10.1016/0021-9991(79)90145-1).
- ENO (Harten, Engquist, Osher and Chakravarthy 1987, doi:10.1016/0021-9991(87)90031-3; Shu and Osher 1989,
  doi:10.1016/0021-9991(89)90222-2): stencil grown one cell at a time toward the side with the smaller
  undivided difference of the cell averages (comparison per component, ties go right), then the face values
  of the degree `order - 1` polynomial with the stencil's reconstruction coefficients (derived in the module
  from exact `Fraction` arithmetic; the centred stencil reproduces the `UpwindLinear` coefficients below).
- `UpwindLinear(order)`: the fixed upwind-biased stencil (cells `i - (order-1)/2 .. i + (order-1)/2`) of the
  same polynomial: order 1 is piecewise constant, order 3 has `c = (-1/6, 5/6, 1/3)` on `(i-1, i, i+1)`,
  order 5 has `c = (2/60, -13/60, 47/60, 27/60, -3/60)` on `(i-2 .. i+2)` (the WENO5 ideal-weight
  combination). `w_plus` mirrors the stencil.
- WENO5-JS (Jiang and Shu 1996, doi:10.1006/jcph.1996.0130): candidate values
  `p_0 = (2 w_{i-2} - 7 w_{i-1} + 11 w_i)/6`, `p_1 = (-w_{i-1} + 5 w_i + 2 w_{i+1})/6`,
  `p_2 = (2 w_i + 5 w_{i+1} - w_{i+2})/6`, smoothness indicators `beta_k` of Jiang and Shu (the `13/12` and `1/4` forms),
  ideal weights `d = (1/10, 6/10, 3/10)`, `alpha_k = d_k/(eps + beta_k)^2`.
- WENO-Z (Borges, Carmona, Costa and Don 2008, doi:10.1016/j.jcp.2007.11.038):
  `alpha_k = d_k (1 + (tau_5/(beta_k + eps))^q)`, `tau_5 = |beta_0 - beta_2|`.

Unit tests (tests/unit/fv/test_reconstruction.py): exactness on polynomials (piecewise constant exact for
constants; ENO2 and MUSCL with every limiter exact for linear cell averages; `UpwindLinear(3)`, ENO3 and both
WENO5 variants exact for quadratic averages (every WENO candidate is), `UpwindLinear(5)` for quartic averages;
`scale = max |w|`, `n_ops = 60`); `UpwindLinear(5)` equals WENO5 with the weights forced to `d` at round-off
(`scale = max |w|`, `n_ops = 60`) on random data; mirror symmetry
`R(reverse(w)) = reverse` of the swapped outputs; shape contract including vmap over a batch axis; float32 in,
float32 out; WENO-Z on float32 constant data is finite (the `tiny` guard of section 2.1); limiters inside
MUSCL never produce a face value outside the range of the two neighbours (Hypothesis, the TVD property of
the slope).

## 5. Numerical fluxes and the exact Riemann solver (`src/cfdlab/fv/riemann/`)

### 5.1 `riemann/fluxes.py`

```python
class AbstractNumericalFlux(eqx.Module):
    @abc.abstractmethod
    def __call__(
        self, law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
    ) -> Float[Array, "*pts ncomp"]: ...


class Rusanov(AbstractNumericalFlux): ...  # final


class HLL(AbstractNumericalFlux): ...  # final; Einfeldt wave speeds


class HLLC(AbstractNumericalFlux): ...  # final; Euler1D only


class Roe(AbstractNumericalFlux):  # final
    entropy_fix: Literal["none", "harten"] = eqx.field(static=True)
    delta: float | None = eqx.field(static=True)  # required (> 0) with "harten", None with "none"


def einfeldt_speeds(
    law: AbstractConservationLaw, u_l: Float[Array, "*pts ncomp"], u_r: Float[Array, "*pts ncomp"]
) -> tuple[Float[Array, "*pts"], Float[Array, "*pts"]]: ...
```

- Rusanov (Rusanov 1961, English translation doi:10.1016/0041-5553(62)90062-9):
  `F = (f_L + f_R)/2 - S (u_R - u_L)/2`, `S = max_k max(|lam_k(u_L)|, |lam_k(u_R)|)`.
- `einfeldt_speeds`: `s_L = min(lam_min(u_L), lam~_min)`, `s_R = max(lam_max(u_R), lam~_max)` with the Roe
  eigenvalues `lam~` (Einfeldt 1988, doi:10.1137/0725021).
- HLL (Harten, Lax and van Leer 1983, doi:10.1137/1025002), written without a three-way branch:
  `F = (s_R^+ f_L - s_L^- f_R + s_L^- s_R^+ (u_R - u_L))/(s_R^+ - s_L^-)`, `s_L^- = min(s_L, 0)`,
  `s_R^+ = max(s_R, 0)`; the denominator is zero only when every wave speed of both states is zero, where
  `F = (f_L + f_R)/2` (double-`where`).
- HLLC (Toro, Spruce and Speares 1994, doi:10.1007/BF01414629; wave speeds as recommended by Batten, Clarke,
  Lambert and Causon 1997, doi:10.1137/S1064827593260140): Einfeldt `s_L, s_R`, contact speed
  `s_* = (p_R - p_L + rho_L v_L (s_L - v_L) - rho_R v_R (s_R - v_R))/(rho_L (s_L - v_L) - rho_R (s_R - v_R))`,
  star states and the four-branch flux of Toro chapter 10.
- Roe (Roe 1981, doi:10.1016/0021-9991(81)90128-5): `F = (f_L + f_R)/2 - sum_k |lam~_k|_fix alpha_k r_k/2`.
  With `entropy_fix = "harten"` (the Harten entropy fix, Harten 1983, doi:10.1016/0021-9991(83)90136-5), on
  genuinely nonlinear fields only: `|lam|_fix = |lam|` if `|lam| >= delta`, else `(lam^2 + delta^2)/(2 delta)`,
  with the constant `delta` of the instance (no scaling by the local state). Linearly degenerate fields keep
  `|lam~_k|` (decision 5 of section 1; applying `Q` to every field, as a literal reading of Harten's scalar
  formula would, breaks P03-C05). The registry rows use `delta = 0.5` (section 12 finding 7).

Unit tests (tests/unit/fv/test_fluxes.py, besides the gate file of P03-C04): hand values for each flux on one
Sod-type pair (computed in the test from the formulas above with NumPy, not from the module); supersonic
upwinding (all `lam > 0` in both states: HLL, HLLC and Roe return `f_L` at round-off; Rusanov does not);
`HLLC` with a scalar law raises; `Roe(entropy_fix="none")` and `Roe("harten", delta)` differ only where a
genuinely nonlinear `|lam~| < delta`; `check_grads(order=1, modes=["fwd", "rev"])` at generic states (away from
switches: states drawn so that every `|lam|` and `s_*` is at least 0.1 from zero).

### 5.2 `riemann/exact.py` (Toro 2009, chapter 4)

```python
class StarState(eqx.Module):  # final; plain data
    p: Float[Array, ""]
    u: Float[Array, ""]
    rho_l: Float[Array, ""]
    rho_r: Float[Array, ""]
    iterations: Int[Array, ""]  # Newton steps until the relative change fell below the tolerance


def exact_star_state(
    left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float, *, n_iter: int, rtol: float
) -> StarState: ...  # primitive inputs (rho, u, p)
def exact_sample(
    left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float, xi: Float[Array, " *pts"]
) -> Float[Array, "*pts 3"]: ...  # primitive state at xi = (x - x0)/t
def wave_speeds(left: Float[Array, " 3"], right: Float[Array, " 3"], gamma: float) -> Float[Array, " 5"]: ...
def exact_cell_averages(
    left: Float[Array, " 3"],
    right: Float[Array, " 3"],
    gamma: float,
    edges: Float[Array, " n1"],
    t: float,
    x0: float,
    *,
    n_gauss: int,
) -> Float[Array, "n 3"]: ...  # conservative cell averages
```

- Pressure function `f(p) = f_L(p) + f_R(p) + u_R - u_L` (Toro chapter 4: shock branch
  `(p - p_K) sqrt(A_K/(p + B_K))`, rarefaction branch `2 c_K/(gamma - 1) ((p/p_K)^{(gamma-1)/(2 gamma)} - 1)`),
  Newton iteration from the two-rarefaction guess, `p` clipped at `rtol p_guess` from below as Toro does. The
  iteration is a `lax.fori_loop` with a static `n_iter` (forward only); `iterations` counts the steps until `2 |p_{k+1} - p_k|/(p_{k+1} + p_k) < rtol`. Tests use `n_iter = 20`,
  `rtol = 1e-15`; measured (prototype, section 12 finding 6) the relative change reaches round-off within 1 to
  6 steps for tests 1 to 5 and `|f(p_*)| <= 1.4e-14`.
- `u_* = (u_L + u_R)/2 + (f_R(p_*) - f_L(p_*))/2`; star densities from the shock (Rankine-Hugoniot) or
  isentropic (rarefaction) relations of Toro chapter 4.
- `exact_sample` follows Toro's sampling procedure (chapter 4), vectorized with `jnp.where`.
- `wave_speeds` returns `(head_L, tail_L, u_*, tail_R, head_R)`, with `tail = head` = shock speed for a shock.
- `exact_cell_averages` splits each cell at the wave positions `x0 + t wave_speeds` (where the solution is
  discontinuous or has a kink) and applies `n_gauss`-point Gauss-Legendre quadrature on each piece, then
  converts to conservative variables per point before averaging. It is the reference of P03-C10
  (`n_gauss = 8`). Prototype: the split quadrature changed the Sod L1 errors of section 10 by less than
  0.4 percent relative to 64-point midpoint sub-sampling.

Unit tests (tests/unit/fv/test_exact_riemann.py, registry-free): `|f(p_*)|` at round-off
(`scale = |f_L(p_*)| + |f_R(p_*)| + |u_R - u_L|`, `n_ops = 60`) on 200 Hypothesis `riemann_problems()` with
the `no_vacuum` filter of section 10 (P03-C04); mirror symmetry (swap and reflect the states: same `p_*`, `u_* -> -u_*`, densities swapped, at
round-off); Rankine-Hugoniot jump conditions across every sampled shock and the Riemann invariant
`u + 2c/(gamma - 1)` (left fan) or `u - 2c/(gamma - 1)` (right fan) constant inside sampled rarefactions, at
round-off with `scale` = summed term magnitudes; `exact_cell_averages` of a constant state equals the state;
vacuum-generating data raise ValueError eagerly and `EquinoxRuntimeError` under jit.

## 6. Semi-discrete model (`src/cfdlab/fv/semidiscrete.py`, `src/cfdlab/fv/models.py`)

### 6.1 `FiniteVolume1D`

```python
OPS_PER_FACE: int = 100


class FiniteVolume1D(eqx.Module):  # final; not an AbstractModel
    law: AbstractConservationLaw
    reconstruction: AbstractReconstruction
    flux: AbstractNumericalFlux
    grid: UniformGrid  # 1D, halo == reconstruction.halo
    bc: AbstractBoundaryCondition  # GhostBC with Periodic or Extrapolate sides
    variables: Literal["conservative", "primitive"] = eqx.field(static=True)

    def face_fluxes(self, u: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n1 ncomp"]: ...
    def rhs(self, u: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n ncomp"]: ...
    def max_wave_speed(self, u: Float[Array, "n ncomp"]) -> Float[Array, ""]: ...
    def totals(self, u: Float[Array, "n ncomp"]) -> Float[Array, " ncomp"]: ...  # h sum_i u_i
    def ops_per_step(self) -> int: ...  # 3 (n + 1) ncomp OPS_PER_FACE
```

`rhs`: pad with `bc.pad(Field(u, grid, "cell", law.names), t, params)`, map to primitive variables if
`variables == "primitive"`, reconstruct, map back, evaluate `flux` once per face, return
`-(F[1:] - F[:-1])/h`. Boundary conditions reuse Phase 01 `GhostBC`; Phase 03 adds one side rule to
`cfdlab.bc.ghost`:

```python
class Extrapolate(eqx.Module): ...  # final; no fields. Every ghost cell copies the adjacent interior cell.
```

This is the transmissive boundary of Toro 2009 (chapter 6, boundary conditions; zeroth-order
extrapolation). In `GhostBC.pad` its closure weights are `w_g = 0`, `w_0 = 1` for every ghost layer and every closure order. It is added to the
`SideRule` union; `boundary_face_values`, `boundary_face_normal_derivative` and `convective_outflow_rate`
raise ValueError for it. Unit tests in tests/unit/bc/test_bc_ghost.py (new cases only): ghosts equal the
boundary cell bitwise for orders 2, 4, 6 and halo 1 to 3; the three helpers raise.

### 6.2 `AbstractFV1DModel` and the registered final classes (`fv/models.py`)

```python
@dataclasses.dataclass(frozen=True, slots=True)
class RowComponents:  # final; plain data
    law: type[AbstractConservationLaw]
    reconstruction: type[AbstractReconstruction]
    reconstruction_order: int | None  # ENO / UpwindLinear order, else None
    limiter: type[AbstractLimiter] | None
    flux: type[AbstractNumericalFlux]
    entropy_fix: Literal["none", "harten"] | None  # Roe only
    variables: Literal["conservative", "primitive"]


class AbstractFV1DModel(AbstractModel[Float[Array, "n ncomp"]]):
    scheme: AbstractVar[FiniteVolume1D]
    components: AbstractClassVar[RowComponents]

    def __check_init__(self) -> None: ...  # scheme matches components (section 2.3)
    def explicit_rhs(self, s: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n ncomp"]: ...
    def implicit_rhs(self, s: Float[Array, "n ncomp"], t: ScalarLike, params: Params) -> Float[Array, "n ncomp"]: ...
    def max_stable_dt(self, s: Float[Array, "n ncomp"], params: Params) -> Scalar: ...  # h / max wave speed
    def conserved_totals(self, s: Float[Array, "n ncomp"]) -> Float[Array, " n_cons"]: ...  # scheme.totals
    def ops_per_step(self) -> int: ...
    def positive_parts(self, s: Float[Array, "n ncomp"]) -> Float[Array, "n npos"]: ...
    def total_entropy(self, s: Float[Array, "n ncomp"]) -> Float[Array, ""]: ...  # h sum_i eta(u_i)
    def entropy_scale(self, s: Float[Array, "n ncomp"]) -> Float[Array, ""]: ...  # h sum_i |eta(u_i)|


class EulerHLLCMUSCLSuperbee(AbstractFV1DModel):  # final; one of the 12 rows of section 9
    metadata: ClassVar[SolverMetadata] = ...
    components: ClassVar[RowComponents] = ...
    scheme: FiniteVolume1D
```

`AbstractFV1DModel` is abstract (it leaves `metadata`, `components` and `scheme` abstract) and implements every
`AbstractModel` method concretely; the final classes add no method and override nothing, which satisfies
hierarchy rules (a) and (b). `implicit_rhs` returns `jnp.zeros_like(s)`. The final classes and their keys are
listed in section 9; `FV1D_MODELS: tuple[type[AbstractFV1DModel], ...]` lists them in registry order.

### 6.3 Case builders (`src/cfdlab/fv/cases.py`)

```python
def make_model(
    cls: type[AbstractFV1DModel],
    *,
    n: int,
    boundary: Literal["periodic", "extrapolate"],
    lower: float = 0.0,
    upper: float = 1.0,
    **law_params: float,
) -> AbstractFV1DModel: ...  # builds law, reconstruction, flux, grid, GhostBC(order 2) from cls.components
def smoke_case(cls: type[AbstractFV1DModel]) -> Case: ...  # objective = fv_objective(..., checkpoint_inner=True)
def riemann_case(
    cls: type[AbstractFV1DModel],
    left: Float[Array, " ncomp"],
    right: Float[Array, " ncomp"],
    *,
    n: int,
    x0: float,
    t_end: float,
    cfl: float,
    **law_params: float,
) -> Case: ...  # primitive left/right for Euler, conservative for scalar laws; Extrapolate sides
```

`make_model` is the registry factory; it passes the row's fixed component parameters (`eps = 1e-6` for
WENO5-JS, `eps = 1e-40, q = 1` for WENO-Z, `delta = 0.5` for the Harten fix, limiter class from
`components`) and requires the law parameters (`a` for advection, `gamma` for Euler; the smoke and gate cases
pass `a = 1.0` and `gamma = 1.4`).

`smoke_case(cls)`: `n = 64` periodic cells on `[0, 1]`, `cfl = 0.5`, `n_steps = 16` (4 snapshots of 4 steps
for the objective), `case.dt = float(0.5 * model.max_stable_dt(state0, params))` computed once when the case is
built and stored as a Python float (as `Case.dt: float` requires; `riemann_case` likewise stores
`float(t_end / n_steps)`), so every run of the case, the unrolled objective and the CATALOG checks use the same
fixed step, generic (non-symmetric) smooth data so that no cell sits exactly on a limiter or flux switch
(section 12 finding 9):

- advection: `u = sin(2 pi x + 0.3) + 0.25 cos(6 pi x + 1.1)`;
- Burgers: `u = 0.5 + 0.16 sin(2 pi x + 0.3) + 0.04 cos(6 pi x + 1.1)` (largest slope about 1.76, so no shock
  before `t = 0.57`; the case ends near `t = 0.18`);
- Euler: `rho = 1 + 0.2 sin(2 pi x + 0.3) + 0.05 cos(6 pi x + 1.1)`, `v = 0.5 + 0.1 sin(4 pi x + 0.7)`,
  `p = 1 + 0.1 cos(2 pi x + 2.0)`.

Cell averages of the smoke data are the point values at the centers (the smoke case tests properties, not
accuracy). `objective(u0) = (1/n) sum_i w_i rho_i(T)^2` (first component for the scalar laws),
`w_i = 1 + i/n`, computed with `integrate(..., n_snapshots = 4, recorder.every = 4, checkpoint_inner = True)`.
Every smoke case runs in under 10 s on CPU (KICKOFF D1); the build step measures and logs it.

## 7. Invariants implemented in Phase 03 (`src/cfdlab/testing/invariants.py`)

```python
@runtime_checkable
class PositivityModel(Protocol):
    def positive_parts(self, s: PyTree) -> Float[Array, "*pts npos"]: ...


@runtime_checkable
class EntropyModel(Protocol):
    def total_entropy(self, s: PyTree) -> Float[Array, ""]: ...
    def entropy_scale(self, s: PyTree) -> Float[Array, ""]: ...
```

- `CATALOG["positivity"]`: `ValueError` if the model is not a `PositivityModel` or `npos == 0`. Runs the case
  with a recorder observable at every step (`every = 1`, `n_snapshots = case.n_steps`) holding
  `min over cells and parts` of `positive_parts`; asserts every recorded minimum and the initial one are finite
  and `> 0` through `assert_positive` (section 14, proposal T1), `scale = max |positive_parts(state0)|`,
  label `f"{key}:positivity"`.
- `CATALOG["entropy"]` (no expansion shocks, entropy inequality): `ValueError` unless the model is an
  `EntropyModel`. Runs the case recording `total_entropy` and `entropy_scale` at every step and asserts, for
  every step `k`, `assert_roundoff(max(S_{k+1} - S_k, 0), scale = A_k + A_{k+1}, n_ops = ops_per_step)` where
  `S` is the total entropy and `A` the entropy scale (on a periodic domain the total entropy of an
  entropy-satisfying scheme cannot increase; Tadmor 1987; Osher 1984 doi:10.1137/0721016 for E-schemes).
  Prototype (section 12 finding 8) on the smoke data: largest per-step change -3.0e-5 (Burgers Rusanov PC) and
  -3.3e-4 (Euler Rusanov PC), against tolerances of about 8e-11; WENO-Z with Rusanov or HLL on Euler showed
  +5.1e-7 on other smooth data, so no WENO or MUSCL row claims `entropy`.
- `CATALOG` keeps its twelve names; `positivity` and `entropy` leave the deferred set. Removed test cases:
  `test_deferred_invariants_raise[positivity]` and `[entropy]` (7 to 5 cases, a computed parametrization),
  compensated by `test_positivity_passes_local_fv_model` (a test-local first-order Euler model over `FiniteVolume1D`, step 13), `test_positivity_detects_negative_part` (a local test model
  whose part crosses zero), `test_positivity_requires_protocol`, `test_entropy_passes_local_fv_model` (test-local first-order Burgers model),
  `test_entropy_detects_increase` (a local model whose entropy grows), `test_entropy_requires_protocol`, and the
  updated `test_deferred_invariant_phases` (deferred set pinned to `rotation_reflection: 04`, `galilean`,
  `similarity`, `energy_budget`, `limits: 05`). Recorded in docs/decisions/invariants.md by build step 0, as
  the Phase 01 free_stream precedent did.

## 8. AD modes

| Component | jvp | reverse | Mechanism |
| --- | --- | --- | --- |
| laws, limiters, reconstructions, fluxes | yes | yes, piecewise | pure jnp; `where`/`min`/`max`/`abs` switches are kinks (C0) of the flux; the ENO stencil choice makes the face value discontinuous in the data |
| `FiniteVolume1D.rhs`, FV models | yes | `vjp_unrolled`, `vjp_checkpointed` through `integrate` | Phase 02 `SSPRK3` inside `integrate`; two-level checkpointing (docs/decisions/integrate.md) |
| `exact_star_state`, `exact_sample`, `exact_cell_averages` | not claimed | not claimed | forward-only Newton `fori_loop`; reference values only |

Registered metadata (section 9) declares `ad_modes` per row by the rule of section 12.1: every row declares
`jvp`; rows with piecewise constant, van Leer, WENO5-JS or WENO-Z reconstruction also declare `vjp_unrolled` and
`vjp_checkpointed` (7 rows); rows with minmod, superbee, MC or ENO declare `jvp` only (5 rows).

Entry point `require_ad_mode` (`src/cfdlab/registry/admodes.py`, new, build step 9; re-exported by the
conductor); the objectives live in `src/cfdlab/fv/cases.py` (step 9, section 6.3):

```python
def require_ad_mode(entry: SolverEntry, mode: ADMode) -> Case: ...  # registry/admodes.py; ValueError if undeclared
def fv_objective(
    model: AbstractFV1DModel,
    stepper: AbstractTimeStepper[Any, Any],
    dt: float,
    n_steps: int,
    params: Params,
    *,
    checkpoint_inner: bool,
) -> Callable[[PyTree], Scalar]: ...  # fv/cases.py; the one QoI builder
def unrolled_objective(case: Case) -> Callable[[PyTree], Scalar]: ...  # fv/cases.py; fv_objective(..., False)
```

`require_ad_mode` raises `ValueError(f"{key}: AD mode {mode!r} not declared; declared: {sorted(modes)}")` unless
`mode in entry.metadata.ad_modes`, and otherwise returns `entry.smoke_case()`. Every AD test reaches the model
only through it (no test calls `entry.smoke_case()` directly before differentiating). `case.objective` is the
checkpointed QoI of section 6.3. Both objectives come from the single helper `fv_objective`: `smoke_case` sets
`objective = fv_objective(model, stepper, dt, n_steps, params, checkpoint_inner = True)`, and
`unrolled_objective(case)` returns `fv_objective(case.model, case.stepper, case.dt, case.n_steps, case.params,
checkpoint_inner = False)` (4 snapshots of `n_steps/4`, the same weights `w_i = 1 + i/n`), so the two differ only
in the checkpoint flag. `registry/admodes.py` does not import `cfdlab.fv`. Known limitation (fv.md (v)): nothing stops a
caller from applying a raw `jax.grad` to a `jvp`-only model; the guard is on the documented entry point, as the
KICKOFF rule "undeclared modes raise a clear error" can only be enforced where the mode is requested.

Tests per mode (P03-C11, file tests/ad/test_taylor.py; every case starts with `require_ad_mode`):

- `vjp_checkpointed` (7 rows): `assert_taylor_slopes` on `case.objective` with the smooth direction of section
  12.1 (three Fourier modes per component, coefficients from `jax.random.key(0)`), `hs = 1e-4 / 2^k`, `k = 0..4`,
  `scale = |J(u0)|`, gradient from `jax.grad(case.objective)`.
- `vjp_unrolled` (7 rows): `jax.grad(unrolled_objective(case))` equals `jax.grad(case.objective)` at round-off
  (`scale = max |g|`, `n_ops = 16 x ops_per_step`), on the generic smoke data where no switch is tied
  (section 12.1: on symmetric data the two differed by up to 1.7e-4; on the generic data by at most 1.2e-15).
- `jvp` on the 7 reverse rows (the test calls `require_ad_mode(entry, "jvp")` and also
  `require_ad_mode(entry, "vjp_checkpointed")` before any `jax.grad`): `jax.jvp(case.objective, (u0,), (d,))`
  equals `<jax.grad(case.objective)(u0), d>`
  at round-off for a white-noise `d` (`jax.random.key(1)`), `scale = sum_i |g_i d_i|`,
  `n_ops = 16 x ops_per_step` (both modes are declared there). Prototype defects 1.1e-16 to 4.7e-15 for
  `|grad . d|` 0.30 to 0.78.
- `jvp` on the 5 `jvp`-only rows, forward mode only (no `jax.grad` anywhere in these cases): Taylor remainders
  `r0(h) = |J(u0 + h d) - J(u0)|`, `r1(h) = |J(u0 + h d) - J(u0) - h jvp(J)(u0; d)|` with the smooth `d` and
  `hs` above, `jvp` from `jax.jvp(case.objective, ...)`. Asserted: `assert_convergence_order(hs, r0,
  expected = 1, reference_abs = |J(u0)|, n_ops_hint = 1)` (continuity: `r0` is first order across kinks, and for
  ENO3 across the measured window; prototype `p0` 0.999 to 1.000, local 0.996 to 1.000 for all five rows, ENO3
  included). Floor `1000 gamma(1) |J(u0)|`: 9.3e-14 (advection, `J0 = 0.840`), 4.1e-14 (Burgers, 0.370), 1.6e-13
  (Euler, 1.463); the smallest `r0` (at `h = 6.25e-6`, about `|dJ| h`) is 6.0e-6, 6.1e-7 and 2.2e-6, margins
  6.4e7, 1.5e7 and 1.4e7. And
  `p1 - p0 >= MIN_REMAINDER_GAP = 0.5` with `p0, p1` the `observed_order` fits of `r0` and `r1` (the
  first-order remainder decays faster than the zeroth, so `jvp` is the derivative of the active piece). Named
  threshold, not a tolerance: the smallest measured gap is 0.622 (HLLC superbee, `p1` 1.622); the others are
  1.001 (Burgers superbee), 1.188 (advection MC), 1.253 (HLL minmod), 1.612 (ENO3).
- `test_undeclared_ad_modes_raise_fv1d[entry][mode]`: for each of the 5 `jvp`-only rows and each of
  `vjp_unrolled`, `vjp_checkpointed`, `require_ad_mode` raises `ValueError` matching the key and
  `"not declared"` (10 cases); for all 12 rows `vjp_implicit` raises (12 cases).

## 9. Registry rows

`src/cfdlab/registry/entries.py` builds `ALL` from the explicit tuple `fv.models.FV1D_MODELS`:
`SolverEntry(metadata=C.metadata, factory=functools.partial(make_model, C), smoke_case=functools.partial(smoke_case, C))`.
Common metadata: `family = "fv"`, `time_order = 3`, `dtypes_verified = {"float64"}`, `invariants` always
include `conservation` and `translation` (periodic smoke case, whole-cell roll commutes with the step).
Equations strings: `"advection1d"`, `"burgers1d"`, `"euler1d"` (the P03-C07 gate selects `-k euler1d`).

| Class | Key | Recon (vars) | Flux | `space_order` | Extra invariants | AD |
| --- | --- | --- | --- | --- | --- | --- |
| `AdvectionRusanovPC` | `fv1d.advection.rusanov.pc.ssprk3` | PC | Rusanov | 1 | | jvp, vjp_unrolled, vjp_checkpointed |
| `AdvectionRusanovMUSCLMC` | `fv1d.advection.rusanov.muscl_mc.ssprk3` | MUSCL-MC | Rusanov | 2 | | jvp |
| `AdvectionRusanovENO3` | `fv1d.advection.rusanov.eno3.ssprk3` | ENO3 | Rusanov | 3 | | jvp |
| `AdvectionRusanovWENO5Z` | `fv1d.advection.rusanov.weno5z.ssprk3` | WENO-Z | Rusanov | 5 | | jvp, vjp_unrolled, vjp_checkpointed |
| `BurgersRusanovPC` | `fv1d.burgers.rusanov.pc.ssprk3` | PC | Rusanov | 1 | entropy | jvp, vjp_unrolled, vjp_checkpointed |
| `BurgersRoeHartenMUSCLSuperbee` | `fv1d.burgers.roe_harten.muscl_superbee.ssprk3` | MUSCL-superbee | Roe, Harten 0.5 | 2 | | jvp |
| `BurgersHLLWENO5JS` | `fv1d.burgers.hll.weno5js.ssprk3` | WENO5-JS | HLL | 5 | | jvp, vjp_unrolled, vjp_checkpointed |
| `EulerRusanovPC` | `fv1d.euler.rusanov.pc.ssprk3` | PC (prim) | Rusanov | 1 | positivity, entropy | jvp, vjp_unrolled, vjp_checkpointed |
| `EulerHLLMUSCLMinmod` | `fv1d.euler.hll.muscl_minmod.ssprk3` | MUSCL-minmod (prim) | HLL | 2 | positivity | jvp |
| `EulerHLLCMUSCLSuperbee` | `fv1d.euler.hllc.muscl_superbee.ssprk3` | MUSCL-superbee (prim) | HLLC | 2 | positivity | jvp |
| `EulerHLLCWENO5Z` | `fv1d.euler.hllc.weno5z.ssprk3` | WENO-Z (prim) | HLLC | 5 | | jvp, vjp_unrolled, vjp_checkpointed |
| `EulerRoeHartenMUSCLVanLeer` | `fv1d.euler.roe_harten.muscl_vanleer.ssprk3` | MUSCL-van Leer (prim) | Roe, Harten 0.5 | 2 | | jvp, vjp_unrolled, vjp_checkpointed |

`space_order` is the design order of the face reconstruction on smooth data (P03-C02); for Euler rows with
discontinuities the observed L1 order is lower (P03-C10, section 12 finding 5). `references` per row: the
law's (Toro 2009 doi:10.1007/b79761), the reconstruction's and the flux's DOIs of sections 4 and 5, and
Shu and Osher 1988 doi:10.1016/0021-9991(88)90177-5 (SSPRK3). `ad_modes`: column "AD" of the table, by the rule
of section 12.1. No row claims `free_stream` (uniform 1D grid, bare 2D state), `steady_state` or
`dt_independence` (the limited right-hand sides are not smooth enough for a clean Richardson order in `dt`).
`tests/invariants/test_generated_invariants.py` picks the rows up unchanged: 12 rows, 29 generated cases (12
conservation, 12 translation, 3 positivity, 2 entropy) plus the 4 harness cases.

## 10. Tests per criterion

All tests run in float64 with exactly one tier marker. Float assertions go through
`cfdlab.testing.tolerances`; each docstring names the law and, for C01 and C07, the reference key. Round-off
assertions state `scale` (magnitude of the summed terms) and `n_ops`. Order tests state levels,
`reference_abs`, `n_ops_hint`, the floor `PLATEAU_FACTOR x C_ROUNDOFF x gamma(n_ops_hint) x reference_abs` and
the margin (finest error / floor). Named thresholds that are not tolerances (they define "visible" for
negative controls, as `VISIBLE_TV_INCREASE` in P02-C03) are module constants in the test file.
`NEGATIVE_CONTROL_FACTOR = 1000`: a negative control must exceed its own round-off tolerance by this factor.
Fast-tier budget: about 60 s per file; anything the worker measures above 10 s is marked `slow` with the time
(except in tests/invariants/test_generated_invariants.py, where a generated case above 10 s, like the file above
60 s, triggers the stop-and-amend path of build step 9 instead of a `slow` marker)
in its PROGRESS entry. The gate runs without marker filters.

### P03-C01 tests/validation/euler1d/test_exact_riemann.py (validation)

`test_star_state_matches_toro_table_4_2[test1..test5]` (slow, because it calls `reference()` on keys that may
stay UNVERIFIED): `t = reference("toro2009_table4_1").value` (array `(5, 7)`), `s = reference(
"toro2009_table4_2").value` (array `(5, 5)`), schema of section 13. For test `k` (row `i = k - 1`, asserted
`t[i, 0] == s[i, 0] == k`): `left = t[i, 1:4]`, `right = t[i, 4:7]`; `star = exact_star_state(left, right,
gamma = 1.4, n_iter = 20, rtol = 1e-15)`; then
`assert_within_band(star.p, ref = s[i, 1], band = s[i, 3], label = f"toro2009_table4_2.test{k}.p_star",
band_kind = ref.band_kind)` and `assert_within_band(star.u, ref = s[i, 2], band = s[i, 4], label =
f"toro2009_table4_2.test{k}.u_star", band_kind = ref.band_kind)` with `ref = reference("toro2009_table4_2")`
(step P sets the entry to `band_kind = "proposed"`); the band of each value is one unit in its last
printed digit (Q3 ruling, docs/decisions/fv.md).
`gamma = 1.4` is the value stated with the tests by Toro; the auditor quotes it in the entry notes.
Also logged (not asserted against the table): `iterations` and `|f(p_*)|` per test. Registry-free companions
are in tests/unit/fv/test_exact_riemann.py (section 5.2). Prerequisite: both keys VERIFIED (build step P);
without them the test raises `UnverifiedReference` and the criterion is reference-blocked by the route of
section 13 (gates.md rules 2 and 3), not weakened.

### P03-C02 tests/verification/fv/test_reconstruction_order.py (verification)

`test_face_value_order[recon]` on periodic `u(x) = sin(2 pi x)` on `[0, 1]`: exact cell averages
`u_i = sin(2 pi x_i) sin(pi h)/(pi h)` (product form, no cancellation), padded with `GhostBC(Periodic)` to the
reconstruction's halo; error `max over faces and both sides |w_minus - u(x_f)|, |w_plus - u(x_f)|`. Levels
N = 32, 64, 128, 256 for every case; `reference_abs = 1`, `n_ops_hint = 60`, floor
`1000 gamma(60) = 6.7e-12`. Prototype (NumPy, same formulas, section 12 finding 1):

| Case | Expected | Errors N = 32 .. 256 | Fit (local) | Margin |
| --- | --- | --- | --- | --- |
| WENO5JS(eps 1e-6) | 5 | 3.41e-05, 1.06e-06, 3.32e-08, 1.04e-09 | 5.001 (5.000, 5.001, 5.002) | 155 |
| WENO5Z(eps 1e-40, q 1) | 5 | 4.85e-06, 1.52e-07, 4.75e-09, 1.48e-10 | 4.999 (4.999, 4.998, 4.999) | 22 |
| UpwindLinear(5) | 5 | 4.82e-06, 1.52e-07, 4.75e-09, 1.48e-10 | 4.997 (4.990, 4.997, 4.999) | 22 |
| ENO(3), UpwindLinear(3) | 3 | 6.27e-04, 7.87e-05, 9.85e-06, 1.23e-06 (both) | 2.997 (2.993, 2.998, 3.000) | 1.8e5 |
| MUSCL x {minmod, van Leer, superbee, MC}, ENO(2) | 2 | 1.28e-02, 3.21e-03, 8.03e-04, 2.01e-04 (all five) | 1.998 (1.996, 1.999, 2.000) | 3.0e7 |
| PiecewiseConstant, UpwindLinear(1) | 1 | 9.79e-02, 4.91e-02, 2.45e-02, 1.23e-02 (both) | 0.999 (0.997, 0.999, 1.000) | 1.8e9 |

`assert_convergence_order(hs, errs, expected = recon.order, reference_abs = 1.0, n_ops_hint = 60)` for every
case. The four MUSCL limiters (and ENO2) give identical maximum errors: for N divisible by 4 the extrema
`x = 1/4, 3/4` of `u` lie on faces, the two cells sharing such a face have equal averages (symmetry), so every
limiter and ENO2 give those cells a zero slope, and the error at
their far face is `|u''| h^2/3 = (2 pi)^2 h^2/3` (13.16 h^2: 1.285e-2 at N = 32, measured 1.28e-2). The second
test below separates the limiters.

`test_muscl_order_on_monotone_data[limiter]` on `u = sin(x)` on `[0, 1]` (no extremum), ghost averages from the
exact function (`u_i = 2 sin(x_i) sin(h/2)/h`), interior faces, levels N = 32, 64, 128, 256,
`reference_abs = sin 1 = 0.84`, `n_ops_hint = 60` (floor 5.6e-12). Prototype: minmod 2.78e-04 .. 4.29e-06,
local 2.010, 2.005, 2.003; van Leer 7.57e-05 .. 1.08e-06, local 2.072, 2.036, 2.018; superbee
2.70e-04 .. 4.27e-06, local 1.989, 1.994, 1.997; MC 7.05e-05 .. 1.07e-06, local 2.021, 2.011, 2.005.

Unordered extra (logged, not gated by an order): WENO5-JS and WENO-Z at N = 512 (3.23e-11, 4.64e-12) still
show order 5 on this function with critical points; the Henrick, Aslam and Powers 2005
(doi:10.1016/j.jcp.2005.01.023) order loss of WENO5-JS at critical points is not visible at these levels with
`eps = 1e-6` (a documented limitation, not a claim).

### P03-C03 tests/invariants/test_tvd.py (invariants)

Scoped exception to the `registry.select` parametrize rule (as tests/invariants/test_ssp.py in Phase 02): the
file tests limiter and scheme properties and parametrizes over limiter classes; decision record in step 0.

- `test_limiter_in_sweby_region[limiter]` (Hypothesis, `r = st.floats(-1e6, 1e6, allow_nan=False,
  allow_infinity=False)`, 200 examples, plus the fixed points `r in (-1, 0, 0.5, 1, 2, 3, 1e6)`): for `r <= 0`
  `phi(r) == 0` exactly; for `r > 0` the violations `max(phi - min(2r, 2), 0)`, `max(-phi, 0)`,
  `max(max(0, min(r, 1)) - phi, 0)` (second-order lower bound, minmod) and `max(phi - superbee(r), 0)` (upper
  bound) are each `assert_roundoff(..., scale = 2 + |r|, n_ops = 4)`; `phi(1) = 1` at round-off (`scale = 1`,
  `n_ops = 4`). Prototype: maximum violation 0.0 on 100001 points of `[-5, 10]` for all four limiters.
- `test_slope_matches_phi[limiter]` (Hypothesis on `(a, b)`): `slope(a, b) = phi(b/a) a`, `scale = |a| + |b|`,
  `n_ops = 8`.
- `test_unlimited_slope_leaves_sweby_region`: negative control with the test-local Fromm slope
  `phi = (1 + r)/2`: at `r = 10` the violation is `5.5 - 2 = 3.5 >= NEGATIVE_CONTROL_FACTOR x roundoff_atol(4,
  12, float64)`.
- `test_tvd_step_advection[limiter]` (Hypothesis): `LinearAdvection(a = 1)`, `MUSCL(limiter)` + Rusanov
  (the upwind flux for `a > 0`), conservative variables, `n = 64` periodic cells, initial data from the new
  strategy `periodic_step_fields(n = 64, max_steps = 4)` (1 to 4 jumps at cell faces, levels in `[-1, 1]`,
  added to `cfdlab.testing.strategies` with its own unit test), SSPRK3 at `cfl = 0.5`, 40 steps; for every
  step `assert_roundoff(max(TV(u^{k+1}) - TV(u^k), 0), scale = sum_i (|u^{k+1}_{i+1}| + |u^{k+1}_i| +
  |u^k_{i+1}| + |u^k_i|), n_ops = 4 x 3 + n)` with the periodic total variation of P02-C03. Theory: a Sweby
  limiter makes the forward-Euler MUSCL update TVD for `nu <= 1/2` (Harten 1983 lemma with incremental
  coefficients `C = nu (1 + (phi(r_i)/r_i - phi(r_{i-1}))/2) <= 2 nu`), and SSPRK3 inherits it (SSP coefficient
  1, Gottlieb, Shu and Tadmor 2001). One jitted step function per limiter (fixed shapes), so 200 examples cost
  one compile.
- `test_tvd_two_pulses[limiter][cfl]`, `cfl in (0.25, 0.5)`, deterministic: the P02-C03 two-pulse data
  (`n = 100`, `TV(u0) = 3.0`), 100 steps, same assertion. Prototype: largest per-step increase 0.0 to
  1.33e-15 (MC at 0.5) for all four limiters at both CFL numbers.
- `test_unlimited_scheme_not_tvd`: same two-pulse data with the Fromm slope at `cfl = 0.25`: the largest
  per-step increase is at least `NEGATIVE_CONTROL_FACTOR` times its round-off tolerance (prototype +0.107,
  tolerance about 1e-11). Measured for context (not asserted): superbee and MC first violate TVD between
  `cfl = 0.6` and `0.8` (+2.97e-4 and +1.51e-4 at 0.8), van Leer at 1.0.

### P03-C04 tests/unit/fv/test_riemann_properties.py (unit)

Fluxes: `Rusanov()`, `HLL()`, `HLLC()` (Euler only), `Roe("none")`, `Roe("harten", delta = 0.5)`. Laws:
`Euler1D(1.4)` with Hypothesis pairs from `riemann_problems()` (primitive, converted) filtered in the test with
`.filter(no_vacuum)`, `no_vacuum(l, r) = (u_R - u_L < 2 (c_L + c_R)/(gamma - 1))` (the pressure positivity
condition, the same rule that `exact_star_state` enforces; the strategy itself is unchanged; prototype: 91.5
percent of draws kept, so Hypothesis' filter health check is not triggered), `Burgers()` and
`LinearAdvection(1.0)` with `st.floats(-3, 3)` pairs. 200 examples per (flux, law). Scale for every flux
identity: `S_F = max over components (|f(u_L)| + |f(u_R)| + S (|u_L| + |u_R|))` with the spectral radius `S`
of section 5.1, `n_ops = 100`.

- `test_consistency[flux][law]`: `F(u, u) = f(u)` at round-off (`scale = S_F` with `u_L = u_R = u`,
  tolerance `10 gamma(100) S_F = 1.1e-13 S_F`). Re-measured on the filtered `riemann_problems()` distribution
  (20000 draws, uniform in the strategy's ranges, and a log-uniform variant): `max defect / S_F` 0 (Rusanov, both
  Roe), 5.3e-17 (HLL), 2.0e-16 (HLLC), so at most 0.002 of the tolerance; 0 for every scalar case.
- `test_conservation[flux][law]`: on a periodic random array of `n = 16` admissible states, the face fluxes of
  `FiniteVolume1D.face_fluxes` (PC, conservative variables) give `sum_i (F_{i+1/2} - F_{i-1/2}) = 0` at
  round-off (`scale = 2 sum_i |F_{i+1/2}|`, `n_ops = 2 n`), and the flux leaving cell `i` is the flux entering
  cell `i + 1` bitwise (one evaluation per face).
- `test_mirror_symmetry[flux][law]` (Euler, Burgers): `F(M u_R, M u_L) = -M F(u_L, u_R)` with
  `M = diag(1, -1, 1)` (Euler) or `M = -1` (Burgers); linear advection is excluded because reflection reverses
  the wind. Re-measured on the same filtered distribution: `max defect / S_F` 0 (Rusanov, HLL), 2.8e-16
  (HLLC), 6.5e-16 (both Roe), at most 0.006 of the tolerance; no NaN in any draw.
- `test_hllc_rejects_scalar_law`: ValueError for Burgers and advection.

### P03-C05 tests/unit/fv/test_contact_entropy.py (unit)

- `test_stationary_contact_exact[flux][recon]`, flux in `{HLLC, Roe("none"), Roe("harten", 0.5)}`, recon in
  `{PiecewiseConstant, MUSCL(Minmod), WENO5Z(1e-40, 1)}`, primitive variables: `n = 100` cells on `[0, 1]`,
  `Extrapolate` sides, `rho = 1` for `x < 1/2` and `0.1` otherwise, `v = 0`, `p = 1`, SSPRK3 with
  `dt = 0.4 h/max c`, 100 steps: `assert_roundoff(max |u - u0|, scale = max |u0| = 2.5, n_ops = 100 x
  ops_per_step)`. Prototype maxima 0.0 to 6.4e-15 (HLLC with WENO-Z).
- `test_contact_diffused_by_rusanov_hll[flux]` (negative control): same data with Rusanov and HLL:
  `max |u - u0| >= NEGATIVE_CONTROL_FACTOR x` the round-off tolerance above (prototype 0.30 to 0.45).
- `test_roe_without_fix_keeps_expansion_shock`: the stationary expansion shock, built from the normal-shock
  relations at `M = 2` (left: the subsonic post-shock state, right: the supersonic state `rho = 1, p = 1,
  v = 2 sqrt(1.4)`; both computed in the test from the textbook relations, not looked up), satisfies
  Rankine-Hugoniot with speed 0, so its jump is a Roe eigenvector with `lam~_1 = 0`. With
  `Roe("none")`, PC, `Extrapolate`, `n = 400`, `t_end = 0.1`, `cfl = 0.5`: `assert_roundoff(max |u - u0|,
  scale = max |u0|, n_ops = n_steps x ops_per_step)` (prototype 8.9e-16 and, re-measured for revision 2 with
  N = 1600, 2.7e-15: the entropy-violating jump persists).
- `test_harten_fix_removes_expansion_shock_euler`: same data with `Roe("harten", 0.5)`: the largest density
  jump between neighbouring cells left of the contact (`x < 1/2 + u_* t/2`, `u_*` from `exact_star_state`)
  decays like `h`: `assert_convergence_order(hs, jumps, expected = 1, reference_abs = 1.667` (the initial
  jump), `n_ops_hint = 1)` over N = 200, 400, 800, 1600. Prototype (constant `delta = 0.5`): jumps 6.818e-02,
  3.126e-02, 1.539e-02, 7.805e-03, fit 1.040 (local 1.125, 1.022, 0.980); N = 100 (1.818e-01, local 1.415) is
  pre-asymptotic and excluded. Floor `1000 gamma(1) x 1.667 = 1.85e-13`; finest jump 7.805e-3, margin 4.2e10.
  Without the fix the jump stays 1.6667 at every N and the L1 density error against the exact entropy solution
  stays at 7.8e-2.
- `test_harten_fix_removes_expansion_shock_burgers`: `u = -1 | 1` on `[-1, 1]`, `t_end = 0.5`, `dt = 0.5 h`:
  `Roe("none")` keeps the jump 2 exactly (round-off, as above), `Roe("harten", 0.5)` gives the largest jump
  `assert_convergence_order(expected = 1, reference_abs = 2, n_ops_hint = 1)` over N = 400, 800, 1600, 3200
  (prototype with `delta = 0.5`: 1.0665e-02, 5.1785e-03, 2.5482e-03, 1.2630e-03, fit 1.026, local 1.042, 1.023,
  1.013). Floor `1000 gamma(1) x 2 = 2.2e-13`; finest jump 1.263e-3, margin 5.7e9.
- `test_fix_does_not_touch_contact_field`: `Roe("harten", 0.5)` on a pure contact pair (equal `v = 0` and `p`)
  returns the `Roe("none")` flux bitwise.

### P03-C06 tests/invariants/test_conservation.py (invariants; gate `-k fv1d`)

Parametrized over `registry.select(family = "fv", invariant = "conservation")` (ids are the keys, all containing
`fv1d`):

- `test_conservation_fv1d_smoke[entry]`: `CATALOG["conservation"](entry, entry.smoke_case())`
  (`scale = max |totals|`, `n_ops = 16 x ops_per_step`; Euler: `scale = 2.6`, tolerance 2.7e-9). Prototype
  (JAX, cfdlab `SSPRK3` and `integrate`): drift 8.9e-16 to 1.8e-15 for six Euler combinations.
- `test_conservation_fv1d_discontinuous[entry]`: `make_model(cls, n = 100, boundary = "periodic", ...)`, data
  with jumps (advection: the P02-C03 two pulses; Burgers: `1` on `(0.25, 0.75)`, `0` elsewhere, which forms a
  shock and a rarefaction; Euler: Sod states inside `(0.25, 0.75)` and the right Sod state outside, a periodic
  double Riemann problem), `cfl = 0.5`, 200 steps through `integrate`. Per component `c`:
  `assert_roundoff(|T_c(final) - T_c(0)|, scale = max over steps of h sum_i |u_{i,c}|` (summed magnitudes,
  because the Euler momentum total is 0), `n_ops = 200 x ops_per_step)`. Prototype (NumPy, the 12 row
  combinations, primitive variables for Euler): every run finite; largest drift over the 200 steps 2.4e-15 to
  3.8e-15 for the scalar rows (scale 0.35 and 0.50) and 8.7e-15 to 1.0e-14 for the Euler rows (scale 1.375);
  tolerances 2.4e-9 (advection) to 2.8e-8 (Euler).

### P03-C07 tests/invariants/test_positivity.py (invariants; gate `-k euler1d`)

Every test function name contains `euler1d`. Tests that call `reference()` carry `@pytest.mark.slow`
(conductor ruling, section 13): the fast tier and the stop hook stay green while the key may be UNVERIFIED, and
`gate.py --check` runs the whole file without marker filters.

- `test_positivity_euler1d_toro_test2[entry]` (slow) over `registry.select(equations = "euler1d", invariant =
  "positivity")` (3 rows): `t = np.atleast_2d(reference(KEY).value)` with the module constant `KEY`
  hard-coded from the conductor's Q7 record in docs/decisions/fv.md (step R): `"toro2009_table4_1"`, or
  `"einfeldt1991_123_problem"` if the record says the substitution is used, the single row with `t[:, 0] == 2` (selected on the test column, no
  row-index assertion; exactly one match is asserted) gives `left = row[1:4]`, `right = row[4:7]` (primitive
  `rho, u, p`, section 13 schema);
  `case = riemann_case(cls, left, right, n = 100, x0 = 0.5, t_end = 0.15, cfl = 0.5, gamma = 1.4)`;
  `CATALOG["positivity"](entry, case)`. Domain, `x0`, `t_end`, `n` and `cfl` are run configuration, not
  reference values (the claim does not depend on them; `t_end = 0.15` lets both rarefactions develop the
  near-vacuum centre). Prototype minima over the run (rho / p), primitive variables: Rusanov PC
  2.70e-2 / 8.14e-3, HLL MUSCL-minmod 2.73e-2 / 6.66e-3, HLLC MUSCL-superbee 2.99e-2 / 3.70e-3; at N = 400
  1.93e-2 / 4.81e-3, 1.86e-2 / 3.85e-3, 2.03e-2 / 2.40e-3.
- `test_positivity_euler1d_toro_test2_n400[entry]` (slow): the same at `n = 400`.
- `test_roe_euler1d_loses_positivity_toro_test2` (slow): negative control for the check itself. The Roe row
  `fv1d.euler.roe_harten.muscl_vanleer.ssprk3` (which does not claim positivity) on the same case:
  (a) `CATALOG["positivity"]` raises `ToleranceError` from `assert_positive`; (b) the cause is asserted directly
  from an eager step-by-step run of the same case: at the first step whose state has a non-finite entry or a
  pressure or density `<= 0`, that condition holds, and it occurs within the first 2 steps. Re-measured for
  revision 2 with the section 5.1 formulas (NumPy, constant `delta = 0.5`, case-builder `dt` rounded to
  `t_end/n_steps`): after stage 1 of step 1 the minimum pressure is -7.20e-2, after step 1 it is -7.38e-3 with
  every entry finite, and the state is non-finite after step 2; PC and MUSCL-van Leer give the same values, and
  `Roe("none")` and `Roe("harten", 0.5)` are identical here because at the initial interface the Roe-averaged
  acoustic speeds are `-+c~ = -+1.166`, with `|lam| > delta`, so the fix is inactive. (With `dt` not rounded the
  first-step minimum is -9.97e-3, NaN again in step 2.) Revision 1's statement that the fixed Roe row goes NaN in
  step 1 does not reproduce: the first step is finite with negative pressure; the NaN follows in step 2.
- `test_positivity_rows_euler1d_are_the_expected_set`: the selected keys are exactly the three of section 9, so
  a row cannot drop its claim silently.

### P03-C08 tests/verification/fv/test_von_neumann.py (verification)

Linear schemes only (the von Neumann factor is exact for linear translation-invariant schemes on a periodic
grid; WENO and limited MUSCL are nonlinear). Subjects: `UpwindLinear(1)`, `UpwindLinear(3)`,
`UpwindLinear(5)`, each with `LinearAdvection(1.0)`, Rusanov (upwind for `a > 0`), `n = 64` periodic cells,
SSPRK3 through `integrate`, 50 steps.

Prediction (Charney, Fjortoft and von Neumann 1950, doi:10.3402/tellusa.v2i4.8607): for the mode
`exp(i k x)`, `theta = k h`, the semi-discrete symbol is `sigma(theta) = (1 - exp(-i theta)) P(theta)` with
`P(theta) = sum_k c_k exp(i k theta)` from `UpwindLinear.coefficients()`, and one step multiplies the mode by
`G = R(-nu sigma(theta))`, `R(z) = 1 + z + z^2/2 + z^3/6` (from `cfdlab.time.tableaus.stability_function(
SSPRK3_TABLEAU, z)`, Phase 02). Measurement: initial cell averages `sin(k x_i) sin(theta/2)/(theta/2)`,
`g = fft(u_50)[m]/fft(u_0)[m]`.

- `test_amplification_matches_prediction[order][m][cfl]`, `m in (1, 4, 8)`, `cfl in (0.5, 0.9)`:
  `assert_roundoff(|g - G^50|, scale = 1, n_ops = 50 x 3 x (order + 4) + 6 n)`; and, for the two quantities the
  criterion names, `assert_roundoff(| |g| - |G|^50 |, ...)` (amplitude error) and
  `assert_roundoff(|G|^50 |arg(g / G^50)|, ...)` (phase error weighted by the amplitude, so a vanishing mode
  cannot hide a phase defect), same scale and `n_ops`. Prototype: complex defects 1.1e-20 to 8.4e-15
  (tolerances 1.3e-12 at `order = 1` to 1.9e-12 at `order = 5`), for predicted amplitudes `|G|^50` from
  1.2e-6 (order 1, `m = 8`, `cfl = 0.9`) to 0.999988 (order 5, `m = 1`, `cfl = 0.5`) and phase errors
  `arg(G^50 exp(i k a t))` from -2.26 to +2.01 rad (order 5, `m = 1`: -4.6e-7).
- `test_prediction_matches_closed_forms`: `sigma` for order 1 equals `1 - exp(-i theta)` and the order-3 and
  order-5 symbols equal the closed forms derived in the test with SymPy from the coefficients (exact); the
  modified-wavenumber leading error is `O(theta^{order+1})` (SymPy series).

### P03-C09 tests/verification/fv/test_burgers_shock.py (verification)

Parametrized over `registry.select(equations = "burgers1d")` (3 rows). Riemann data `u_L = 1`, `u_R = 0`,
`x0 = 0.25` on `[0, 1]`, `Extrapolate` sides, `t_end = 1`, `dt = 0.4 h` (CFL 0.4 for `max |u| = 1`),
levels N = 200, 400, 800, 1600 (`n_steps = 2.5 N`, snapshots every `n_steps/20` steps, a multiple of 5 so
that `s dt/h = 1/5` makes every snapshot a whole number of cell shifts of the discrete travelling wave).
Rankine-Hugoniot speed `s = (f(u_L) - f(u_R))/(u_L - u_R) = 1/2`, computed in the test from the flux (derived,
no registry key).

- `test_mass_centroid_moves_at_rh_speed[entry]`: `x_m(t) = (h sum_i u_i - u_R)/(u_L - u_R)` equals
  `x0 + s t` at every snapshot: `assert_roundoff(max_k |x_m(t_k) - x0 - s t_k|, scale = 1, n_ops = n_steps x
  ops_per_step)`. This is the discrete conservation law with consistent boundary fluxes `F(u, u) = f(u)`
  (Lax and Wendroff 1960, doi:10.1002/cpa.3160130205). Prototype maxima over the 20 snapshots: Rusanov PC
  1.3e-14 (N = 200) and 2.9e-14 (N = 400), HLL WENO5-JS 5.3e-15 and 5.7e-15, Roe-Harten superbee
  (`delta = 0.5`) 6.7e-16 to 7.2e-16 (N = 200 to 1600); tolerance `10 gamma(500 x 60300) x 1 = 3.3e-8` at N = 200. The non-conservative negative control below misses by 0.5.
- `test_shock_speed_rankine_hugoniot[entry]`: crossing positions `x_c(t_k)` of the level `(u_L + u_R)/2` (linear
  interpolation between the two cells that bracket it, rightmost crossing), least-squares slope over
  `t_k >= t_end/2`: `assert_roundoff(s_fit - s, scale = 4, n_ops = n_steps)`, where `scale = 2 L / W` with
  domain length `L = 1` and fit window `W = t_end/2 = 0.5` (a position error of size `u L` at both ends of the
  window moves the slope by at most `2 u L / W`). Tolerance `roundoff_atol(n_steps, 4) = 10 gamma(n_steps) x 4`:
  2.2e-12 (N = 200, 500 steps), 4.4e-12 (N = 400, 1000 steps), 8.9e-12 (N = 800, 2000 steps), 1.8e-11
  (N = 1600, 4000 steps). Gated levels N = 400, 800, 1600. Prototype `|s_fit - s|`: Rusanov PC 2.1e-14,
  4.6e-14, 9.7e-14 (margins 210, 190, 180); HLL WENO5-JS 3.8e-15 to 4.4e-15; Roe-Harten superbee (`delta = 0.5`)
  8.9e-16, 1.1e-15, 9.4e-16. N = 200 is excluded from this test because it is implementation-sensitive: the
  prototype's Rusanov PC gave 9.4e-13 there and an independent implementation (the verifier's) gave 4.2e-12,
  above the 2.2e-12 tolerance, while the finer levels keep margins of 180 or more; the N = 200 error is tens of
  times the N = 400 error, so
  it is the transient of the discrete travelling wave still settling at `t = t_end/2`, not round-off, and the
  test would gate on the transient. (Roe-Harten superbee at N = 200: 7.8e-16.)
- `test_crossing_position_converges[entry]`: `|x_c(t_end) - x0 - s t_end|` with
  `assert_convergence_order(expected = 1, reference_abs = 1, n_ops_hint = n_steps)` (the discrete profile is
  offset by `O(h)`; Jennings 1974, doi:10.1002/cpa.3160270103), levels N = 200..1600, `n_steps` of the finest
  level (4000; floor `1000 gamma(4000) = 4.4e-10`). Prototype local orders 1.00, 1.00, 1.00 for all three
  schemes (Rusanov PC 5.07e-4 .. 6.33e-5, HLL WENO5-JS 1.31e-5 .. 1.64e-6, Roe-Harten superbee with
  `delta = 0.5` 9.72e-6 .. 1.215e-6; smallest margin 2700).
- `test_nonconservative_scheme_has_wrong_speed`: negative control with a test-local model
  `u_t = -u (u_i - u_{i-1})/h` (upwind, non-conservative): `|s_fit - s| = 0.5` (the shock does not move), at
  least `NEGATIVE_CONTROL_FACTOR` times the tolerance; Hou and LeFloch 1994,
  doi:10.1090/S0025-5718-1994-1201068-0.

### P03-C10 tests/verification/euler1d/test_sod_convergence.py (verification)

Row `fv1d.euler.hllc.muscl_superbee.ssprk3` (`registry.get`). Sod 1978 (doi:10.1016/0021-9991(78)90023-2)
configuration: left `(rho, v, p) = (1, 0, 1)`, right `(0.125, 0, 0.1)`, `gamma = 1.4`, `x0 = 0.5` on `[0, 1]`,
`t_end = 0.2`, `Extrapolate` sides, fixed `dt = 0.25 h` (`n_steps = 0.8 N`; CFL at most 0.44 because the maximum
wave speed stays below 1.76). These are the problem definition, not compared values; the compared reference is
`exact_cell_averages(..., n_gauss = 8)` of section 5.2, validated by P03-C01 and its unit tests.

`test_sod_l1_density_order`: `E_N = h sum_i |rho_i - rho_exact,i|`, levels N = 100, 200, 400, 800, 1600,
`assert_convergence_order(hs, errs, expected = 1, reference_abs = 1, n_ops_hint = 1280)` (the finest level's step
count; floor `1000 gamma(1280) = 1.4e-10`, margin 1.2e6). Prototype (NumPy, same scheme, exact split quadrature): 2.837e-03, 1.586e-03,
8.035e-04, 3.597e-04, 1.745e-04, fit 1.019 (local 0.840, 0.981, 1.160, 1.044), monotone. Why order 1 needs a
compressive limiter: the L1 error of a captured contact behaves like `h^{p/(p+1)}` for a scheme of order `p`
because the contact spreads, while shocks contribute `O(h)`; superbee keeps the contact a few cells wide, so
the error is `O(h)`. Measured for context and logged by `test_sod_l1_rates_logged` (asserting only that errors
decrease monotonically): HLLC PC fit 0.657, MUSCL-minmod 0.826, MUSCL-MC 0.866, WENO-Z 0.974 (local down to
0.80 at N = 1600), HLL superbee 1.023.

### P03-C11 tests/ad/test_taylor.py (ad; gate `-k fv1d`)

Parametrized over `registry.select(family = "fv", ...)`; ids are keys and contain `fv1d`. Every case obtains its
`Case` from `require_ad_mode(entry, mode)` (section 8). Euler cases are `slow` (section 12.1 timings).

- `test_taylor_fv1d[entry]`, `mode = "vjp_checkpointed"` (7 rows): `J = case.objective` (reverse mode through
  `integrate` with `checkpoint_inner = True`, 4 snapshots of 4 steps), `g = jax.grad(J)(u0)`, smooth direction
  of section 12.1, `hs = 1e-4 / 2^k`, `k = 0..4`, `assert_taylor_slopes(hs, r0, r1, scale = |J(u0)|)`
  (prototype `p1` 1.997 to 2.000, `r1` at least 400 times the floor; Roe van Leer re-measured with constant
  `delta = 0.5`: 1.997, local 1.978 to 2.009).
- `test_checkpointed_equals_unrolled_fv1d[entry]`, `mode = "vjp_unrolled"` (7 rows): section 8 (Roe van Leer
  with `delta = 0.5`: difference 0.0).
- `test_jvp_dot_vjp_fv1d[entry]`, `mode = "jvp"`, the 7 rows that also declare reverse modes: section 8; it calls
  `require_ad_mode(entry, "jvp")` and `require_ad_mode(entry, "vjp_checkpointed")` before `jax.grad`.
- `test_jvp_taylor_remainders_fv1d[entry]`, `mode = "jvp"`, the 5 `jvp`-only rows, forward mode only:
  section 8 (`r0` order 1 and `p1 - p0 >= 0.5`). Prototype (JAX, `jax.jvp` directional derivative):

  | Row | p0 (local) | p1 (local) | p1 - p0 |
  | --- | --- | --- | --- |
  | advection rusanov muscl_mc | 1.000 (1.000 x4) | 2.188 (2.016, 2.616, 2.000, 2.000) | 1.188 |
  | advection rusanov eno3 | 0.999 (0.996, 1.000 x3) | 2.611 (5.055, 2.000 x3) | 1.612 |
  | burgers roe_harten muscl_superbee | 0.999 (0.997, 0.999, 0.999, 1.000) | 2.001 (2.006, 2.000 x3) | 1.001 |
  | euler hll muscl_minmod | 1.000 (0.999, 1.000 x3) | 2.253 (2.247, 2.246, 2.397, 2.056) | 1.253 |
  | euler hllc muscl_superbee | 1.000 (1.000 x4) | 1.622 (1.706, 1.434, 1.684, 1.730) | 0.622 |

  ENO3 is measured (review gap 3) and kept in the `r0` assertion: no stencil switch was crossed in the window
  (the jump in its first local `p1`, 5.06, is the remainder falling from 2.74e-7 to a smooth `O(h^2)` regime);
  if a JAX build crosses a switch, `r0` jumps by `O(1)` relative to `h` and the test fails, which is the
  intended detection, not a reason to drop the row.
- `test_undeclared_ad_modes_raise_fv1d[entry][mode]`: section 8 (22 cases).

### Unit tests without a gate criterion

tests/unit/fv/{test_laws.py, test_limiters.py, test_reconstruction.py, test_fluxes.py, test_exact_riemann.py,
test_semidiscrete.py, test_models.py, test_cases.py}, tests/unit/bc/test_bc_ghost.py (Extrapolate cases),
tests/unit/testing/test_invariants.py (section 7), tests/unit/testing/test_strategies.py
(`periodic_step_fields`), tests/unit/registry/test_entries.py (12 keys, unique, factories build, every smoke case
under 10 s and finite). Each follows the D4 checklist. Highlights: `FiniteVolume1D` equals a NumPy reference
update bitwise-to-round-off for each reconstruction on random periodic data; `__check_init__` of every final model
rejects a mismatched component; `translation` holds for every row (generated); `max_stable_dt` equals
`h / max |lam|`.

## 11. Import graph and package exports

| Module | cfdlab imports |
| --- | --- |
| fv/laws.py | none |
| fv/reconstruction/limiters.py | none |
| fv/reconstruction/{constant,muscl,eno,linear,weno}.py | fv.reconstruction.limiters (muscl only) |
| fv/riemann/fluxes.py | fv.laws |
| fv/riemann/exact.py | none |
| fv/semidiscrete.py | core.interfaces, grids.uniform, bc.ghost, fv.laws, fv.reconstruction.*, fv.riemann.fluxes |
| fv/models.py | core.interfaces, fv.semidiscrete, fv.laws, fv.reconstruction.*, fv.riemann.fluxes |
| fv/cases.py (incl. `fv_objective`, `unrolled_objective`) | core.interfaces, grids.uniform, bc.ghost, time.ssp, time.integrate, fv.models, fv.semidiscrete |
| registry/entries.py | core.interfaces, fv.models, fv.cases |
| registry/admodes.py | core.interfaces (no fv import) |
| testing/invariants.py | (adds) testing.tolerances only |

`cfdlab.fv` never imports `cfdlab.testing`. `registry/entries.py` importing `cfdlab.fv` is new: the registry
package imports `entries`, so `import cfdlab.registry` now loads `cfdlab.fv`, `cfdlab.time` and `cfdlab.grids`;
none of them imports `cfdlab.registry`, so no cycle (tests/unit/test_import_order.py walks every module and
needs no edit). Conductor exports at merge: `cfdlab.fv` re-exports `FiniteVolume1D`, the laws, `FV1D_MODELS`
and `make_model`, `smoke_case`, `riemann_case`; `cfdlab.fv.reconstruction` and `cfdlab.fv.riemann` re-export
their public names; `cfdlab.bc` adds `Extrapolate`.

## 12. Prototype measurements (design evidence)

NumPy prototypes of every law, limiter, reconstruction, flux, the exact solver and the semi-discrete update
(same formulas as sections 3 to 6), plus a JAX prototype of the Euler model on the pinned cfdlab `SSPRK3` and
`integrate` (jax 0.12.0.1), in the worktree's `.scratch/` (deleted before this commit). Toro test states were
entered from memory in the prototype only, as UNVERIFIED design input to measure solver behaviour; no such
value appears in this contract or in any test, which read the registry.

1. Reconstruction orders (P03-C02): clean order 5.00 (WENO), 3.00 (ENO3), 2.00 (MUSCL, ENO2), 1.00 (PC) over
   N = 32..256 on periodic `sin(2 pi x)`; WENO-Z with `eps = 1e-6` and `1e-40` agree to 4 digits.
2. TVD (P03-C03): all four limiters TVD to 1.3e-15 per step at CFL 0.25 and 0.5; unlimited Fromm +0.107 at
   CFL 0.25.
3. Flux identities (P03-C04): consistency and mirror defects at most 1.4e-14 relative on 2000 random Euler
   pairs; HLL divides by zero for `s_L = s_R` with the naive three-way formula (scalar advection), hence the
   clamped form of section 5.1.
4. Positivity (P03-C07): conservative-variable reconstruction gave NaN for all MUSCL and WENO combinations on
   Toro test 2 (N = 100 and 400, CFL 0.5); primitive reconstruction kept `rho, p > 0` for Rusanov, HLL and HLLC
   with PC and all MUSCL limiters (minimum pressures 2.2e-3 to 8.1e-3), and with WENO except HLL WENO-Z at
   N = 400 (NaN at step 3); Roe gave `p < 0` after one step in every combination: -7.4e-3 (PC, all MUSCL limiters, N = 100), -9.7e-3
   (PC and MUSCL, N = 400), -3.3e-2 and -3.5e-2 (WENO-Z, N = 100 and 400), -9.2e-2 and -9.6e-2 (WENO5-JS, N = 100
   and 400).
5. Sod L1 density orders (P03-C10), HLLC unless stated, N = 100..1600: PC 0.657, minmod 0.826, MC 0.866,
   superbee 1.019, WENO-Z 0.974, HLL superbee 1.023.
6. Exact Riemann solver: Newton from the two-rarefaction guess reaches a relative change below 1e-15 within
   1 to 6 iterations for the five Toro tests (test 2 in 1, because the guess is exact for two rarefactions);
   `|f(p_*)|` 1.1e-16 to 1.4e-14.
7. Contact and entropy fix (P03-C05), Harten 1983 fix with a constant `delta` on the acoustic fields, Euler
   stationary expansion shock, largest fan jump over N = 200..1600: `delta = 0.2` erratic (local 2.12, 1.55,
   1.20, fit 1.615, a sonic-point entropy glitch survives to N = 400), `delta = 0.5` fit 1.040 (local 1.125, 1.022,
   0.980), `delta = 1.0` fit 0.959 (local 0.967, 0.956, 0.955). Burgers `-1 | 1`, N = 400..3200: `delta = 0.2`
   fit 1.105 (local 1.185, 1.090, 1.046), `delta = 0.5` fit 1.026. Both Roe rows therefore use `delta = 0.5`.
   The contact stays exact with the fix (4.4e-16 after 100 steps, PC). Revision 1 had scaled `delta` by the
   local spectral radius (a Harten-Hyman variant); revision 2 follows KICKOFF's "Harten entropy fix" with the
   constant of Harten 1983.
8. Entropy (CATALOG): total entropy strictly decreasing per step for first-order Rusanov and HLL on smooth
   periodic Burgers and Euler data over 200 steps (largest increment -2.0e-4), +5.1e-7 for WENO-Z on Euler. On
   the smoke data of section 6.3 (16 steps): largest per-step change -3.0e-5 (Burgers Rusanov PC, entropy scale
   0.132) and -3.3e-4 (Euler Rusanov PC, scale 0.609); tolerances of order 1e-10 x scale.
9. AD (P03-C11): see section 12.1.
10. Burgers shock (P03-C09): mass centroid exact, fitted speed exact to 1e-13, crossing offset order 1.00; the
    non-conservative scheme keeps the shock at rest (speed error 0.5).
11. Translation (generated invariant): for all 12 row combinations on the smoke data, a one-cell roll commutes
    with 16 SSPRK3 steps bitwise (maximum difference 0.0).

### 12.1 AD measurements (JAX, smoke-case size n = 64, 4 x 4 SSPRK3 steps)

Probe: the smoke-case configuration of section 6.3 (generic data, `cfl = 0.5`, 4 snapshots of 4 steps), JAX
models with the formulas of sections 3 to 6 on the pinned `SSPRK3` and `integrate`, objective of section 6.3.
Columns: gradient with `checkpoint_inner = True` versus `False`; jvp versus `grad . d` (white-noise `d`); Taylor
fit `p1` of the first-order remainder over `hs = 1e-4 / 2^k`, `k = 0..4`, with the smooth direction
`d_c(x) = sum_{m=1..3} (a_{cm} sin(2 pi m x) + b_{cm} cos(2 pi m x))`, `(a, b) = jax.random.normal(key(0), (2, 3,
ncomp))` (`p0` was 0.999 to 1.000 in every run).

| Row | max abs(g_ckpt - g_plain) | abs(jvp - grad . d) | p1 (local) | Declared |
| --- | --- | --- | --- | --- |
| advection rusanov pc | 0.0 | (not run) | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| advection rusanov muscl_mc | 0.0 | (not run) | 2.188 (2.016, 2.616, 2.000, 2.000) | jvp |
| advection rusanov eno3 | (no reverse run) | (no reverse run) | 2.611 (5.055, 2.000 x3), jvp-only probe, revision 2 | jvp |
| advection rusanov weno5z | 8.3e-17 | (not run) | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| burgers rusanov pc | 0.0 | (not run) | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| burgers roe_harten muscl_superbee | (no reverse run) | (no reverse run) | 2.001 (2.006, 2.000 x3), jvp-only probe | jvp |
| burgers hll weno5js | 5.3e-16 | (not run) | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| euler rusanov pc | 6.9e-18 | 2.2e-16 | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| euler hll muscl_minmod | 2.8e-17 | 3.3e-16 | 2.253 (2.247, 2.246, 2.397, 2.056); `h0 = 1e-5`: 1.725 | jvp |
| euler hllc muscl_superbee | 2.1e-17 | 3.3e-16 | 1.622 (1.706, 1.434, 1.684, 1.730) | jvp |
| euler hllc weno5z | 1.2e-15 | 1.7e-16 | 2.000 (2.00 x4) | jvp, vjp_unrolled, vjp_checkpointed |
| euler roe_harten muscl_vanleer | 0.0 | 2.8e-16 | 1.997 (1.978, 1.993, 2.009, 2.004) | jvp, vjp_unrolled, vjp_checkpointed |

Maximum gradient entries 5.5e-2 to 6.4e-2 (Euler); `|grad . d|` 0.30 to 0.36 (Euler). Remainders `r1` from
about 3e-8 (`h = 1e-4`) to 7e-11 (`h = 6.25e-6`), at least 400 times the Taylor floor `1000 u |J0|` (1.6e-13 for
Euler, `J0 = 1.461` to `1.463`; 4.1e-14 for Burgers, `J0 = 0.369`).

Rule for `ad_modes` (decision record fv.md (v)): reverse modes are declared for rows whose reconstruction is
smooth in the data away from measure-zero sets reached only through extrema of the solution (piecewise constant,
van Leer, WENO5-JS, WENO-Z) and whose smoke-case Taylor fit passed; rows with a piecewise-linear limiter
(minmod, superbee, MC: kinks at `r = 1/3, 1/2, 1, 2, 3` inside the smooth region) or ENO (the stencil choice
makes the face value discontinuous in the data) declare `jvp` only. The Burgers superbee row passed the probe
but is not declared, because the rule, not a lucky direction, decides. Revision 2 re-ran the five `jvp`-only rows
with forward mode only (`jax.jvp` derivative, P03-C11 table), giving the same `p1` to 3 digits, and the Roe van
Leer row with the constant Harten `delta = 0.5` (`p1` 1.997, checkpointed versus plain gradient 0.0,
`|grad . d - jvp|` 2.8e-16). Both Roe rows in the table are these constant-`delta = 0.5` values; the Euler Roe
row's reverse-mode declaration rests on them (van Leer reconstruction, Taylor fit 1.997 within the 0.15 band,
gradients equal at round-off).

Findings that changed the design:

- White-noise directions fail the Taylor test for every limited or switched scheme: with `hs = 1e-2 / 2^k` on
  symmetric data `sin(2 pi x)`, only Rusanov PC passed (`p1` 1.999); HLL minmod 1.012, HLLC superbee 1.557,
  Roe van Leer 1.613, HLL WENO5-JS 1.714, HLLC WENO-Z 1.950 with erratic local slopes; with `h0 = 1e-4` and
  white noise on generic data, HLL minmod 1.817 and HLLC WENO-Z 1.578. A random-normal perturbation changes the
  cell differences by about `h` itself, while the differences of the smooth data are about 0.02, so switches are
  crossed inside the window; a smooth direction changes them by `O(h dx)`.
- On the symmetric data, `|g_ckpt - g_plain|` was 1.4e-4 (HLL minmod), 1.7e-4 (HLLC superbee) and 3.3e-5 (Roe
  van Leer), while WENO and PC rows agreed to 6.6e-16. Hypothesis (not isolated): the symmetric data create exact
  ties (`|a| = |b|` in a limiter, equal wave speeds in a `max`), and the rematerialized forward pass rounds
  differently and takes the other branch. With the generic data every row agrees to 1.2e-15, which is why the
  smoke data are generic.
- Compile plus four evaluations took 39 to 270 s per Euler row with three processes in parallel (1 to 10 s for
  the scalar rows), so the Euler AD tests are planned `slow`.

## 13. Reference keys

| Key | Status (2026-11-19) | Used by | Needed content |
| --- | --- | --- | --- |
| `toro2009_table4_1` | UNVERIFIED (seed, value nan) | P03-C01, P03-C07 | Toro 2009 Table 4.1: initial states `rho_L, u_L, p_L, rho_R, u_R, p_R` of tests 1 to 5 |
| `toro2009_table4_2` | UNVERIFIED (seed, value nan) | P03-C01 | Toro 2009 Table 4.2: exact star values of tests 1 to 5 as printed (at least `p_*`, `u_*`) |

Data schema (fixed now; the auditor fills values, never columns). Each key becomes a table entry with
`data = "data/<key>.csv"`, its `sha256`, `status`, `source`, `locator`, verbatim `quote` and `notes`; the entry's
`band` is left at `nan` because the bands are per value. `reference(key).value` is then
`np.loadtxt(path, delimiter=",", comments="#")`, so every header and provenance line starts with `#`:

```text
# key: toro2009_table4_1
# source: Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., Springer 2009, Table 4.1
# gamma = 1.4 (quoted in notes); one row per test, values exactly as printed
# columns: test, rho_L, u_L, p_L, rho_R, u_R, p_R
1, <rho_L>, <u_L>, <p_L>, <rho_R>, <u_R>, <p_R>
...  (rows for tests 2 to 5)
```

```text
# key: toro2009_table4_2
# source: Toro 2009, Table 4.2 (exact star values of tests 1 to 5)
# columns: test, p_star, u_star, p_star_unit, u_star_unit
# *_unit = one unit in the last printed digit of the value (for example 0.30313 -> 1e-05)
1, <p_star>, <u_star>, <p_unit>, <u_unit>
...  (rows for tests 2 to 5)
```

Column indices used by the tests: Table 4.1 array `(5, 7)`: 0 test, 1 `rho_L`, 2 `u_L`, 3 `p_L`, 4 `rho_R`,
5 `u_R`, 6 `p_R`. Table 4.2 array `(5, 5)`: 0 test, 1 `p_star`, 2 `u_star`, 3 `p_star_unit`, 4 `u_star_unit`. A
unit test of the schema (tests/unit/fv/test_cases.py, step 9, using a temporary CSV with placeholder numbers
that are not reference values) checks `np.loadtxt` parses this layout into these shapes. Star densities, if the
table prints them, are not part of the key (P03-C01 tests `p_*` and `u_*`, the seed locator's content); adding
them later is an amendment. `band_kind = "proposed"` (Q3 ruling) with the decision entry docs/decisions/fv.md
(vi): the band is the printed precision of the table, one unit in the last digit, which covers both rounding and
truncation of the printed value. The auditor must also confirm that the star values are in Table 4.2 (the
criterion and the seed locator say so); if they are in a neighbouring table, the locator records the true table
and the key name stays (phase_gates.json is not edited).

Reference route (docs/decisions/gates.md, human standing rules of 2026-11-19):

- Rule 1 (derivable values) does not apply. Table 4.1 holds chosen initial data, which no formula produces.
  Table 4.2 holds the root `p_*` of the nonlinear pressure function and the `u_*` that follows from it; it has no
  closed form, and "deriving" it would mean running the Newton iteration of `exact_star_state`, the code that
  P03-C01 exists to validate, so the solver would be checked against itself.
- Rule 2 (inaccessible tabulated values): the auditor tries, in this order, and records each attempt and its
  outcome in `notes`: (1) Toro's own pages and the publisher's companion or benchmark pages for the book (for
  example a NUMERICA or book-companion page publishing the test data; only pages by the author or publisher count);
  (2) arXiv or an open-copy search (an author-posted copy of the chapter or of a paper by Toro that prints the same
  tables as the book); (3) the Springer preview of chapter 4 of Toro 2009 (doi:10.1007/b79761, link.springer.com
  chapter preview pages) and the Google Books preview of the 3rd edition; archive.org counts only where it offers
  an open preview, never a borrow-only copy; (4) for test 2 only, Einfeldt, Munz, Roe and Sjogreen 1991
  (doi:10.1016/0021-9991(91)90211-3), the primary source of the 1-2-3 problem. Any copy of an edition other than
  the 3rd is checked to print the same tests. Item (4) can verify at most the test-2 row of Table 4.1, not the whole key: if Toro's table stays
  unreadable but Einfeldt et al. state the 1-2-3 data, the auditor records them as a separate key
  `einfeldt1991_123_problem` (same CSV columns, one row; its test column holds 2, the Toro test number of the
  same problem, so the P03-C07 selection `t[:, 0] == 2` is unchanged; `np.loadtxt` returns a 1D array for one
  row, which the tests pass through `np.atleast_2d`), and the P03-C07 tests read that key instead, a
  substitution recorded in docs/decisions/fv.md and reviewed by the gate verifier (open question Q7).
- Seed-test bookkeeping (docs/decisions/gates.md, main 6b54a1b): the commit of step P that changes a registry
  entry also updates `tests/harness/test_provenance.py` in the same commit: each VERIFIED key goes into
  `VERIFIED_KEYS` with `method = "tabulated"` (rule 2; the registry entry carries `method = "tabulated"` too),
  a substitute key such as `einfeldt1991_123_problem` also goes into `ADDED_KEYS`, and a seed key split into
  sub-keys goes into `SPLIT_KEYS`. No separate build step is needed. Step P also sets `band_kind = "proposed"`
  on `toro2009_table4_2`.
- Failure branch (rule 2, then rule 3): if a key stays UNVERIFIED, the conductor writes a BLOCKERS.md entry
  (commands, sources tried, outcome) and runs
  `uv run python scripts/gate.py --block 03 P03-C01 --kind reference --reason "<key> UNVERIFIED: <sources tried>"`,
  and the same for P03-C07 if it still depends on an UNVERIFIED key (none if `einfeldt1991_123_problem` is
  VERIFIED and accepted under Q7). Steps 18 and 23 are written, reviewed and committed anyway (their tests raise
  `UnverifiedReference` until the keys are VERIFIED), and Phase 03 closes as `passed_with_blocks` (rule 3),
  which counts as green for Phase 04. When a key is later VERIFIED, `gate.py --unblock 03 CID` and `--check 03`
  follow.
- Fast tier (conductor ruling, recorded by step 0 in docs/decisions/fv.md (vii)): every test that calls
  `reference()` on a key that may stay UNVERIFIED carries `@pytest.mark.slow` (the C01 test and the three C07
  tests that read Table 4.1). The fast tier and the stop hook stay green; `gate.py --check` runs the whole file
  without marker filters, so a reference-blocked criterion shows as "blocked: unverified reference".

No other key is needed. Derived without the registry (Appendix G rule): the Rankine-Hugoniot speed, the
normal-shock relations of the expansion-shock data, the von Neumann factors (SymPy), the Sweby bounds, the
Sod exact solution (computed by the exact solver), the TVD CFL bound 1/2.

Algorithm references (all resolved on doi.org, `responseCode 1`, 2026-11-19; titles checked on Crossref):
Toro 2009 doi:10.1007/b79761; LeVeque 2002 doi:10.1017/CBO9780511791253; Godunov 1959 (Mat. Sb. 47(89),
271-306, no DOI); Lax and Wendroff 1960 doi:10.1002/cpa.3160130205; Rusanov 1961 (English 1962)
doi:10.1016/0041-5553(62)90062-9; van Leer 1974 doi:10.1016/0021-9991(74)90019-9; van Leer 1977
doi:10.1016/0021-9991(77)90095-X; van Leer 1979 doi:10.1016/0021-9991(79)90145-1; Sod 1978
doi:10.1016/0021-9991(78)90023-2; Roe 1981 doi:10.1016/0021-9991(81)90128-5; Harten 1983
doi:10.1016/0021-9991(83)90136-5; Harten, Lax and van Leer 1983 doi:10.1137/1025002;
Osher 1984 doi:10.1137/0721016; Sweby 1984 doi:10.1137/0721062; Roe 1986
doi:10.1146/annurev.fl.18.010186.002005; Harten, Engquist, Osher and Chakravarthy 1987
doi:10.1016/0021-9991(87)90031-3; Tadmor 1987 doi:10.1090/S0025-5718-1987-0890255-3; Einfeldt 1988
doi:10.1137/0725021; Shu and Osher 1988 doi:10.1016/0021-9991(88)90177-5; Shu and Osher 1989
doi:10.1016/0021-9991(89)90222-2; Einfeldt, Munz, Roe and Sjogreen 1991 doi:10.1016/0021-9991(91)90211-3;
Toro, Spruce and Speares 1994 doi:10.1007/BF01414629; Hou and LeFloch 1994
doi:10.1090/S0025-5718-1994-1201068-0; Jiang and Shu 1996 doi:10.1006/jcph.1996.0130; Perthame and Shu 1996
doi:10.1007/s002110050187; Batten, Clarke, Lambert and Causon 1997 doi:10.1137/S1064827593260140; Henrick,
Aslam and Powers 2005 doi:10.1016/j.jcp.2005.01.023; Borges, Carmona, Costa and Don 2008
doi:10.1016/j.jcp.2007.11.038; Jennings 1974 doi:10.1002/cpa.3160270103; Charney, Fjortoft and von Neumann
1950 doi:10.3402/tellusa.v2i4.8607; Gottlieb, Shu and Tadmor 2001 doi:10.1137/S003614450036757X; Griewank
and Walther 2000 doi:10.1145/347837.347846; Higham 2002 doi:10.1137/1.9780898718027. Rejected during the check:
10.1090/S0025-5718-1987-0890256-5 (Shu's TVB paper, not Tadmor) and 10.1007/s002110050203 (a different
Numerische Mathematik paper, not Perthame and Shu).

## 14. Interface proposals

No change to `src/cfdlab/core/interfaces.py`. Considered and rejected for Phase 03:

- IC-2, `AbstractModel.metadata` as an `AbstractVar[SolverMetadata]` (one generic FV model class whose instances
  carry per-row metadata). It would remove the 12 one-line final classes, but it changes every existing model
  (13 classes in cfdlab.testing) from `ClassVar` to a static field and rewrites hierarchy rule (c) to compare
  instance metadata with registry entries. Phase 04 (2D/3D, many more combinations) is the natural place to
  decide it; recorded as open question Q5.
- A defaulted trailing field `Case.positive_parts` for the positivity check. The Protocols of section 7 reach
  the same quantities without touching core, as `free_stream` reads the state layout.

Proposal T1, approved by the conductor (Q2): a new, additive helper in `src/cfdlab/testing/tolerances.py`
(build step T, applied by the conductor because the file is protected; the gate verifier reviews it and marks the
entry). No existing constant, helper or formula changes.

```python
def assert_positive(values: ArrayLike, *, scale: float, label: str) -> None: ...
```

Semantics: `v = np.asarray(values, float)`; `ok = v.size > 0 and bool(np.all(np.isfinite(v))) and
float(np.min(v)) > 0.0`; a NaN or infinite entry fails (it is never silently skipped by `min`); logs
`{"kind": "positive", "label", "min" (nanmin, or nan if every entry is NaN), "argmin", "n_nonfinite",
"ref_abs": scale, "ok"}` through `_log`; raises `ToleranceError` with `min`, `argmin`, `n_nonfinite` and `scale` in
the message. Used by `CATALOG["positivity"]` (section 7).

Draft entry for docs/decisions/tolerances.md (step T writes it verbatim; the gate verifier appends
APPROVED-BY-VERIFIER):

```text
## <date> Phase 03: assert_positive (additive helper, no existing helper or constant changed)

| Helper | Assertion | Basis |
| --- | --- | --- |
| assert_positive(values, *, scale, label) | every value finite and min(values) > 0 | sign condition of the
  Euler equations (density and pressure of an admissible state, Toro 2009 ch. 3; positivity-preserving schemes,
  Perthame and Shu 1996, doi:10.1007/s002110050187); no tolerance: a negative pressure of any size makes the
  sound speed undefined, and NaN or inf fails |

The helper only adds a check and a log record (kind "positive": label, min, argmin, n_nonfinite, ref_abs = scale,
ok), so the magnitude of the closest approach to zero reaches artifacts/test_metrics.jsonl like every other float
assertion. C_ROUNDOFF, ORDER_SLACK, MIN_LEVELS, PLATEAU_FACTOR, N_SIGMA, MIN_R2_EXP and the existing helpers are
unchanged. Tests: tests/unit/testing/test_tolerances.py (positive passes; zero, negative, NaN, inf and empty input
fail; the record is logged with these fields).
```

## 15. Build order

One module (plus its tests) per worker call; each step ends with ruff, ruff format, pyright, its tests and the
fast tier, then a commit `03/<module>: ...`. At most 3 parallel git worktrees branched from main. A step starts
when every step in "Depends on" is merged. Workers never edit package inits, NOTICE, docs/api/index.md,
PROGRESS.md or docs/decisions/phase03-contract-amendments.md (conductor only). Files with more than one writer:
none; tests/unit/testing/test_invariants.py is written only by step 13, docs/decisions/invariants.md,
docs/decisions/index.md (toctree entries `fv`, `phase03-contract-amendments`), the initial docs/decisions/fv.md and the
stub docs/decisions/phase03-contract-amendments.md only by step 0 (later amendments: conductor), src/cfdlab/references/registry.toml, references/data and tests/harness/test_provenance.py only by step
P, docs/decisions/fv.md amendments after step 0 only by the conductor (step R), testing/tolerances.py and
docs/decisions/tolerances.md only by the conductor (step T).

| Step | Module | Tests | Depends on |
| --- | --- | --- | --- |
| 0 | decision records: invariants.md entries "Phase 03 positivity and entropy" (section 7, removed deferred cases and their compensation) and "Phase 03 scoped exceptions" (tests/invariants/test_tvd.py, section 10 C03); new docs/decisions/fv.md with (i) primitive-variable Euler reconstruction (section 12 finding 4), (ii) the Harten 1983 entropy fix with constant `delta = 0.5`, on genuinely nonlinear fields only (section 12 finding 7), (iii) one final class per row (section 6.2), (iv) Roe rows without positivity, (v) AD modes per row and `require_ad_mode` (section 12.1), with the known limitation that a raw `jax.grad` call on a `jvp`-only row is not blocked, (vi) Table 4.2 bands `band_kind = "proposed"`, one unit in the last printed digit (Q3), (vii) conductor ruling: tests that call `reference()` on a key that may stay UNVERIFIED carry `@pytest.mark.slow` (section 13), (viii) the reference route of section 13 under gates.md rules 1 to 3; step 0 also creates docs/decisions/phase03-contract-amendments.md as a stub (title only) and adds `fv` and `phase03-contract-amendments` to the toctree of docs/decisions/index.md so `sphinx-build -W` and tests/harness/test_docs_build.py stay green | `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: `toro2009_table4_1`, `toro2009_table4_2` (and `einfeldt1991_123_problem` if used); entries VERIFIED under rule 2 carry `method = "tabulated"`, `toro2009_table4_2` gets `band_kind = "proposed"`, and the same commit updates `VERIFIED_KEYS` / `ADDED_KEYS` / `SPLIT_KEYS` in tests/harness/test_provenance.py (section 13) | `uv run python scripts/guard_tests.py`; `uv run pytest tests/harness/test_provenance.py -q` | contract OK |
| R | conductor: Q7 record, an amendment in docs/decisions/fv.md naming the key P03-C07 reads (`toro2009_table4_1` or `einfeldt1991_123_problem`) and the outcome per key | none | P |
| T | `assert_positive` (proposal T1, section 14), conductor only, in this order: (i) the conductor drafts the section 14 spec text as the new entry in docs/decisions/tolerances.md (working tree) and a verifier approves that spec text; (ii) the conductor adds the line `APPROVED-BY-VERIFIER: <verdict quoted>` to the entry while docs/decisions/tolerances.md is still unstaged; (iii) the conductor edits testing/tolerances.py (the helper only) and writes its unit tests; (iv) the verifier re-checks the helper diff against the approved spec; (v) the entry, the helper and its unit tests go in a single commit (guard and protect-paths require APPROVED-BY-VERIFIER in that diff). All of this before any step that uses `assert_positive` (step 13 and, through it, 9, 17, 18) | tests/unit/testing/test_tolerances.py (new cases: positive passes; zero, negative, NaN, inf and empty fail; record logged) | contract OK |
| 1 | fv/laws.py | tests/unit/fv/test_laws.py | none |
| 2 | fv/reconstruction/limiters.py | tests/unit/fv/test_limiters.py | none |
| 3 | bc/ghost.py `Extrapolate` | tests/unit/bc/test_bc_ghost.py (new cases) | none |
| 4 | fv/riemann/exact.py | tests/unit/fv/test_exact_riemann.py | none |
| 5 | testing/strategies.py `periodic_step_fields` | tests/unit/testing/test_strategies.py (new cases) | none |
| 6 | fv/reconstruction/{constant,muscl,eno,linear,weno}.py | tests/unit/fv/test_reconstruction.py | 2 |
| 7 | fv/riemann/fluxes.py | tests/unit/fv/test_fluxes.py | 1 |
| 8 | fv/semidiscrete.py | tests/unit/fv/test_semidiscrete.py | 1, 3, 6, 7 |
| 13 | testing/invariants.py `positivity` and `entropy` checks (section 7); the pass/fail tests use test-local `AbstractModel` subclasses defined in the test file over `FiniteVolume1D` (a first-order Euler and a first-order Burgers model that implement the two Protocols; test modules are outside rule (c), as the Phase 02 local test models were), plus the local failing models of section 7; no registered row is needed | tests/unit/testing/test_invariants.py | 0, 8, T |
| 9 | one commit, one worker: fv/models.py (the 12 final classes and `FV1D_MODELS`), fv/cases.py (`make_model`, `smoke_case`, `riemann_case`, `fv_objective`, `unrolled_objective`), registry/entries.py (12 rows) and registry/admodes.py (`require_ad_mode`). Merged so that no commit adds a final `AbstractModel` subclass without its registry row (tests/unit/core/test_class_hierarchy.py::test_final_models_registered) and no row claims `positivity` or `entropy` before step 13 implements them (tests/invariants/test_generated_invariants.py) | tests/unit/fv/test_models.py, tests/unit/fv/test_cases.py, tests/unit/registry/test_entries.py, tests/unit/registry/test_admodes.py; the fast tier including test_class_hierarchy.py and test_generated_invariants.py (12 rows, 29 cases plus 4 harness cases). Fast-tier budget: the worker measures and logs the runtime of tests/invariants/test_generated_invariants.py (`uv run pytest tests/invariants/test_generated_invariants.py -q --durations=0`) in its return and the PROGRESS entry; the budget is the about 60 s per file rule of section 10. If the file exceeds it, the step stops before committing and reports the per-case durations; the conductor writes an amendment in docs/decisions/phase03-contract-amendments.md (cheaper smoke cases for the heaviest rows, for example fewer cells or steps, keeping the generic data and the invariants claimed) which the verifier reviews before the step resumes. A single generated case above 10 s triggers the same stop-and-amend path; the section 10 rule "above 10 s is marked `slow`" does not apply to this file. The worker does not change smoke cases, mark cases slow or drop claims on its own | 3, 8, 13 |
| 12 | (tests only) | tests/verification/fv/test_reconstruction_order.py (P03-C02) | 3, 6 |
| 14 | (tests only) | tests/invariants/test_tvd.py (P03-C03) | 0, 5, 8 |
| 15 | (tests only) | tests/unit/fv/test_riemann_properties.py (P03-C04) | 7, 8 |
| 16 | (tests only) | tests/unit/fv/test_contact_entropy.py (P03-C05) | 4, 8 |
| 17 | (tests only) | tests/invariants/test_conservation.py (P03-C06) | 9 |
| 18 | (tests only) | tests/invariants/test_positivity.py (P03-C07), `KEY` from the step R record | 9, 13, R (written and committed whatever P's outcome; R only fixes `KEY`) |
| 19 | (tests only) | tests/verification/fv/test_von_neumann.py (P03-C08) | 8 |
| 20 | (tests only) | tests/verification/fv/test_burgers_shock.py (P03-C09) | 9 |
| 21 | (tests only) | tests/verification/euler1d/test_sod_convergence.py (P03-C10) | 4, 9 |
| 22 | (tests only) | tests/ad/test_taylor.py (P03-C11) | 9 |
| 23 | (tests only) | tests/validation/euler1d/test_exact_riemann.py (P03-C01) | 4 (written and committed whatever P's outcome) |

Steps 10 and 11 of revisions 1 to 3 are merged into step 9 (review 3); the numbers are not reused. Commit-level
invariant: after every merged commit the fast tier is green, because (a) a final FV model class and its registry
row land together (step 9), (b) `positivity` and `entropy` are implemented (step 13) before any row claims them
(step 9), and (c) `assert_positive` exists (step T, with its APPROVED-BY-VERIFIER entry in the same commit) before
step 13 uses it.

Parallel waves (at most 3 workers at a time, in the listed order; P, R and T are not worker steps): A = {0, 1, 2,
3, 4, 5} with P and T beside them; B = {6, 7}; C = {8, 12}; D = {13, 14, 15, 16, 19} (13 once T is committed);
E = {9}; F = {17, 20, 21, 22}; G = {18, 23}, with 18 after R. Steps 18 and 23 run whether or not P has
VERIFIED the keys (their reference-reading tests are `slow`). Before `gate.py --check 03`: if P left a key
UNVERIFIED, the conductor applies the failure branch of section 13 (BLOCKERS.md entry, `gate.py --block 03
P03-C01 --kind reference`, and P03-C07 if it still needs the key). No cycles: every edge points to an earlier wave
or to P, R or T. After all steps merge: the reviewer pass, `gate.py --check 03` (Phase 02 has passed, so the
dependencies are green), the verifier, and `gate.py --mark 03` (`passed` or `passed_with_blocks`).

## 16. Risks and open questions

Risks:

1. Thin or noisy order windows. C10 rests on a fit of 1.019 with local orders 0.84 to 1.16 (superbee keeps the
   contact compact, but the shock and contact positions relative to the grid change the error by up to 15
   percent between levels); WENO-Z C02 has a floor margin of 22. Mitigation: levels and schemes fixed here
   from prototypes of the same formulas; the JAX build must reproduce every tabulated error within a factor of 2
   and every fit within 0.02; a larger deviation is investigated before any change, and changing a level, a
   scheme or a problem is a recorded amendment, never a retry.
2. AD through switches. Limiters, ENO stencil choice, flux branches and Rusanov's `max` are kinks; Taylor
   remainders lose slope 2 when a perturbation crosses one, and rematerialization can resolve an exact tie
   differently from the forward pass. Mitigation: generic smoke data (no exact ties), a smooth Taylor direction,
   and reverse modes declared only for the rows of section 12.1 whose reconstruction has no kink in its smooth
   region and whose Taylor fit passed; five rows declare `jvp` only.
3. Provenance: both Toro keys are UNVERIFIED and gates rule 1 cannot verify them (section 13). If none of the
   rule-2 sources is readable, C01 (and C07 unless the Einfeldt et al. 1991 substitute of Q7 is VERIFIED and
   accepted) is reference-blocked (`gate.py --block 03 CID --kind reference` with a BLOCKERS.md entry), steps 18
   and 23 are still committed, and the phase closes `passed_with_blocks`; nothing is weakened. The tests that
   read the keys are `slow`, so an UNVERIFIED key never turns the fast tier red.
4. Fast-tier time: the JAX prototype took 135 to 440 s per scheme for compile plus four gradient evaluations
   when six ran in parallel; C11 and the n = 400 positivity cases will likely be `slow`.
5. Positivity is measured, not proven, for MUSCL with primitive reconstruction under SSPRK3 at CFL 0.5
   (Perthame and Shu 1996 give sufficient conditions for conservative-variable reconstructions); it is claimed
   only for the three rows and the configuration that C07 tests.

Open questions (recommended ruling first):

- Q1. Gate dependency. Closed: Phase 02 passed (gate-02, 12/12, P02-C02 VERIFIED by derivation under gates
  rule 1); Phase 03 dependencies are green.
- Q2. `assert_positive`: approved by the conductor (section 14, proposal T1, with the draft tolerances.md entry).
- Q3. Band for Table 4.2: ruled `band_kind = "proposed"`, one unit in the last printed digit, entry
  docs/decisions/fv.md (vi).
- Q4. Undeclared AD modes: ruled per review gap 2, `cfdlab.registry.admodes.require_ad_mode` (section 8).
- Q5. IC-2 (metadata as an instance field). Recommended: defer to the Phase 04 architect with the Phase 03 row
  count as evidence.
- Q6. Characteristic-variable reconstruction for Euler (the usual choice for WENO on systems). Recommended: out
  of scope; primitive variables meet every Phase 03 criterion (section 12 findings 4 and 5), and Phase 04 adds
  the Zhang-Shu limiter that WENO positivity needs. (Accepted with Q5.)
- Q7. Substitute key for P03-C07. phase_gates.json lists `toro2009_table4_1` for P03-C07, but only its test-2 row
  is used, and Einfeldt et al. 1991 is the primary source of that problem. Recommended: if Toro's table stays
  unreadable and `einfeldt1991_123_problem` is VERIFIED with data equal to the test-2 problem, the P03-C07 tests
  read the substitute key and P03-C07 is not reference-blocked; the gate verifier confirms that the substitution
  is recorded in docs/decisions/fv.md. Otherwise P03-C07 is reference-blocked with P03-C01. Record (build step
  R): after step P the conductor writes an amendment to docs/decisions/fv.md naming the key P03-C07 reads
  (`toro2009_table4_1` or `einfeldt1991_123_problem`) with the auditor's outcome for each key; step 18 hard-codes
  `KEY` from that record and depends on step R.
