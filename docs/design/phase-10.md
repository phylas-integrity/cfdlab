# Phase 10: turbulence models

Contract for criteria P10-C01 to P10-C08 (`phase_gates.json`, phase `10`, depends on `05`) and KICKOFF_FULL.md
Appendix F row 10. Status: revision 2, closing the 3 gaps and amendments A1 to A4 of the single verifier pass on revision 1
(e0f8844; human ruling of 2026-11-26: one pass, no further review; rulings in section 17). P10-C01 to P10-C07 are
`env = "cpu"`; P10-C08 is `env = "gpu"` and its queue line already exists in scripts/vast/queue.txt. This phase also
implements the deferred CATALOG invariant `limits` (docs/decisions/invariants.md, entry "Re-deferral of similarity
and limits": its first consumer is P10-C03).

## 1. Scope and summary

Phase 10 adds RANS closures on a 1D channel and in homogeneous decay, LES subgrid models on the Phase 06 Fourier
solver, filters and spectral diagnostics. It reuses, and never re-implements:

- Phase 01 `grids.stretched.StretchedGrid` (`tanh` map, clustering at both walls) for the channel;
- Phase 02 `time.explicit.RK4`, `time.implicit.BackwardEuler`, `nonlinear.jfnk.NewtonSolver` with `linalg.dense`
  `DenseLU`, `time.exponential.ETDRK4`;
- Phase 05 `verification.exact.incompressible.poiseuille` (the laminar limit target) and the Phase 05 energy
  conventions;
- Phase 06 `spectral.fourier` (`FourierGrid`, `to_spectral`, `to_physical`, `wavenumbers`, `half_spectrum_weights`,
  `parseval_mean_square`), `spectral.dealias.Dealiasing`, `spectral.ns3d` (`RotationalNS3D`, `curl_hat`,
  `leray_project`, `taylor_green_state`, `KineticEnergy3D`, `DissipationRate3D`) and the P06-C09 run function of
  tests/validation/spectral/test_tgv1600.py (copied pattern, not imported);
- Phase 11 `adjoint.steady_ift.steady_state` (IFT gradients of steady states), `adjoint.taylor` (`select_h0`,
  `step_sequence`, `taylor_remainders`) and `registry.admodes.require_ad_mode`.

The Phase 03/04 FV code is not needed: the channel is a 1D diffusion-reaction system (second-order conservative
finite differences on the stretched grid) and the LES is pseudo-spectral; neither has a convective flux that a
Riemann solver would serve. This is stated so the verifier can check that nothing duplicates `cfdlab.fv`.

Decisions that shape everything else:

1. Closures are not models. `turbulence.rans.base.AbstractRANSClosure` holds coefficients and pointwise source
   terms; final `AbstractModel` subclasses (one per registry row, the ClassVar-metadata identity rule) compose a
   closure with a geometry: `HomogeneousDecay*` (0D, homogeneous isotropic decay) and `Channel1D*` (fully developed
   channel, `u_tau = h = 1` units, `nu = 1 / Re_tau`, unit pressure gradient). LES models
   (`turbulence.les.models`) wrap `RotationalNS3D` and add `P_L div(2 nu_t S)`; eddy viscosities are pointwise
   functions of the velocity-gradient tensor (`smagorinsky.py`, `wale.py`, `dynamic.py`).
2. Steady channel solutions are `steady_state(model, guess, params, NewtonSolver(...))` (Phase 11) from a guess
   produced by pseudo-time `BackwardEuler` continuation (pseudo-transient continuation, Kelley and Keyes 1998). The
   inventory's "1D channel with Newton solve" is exactly this; no new solver.
3. The channel gates use SA and SST, which integrate to the wall (`y+_1 < 1`). The standard k-epsilon model needs
   wall functions or damping in a channel; no criterion asks for a k-epsilon channel, so k-epsilon is implemented as
   a closure and gated in decay (P10-C01) and positivity (P10-C02) only (Q2).
4. Every reference value is either derived in the test (rule 1: decay exponents, Poiseuille, Parseval, Germano,
   filter moments, near-wall power law) or tabulated with a sha256 data file (rule 2: MKM profiles, HiOCFD series).
   No test contains a literal tolerance: round-off assertions use `assert_roundoff` / `assert_array_roundoff`
   with a stated scale and `n_ops`; orders use `assert_convergence_order`; DNS comparisons use
   `assert_within_band` with the V&V 20 band of numerical and reference uncertainty (section 8); LES versus
   no-model compares two measured numbers.
5. Modeling gaps are measured, not hidden. P10-C04 asserts separately (a) the numerical error decreases under
   refinement and is small against the gap (both measured), and (b) the modeling gap against the DNS sits inside
   the frozen D2 reproduction band (section 9, unverified design evidence from TLS-unverified files: SA max
   `|U+ - U+_DNS|` 0.29, 0.47, 0.47 at `Re_tau` 180, 395, 590 while
   the numerical error estimate `|U_c(513) - U_c(257)|` is 0.0076 and 0.0105 at 178 and 587).
6. `limits` is implemented in `cfdlab.testing.invariants` through a runtime-checkable Protocol `LimitModel` (the
   Phase 03 `PositivityModel` precedent; no core interface change): the model returns the limit state and the
   reduced case, and the check compares the two runs at round-off.
7. Rows (section 4): 9 rows in two new families, `rans` and `les`, so no Phase 05 or 06 family-scoped selection
   (`family="spectral"`, `equations="ins3d"`) picks them up. Each final model and its row land in the same commit.

## 2. Conventions

### 2.1 Inherited (docs/design/phase-02.md, phase-04.md, phase-07.md and phase-11.md section 2, binding)

AbstractVar as `eqx.field(static=True)` of exactly the declared type; AbstractClassVar as `ClassVar`; no
`from __future__ import annotations` in modules that implement abstract classes; static float configuration
`float | int` coerced with `float()`, one `test_int_config_accepted` per unit file; dtype-generic library code,
verification in float64; `eqx.filter_jit` only at public API boundaries; module docstrings state discretization,
design order, AD modes, claimed invariants and limitations; full-path in-library imports; workers never edit package
`__init__.py`, NOTICE, docs/api/index.md, PROGRESS.md and return exports instead. ValueError policy: value-range
checks only, one `test_invalid_config_raises[rule]` per rule, `pytest.raises(ValueError, match=<field>)`. Divide
before multiply where a product of small factors can underflow (near-wall `nu_t ~ y^4` reaches `1e-20` at the first
node: `chi^3 / (chi^3 + c_v1^3)` is evaluated as `1 / (1 + (c_v1 / chi)^3)` only where `chi > 0`, else 0 by
`jnp.where` on a branch whose derivative is not claimed). No `jnp.clip`, `jnp.minimum` or `jnp.maximum` at a point
where a derivative is claimed (section 6 lists the three places a `min`/`max` is part of a model definition and why
no claimed derivative sits on its tie). Forward-only eigen decompositions in float64 NumPy. Lineax Krylov solves
take an absolute tolerance (`rtol = 0` never converges on near-zero right-hand sides; Phase 10 uses `DenseLU` only).
Beartype rejects `int` for `float` and NumPy for jax `Array`: tests pass `jnp.asarray` values.

### 2.2 New in Phase 10

- Channel units: lengths in `h` (half height), velocities in `u_tau`, so `nu = 1 / Re_tau`, the driving pressure
  gradient is `1` and the exact total-stress line is `(nu + nu_t) dU/dy = 1 - y` on `y in [0, 1]`. The domain is the
  full channel `y in [0, 2]` with `n` cells of `StretchedGrid((n,), (0.0,), (2.0,), ("tanh",), (beta,))`, `n` odd
  so that no node sits on `y = 1` and the midpoint `y = 1` carries the symmetric flux (`|dU/dy|` is not differentiated at its kink). Unknowns live on the `n - 1`
  interior nodes; walls are Dirichlet (`U = 0`, `nu_tilde = 0`, `k = 0`, `omega_wall = 10 * 6 nu / (beta_1 d_1^2)`, the NASA TMR SST wall value, `d_1` the first-node wall distance).
- Discrete operators (second order, conservative): `D(mu, f)_i = (F_{i+1/2} - F_{i-1/2}) / (y_{i+1/2} - y_{i-1/2})`
  with `F_{i+1/2} = (mu_i + mu_{i+1}) / 2 (f_{i+1} - f_i) / (y_{i+1} - y_i)`, and the three-point first derivative
  `d_i = (h_-^2 f_{i+1} - h_+^2 f_{i-1} + (h_+^2 - h_-^2) f_i) / (h_- h_+ (h_- + h_+))`, `h_- = y_i - y_{i-1}`,
  `h_+ = y_{i+1} - y_i`. Both are exact for quadratics (used by P10-C03).
- Closure coefficients are PyTrees of float arrays passed in `params["coeffs"]` (default from the closure's
  `default_coefficients()`), so P10-C05 differentiates through them with `jax.grad` / `jax.jvp`; `params["nu"]` is
  the viscosity.
- Families and equations tags: `family = "rans"` with `equations` `"rans0d"` (decay) and `"rans1d_channel"`;
  `family = "les"` with `equations = "les3d"`. Tests select by family and key, never by `equations` alone.
- Round-off assertions state the scale (summed magnitudes of the cancelling terms) and `n_ops`; order tests state
  levels, expected order, the floor `PLATEAU_FACTOR * roundoff_atol(n_ops_hint, reference_abs)` and its measured
  margin.

## 3. Modules and typed public signatures

Paths under `src/cfdlab/turbulence/` (Appendix B names plus `base.py`, `k_omega.py`, `decay.py`, `cases.py` in
`rans/` and `base.py`, `models.py`, `cases.py` in `les/`). Every final class names the abstract class it implements.
A coefficient set is an `eqx.Module` of scalar float arrays, one field per constant, named as in the source.

### 3.1 `rans/base.py`

```python
class AbstractRANSClosure(eqx.Module):  # abstract; not an AbstractModel
    names: AbstractClassVar[tuple[str, ...]]  # turbulence variables, e.g. ("k", "epsilon")

    def default_coefficients(self) -> eqx.Module: ...
    def eddy_viscosity(
        self,
        q: Float[Array, "nvar *pts"],
        grad_u_sq: Float[Array, "*pts"],
        d: Float[Array, "*pts"],
        nu: Float[Array, ""],
        c: eqx.Module,
    ) -> Float[Array, "*pts"]: ...
    def sources(self, q, grad_u_sq, d, nu, c) -> Float[Array, "nvar *pts"]: ...  # production minus destruction
    def diffusivities(self, q, d, nu, c) -> Float[Array, "nvar *pts"]: ...  # nu + nu_t / sigma per variable
    def cross_terms(self, q, dq, d, nu, c) -> Float[Array, "nvar *pts"]: ...  # c_b2 |grad nu~|^2 / sigma, CD_kw
    def homogeneous_rates(self, q: Float[Array, " nvar"], c: eqx.Module) -> Float[Array, " nvar"]: ...  # d = inf
```

`grad_u_sq` is `(dU/dy)^2` (channel) or 0 (decay). The shear rate `S = sqrt(grad_u_sq)` appears only in the
closures whose formula needs `|S|` (SA, SST) and never at a node where `grad_u_sq = 0` carries a claimed derivative
(section 2.2: no node on `y = 1`; decay rows never evaluate `S`).

### 3.2 `rans/k_epsilon.py`, `rans/k_omega_sst.py`, `rans/k_omega.py`, `rans/spalart_allmaras.py`

| Final class | Implements | Variables | Coefficients (source of the default values) |
| --- | --- | --- | --- |
| `KEpsilon` | `AbstractRANSClosure` | `k, epsilon` | `C_mu, C_e1, C_e2, sigma_k, sigma_e`; Launder and Spalding 1974 or Pope 2000 section 10.4, read by the auditor (Q3) |
| `KOmegaSST` | `AbstractRANSClosure` | `k, omega` | `sigma_k1, sigma_w1, beta_1, sigma_k2, sigma_w2, beta_2, beta_star, kappa, a_1`; `gamma_i = beta_i / beta_star - sigma_wi kappa^2 / sqrt(beta_star)`; Menter 1994 as printed on the NASA TMR SST page (section 10) |
| `KOmega2006` | `AbstractRANSClosure` | `k, omega` | `sigma_k, sigma_w, beta_star, gamma, beta_0, C_lim, sigma_d`; Wilcox 2006/2008 as printed on the TMR Wilcox2006 page (Q1) |
| `SpalartAllmaras` | `AbstractRANSClosure` | `nu_tilde` | `c_b1, sigma, c_b2, kappa, c_w2, c_w3, c_v1`; `c_w1 = c_b1 / kappa^2 + (1 + c_b2) / sigma`; SA standard (no `f_t2`) on the TMR SA page |

`KOmegaSST(blend: Literal["wall", "inner", "outer"] = "wall")`: `"wall"` computes `F1, F2` from the wall distance
(Menter 1994); `"inner"` and `"outer"` fix `F1 = 1` and `F1 = 0`. In homogeneous decay `d = inf` gives `arg1 = 0`
and `F1 = 0` analytically, so the decay row uses `"outer"`. Homogeneous rates: `KEpsilon`
`(-eps, -C_e2 eps^2 / k)`; k-omega closures `(-beta_star k omega, -beta omega^2)` with `beta = beta_1` (SST inner),
`beta_2` (SST outer) or `beta_0 f_beta`, `f_beta = 1` (`chi_omega = 0` without rotation; Wilcox 2006). SA has no
homogeneous decay (every source carries `1 / d`), so no SA decay row exists.

SST production terms (A3): `P_k = nu_t S^2` and the `omega` production `gamma S^2` (Menter 1994 as written on the
TMR SST page; not `gamma (omega / k) P_k`, which differs once the stress limiter acts), with `gamma = F1 gamma_1 +
(1 - F1) gamma_2`. SA guard (A4): the TMR `S_tilde` modification with `c_2 = 0.7`, `c_3 = 0.9` (TMR SA page alt
text "c_2=0.7", "c_3=0.9"), applied when `S_bar < -c_2 S`, is a `jnp.where` branch; the channel never reaches
it (prototype: `S_bar >= 0` at every node, section 9), so no derivative is claimed on it.

### 3.3 `rans/decay.py` (P10-C01, C02)

```python
class AbstractHomogeneousDecay(AbstractModel[Float[Array, " 2"]]):
    closure: AbstractVar[AbstractRANSClosure]

    def explicit_rhs(self, s, t, params): ...  # closure.homogeneous_rates(s, params["coeffs"])
    def implicit_rhs(self, s, t, params): ...  # zeros
    def positive_parts(self, s) -> Float[Array, " 2"]: ...  # PositivityModel: (k, eps) or (k, omega)
    def exact_exponent(self, c: eqx.Module) -> Float[Array, ""]: ...
    def conserved_totals(self, s): ...  # empty (no conservation claim)


class KEpsilonDecay(AbstractHomogeneousDecay): ...  # final, row rans0d.decay.keps.rk4


class SSTDecay(AbstractHomogeneousDecay): ...  # final, KOmegaSST("outer"), row rans0d.decay.sst.rk4


class KOmega2006Decay(AbstractHomogeneousDecay): ...  # final, row rans0d.decay.komega2006.rk4
```

`exact_exponent` returns `1 / (C_e2 - 1)` (k-epsilon) and `beta_star / beta` (k-omega), computed from `c`. The
closed-form solutions are derived in the test (rule 1): `k(t) = k0 (1 + t / t0)^(-n)` with `t0 = n k0 / eps0`
(k-epsilon) and `t0 = 1 / (beta omega0)` (k-omega). `ops_per_step()` is `4 * 8` (RK4 stages times flops per rate).

### 3.4 `rans/channel1d.py` (P10-C02 to C05)

```python
class ChannelGrid(eqx.Module):  # final helper: nodes, midpoints, wall distance, from StretchedGrid((n,), ...)
    @classmethod
    def make(cls, n: int, beta: float | int) -> "ChannelGrid": ...
    def div_flux(self, mu: Float[Array, " n1"], f: Float[Array, " n1"]) -> Float[Array, " m"]: ...  # D(mu, f)
    def ddy(self, f: Float[Array, " n1"]) -> Float[Array, " m"]: ...  # three-point


class ChannelState(eqx.Module):  # interior nodes only, m = n - 1
    U: Float[Array, " m"]
    q: Float[Array, "nvar m"]


class AbstractChannel1D(AbstractModel[ChannelState]):
    grid: AbstractVar[ChannelGrid]
    closure: AbstractVar[AbstractRANSClosure | None]

    def explicit_rhs(self, s, t, params) -> ChannelState: ...  # zeros (all terms implicit)
    def implicit_rhs(self, s, t, params) -> ChannelState: ...  # D(nu + nu_t, U) + 1 and the closure equations
    def eddy_viscosity(self, s, params) -> Float[Array, " n1"]: ...  # all n + 1 nodes, wall values included
    def positive_parts(self, s) -> Float[Array, "m nvar"]: ...  # PositivityModel: interior q (walls are BCs)
    def limits(self) -> tuple[LimitSpec, ...]: ...  # LimitModel, section 7
    def conserved_totals(self, s): ...  # empty


class LaminarChannel1D(AbstractChannel1D): ...  # final, closure None, row rans1d.channel.laminar.be


class SAChannel1D(AbstractChannel1D): ...  # final, SpalartAllmaras(), row rans1d.channel.sa.be


class SSTChannel1D(AbstractChannel1D): ...  # final, KOmegaSST("wall"), row rans1d.channel.sst.be


def solve_channel(
    model: AbstractChannel1D,
    params: Params,
    *,
    guess: ChannelState | None = None,
    pseudo_dts: tuple[float, ...] = PSEUDO_DTS,
) -> ChannelState: ...
```

`LaminarChannel1D` has `q` of shape `(0, m)`. `solve_channel` runs `BackwardEuler(NewtonSolver(rtol = 0, atol,
max_steps = 8, linear_solver = DenseLU()))` over the pre-registered pseudo-time ladder
`PSEUDO_DTS = tuple(geomspace(1e-3, 1e3, 40))` and then `adjoint.steady_ift.steady_state(model, s, params,
NewtonSolver(...))` for the root with implicit gradients. `atol = 10 * gamma(n_ops) * max |terms of the residual|`
at the guess (computed, not a literal). Default guess (prototype values): `U = 0.1 Re_tau y (2 - y) / 2`, SA
`nu_tilde = 3 nu` (the TMR free-stream value), SST `k = 1e-2`, `omega = k / nu`. Limitation in the docstring: the
laminar guess diverged at `Re_tau = 4000` (section 9); the gates stay at `Re_tau <= 590`.

### 3.5 `les/filters.py` (P10-C06)

```python
class AbstractFilter(eqx.Module):
    width: AbstractVar[float]  # Delta

    def transfer(self, grid: FourierGrid) -> Float[Array, "*spec"]: ...
    def __call__(self, s: Complex[Array, "... *spec"], grid: FourierGrid) -> Complex[Array, "... *spec"]: ...


class BoxFilter(AbstractFilter): ...  # final, G = prod_i sinc(k_i Delta / 2)  (top hat, tensor product)


class GaussianFilter(AbstractFilter): ...  # final, G = exp(-|k|^2 Delta^2 / 24)


class SpectralCutoff(AbstractFilter): ...  # final, G = 1 where max_i |k_i| <= pi / Delta, else 0
```

Every filter multiplies Fourier coefficients by `G`, so linearity and commutation with Fourier derivatives hold by
construction and are tested at round-off. `sinc` is evaluated as `jnp.sinc(x / pi)` (no 0/0 at `k = 0`).

### 3.6 `les/base.py`, `les/smagorinsky.py`, `les/wale.py`, `les/dynamic.py`

```python
def velocity_gradient(s: Complex[Array, "3 *spec"], grid: FourierGrid) -> Float[Array, "3 3 *phys"]: ...
def strain_rate(g: Float[Array, "3 3 *pts"]) -> Float[Array, "3 3 *pts"]: ...            # (g + g^T) / 2
class AbstractEddyViscosity(eqx.Module):
    def __call__(self, g: Float[Array, "3 3 *pts"], delta: float | int, c: eqx.Module) -> Float[Array, "*pts"]: ...
class Smagorinsky(AbstractEddyViscosity): ...   # final, (C_s Delta)^2 |S|, |S| = sqrt(2 S:S)
class WALE(AbstractEddyViscosity): ...          # final, (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))
class DynamicSmagorinsky(eqx.Module): ...      # final helper; needs the whole field
    def coefficient(self, s: Complex[Array, "3 *spec"], grid: FourierGrid) -> Float[Array, ""]: ...
def germano_terms(s, grid, grid_filter: AbstractFilter, test_filter: AbstractFilter) -> GermanoTerms: ...
```

`Sd_ij = (g2_ij + g2_ji) / 2 - delta_ij g2_kk / 3`, `g2 = g g` (Nicoud and Ducros 1999). Where `g = 0` both WALE
terms vanish and the value is 0 by `jnp.where`; no derivative is claimed at `g = 0`. Dynamic model (Germano et al.
1991, Lilly 1992): `L_ij = hat(u_i u_j) - hat(u_i) hat(u_j)`, `M_ij = 2 Delta^2 (hat(|S| S_ij) - a^2 |hat S|
hat S_ij)`, `a = 2` (test filter `GaussianFilter(2 Delta)`), `C_s^2 = max(<L_ij M_ij> / <M_ij M_ij>, 0)` with
volume averages (the inventory's clipping). `GermanoTerms` holds `L, T, hat_tau` for the identity of P10-C06.

### 3.7 `les/models.py`, `les/cases.py` (P10-C06, C08)

```python
class AbstractSpectralLES(AbstractModel[Complex[Array, "3 nx ny mz"]]):
    base: AbstractVar[RotationalNS3D]

    def explicit_rhs(self, s, t, params): ...  # base.explicit_rhs + leray_project(mask * div_hat(2 nu_t S))
    def implicit_rhs(self, s, t, params): ...  # base.implicit_rhs (linear part exact for ETDRK4)
    def sgs_dissipation(self, s, params) -> Float[Array, ""]: ...  # <2 nu_t S:S>
    def limits(self) -> tuple[LimitSpec, ...]: ...  # coefficient 0 recovers base, section 7
    def conserved_totals(self, s): ...  # base.conserved_totals: mean momentum


class SmagorinskyLES3D(AbstractSpectralLES): ...  # final, row les3d.smagorinsky.etdrk4


class WALELES3D(AbstractSpectralLES): ...  # final, row les3d.wale.etdrk4


class DynamicLES3D(AbstractSpectralLES): ...  # final, row les3d.dynamic.etdrk4
```

The SGS stress is formed in physical space on the base grid and masked by the base rule; `nu_t` is not polynomial,
so no dealiasing rule makes it exact (docstring limitation). `les/cases.py` holds the factories, smoke cases and
`tgv_les_run(model_cls, n, dt, t_end)` for P10-C08.

### 3.8 `diagnostics.py` (P10-C07)

```python
def energy_spectrum(s: Complex[Array, "3 *spec"], grid: FourierGrid) -> tuple[Float[Array, " nk"], Float[Array, " nk"]]:
    """Shell sums E_n over |k| in [n - 1/2, n + 1/2), half-spectrum weights included; returns (k_n, E_n)."""


def kinetic_energy(s, grid) -> Float[Array, ""]: ...  # 0.5 <|u|^2> by Parseval
def dissipation_strain(s, grid, nu) -> Float[Array, ""]: ...  # 2 nu <S_ij S_ij>
def dissipation_vorticity(s, grid, nu) -> Float[Array, ""]: ...  # nu <|omega|^2>
def dissipation_from_modes(s, grid, nu) -> Float[Array, ""]: ...  # 2 nu sum_k w_k |k|^2 E(k) (mode sum)
def energy_rate(model: AbstractModel, s, params) -> Float[Array, ""]: ...  # <u, F(u)>, semi-discrete dE/dt
```

`kinetic_energy` delegates to `parseval_mean_square`; `KineticEnergy3D` and `DissipationRate3D` stay the observables.

## 4. Registry rows and smoke cases

Nine rows, appended to `src/cfdlab/registry/entries.py` by the conductor (append-only multi-writer file), each in
the commit of its final class. `space_order` 2 for the channel rows, `None` otherwise; `time_order` is the
stepper's order; `dtypes_verified = {"float64"}`; `references` are DOIs of section 11.

| Key | Final class | Smoke case (float64) | AD modes | Invariants |
| --- | --- | --- | --- | --- |
| `rans0d.decay.keps.rk4` | `KEpsilonDecay` | `(k, eps) = (1, 1)`, RK4, `dt = 0.2`, 10 steps | jvp, vjp_unrolled, vjp_checkpointed | positivity, dt_independence |
| `rans0d.decay.sst.rk4` | `SSTDecay` | `(k, omega) = (1, 1 / 0.09)`, same stepper | same | positivity, dt_independence |
| `rans0d.decay.komega2006.rk4` | `KOmega2006Decay` | as SST | same | positivity, dt_independence |
| `rans1d.channel.laminar.be` | `LaminarChannel1D` | `n = 33`, `beta = 3`, `Re_tau = 180`, state0 the discrete Poiseuille `U = Re_tau y (2 - y) / 2`, BackwardEuler `dt = 1e-2`, 4 steps | jvp, vjp_implicit | steady_state |
| `rans1d.channel.sa.be` | `SAChannel1D` | same grid, default guess (section 3.4), BackwardEuler `dt = 1e-2`, 8 steps | jvp, vjp_implicit | positivity, limits |
| `rans1d.channel.sst.be` | `SSTChannel1D` | as SA | jvp, vjp_implicit | positivity, limits |
| `les3d.smagorinsky.etdrk4` | `SmagorinskyLES3D` | `N = 8`, `nu = 0.05`, two_thirds, `random_velocity3d(seed 7, k0 2, amp 2, mean (0.3, -0.2, 0.1))`, ETDRK4(16, 1.0), `dt = 0.02`, 4 steps | jvp, vjp_unrolled, vjp_checkpointed | conservation, limits |
| `les3d.wale.etdrk4` | `WALELES3D` | as Smagorinsky | same | conservation, limits |
| `les3d.dynamic.etdrk4` | `DynamicLES3D` | as Smagorinsky | same | conservation |

Notes. The conservation totals of the LES rows are the mean momenta (nonzero: `(0.3, -0.2, 0.1)`); the SGS term
has no `k = 0` mode because it is a Fourier divergence, so the claim is exact, not vacuous. The decay rows claim no
conservation (nothing is conserved). `case.objective` is `0.5 sum(s^2)` (decay), `mean(U)` (channel) and the
kinetic energy (LES). Factories: `make_decay(kind)`, `make_channel(kind, n, beta, re_tau)`,
`make_les(kind, n, nu, rule)`. Every smoke number above that is not inherited from Phase 06 is re-measured by the
step that lands the row (runtime, positivity margins, conservation drift) and recorded in its commit message.

## 5. Import graph and exports

`turbulence.rans.*` imports `grids.stretched`, `time.*`, `nonlinear.jfnk`, `linalg.dense`, `adjoint.steady_ift`;
`turbulence.les.*` and `turbulence.diagnostics` import `spectral.*`; nothing in `cfdlab` imports `turbulence`
except `registry.entries`. `testing.invariants` gains `LimitModel` and `LimitSpec` and imports nothing from
`turbulence` (the Protocol is structural). Exports returned by workers for the conductor's `__init__` edits: the
public names of section 3.

## 6. AD modes

| Rows | Modes | How tested (always through `require_ad_mode(entry, mode)`) |
| --- | --- | --- |
| decay | jvp, vjp_unrolled, vjp_checkpointed | P10-C05 (coefficient gradients), P11-C01 registry sweep (Taylor and dot product); undeclared `vjp_implicit` raises |
| channel | jvp, vjp_implicit | P10-C05 IFT gradient of the steady channel, jvp checked with `jax.jvp` itself against the Taylor remainder; P11-C01 sweep; undeclared `vjp_unrolled`, `vjp_checkpointed` raise |
| LES | jvp, vjp_unrolled, vjp_checkpointed | P10-C05 (`C_s`, `C_w` through a smoke rollout), P11-C01 sweep; `vjp_checkpointed` goes through `integrate(checkpoint_inner = True)`; undeclared `vjp_implicit` raises |

Every Taylor test uses `adjoint.taylor.select_h0` (start condition `h0 |dJ| / r1(h0) >= 10`, asserted with
`assert_positive`) and `assert_taylor_slopes(step_sequence(h0), r0, r1, scale = |J0|)`.

The three model-defining `min` / `max` operations and why no claimed derivative sits on a tie: SA `r =
min(nu~ / (S~ kappa^2 d^2), 10)` (prototype: `r < 10` at every interior node of every converged channel, section
9; ties need equality in float64); SST `F1`, `F2` arguments `min(max(...))` and the stress limiter
`max(a_1 omega, S F2)` (the step that lands SST measures and records the margin of each at the smoke state; a tie
found there is a stop-and-amend point); dynamic `max(C^2, 0)` (smoke data give `<LM> / <MM> > 0`, margin measured
at the step). These are part of the published models, so they are not replaced by smooth surrogates.

## 7. Invariants

### 7.1 `limits` (implemented in this phase)

```python
@dataclasses.dataclass(frozen=True)
class LimitSpec:
    name: str  # e.g. "nu_t -> 0 (laminar)"
    state0: PyTree  # a state of the full model in the limit
    reduced: Case  # reduced model, stepper, params (dt and n_steps from the case)
    project: Callable[[PyTree], PyTree]  # full state -> reduced state
    n_ops: int  # ops of one full step, solves included (see below)


@runtime_checkable
class LimitModel(Protocol):
    def limits(self) -> tuple[LimitSpec, ...]: ...
```

`CATALOG["limits"](entry, case)`: `ValueError` unless `case.model` is a `LimitModel` with at least one spec. For
each spec: `a = project(run_case(case, state0 = spec.state0))`, `b = run_case(spec.reduced, state0 =
project(spec.state0))` with the full case's `dt` and `n_steps`, then `assert_array_roundoff(a, b, n_ops =
case.n_steps * spec.n_ops)` leafwise (scale `max |b|` inside the helper), label `f"{key}:limits:{name}"`. `n_ops` of a channel
spec counts the implicit solve: `n_newton * (ops_residual + M^3)` per step, `M = (1 + nvar) m` the unknowns of the
dense LU, `n_newton = 8` (the `max_steps` of section 3.4); LES specs use `ops_per_step()` of the base model. A spec
whose `state0` equals the full case's reduced projection trivially is still a real check: the full model evolves
its turbulence variables and the eddy viscosity enters every momentum update.

Specs: SA channel `nu_tilde = 0` (production `c_b1 S~ nu~`, destruction and diffusion all vanish, so `nu~` stays
0 and `nu_t = nu~ f_v1 = 0`), reduced `LaminarChannel1D` on the same grid, `project(s) = ChannelState(s.U, q[:0])`;
SST channel `k = 0` with the smoke `omega` (`nu_t = a_1 k / max(a_1 omega, S F2) = 0`, `k` source `P_k -
beta_star k omega = 0`), same reduced model; Smagorinsky and WALE rows coefficient `C_s = 0`, `C_w = 0` in `params["coeffs"]`, reduced the base
`RotationalNS3D` row's model on the same grid, `project = identity`. k-epsilon has no laminar fixed point (`k = 0`
with `eps > 0` drives `k` negative; `eps = 0` is `0 / 0`), so `KEpsilon` claims no `limits` (docstring). The dynamic row has no coefficient parameter (`C` is computed from the field), so it claims no `limits` either.

Removed test case: `test_deferred_invariants_raise[limits]` (the parametrization follows the deferred set, 1 case to
0 remaining for `limits`; `similarity` keeps its case). Compensated in tests/unit/testing/test_invariants.py (step
L) by `test_limits_passes_local_model` (a test-local linear model whose coefficient-0 limit equals a reduced
model), `test_limits_detects_mismatch` (a local model whose limit leaves a residual source, fails),
`test_limits_requires_protocol` and the updated pinned sets `IMPLEMENTED` (gains `limits`) and `DEFERRED_PHASES =
{"similarity": "13"}`, in the same commit. docs/decisions/invariants.md gets the entry (step 0 records the decision,
step L the code).

### 7.2 Claims of the new rows

Section 4 table: positivity (decay, SA, SST), dt_independence (decay), steady_state (laminar), limits (SA, SST,
Smagorinsky, WALE), conservation (LES). Not claimed, with reason: translation, rotation_reflection, free_stream (channel walls
break them; LES states are `rfftn` coefficients, the Phase 06 reason), galilean (wall axis; LES mean flow is not
uniform-boost tested in Phase 06 either), energy_budget (no boundary-work term; the LES budget is P10-C07's
`energy_rate` identity instead), entropy, similarity (deferred to 13).

### 7.3 Generated-invariants budget and the pre-registered fallback order

Rule (docs/decisions/invariants.md 2026-11-23): every generated case at most 10 s, the 16 new cases add at most
15 s, measured idle against a same-session baseline (step B). Fallback order, applied in this order and stopping
at the first that passes, each with verifier review: (1) smaller smoke cases with the same claims (decay 5 steps;
channel `n = 17`, 4 steps; LES `N = 8` kept, 2 steps); (2) the LES `conservation` claims are
dropped from the rows' metadata and the same `CATALOG["conservation"]` check runs directly by key in
tests/unit/turbulence/les/test_models.py (the Phase 09 form: the docstring names the dropped claim and the test that
runs it); (3) likewise the channel `positivity` claims are dropped from metadata and run by key in the P10-C02 gate
file (it already does, section 8); (4) likewise the decay `dt_independence` claims, run by key in
tests/unit/turbulence/rans/test_decay_unit.py. A dropped claim never removes a check. No case is marked
`slow` (Phase 04 ruling). Each move is recorded as a Phase 10 amendment before the row's commit.

## 8. Tests per criterion

Every row selection is `registry.select(family="rans")` or `registry.select(family="les")` filtered by a key prefix
and checked against an expected key set (`test_..._rows_are_the_expected_set`), the Phase 03 pattern. Runtimes are
measured by the step and stated in its commit; a fast part above 60 s or a case above 10 s stops the step for a
conductor ruling (mark slow by measurement, never shrink a level).

### P10-C01 tests/verification/turbulence/test_decay.py (verification; keys `pope2000_keps_decay`, `wilcox2006_komega`, rule 1)

- `test_exponent_derivation[keps|komega]`: SymPy substitutes `k = k0 (1 + t / t0)^(-n)` and the matching
  `eps` / `omega` power law into the homogeneous equations of section 3.2 and solves for `n` and `t0`: `n = 1 /
  (C_e2 - 1)`, `t0 = n k0 / eps0`; `n = beta_star / beta`, `t0 = 1 / (beta omega0)`. The symbolic `n` evaluated at
  the closure's default coefficients equals `model.exact_exponent(c)` by `assert_roundoff(scale = n, n_ops = 4)`.
  The registry value is never read (rule 1).
- `test_decay_exponent_converges[row]` for the three decay rows plus the test-built `SSTDecay(KOmegaSST("inner"))`:
  RK4 at `dt in (0.2, 0.1, 0.05, 0.025)` from `(k0, eps0) = (1, 1)` or `(k0, omega0) = (1, 1 / 0.09)`, measured
  exponent `n_h = -ln(k(t2) / k(t1)) / ln((t2 + t0) / (t1 + t0))` with `t1 = 1.2`, `t2 = 4.0` (integer step counts
  at every level), error `|n_h - n|`, `assert_convergence_order(dts, errs, expected = 4, reference_abs = n,
  n_ops_hint = (t2 / 0.025) * ops_per_step = 160 * 32 = 5120)`. Floor `100 * 10 * gamma(5120) * n` = 6.3e-10
  (k-epsilon, SST outer), 6.9e-10 (inner), 7.2e-10 (2006).
  Prototype errors (exact formulas above, section 9): k-epsilon 1.022e-4, 6.182e-6, 3.698e-7, 2.252e-8 (local 4.05,
  4.06, 4.04; floor margin 36 at the finest); SST outer 4.246e-6, 2.833e-7, 1.794e-8, 1.125e-9 (3.91, 3.98, 4.00;
  margin 1.8); SST inner 3.271e-6, 2.148e-7, 1.355e-8, 8.485e-10 (margin 1.2); Wilcox 2006 2.775e-6, 1.808e-7,
  1.138e-8, 7.120e-10 (the finest is dropped by the floor; 3 levels, local 3.94, 3.99). `dt = 0.4` is
  pre-asymptotic (local 2.62 for k-epsilon) and is not a level.
- `test_decay_rows_are_the_expected_set`.

The criterion's "model-derived values" are the SymPy exponents; the exponent of the integrated solution converges
to them at the stepper's order, so the match is exact in the limit and the only tolerance is the order slack.

### P10-C02 tests/invariants/test_positivity.py -k rans (invariants; shared file, appended)

Appended tests, every id containing `rans` (function names `test_positivity_rans_*`); the Phase 03 and 04 test ids
contain no `rans` (step checks `--collect-only -k rans` selects only the appended tests, and the Phase 03 and 04
counts of `-k euler1d` and `-k compressible` are unchanged).

- `test_positivity_rans_smoke[row]`: `CATALOG["positivity"](entry, entry.smoke_case())` for the five rows of the
  expected set (`rans0d.decay.*`, `rans1d.channel.sa.be`, `rans1d.channel.sst.be`), by key, whatever section 7.3
  decides. The check asserts `min(k, eps / omega, nu~) > 0` at every step through `assert_positive`, The `nu_t >= 0`
  part of the criterion is not in the CATALOG check: it lives in the same appended test function, which reruns the
  channel smoke cases with a `SnapshotRecorder` of `eddy_viscosity` at every step and asserts the wall values `== 0`
  exactly and `assert_positive` on the interior values (scale `max nu_t`); decay rows assert `nu_t = C_mu k^2 / eps`
  or `k / omega` positive the same way (A4).
- `test_positivity_rans_channel_transient[sa|sst]`: the full `solve_channel` pseudo-time ladder at `Re_tau = 180`,
  `n = 65`, recording the minimum of the positive parts and of `nu_t` at every pseudo step. Prototype (SA, `n = 64`
  to 256, 45 pseudo steps): minimum `nu~` 1.36e-4, 6.49e-5, 3.17e-5 (`Re_tau = 180`), positive at every step.
- `test_rans_negative_control_loses_positivity`: forward Euler on the SA channel at `dt = 4 dt_D`, `dt_D =
  min_i (y_{i+1} - y_i)^2 / (2 max(nu + nu~))` the explicit diffusion limit from the state, must produce a
  non-positive or non-finite part within 4 steps (`pytest.raises(ToleranceError)` around the same check),
  pre-registered: if it does not fail within 4 steps the step stops (the check would be vacuous on this data).
- `test_positivity_rows_rans_are_the_expected_set`.

### P10-C03 tests/unit/turbulence/test_limits.py (unit; derived)

- `test_limits_catalog[row]`: `CATALOG["limits"]` on `rans1d.channel.sa.be` and `rans1d.channel.sst.be` by key.
  Assertion: `assert_array_roundoff(project(full), reduced, n_ops = n_steps * ops_per_step)`. Expected defect: 0 to
  round-off (every turbulence term is multiplied by an exact zero).
- `test_laminar_limit_reproduces_poiseuille`: `solve_channel(LaminarChannel1D, Re_tau = 180, n = 33)` against
  `verification.exact.incompressible.poiseuille` evaluated at the nodes (`U = Re_tau y (2 - y) / 2` in channel
  units; the parameter mapping is in the test docstring). The three-point conservative scheme is exact for
  quadratics on any grid, so `assert_array_roundoff(U, U_exact, n_ops = 8 m)` with the helper's scale `max |U|`
  (`Re_tau / 2`); the Newton `atol` of section 3.4 is below this tolerance by construction (`10 gamma(n_ops)`).
- `test_sa_limit_steady_is_poiseuille`: the SA channel from the `nu~ = 0` limit state solved to steady state equals
  the same Poiseuille profile at round-off (the limit holds for the steady solve, not only for the smoke steps).
- `test_sa_nu_t_vanishes_at_wall`: on the converged SA channel at `Re_tau = 180`, `n = 129`: `eddy_viscosity` at
  both wall nodes equals 0 exactly, and `nu_t(y_j) ~ y_j^4` over the first 4 interior nodes,
  `assert_convergence_order(y_j, nu_t_j, expected = 4, reference_abs = max nu_t, n_ops_hint = 16)` (floor 100 * 10
  * gamma(16) * max nu_t, far below `nu_t(y_1)`, measured at the step). Derived: `nu~ -> kappa u_tau y` and `f_v1 ~
  chi^3 / c_v1^3` give `nu_t ~ y^4`. Prototype local slopes 4.000, 4.000, 4.000 (`Re_tau` 1000 and 4000),
  3.998, 3.994, 3.984 (16000).
- `test_sst_nu_t_vanishes_at_wall`: `k_wall = 0` gives `nu_t = 0` at the walls exactly (no power law claimed for SST:
  its near-wall `k ~ y^2` is not pinned here).

### P10-C04 tests/validation/turbulence/test_channel_rans.py (validation, slow; key `mkm1999`, rule 2)

Rows `rans1d.channel.sa.be` and `rans1d.channel.sst.be` (by key), `Re_tau` = 178.12, 392.24, 587.19 (the values in
the MKM file headers, read from the registry leaves, not written in the test), `beta = 3`. Law of the wall, derived
(rule 1, no key):

- `test_total_stress_identity[model-re]` (`n = 129`): at the converged state the discrete flux equals the exact
  total-stress line at every midpoint, `max |F_{i+1/2} - (1 - y_{i+1/2})|` by `assert_roundoff(scale = max_i (|F|
  + |1 - y_m|), n_ops = 8 m)`; by symmetry `F = 0` at the midpoint `y = 1` (odd `n`). Consequence: the wall shear
  is `u_tau = 1`, the normalisation of the law of the wall. Prototype (SA): defect 8.8e-15 (`Re_tau` 178, scale 2,
  tolerance `10 gamma(1024) 2` = 2.3e-12), 1.0e-14 and 2.0e-14 (587, `n` 129 and 257); `F_mid` 0.0.
- `test_viscous_sublayer[model-re]` (`n = 129`): `U+ = y+ - y+^2 / (2 Re_tau) + O(y+^5)` (derived from the stress
  line with `nu_t = O(y^4)`), so `e_j = |U+_j - y+_j|` over the first 4 interior nodes has slope 2:
  `assert_convergence_order(y+_j, e_j, expected = 2, reference_abs = max |U+|, n_ops_hint = 8 m)` (floor about
  `1e-9`, `e_1` about `2e-5`). Prototype local slopes (SA): 2.000, 2.000, 2.001 (178); 2.006, 2.028, 2.081 (587, `y+`
  up to 1.3). The `O(y+^5)` remainder is pre-asymptotic on these nodes (local 4.25 to 4.86) and is not asserted.
- Log layer: not gated. The indicator `y+ dU+/dy+` of SA at `Re_tau` 1000, 4000, 16000 is 2.66, 2.40, 2.40 at
  `y+ = Re_tau^(1/2)` and 2.53, 2.55, 2.56 at `y+ = 0.1 Re_tau` against `1 / kappa = 2.439`, with no monotone
  approach (prototype, section 9), so no order or band can be pre-registered for it (limitation; Q4).

DNS comparison (modeling gap measured explicitly):

Notation (per model and `Re_tau`, DNS points `i` with `0 < y_i/h <= 1`, RANS nodes interpolated linearly):
`e_i^n = U+_n(y_i) - U+_DNS,i`, the modeling gap `g^n = max_i |e_i^n|`, `u_num,i = |U+_257(y_i) - U+_129(y_i)|`
(the 129/257 levels), `d_129 = max_i u_num,i`, `u_ref,i` = half a unit in the last printed digit of `Umean_i` in the
leaf (the Ghia half-digit term of P05-C07 / P08-C08), and the band `b_i = sqrt(u_num,i^2 + u_ref,i^2)` (ASME V&V 20
without input uncertainty, the P08-C08 form). The band holds only numerical and reference uncertainty; nothing
measured from the model-versus-DNS difference enters it (conductor ruling, standing measured-gap rule).

- `test_modeling_gap_grid_converged[model-re]`: `assert_positive([d_129 - |g_257 - g_129|], scale = d_129)` (the gap
  is grid-converged to within the numerical difference) and `assert_positive([d_65 - d_129], scale = d_65)` with
  `d_65 = max_i |U+_129(y_i) - U+_65(y_i)|` (the numerical difference decreases). No order fit: centreline
  differences 0.0924, 0.0326, 0.0076 (SA, 178, `n` 65 to 513; local 1.50, 2.11) are pre-asymptotic at `n = 65`.
- `test_modeling_gap_dominates[model-re]`: `assert_positive([g_257 - d_129], scale = g_257)`.
- `test_mkm_reproduces_frozen_gap[model-re]`: per point `assert_within_band(e_i^257, ref = e_i^frozen, band = b_i,
  band_kind = "proposed")`, label carrying the leaf and point. D2 freeze (Phase 05 D2 precedent): the first run of
  this file on VERIFIED leaves (step 19) records `g^257` and every `e_i^257` per model and `Re_tau`; the conductor
  freezes them into docs/decisions/references.md, entry "P10-C04 D2 freeze", before step 19 commits, and the test
  holds them as a module constant citing that entry. Later runs must reproduce them within `b_i`. The gap values are
  reported at the gate as modeling gaps, never as a pass margin.
- The leaves are read with `reference(...)` (slow; `UnverifiedReference` while UNVERIFIED, section 10).
- Design evidence only, from TLS-unverified bytes (section 10): SA `g` 0.2642, 0.2806, 0.2918, 0.2940 (178, `n` 65
  to 513), 0.4213, 0.4589, 0.4696 (392, `n` 64 to 256), 0.5968, 0.4548, 0.4701, 0.4738 (587, `n` 65 to 513);
  `|g_257 - g_129|` 0.0112 (178) and 0.0153 (587). Per-point `d_129` was not measured in the prototype; step 19
  measures it from the verified files before any C04 amendment.
- `test_channel_rows_are_the_expected_set`.

### P10-C05 tests/ad/test_turbulence_coeffs.py (ad)

Coefficient vector `c` (the row's coefficient Module), direction `d_i = c_i z_i`, `z = normal(key(0))` (relative
perturbation, never chosen per row), `h0 = select_h0(J, c, d, dJ)`, `assert_taylor_slopes(step_sequence(h0), r0,
r1, scale = |J(c)|)`: the first-order remainder `|J(c + h d) - J(c) - h dJ|` slope 2 is the finite-difference
statement; the zeroth-order slope 1 shows `dJ != 0`.

- `test_channel_coefficient_gradient[sa|sst]` (mode `vjp_implicit` from `require_ad_mode`): `J(c) = U_b`, the
  trapezoid bulk velocity of `solve_channel` at `Re_tau = 178.12`, `n = 33`; the gradient is the IFT gradient of
  `steady_state`. Mode `jvp`: `jax.jvp(J, (c,), (d,))` equals `<grad J, d>` by `assert_roundoff(scale = sum_i
  |grad_i d_i|, n_ops = 2 len(c) + 4 m^2)` (the `m^2` counts the dense adjoint solve), and its own Taylor test.
- `test_decay_coefficient_gradient[row-mode]` (`jvp`, `vjp_unrolled`, `vjp_checkpointed`): `J(c) = n_h(c)` at `dt =
  0.025`; plus the derived check `d exact_exponent / dC_e2 = -1 / (C_e2 - 1)^2` and `d (beta_star / beta)` by
  `jax.grad` at round-off (`scale = |derivative|`, `n_ops = 4`).
- `test_les_coefficient_gradient[smagorinsky|wale-mode]`: `J(c)` = kinetic energy after the smoke rollout,
  gradient through `integrate` (`checkpoint_inner` per mode).
- `test_undeclared_modes_raise[row]`: every mode outside the row's set raises `ValueError` in `require_ad_mode`.

### P10-C06 tests/unit/turbulence/les (unit; derived)

- test_eddy_viscosity.py. `test_smagorinsky_zero_in_solid_rotation`: `g = W` antisymmetric (random float64
  rotation vector, 32 points); `S = (g + g^T) / 2` is exactly 0 in IEEE arithmetic, so `nu_t == 0` bitwise.
  `test_wale_zero_in_pure_shear`: `g = a e_1 e_2^T` (random `a`); `g g = 0` exactly, so `Sd = 0` and `nu_t == 0`
  bitwise. `test_wale_zero_in_rotated_shear`: `g = R a e_1 e_2^T R^T` (random rotations), `nu_t` at round-off,
  `assert_roundoff(nu_t, scale = (C_w Delta)^2 |g|, n_ops = 64)`. Controls (must be nonzero, `assert_positive`):
  Smagorinsky in pure shear, WALE in solid rotation.
- test_filters.py. For each filter on `N = 16` random fields with nonzero mean: mean preserved (`G(0) = 1`),
  linearity and commutation with `fourier_derivative`, each by `assert_array_roundoff(n_ops = 10 N^3 log2 N^3)`
  (FFT count); `SpectralCutoff` idempotent at round-off, `BoxFilter` and `GaussianFilter` not (control:
  `assert_positive` on the defect minus its round-off tolerance); second moment `G''(0) = -Delta^2 / 12` for box and
  Gaussian by `jax.grad` twice on the transfer along one axis (`assert_roundoff(scale = Delta^2 / 12, n_ops = 16)`).
- test_germano.py. `L_ij = T_ij - hat(tau_ij)` with `tau = bar(u_i u_j) - bar(u_i) bar(u_j)`, `T = hat(bar(u_i
  u_j)) - hat(bar u_i) hat(bar u_j)`, `L = hat(bar u_i bar u_j) - hat(bar u_i) hat(bar u_j)`, bar = `BoxFilter`,
  hat = `GaussianFilter(2 Delta)`, products in physical space on the same grid; `assert_roundoff(max |L - T +
  hat tau|, scale = max(|L| + |T| + |hat tau|), n_ops = 60 log2 N^3)`. `test_lilly_clip`: `lilly_coefficient(L, M)`
  is 0 for `<LM> < 0` and `<LM> / <MM>` otherwise (direct arrays).
- test_models.py. LES rows: `CATALOG["limits"]` (Smagorinsky, WALE) and `CATALOG["conservation"]` (all three) by
  key (the section 7.3 home), `sgs_dissipation >= 0` for Smagorinsky and WALE on the smoke state, and an `N = 16`,
  `T = 0.5` Taylor-Green wiring run of each row (finite, energy decreasing).

### P10-C07 tests/unit/turbulence/test_diagnostics.py (unit; derived)

On `random_velocity3d(N = 16, seed 7)` and `taylor_green_state(N = 16)`: `sum_n E_n = 0.5 <|u|^2>` by
`assert_roundoff(scale = E, n_ops = N^3)`; for Taylor-Green `E = 1/8` derived by SymPy integration in the test (the
HiOCFD first row reads 0.125, a consistency note only). Dissipation identities: `2 nu <S:S> = nu <|omega|^2> =
dissipation_from_modes` for solenoidal fields, each pair by `assert_roundoff(scale = sum of the two, n_ops = 10
N^3 log2 N^3)`, and `DissipationRate3D` equals `dissipation_vorticity`; control on a gradient field `u = grad phi`:
`2 nu <S:S> - nu <|omega|^2> = 2 nu <(div u)^2>` (derived identity, nonzero) at round-off. Semi-discrete budget:
`energy_rate(RotationalNS3D(two_thirds), s) = -nu <|omega|^2>` at round-off (scale `|advective| + |viscous|`
terms, the Phase 06 Galerkin energy property).

### P10-C08 tests/validation/turbulence/test_les_tgv.py (validation, gpu, slow; key `hiocfd_tgv1600`, VERIFIED)

Taylor-Green at `Re = 1600` on `N = 64` (same `N` for every run), two_thirds, ETDRK4(16, 1.0), `dt = 4e-3`, `T =
20`, snapshots every 0.05 (the P06-C09 setup). `eps(t) = -dE/dt` by central differences of the resolved energy.
Metric `D = max_t |eps(t) - eps_ref(t)|` against `hiocfd_tgv1600.series` interpolated to the snapshot times. Gate:
`D(row) < D(no model)` for `les3d.wale.etdrk4` and `les3d.dynamic.etdrk4` (`assert_positive([D_none - D_row],
scale = D_none)`); the Smagorinsky value is printed and recorded, not asserted (it is known to dissipate in the
laminar transition; Q5). No CPU prototype (`N = 64`, `T = 20` is a GPU job). The criterion stays pending until the
queue result is ingested; it is outside `gate.py --check 10` on CPU.

## 9. Prototype measurements (design evidence)

Every number in this section computed from the MKM files (the DNS gap rows and the gap figures quoted in
sections 1 and 8) is unverified design evidence: the files were read over TLS without certificate verification
(section 10). Step 19 re-measures them from the verified files of step P before any C04 amendment or freeze.

Scratch scripts (NumPy and JAX float64, the exact formulas of sections 2.2, 3 and 8; deleted before the commit;
loaded laptop, so runtimes are not evidence). Channel: full channel, `tanh` `beta = 3`, SA standard with the TMR
constants, pseudo-time backward Euler over `geomspace(1e-3, 1e3, 40)` plus 5 steps of `1e6`, 8 dense Newton
iterations per step, laminar guess scaled by 0.1 and `nu~ = 3 nu`.

| Quantity | Measured |
| --- | --- |
| Decay `|n_h - n|`, `dt` 0.2 to 0.025 (section 8 P10-C01) | k-eps 1.022e-4 to 2.252e-8 (local 4.05, 4.06, 4.04); SST outer 4.246e-6 to 1.125e-9 (3.91, 3.98, 4.00); SST inner 3.271e-6 to 8.485e-10; Wilcox 2006 2.775e-6 to 7.120e-10 |
| Derived exponents | `1 / 0.92` = 1.086957; `0.09 / 0.0828` = 1.086957; `0.09 / 0.075` = 1.2; `0.09 / 0.0708` = 1.271186 |
| SA channel residual, max `|F|` at the end | 3.1e-13 to 2.2e-11 (`n` 65 to 513) |
| SA min `nu~` over all pseudo steps | 1.34e-4, 6.44e-5, 3.16e-5, 1.56e-5 (`Re_tau` 178, `n` 65, 129, 257, 513); same order at 587 |
| SA `U_c` (odd `n` 65, 129, 257, 513), 178 | 18.312977, 18.405412, 18.437966, 18.445535 (differences 0.0924, 0.0326, 0.0076) |
| SA `U_c`, 587 | 20.666219, 20.818873, 20.864313, 20.874826 (differences 0.1527, 0.0454, 0.0105) |
| SA DNS gap max `|U+ - U+_DNS|` (unverified bytes) | 178: 0.2642, 0.2806, 0.2918, 0.2940 (`n` 65 to 513); 392: 0.4213, 0.4589, 0.4696 (`n` 64, 128, 256); 587: 0.5968, 0.4548, 0.4701, 0.4738 (`n` 65 to 513) |
| Total-stress defect | 8.8e-15 (178, `n` 129), 1.0e-14, 2.0e-14 (587, `n` 129, 257); `F_mid = 0.0` |
| Sublayer `|U+ - y+|` local slopes | 2.000, 2.000, 2.001, 2.002 (178); 2.001, 2.003, 2.008, 2.018 (587, `n` 257) |
| Near-wall `nu_t` local slopes | 4.000, 4.000, 4.000 (`Re_tau` 1000, 4000), 3.998, 3.994, 3.984 (16000) |
| Log indicator `y+ dU+/dy+` | 2.660, 2.399, 2.397 at `y+ = Re_tau^(1/2)`; 2.526, 2.551, 2.562 at `0.1 Re_tau` (1000, 4000, 16000), `1 / kappa = 2.439` |
| High `Re_tau` | laminar guess at 4000, `beta = 4.5`: Newton diverged (residual 3.6e13); a turbulent guess converged at 4000 and 16000 |

Not prototyped (pre-registered instead): the SST channel (spike S-SST, section 14), the LES rows and their smoke
costs (step B), P10-C08 (GPU). The LES unit properties (exact zeros, Germano, Parseval, filter moments) are
algebraic identities whose tolerance is round-off by construction; their steps record the measured defects.

## 10. Reference keys

| Key | Criterion | Route | What the auditor records |
| --- | --- | --- | --- |
| `pope2000_keps_decay` | P10-C01 | rule 1 (derived) | `method = "derived"`, quote the SymPy derivation `n = 1 / (C_e2 - 1)`, value at the source's `C_e2`; locator Pope 2000 section 10.4 (doi:10.1017/CBO9780511840531) for the decay solution and Launder and Spalding 1974 (doi:10.1016/0045-7825(74)90029-2) for `C_e2`. Both are not open; if neither can be read the key stays UNVERIFIED (rule 2) and C01 is reference-blocked although its test passes (Q3) |
| `wilcox2006_komega` | P10-C01 | rule 1 (derived) | `n = beta_star / beta_0` with `f_beta = 1`; constants read on the NASA TMR Wilcox2006 page (archived copy web.archive.org/web/20241222073538/https://turbmodels.larc.nasa.gov/wilcox.html, alt text "beta^* = 0.09", "beta_0 = 0.0708"), primary paper Wilcox 2008 (doi:10.2514/1.36541) |
| `mkm1999` | P10-C04 | rule 2 (tabulated), split | leaves `mkm1999.re180`, `.re395`, `.re590` (split-key rule: `SPLIT_KEYS`, gate.py counts the parent VERIFIED only when every leaf is), each a CSV of columns `y/h, y+, Umean` copied as printed strings from `chan{180,395,590}/profiles/chan*.means` at turbulence.oden.utexas.edu. UNVERIFIED design evidence only: this contract read the files over TLS with certificate verification disabled (section 16 Q7), so the hash prefixes it saw (f54c86e3, 211c6b81, 878bc951) and the header `Re_tau` values (178.12, 392.24, 587.19) are not provenance. Step P re-fetches over verified TLS (no `verify=False`, no `-k`, anywhere) and records the full sha256, the URL, the fetch date and the locator (file, columns, header lines) per leaf; if no verified fetch succeeds, or a re-fetch disagrees with itself, the leaves stay UNVERIFIED and P10-C04 is reference-blocked, with no fallback source. No band value is stored in the leaf for the model comparison: the band is computed per point by the V&V 20 formula of section 8 (`band_kind = "proposed"` in its records) |
| `hiocfd_tgv1600` | P10-C08 | already VERIFIED (split, Phase 06) | nothing new; `.series` is used, no band needed (C08 compares two deviations) |

Step P (provenance-auditor) updates `VERIFIED_KEYS`, `ADDED_KEYS`, `SPLIT_KEYS` in tests/harness/test_provenance.py
in the same commit as the registry; steps P of different phases run one after another (conductor). Model
coefficients are not reference values; each closure docstring cites the page or paper it took them from (the
three TMR pages and Launder and Spalding), and the auditor's step P confirms the SA and SST values against the
archived TMR alt text read here (SA `c_b1 = 0.1355`, `sigma = 2/3`, `c_b2 = 0.622`, `kappa = 0.41`, `c_w2 = 0.3`,
`c_w3 = 2`, `c_v1 = 7.1`; SST `beta_1 = 0.075`, `beta_2 = 0.0828`, `beta^* = 0.09`, `sigma_k1 = 0.85`, `sigma_w1 =
0.5`, `sigma_k2 = 1.0`, `sigma_w2 = 0.856`, `a_1 = 0.31`, `kappa = 0.41`).

## 11. Algorithm references (DOIs checked 2026-11-26: handle responseCode 1 and Crossref title and first author)

| DOI | Work (Crossref) | Used for |
| --- | --- | --- |
| 10.2514/6.1992-439 | Spalart and Allmaras 1992, "A one-equation turbulence model for aerodynamic flows" | SA |
| 10.2514/3.12149 | Menter 1994, "Two-equation eddy-viscosity turbulence models for engineering applications" | SST |
| 10.1016/0045-7825(74)90029-2 | Launder and Spalding 1974, "The numerical computation of turbulent flows" | standard k-epsilon |
| 10.2514/1.36541 | Wilcox 2008, "Formulation of the k-w turbulence model revisited" | k-omega 2006 |
| 10.1017/CBO9780511840531 | Pope 2000, "Turbulent Flows" | decay law, filters, spectra |
| 10.1063/1.869966 | Moser, Kim and Mansour 1999, Phys. Fluids 11, 943-945 | DNS data |
| 10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2 | Smagorinsky 1963 | Smagorinsky model |
| 10.1063/1.857955 | Germano, Piomelli, Moin and Cabot 1991 | dynamic model, identity |
| 10.1063/1.858280 | Lilly 1992 | least-squares coefficient |
| 10.1023/A:1009995426001 | Nicoud and Ducros 1999 | WALE |
| 10.1007/b137536 | Sagaut 2006, "Large Eddy Simulation for Incompressible Flows" | filters (box, Gaussian, cutoff) |
| 10.1137/S0036142996304796 | Kelley and Keyes 1998, "Convergence analysis of pseudo-transient continuation" | channel solve |
| 10.1017/S0022112083001159 | Brachet et al. 1983 (checked in Phase 06) | Taylor-Green |

## 12. Interface proposals and dependencies

No change to `cfdlab.core`. New structural Protocol `LimitModel` and dataclass `LimitSpec` in
`cfdlab.testing.invariants` (section 7.1; the `PositivityModel` precedent). No dependency change (SymPy, already a
project dependency, is used in tests only).

## 13. Merge coordination for shared files

| Shared file | Phase 10 change | Rule |
| --- | --- | --- |
| src/cfdlab/registry/entries.py | rows appended by steps 6 (3 rows), 7 (2), 8 (1), 14 (3) | append-only multi-writer; at most one Phase 10 writer per wave; merged serially by the conductor |
| tests/unit/registry/test_turbulence_rows.py (new) | created by step 6, rows appended by 7, 8, 14 | single phase, serial steps |
| src/cfdlab/testing/invariants.py, tests/unit/testing/test_invariants.py | step L: `limits`, `LimitModel`, `LimitSpec`; pinned sets | conductor merges with any other phase editing the pinned sets |
| tests/invariants/test_positivity.py | step 17 appends `test_positivity_rans_*` | Phase 03 and 04 own the rest; `-k rans` checked to select only the appended tests |
| tests/invariants/test_generated_invariants.py | none (parametrized from the registry) | step B times it (section 7.3) |
| tests/ad/test_taylor.py, tests/ad/test_dot_product.py (Phase 11) | none; the new reverse rows join the P11-C01 sweep automatically | each row step runs both files `-k <key>` and records slopes and defects; a failure stops the step |
| src/cfdlab/references/registry.toml, tests/harness/test_provenance.py | step P only | provenance-auditor; steps P of different phases run serially |
| docs/decisions/index.md | step 0 appends `turbulence` and `phase10-contract-amendments` | append-only |
| docs/decisions/invariants.md | step 0 (decision), step L (code record) | conductor |
| package `__init__` files, NOTICE, docs/api/index.md, PROGRESS.md | exports and references returned by workers | conductor only |
| scripts/vast/queue.txt | none (the `10 P10-C08` line exists) | |
| src/cfdlab/spectral/*, adjoint/*, time/*, nonlinear/*, grids/* | none (imported read-only) | owned by Phases 01, 02, 06, 11 |

## 14. Build order

One module with its unit tests, or one gate test, per worker step; each step ends with ruff, ruff format, pyright,
its tests and the fast tier, and a commit `10/<module>: ... | tests: <n> passed | evidence: <magnitudes>`. Steps run
in worktrees from main, at most 3 at a time, never two writers of one file in a wave; a step starts when its
dependencies are merged. A final model and its row land in the same commit; no row claims `limits` before step L
is merged.

| Step | Module or test | Depends on |
| --- | --- | --- |
| 0 | conductor: docs/decisions/turbulence.md (decisions 1 to 7 of section 1, family tags, band rule), stub docs/decisions/phase10-contract-amendments.md, both in the index toctree; invariants.md entry "limits implemented in Phase 10" (decision only); `uv run pytest tests/harness/test_docs_build.py -q` | contract OK |
| P | provenance-auditor: `pope2000_keps_decay`, `wilcox2006_komega` (rule 1), `mkm1999` split (rule 2), seed-test sets in the same commit | 0; serial with other phases' P |
| L | testing/invariants.py `limits` + tests/unit/testing/test_invariants.py (section 7.1) | 0 |
| 1 | rans/base.py, tests/unit/turbulence/rans/test_base.py | 0 |
| 2 | rans/k_epsilon.py, rans/test_k_epsilon.py | 1 |
| 3 | rans/k_omega_sst.py, rans/test_k_omega_sst.py (blend modes, `F1`, `F2` margins at a sample state) | 1 |
| 4 | rans/k_omega.py, rans/test_k_omega.py (Q1) | 1 |
| 5 | rans/spalart_allmaras.py, rans/test_spalart_allmaras.py | 1 |
| 6 | rans/decay.py + 3 decay rows + tests/unit/registry/test_turbulence_rows.py | 2, 3, 4 |
| 7 | rans/channel1d.py (`ChannelGrid`, `LaminarChannel1D`, `SAChannel1D`, `solve_channel`) + 2 rows, rans/test_channel1d.py; pre-registered P11 sweep check (section 16 R1) for both rows | 5, L |
| S | spike S-SST (scratch, conductor's debugger, before step 8). Pre-registered pass: from the default guess the SST channel converges (final residual below the section 3.4 `atol`) at `Re_tau` 178 and 587, `n` 65, 129, 257; positive `k`, `omega` at every pseudo step; total-stress defect at round-off; sublayer slope within `ORDER_SLACK` of 2; record `U_c` and `d_129` (gap only from the verified leaves of step P). Fallbacks in order: (a) guess from the converged SA profile (`k = nu_t omega`, `omega` from the SA `nu_t` and the log-law `omega = u_tau / (sqrt(beta_star) kappa y)`); (b) `PSEUDO_DTS` starting at 1e-5; (c) SST leaves P10-C04 (SA only, amendment) but keeps its row, C02 and C03 claims | 3, 7 |
| 8 | SSTChannel1D + row; pre-registered P11 sweep check (section 16 R1) | S |
| 9 | les/filters.py, tests/unit/turbulence/les/test_filters.py (C06 part) | 0 |
| 10 | les/base.py, les/test_base.py | 0 |
| 11 | les/smagorinsky.py, les/test_smagorinsky.py (C06 part) | 10 |
| 12 | les/wale.py, les/test_wale.py (C06 part) | 10 |
| 13 | les/dynamic.py, les/test_germano.py (C06 part) | 9, 10 |
| 14 | les/models.py, les/cases.py + 3 LES rows, les/test_models.py (C06 part) | 11, 12, 13, L |
| 15 | diagnostics.py, tests/unit/turbulence/test_diagnostics.py (P10-C07) | 0 |
| B | idle timing of test_generated_invariants.py (baseline main vs branch, section 7.3; fallback order on failure) | 6, 7, 8, 14 |
| 16 | (tests only) tests/verification/turbulence/test_decay.py (P10-C01) | 6 |
| 17 | (tests only) appended tests in tests/invariants/test_positivity.py (P10-C02) | 6, 7, 8 |
| 18 | (tests only) tests/unit/turbulence/test_limits.py (P10-C03) | 7, 8 |
| 19 | (tests only) tests/validation/turbulence/test_channel_rans.py (P10-C04); gap figures re-measured from the verified leaves, then the D2 freeze entry (section 8) before the commit | 7, 8, P |
| 20 | (tests only) tests/ad/test_turbulence_coeffs.py (P10-C05) | 6, 7, 8, 14 |
| 21 | (tests only) tests/validation/turbulence/test_les_tgv.py (P10-C08, gpu) | 14, 15 |

Waves (at most 3; no file with two writers inside a wave; entries.py at most once per wave): A = {L, 1, 10};
B = {2, 3, 4}; C = {5, 6, 9}; D = {7, 11, 12}; then S; E = {8, 13, 15}; F = {14, 16, 18}; then B; G = {17, 19, 20};
H = {21}. Step 0 precedes A; P runs when the conductor's serial P queue reaches it, before G. P10-C06 is complete
when steps 9, 11, 12, 13 and 14 are merged (its gate path is the directory). Commit-level invariant: every merged
commit keeps the fast tier green (rows only with their final classes; gate tests only after their modules).

## 15. How the phase closes

- `gate.py --check 10` runs P10-C01 to P10-C07 on CPU, slow cases included (C04 is slow because it reads
  `mkm1999` and solves at `n = 257`).
- Reference blocks (rule 3, kind `reference`) are possible on P10-C01 (if `pope2000_keps_decay` or
  `wilcox2006_komega` stay UNVERIFIED; the test itself passes because it derives the values) and P10-C04 (if any
  `mkm1999` leaf stays UNVERIFIED; the test raises `UnverifiedReference`). With either block `gate.py --mark 10`
  sets `passed_with_blocks`; otherwise `passed`. No block of kind `other` is planned; spike S's fallback (c) is an
  amendment, not a block.
- P10-C08 (`gpu`) is pending: deselected locally, run from the existing queue line, ingested with `gate.py
  --ingest 10`; it does not hold the CPU gate.
- Later phases: Phase 12 learned closures and Phase 13 benchmarks may depend on 10; the rows of this phase stay in
  the P11-C01 sweep and the generated invariants.

## 16. Risks and open questions (recommended rulings)

1. Q1 (accepted). `KOmega2006` closure and decay row (step 4), gated in C01, C02, C05; `wilcox2006_komega` is
   VERIFIED only from the book or Wilcox 2008 (doi:10.2514/1.36541); the archived TMR page is a pointer, not the
   source of record.
2. Q2 (scope note, reported at the gate). No k-epsilon channel (wall functions or damping needed; no criterion uses
   it); docstring limitation and a `# PHASE2:` comment in channel1d.py.
3. Q3 (accepted). The auditor tries Pope 2000 and Launder and Spalding 1974 for `C_e2`; if unread, C01 is
   reference-blocked by rule 2 while its test passes.
4. Q4 (scope note, reported at the gate). The law of the wall is gated as the total-stress identity (`u_tau = 1`)
   and the viscous-sublayer law (order 2); the log law is reported, not gated.
5. Q5. P10-C08 asserts WALE and dynamic only; Smagorinsky is recorded (pre-registered before any run). If WALE or
   dynamic fails on the GPU run, the criterion is blocked kind `other` with a BLOCKERS entry and the conductor
   rules; no re-run at a different `N` after seeing the result.
6. Q6 (ruled, gap 1). C04 band in the V&V 20 form of section 8; the modeling gap is a separate asserted and frozen
   quantity.
7. Q7 (ruled, gap 2). TLS handling of section 10: no `verify=False` anywhere; no verified fetch or a hash mismatch
   leaves the leaves UNVERIFIED and C04 reference-blocked, with no fallback.
8. Risk R1 (P11 sweep, corrected). Every new reverse row joins P11-C01. `select_h0` picks the first rung of the
   ladder that meets the start condition once and never retries a smaller rung after a failure, so a rung at which
   `x0 + h d` drives `nu~` or `k` through zero (NaN or a kink in the remainders) fails the sweep. Pre-registered in
   steps 7 and 8 (and 6, 14 for their rows): measure the smallest positive-part margin over the smoke run, `mu =
   min over steps and nodes of positive_parts`, and compare it with `h0 max |d|` at the rung `select_h0` chooses
   (`d` the sweep's `key(0)` direction on the real view); record both and the sweep result in the commit. If `mu <=
   h0 max |d|` or the sweep fails, remedy order: (a) change the smoke case, same claims, so the positive parts stay
   away from zero (larger `nu~` or `k` floor in the initial data, fewer steps), re-measured; (b) else a Phase 11
   amendment (state-scaled directions in the sweep), which needs a human ruling; the step stops meanwhile.
9. Risk R2 (budget). 16 generated cases, LES cost unmeasured; the section 7.3 fallback order applies.
10. Risk R3 (ties and underflow). SA `min(r, 10)`, SST `F1`/`F2`/limiter, dynamic clip: margins measured at the
    steps (section 6). Near-wall `nu_t` reaches about 1e-12 at the first node; `f_v1` is evaluated divide first.
11. Risk R4 (SST unmeasured). Spike S with pre-registered pass and fallbacks (section 14).

## 17. Rulings of the verifier pass on revision 1 (recorded in revision 2)

Single verifier pass on e0f8844 (human ruling 2026-11-26: one pass, no further review), GAPS 3 plus amendments:

- Gap 1 (Q6, P10-C04): the band is the per-point V&V 20 form `sqrt(u_num^2 + u_ref^2)` of P08-C08, `u_num` from the
  129/257 levels; the modeling gap `g` is a separate asserted quantity (grid-converged `|g_257 - g_129| <= d_129`,
  dominates the numerical error) and is frozen into docs/decisions/references.md on the first verified run (D2
  freeze); later runs reproduce it within the numerical band. Nothing measured enters the band. Section 8 P10-C04.
- Gap 2 (Q7): section 10 hashes and every number computed from the TLS-unverified bytes are labelled unverified
  design evidence; step P re-fetches over verified TLS with full sha256, URL, date and locator; no `verify=False`;
  no verified fetch or a mismatch keeps the leaves UNVERIFIED and C04 reference-blocked, no fallback. Sections 9,
  10, 14 (step 19).
- Gap 3 (Phase 11 sweep): R1 corrected (the ladder picks once, never retries); steps 7 and 8 (and 6, 14)
  pre-register the margin measurement against `h0 max |d|` and the remedy order. Section 16 R1, section 14.
- A1: budget fallback in the Phase 09 form (claim dropped from metadata, same check run directly by key). Section
  7.3. A2: `LimitSpec.n_ops` counts the dense LU, `n_newton * (ops_residual + M^3)`. Section 7.1. A3: SST `omega`
  production `gamma S^2`. Section 3.2. A4: SA `c_2 = 0.7`, `c_3 = 0.9` listed; the C02 `nu_t >= 0` check lives in
  `test_positivity_rans_smoke`, not in the CATALOG check. Sections 3.2, 8.
- Accepted: Q1 (`KOmega2006`; VERIFIED needs the book or Wilcox 2008), Q3. Q2 and Q4 are scope notes reported at
  the gate.
