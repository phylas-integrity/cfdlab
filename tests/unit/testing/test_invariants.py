"""Invariants CATALOG (KICKOFF Appendix C7): names, implemented checks, generation helper."""

import dataclasses
import math
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from equinox import AbstractVar

from cfdlab import registry
from cfdlab.bc.ghost import GhostBC, Periodic
from cfdlab.core.interfaces import (
    AbstractEnergyBudget,
    AbstractGalilean,
    AbstractModel,
    AbstractTimeStepper,
    Case,
    SolverEntry,
    SolverMetadata,
)
from cfdlab.fv.laws import Burgers, Euler1D
from cfdlab.fv.reconstruction.constant import PiecewiseConstant
from cfdlab.fv.riemann.fluxes import Rusanov
from cfdlab.fv.semidiscrete import FiniteVolume1D
from cfdlab.grids.staggered import StaggeredGrid
from cfdlab.grids.uniform import UniformGrid
from cfdlab.testing import fixtures as F
from cfdlab.testing import invariants as inv_mod
from cfdlab.testing.invariants import (
    CATALOG,
    EntropyModel,
    LimitModel,
    LimitSpec,
    PositivityModel,
    SymmetricModel,
    case_id,
    invariant_cases,
    run_case,
)
from cfdlab.testing.tolerances import ToleranceError, assert_array_roundoff, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

NAMES = {
    "conservation",
    "steady_state",
    "free_stream",
    "translation",
    "rotation_reflection",
    "galilean",
    "similarity",
    "positivity",
    "entropy",
    "energy_budget",
    "dt_independence",
    "limits",
}


def _case(model, u0, k=0.7, dt=0.05, n_steps=20):
    return Case(
        model=model,
        stepper=F.RK4(),
        state0=u0,
        params={"k": k},
        dt=dt,
        n_steps=n_steps,
        objective=lambda u: jnp.sum(u**2),
    )


def _entry(model_cls, u0, **kw):
    return SolverEntry(metadata=model_cls.metadata, factory=model_cls, smoke_case=lambda: _case(model_cls(), u0, **kw))


U0 = jnp.linspace(0.5, 1.5, 16)


def _stretched_entry() -> SolverEntry:
    (entry,) = [e for e in F.HARNESS_ENTRIES if e.metadata.key == "toy.stretched_advection"]
    return entry


def test_catalog_names():
    """CATALOG holds exactly the twelve names of Appendix C7."""
    assert set(CATALOG) == NAMES


def test_registry_invariants_exist():
    """Meta-test: every invariant named in registry metadata exists in CATALOG."""
    for e in registry.ALL:
        assert e.metadata.invariants <= set(CATALOG), e.metadata.key


def test_invariant_cases_generation():
    """invariant_cases yields one pair per claimed invariant and rejects unknown names."""
    e = _entry(F.Identity, U0)
    pairs = invariant_cases([e])
    assert [inv for _, inv in pairs] == sorted(F.Identity.metadata.invariants)
    assert case_id(e) == "toy.identity"
    assert case_id("conservation") == "conservation"
    bad = SolverEntry(
        metadata=dataclasses.replace(F.Identity.metadata, invariants=frozenset({"nope"})),
        factory=F.Identity,
        smoke_case=e.smoke_case,
    )
    with pytest.raises(KeyError, match="nope"):
        invariant_cases([bad])


@pytest.mark.parametrize("inv", sorted(F.Identity.metadata.invariants))
def test_identity_satisfies_claimed_invariants(inv):
    """du/dt = 0 conserves its total, keeps any state steady and commutes with shifts."""
    e = _entry(F.Identity, U0)
    CATALOG[inv](e, e.smoke_case())


def test_conservation_detects_drift():
    """Decay changes sum(u): a model whose totals drift fails the conservation check."""
    e = _entry(F.Identity, U0)
    drifting = _case(F.LinearDecay(), U0)
    with pytest.raises(ValueError, match="conserved_totals is empty"):
        CATALOG["conservation"](e, drifting)


def test_steady_state_detects_motion():
    """Exponential decay is not steady: the steady_state check fails."""
    e = _entry(F.LinearDecay, U0)
    with pytest.raises(ToleranceError, match="steady_state"):
        CATALOG["steady_state"](e, e.smoke_case())


def test_translation_detects_inhomogeneity():
    """With a spatially varying rate k(x) a periodic shift does not commute with the step."""
    e = _entry(F.LinearDecay, U0, k=jnp.linspace(0.1, 1.0, 16))
    with pytest.raises(ToleranceError, match="translation"):
        CATALOG["translation"](e, e.smoke_case())
    homogeneous = _entry(F.LinearDecay, U0)
    CATALOG["translation"](homogeneous, homogeneous.smoke_case())


def test_dt_independence_rk4_order4():
    """Richardson differences of RK4 on linear decay shrink as dt^4 (Hairer, Norsett, Wanner 1993).

    Linear decay is asymptotic from dt = 0.1 (local slopes 4.04, 4.02 measured in Phase 0);
    cubic decay is not (slopes 5.9, 2.5, 3.7 from dt = 0.1), so it is not used here.
    """
    e = _entry(F.LinearDecay, U0, dt=0.1, n_steps=5)
    CATALOG["dt_independence"](e, e.smoke_case())


class _MislabeledEuler(AbstractTimeStepper):
    """Forward Euler that claims order 4: dt_independence must reject it."""

    order = 4

    def init(self, model, s, t0, dt, params):
        return None

    def step(self, model, s, ss, t, dt, params):
        return s + dt * model.explicit_rhs(s, t, params), None


def test_dt_independence_detects_wrong_order():
    """A first-order stepper declared fourth order fails the dt_independence check."""
    case = dataclasses.replace(_case(F.LinearDecay(), U0, dt=0.1, n_steps=5), stepper=_MislabeledEuler())
    with pytest.raises(ToleranceError, match="dt_independence"):
        CATALOG["dt_independence"](_entry(F.LinearDecay, U0), case)


IMPLEMENTED = {
    "conservation",
    "steady_state",
    "translation",
    "dt_independence",
    "free_stream",
    "positivity",
    "entropy",
    "energy_budget",
    "galilean",
    "rotation_reflection",
    "limits",
}
DEFERRED_PHASES = {
    "similarity": "13",
}


@pytest.mark.parametrize("inv", sorted(NAMES - IMPLEMENTED))
def test_deferred_invariants_raise(inv):
    """Invariants needing later-phase operators raise NotImplementedError naming the phase."""
    e = _entry(F.Identity, U0)
    with pytest.raises(NotImplementedError, match="Phase"):
        CATALOG[inv](e, e.smoke_case())


def test_deferred_invariant_phases():
    """The deferred set and the phase named by each deferred check are exactly the contract's (Phase 01 section 9)."""
    assert set(DEFERRED_PHASES) == NAMES - IMPLEMENTED
    assert len(DEFERRED_PHASES) + len(IMPLEMENTED) == len(NAMES)
    e = _entry(F.Identity, U0)
    for name, phase in DEFERRED_PHASES.items():
        with pytest.raises(NotImplementedError, match=f"Phase {phase}"):
            CATALOG[name](e, e.smoke_case())


def test_free_stream_passes_stretched_advection():
    """Free-stream preservation: the semi-discrete operator keeps a uniform state uniform on a stretched grid.

    This checks uniform-state preservation only, not the discrete geometric conservation law proper
    (metric identities; P04-C03, P7F-C06). See docs/decisions/invariants.md.
    """
    entry = _stretched_entry()
    case = entry.smoke_case()
    CATALOG["free_stream"](entry, case)


def test_stretched_advection_ops_per_step_breakdown():
    """ops_per_step is the documented 56 + 8 (4 RK4 stages x per-axis stencil, scale, accumulate, plus combination)."""
    model = _stretched_entry().smoke_case().model
    stages, stencil_ops, combine = F.RK4.order, 4, 8  # four-stage RK4: stages == order
    per_stage = len(model.wind) * (stencil_ops + 1 + 1) + len(model.wind)
    assert stages * per_stage == 56
    assert model.ops_per_step() == stages * per_stage + combine


def test_free_stream_detects_inconsistent_metric():
    """Negative control: u_t = -(1/J) d(J u)/dxi with inconsistent J does not preserve a uniform state."""
    assert F.InconsistentMetricAdvection.metadata not in {e.metadata for e in F.HARNESS_ENTRIES}
    case = Case(F.InconsistentMetricAdvection(), F.RK4(), U0, {}, 0.05, 20, lambda u: jnp.sum(u**2))
    entry = _entry(F.InconsistentMetricAdvection, U0)
    with pytest.raises(ToleranceError, match="free_stream"):
        CATALOG["free_stream"](entry, case)


def test_free_stream_rejects_bare_2d_state():
    """A bare (nx, ny) state has no identifiable component axis: free_stream raises ValueError."""
    entry = _stretched_entry()
    case = dataclasses.replace(entry.smoke_case(), state0=jnp.ones((16, 12)))
    with pytest.raises(ValueError, match="component axis"):
        CATALOG["free_stream"](entry, case)


def test_free_stream_detects_nonuniform_source():
    """A spatially varying source u_t = (x - mean x) u moves a uniform state: free_stream fails."""
    assert F.NonUniformSource.metadata not in {e.metadata for e in F.HARNESS_ENTRIES}
    case = Case(F.NonUniformSource(), F.RK4(), U0, {}, 0.05, 20, lambda u: jnp.sum(u**2))
    entry = _entry(F.NonUniformSource, U0)
    with pytest.raises(ToleranceError, match="free_stream"):
        CATALOG["free_stream"](entry, case)


def test_free_stream_zero_state_raises():
    """A state with zero mean proves nothing for a linear model: free_stream raises ValueError."""
    entry = _stretched_entry()
    case = dataclasses.replace(entry.smoke_case(), state0=jnp.zeros((16, 12, 1)))
    with pytest.raises(ValueError, match="nonzero mean"):
        CATALOG["free_stream"](entry, case)


def test_run_case_matches_exact_decay():
    """run_case integrates the case: RK4 decay after 20 steps of 0.05 is near u0 exp(-k t)."""
    s = run_case(_case(F.LinearDecay(), U0))
    exact = U0 * jnp.exp(-0.7 * 1.0)
    err = float(jnp.max(jnp.abs(s - exact)))
    assert 0.0 < err < 1e-6
    assert_array_roundoff(run_case(_case(F.Identity(), U0)), U0, n_ops=1, dtype="float64", label="identity")


# Phase 03 step 13: positivity and entropy (contract docs/design/phase-03.md section 7).

PERIODIC_FV = GhostBC(rules=((Periodic(), Periodic()),), order=2)
N_FV = 64


def _local_meta(key, equations, invariants):
    return SolverMetadata(
        key=key,
        family="fv",
        equations=equations,
        ad_modes=frozenset({"jvp"}),
        space_order=1,
        time_order=3,
        invariants=frozenset(invariants),
        dtypes_verified=frozenset({"float64"}),
        references=(),
    )


class _LocalFV1D(AbstractModel[Any]):
    """Test-local first-order finite-volume model over FiniteVolume1D (outside hierarchy rule (c))."""

    scheme: AbstractVar[FiniteVolume1D]

    def explicit_rhs(self, s, t, params):
        return self.scheme.rhs(s, t, params)

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return self.scheme.h / self.scheme.max_wave_speed(s)

    def conserved_totals(self, s):
        return self.scheme.totals(s)

    def ops_per_step(self):
        return self.scheme.ops_per_step()

    def positive_parts(self, s):
        return self.scheme.law.positive_parts(s)

    def total_entropy(self, s):
        return self.scheme.h * jnp.sum(self.scheme.law.entropy(s))

    def entropy_scale(self, s):
        return self.scheme.h * jnp.sum(jnp.abs(self.scheme.law.entropy(s)))


def _pc_rusanov(law):
    return FiniteVolume1D(
        law=law,
        reconstruction=PiecewiseConstant(),
        flux=Rusanov(),
        grid=UniformGrid(shape=(N_FV,), lower=(0.0,), upper=(1.0,), halo=1),
        bc=PERIODIC_FV,
        variables="conservative",
    )


class _LocalEulerPC(_LocalFV1D):
    """Euler (gamma = 1.4), piecewise-constant reconstruction, Rusanov flux, periodic."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.euler1d.rusanov.pc", "euler1d", {"positivity"})
    scheme: FiniteVolume1D = eqx.field(default_factory=lambda: _pc_rusanov(Euler1D(1.4)))


class _LocalBurgersPC(_LocalFV1D):
    """Burgers, piecewise-constant reconstruction, Rusanov flux, periodic."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.burgers1d.rusanov.pc", "burgers1d", {"entropy"})
    scheme: FiniteVolume1D = eqx.field(default_factory=lambda: _pc_rusanov(Burgers()))


def _x_centers():
    return (jnp.arange(N_FV) + 0.5) / N_FV


def _euler_smoke_state():
    """Section 6.3 Euler smoke data (point values at the cell centers), conservative variables."""
    x = _x_centers()
    rho = 1.0 + 0.2 * jnp.sin(2 * jnp.pi * x + 0.3) + 0.05 * jnp.cos(6 * jnp.pi * x + 1.1)
    v = 0.5 + 0.1 * jnp.sin(4 * jnp.pi * x + 0.7)
    p = 1.0 + 0.1 * jnp.cos(2 * jnp.pi * x + 2.0)
    return Euler1D(1.4).from_primitive(jnp.stack([rho, v, p], axis=-1))


def _burgers_smoke_state():
    """Section 6.3 Burgers smoke data."""
    x = _x_centers()
    return (0.5 + 0.16 * jnp.sin(2 * jnp.pi * x + 0.3) + 0.04 * jnp.cos(6 * jnp.pi * x + 1.1))[:, None]


def _fv_entry(cls, u0):
    def smoke():
        model = cls()
        dt = float(0.5 * model.max_stable_dt(u0, {}))
        return Case(model, SSPRK3(), u0, {}, dt, 16, lambda u: jnp.sum(u[:, 0] ** 2))

    return SolverEntry(metadata=cls.metadata, factory=cls, smoke_case=smoke)


class _Drain(AbstractModel[Any]):
    """du/dt = -1: the single positive part u reaches zero at t = min u0 (negative control)."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.drain", "du/dt=-1", {"positivity"})

    def explicit_rhs(self, s, t, params):
        return -jnp.ones_like(s)

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return jnp.asarray(jnp.inf, s.dtype)

    def conserved_totals(self, s):
        return jnp.sum(s, keepdims=True)

    def ops_per_step(self):
        return 16

    def positive_parts(self, s):
        return s[..., None]


class _Growth(AbstractModel[Any]):
    """du/dt = u: the quadratic entropy sum u^2/2 grows like exp(2 t) (negative control)."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.growth", "du/dt=u", {"entropy"})

    def explicit_rhs(self, s, t, params):
        return s

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return jnp.asarray(jnp.inf, s.dtype)

    def conserved_totals(self, s):
        return jnp.sum(s, keepdims=True)

    def ops_per_step(self):
        return 16

    def total_entropy(self, s):
        return jnp.sum(0.5 * s**2)

    def entropy_scale(self, s):
        return jnp.sum(jnp.abs(0.5 * s**2))


def test_positivity_passes_local_fv_model():
    """Positivity of density and pressure: first-order Rusanov FV with SSPRK3 at CFL 0.5 keeps rho, p > 0.

    Rusanov (local Lax-Friedrichs) is positivity preserving under its CFL restriction (Perthame and Shu 1996),
    and SSPRK3 is a convex combination of forward Euler steps (Shu and Osher 1988).
    """
    assert isinstance(_LocalEulerPC(), PositivityModel)
    e = _fv_entry(_LocalEulerPC, _euler_smoke_state())
    CATALOG["positivity"](e, e.smoke_case())


def test_positivity_detects_negative_part():
    """Negative control: under du/dt = -1 from min u0 = 0.5, the part u crosses zero at t = 0.5 < T = 1."""
    e = _entry(_Drain, U0)
    with pytest.raises(ToleranceError, match=r"local\.drain:positivity"):
        CATALOG["positivity"](e, _case(_Drain(), U0))


def test_positivity_requires_protocol():
    """A model without positive_parts, or with npos = 0 (Burgers), cannot claim positivity: ValueError."""
    e = _entry(F.Identity, U0)
    with pytest.raises(ValueError, match="PositivityModel"):
        CATALOG["positivity"](e, e.smoke_case())
    b = _fv_entry(_LocalBurgersPC, _burgers_smoke_state())
    with pytest.raises(ValueError, match="npos"):
        CATALOG["positivity"](b, b.smoke_case())


def test_entropy_passes_local_fv_model():
    """Entropy inequality: total entropy h sum u^2/2 of a first-order E-scheme does not increase (Osher 1984).

    Periodic Burgers, Rusanov flux (an E-scheme), SSPRK3 (convex combination of forward Euler steps), CFL 0.5;
    Tadmor 1987 for the discrete entropy inequality of E-schemes.
    """
    assert isinstance(_LocalBurgersPC(), EntropyModel)
    e = _fv_entry(_LocalBurgersPC, _burgers_smoke_state())
    CATALOG["entropy"](e, e.smoke_case())


def test_entropy_detects_increase():
    """Negative control: under du/dt = u the entropy sum u^2/2 grows each step by a factor near exp(2 dt)."""
    e = _entry(_Growth, U0)
    with pytest.raises(ToleranceError, match=r"local\.growth:entropy"):
        CATALOG["entropy"](e, _case(_Growth(), U0))


def test_entropy_requires_protocol():
    """A model without total_entropy and entropy_scale cannot claim the entropy invariant: ValueError."""
    e = _entry(F.Identity, U0)
    with pytest.raises(ValueError, match="EntropyModel"):
        CATALOG["entropy"](e, e.smoke_case())


# Phase 05 step 19: energy_budget and galilean (contract docs/design/phase-05.md section 6.1).

S0_HARMONIC = jnp.array([1.0, 0.5])
HARMONIC_DT, HARMONIC_STEPS = 0.05, 20


def _harmonic_entry(cls, **kw):
    def smoke():
        return Case(cls(**kw), F.RK4(), S0_HARMONIC, {}, HARMONIC_DT, HARMONIC_STEPS, lambda s: jnp.sum(s**2))

    return SolverEntry(metadata=cls.metadata, factory=cls, smoke_case=smoke)


class _WalledHarmonic(AbstractModel[Any], AbstractEnergyBudget):
    """RotatingHarmonic carrying a grid with a wall axis: energy_budget must refuse it in Phase 05."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.walled_harmonic", "rotating_harmonic", {"energy_budget"})
    inner: F.RotatingHarmonic = eqx.field(default_factory=F.RotatingHarmonic)
    grid: StaggeredGrid = eqx.field(
        default_factory=lambda: StaggeredGrid(
            shape=(4, 4), lower=(0.0, 0.0), upper=(1.0, 1.0), periodic=(True, False), halo=1
        )
    )

    def explicit_rhs(self, s, t, params):
        return self.inner.explicit_rhs(s, t, params)

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return self.inner.max_stable_dt(s, params)

    def conserved_totals(self, s):
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self):
        return self.inner.ops_per_step()

    def kinetic_energy(self, s):
        return self.inner.kinetic_energy(s)

    def energy_budget(self, s, t, params):
        return self.inner.energy_budget(s, t, params)


def test_energy_budget_passes_rotating_harmonic():
    """Energy identity dE/dt = <s, A s> = -gamma |s|^2 for s' = A s (rotation plus damping), E = |s|^2/2.

    The semi-discrete identity holds to round-off at five states; the per-step trapezoid closure of the budget
    converges at order min(4, 2) = 2 (trapezoid rule, RK4 error O(dt^4) per unit time).
    """
    e = _harmonic_entry(F.RotatingHarmonic)
    CATALOG["energy_budget"](e, e.smoke_case())


def test_energy_budget_detects_missing_term():
    """Negative control: a budget that omits the damping term -gamma |s|^2 violates the energy identity."""
    e = _harmonic_entry(F.LeakyEnergy)
    with pytest.raises(ToleranceError, match=r"toy\.leaky_energy:energy_budget:identity"):
        CATALOG["energy_budget"](e, e.smoke_case())


def test_energy_budget_requires_interface():
    """A model that is not an AbstractEnergyBudget (IC-1) cannot claim energy_budget: ValueError."""
    e = _entry(F.Identity, U0)
    with pytest.raises(ValueError, match="AbstractEnergyBudget"):
        CATALOG["energy_budget"](e, e.smoke_case())


def test_energy_budget_rejects_wall_axis():
    """Phase 05 scope (docs/decisions/invariants.md): a wall axis needs a boundary-work term, so ValueError."""
    e = _harmonic_entry(_WalledHarmonic)
    with pytest.raises(ValueError, match="periodic"):
        CATALOG["energy_budget"](e, e.smoke_case())


def test_energy_budget_rejects_n_steps_not_divisible_by_4():
    """The five identity states sit at k n / 4 steps: n_steps not divisible by 4 raises ValueError."""
    e = _harmonic_entry(F.RotatingHarmonic)
    case = dataclasses.replace(e.smoke_case(), n_steps=HARMONIC_STEPS + 1)
    with pytest.raises(ValueError, match="divisible by 4"):
        CATALOG["energy_budget"](e, case)


def test_energy_budget_pins_scales(monkeypatch):
    """Section 6.1 energy_budget scales are the contract's (identity and per-step closure).

    Identity: n_ops = ops_per_step and scale = B.scale + sum |terms| at s_k = run(k n/4).
    Closure: hs = dt / 2^j, expected = min(order, 2), n_ops_hint = 16 n ops_per_step, reference_abs = max |B_m|.
    For s' = A s with damping gamma the largest |B| = gamma |s|^2 is at the initial state (|s| decays).
    """
    calls: dict[str, list[dict[str, Any]]] = {"roundoff": [], "order": []}
    monkeypatch.setattr(inv_mod, "assert_roundoff", lambda d, **kw: calls["roundoff"].append({"d": d, **kw}))
    monkeypatch.setattr(inv_mod, "assert_convergence_order", lambda h, e, **kw: calls["order"].append({"hs": h, **kw}))
    e = _harmonic_entry(F.RotatingHarmonic)
    case = e.smoke_case()
    model = case.model
    CATALOG["energy_budget"](e, case)
    assert len(calls["roundoff"]) == 5
    q = HARMONIC_STEPS // 4
    for k, c in enumerate(calls["roundoff"]):
        s_k = S0_HARMONIC if k == 0 else run_case(case, n_steps=k * q)
        b = model.energy_budget(s_k, k * q * HARMONIC_DT, {})
        want = float(b.scale) + sum(abs(float(v)) for v in b.terms.values())
        assert_roundoff(c["scale"] - want, scale=want, n_ops=4, dtype="float64", label="pin:identity_scale")
        assert c["n_ops"] == model.ops_per_step()
        assert c["label"] == "toy.rotating_harmonic:energy_budget:identity"
    (o,) = calls["order"]
    assert list(o["hs"]) == [HARMONIC_DT / 2**j for j in range(5)]
    assert o["expected"] == 2.0
    assert o["n_ops_hint"] == 16 * HARMONIC_STEPS * model.ops_per_step()
    b_max = model.gamma * float(jnp.sum(S0_HARMONIC**2))
    assert_roundoff(o["reference_abs"] - b_max, scale=b_max, n_ops=4, dtype="float64", label="pin:closure_ref")


BURGERS_NU, BURGERS_T, BURGERS_AMP, BURGERS_N0 = 0.01, 1.0, 0.25, 128


def _burgers_dt(n: int, length: float) -> tuple[float, int]:
    """Return (dt, n_steps) with n_steps dt = T, stable for RK4 under the boost U = L / T (CFL 0.5, diffusion 0.25)."""
    h, u = length / n, length / BURGERS_T
    m = math.ceil(BURGERS_T / min(0.5 * h / (u + BURGERS_AMP), 0.25 * h * h / BURGERS_NU))
    return BURGERS_T / m, m


def _burgers_case(k: int) -> Case:
    """Level k of the Burgers refinement family: n = 128 2^k, u0 = 0.25 sin x, T = 1, nu = 0.01."""
    model = F.ViscousBurgers1D(n=BURGERS_N0 * 2**k)
    dt, m = _burgers_dt(model.n, model.length)
    x = jnp.arange(model.n) * (model.length / model.n)
    return Case(model, F.RK4(), BURGERS_AMP * jnp.sin(x), {"nu": BURGERS_NU}, dt, m, lambda u: jnp.sum(u**2))


def _burgers_entry(space_order: int | None = 1, refine: bool = True) -> SolverEntry:
    meta = dataclasses.replace(F.ViscousBurgers1D.metadata, space_order=space_order)
    return SolverEntry(
        metadata=meta,
        factory=F.ViscousBurgers1D,
        smoke_case=lambda: _burgers_case(0),
        refine=_burgers_case if refine else None,
    )


class _BurgersRows(AbstractModel[Any], AbstractGalilean):
    """Two independent viscous Burgers rows along periodic axis 1; axis 0 is a wall axis (2D galilean fixture)."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.burgers_rows", "burgers_rows", {"galilean"})
    inner: F.ViscousBurgers1D
    walls_only: bool = eqx.field(static=True, default=False)

    def explicit_rhs(self, s, t, params):
        return jax.vmap(lambda r: self.inner.explicit_rhs(r, t, params))(s)

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return self.inner.max_stable_dt(s[0], params)

    def conserved_totals(self, s):
        return jnp.sum(s, axis=1)

    def ops_per_step(self):
        return self.inner.ops_per_step()

    def boost(self, s, velocity):
        if len(velocity) != 2 or velocity[0] != 0.0:
            raise ValueError(f"boost must lie along periodic axis 1, got {velocity}")
        return s + velocity[1]

    def galilean_lengths(self):
        return (None, None if self.walls_only else self.inner.length)


def _rows_entry(walls_only: bool = False) -> SolverEntry:
    def refine(k):
        c = _burgers_case(k)
        s0 = jnp.stack([c.state0, -0.6 * c.state0])
        return dataclasses.replace(c, model=_BurgersRows(c.model, walls_only), state0=s0)

    return SolverEntry(
        metadata=_BurgersRows.metadata, factory=_BurgersRows, smoke_case=lambda: refine(0), refine=refine
    )


def test_galilean_passes_viscous_burgers_order1():
    """Galilean invariance of u_t + u u_x = nu u_xx (boost by U = L / T, one period in T) holds at O(h).

    First-order upwind convection breaks the continuum symmetry at its design order 1: measured
    d_k = 3.83e-2, 2.02e-2, 1.04e-2, 5.30e-3 (n = 128..1024), local slopes 0.92, 0.96, 0.98 (NumPy prototype).
    """
    e = _burgers_entry()
    CATALOG["galilean"](e, e.smoke_case())


def test_galilean_detects_wrong_order():
    """Negative control: the same first-order Burgers model declared space_order = 2 fails the order check."""
    e = _burgers_entry(space_order=2)
    with pytest.raises(ToleranceError, match=r"toy\.viscous_burgers1d:galilean"):
        CATALOG["galilean"](e, e.smoke_case())


def test_galilean_requires_interface_and_refine():
    """The galilean check needs an AbstractGalilean model (IC-1) and entry.refine (IC-2): ValueError otherwise."""
    e = _entry(F.Identity, U0)
    with pytest.raises(ValueError, match="AbstractGalilean"):
        CATALOG["galilean"](e, e.smoke_case())
    b = _burgers_entry(refine=False)
    with pytest.raises(ValueError, match="refine"):
        CATALOG["galilean"](b, b.smoke_case())


def test_galilean_all_wall_axes_raise():
    """galilean_lengths None on every axis (no periodic axis to boost along): ValueError."""
    e = _rows_entry(walls_only=True)
    with pytest.raises(ValueError, match="periodic axis"):
        CATALOG["galilean"](e, e.smoke_case())


def test_galilean_boosts_first_periodic_axis_2d():
    """Dimension-generic boost: lengths (None, L) give U = (0, L / T); Burgers rows pass at order 1.

    The model's boost raises ValueError on a nonzero wall-axis component, so passing pins U[0] = 0.
    """
    e = _rows_entry()
    CATALOG["galilean"](e, e.smoke_case())


def test_galilean_pins_order_inputs(monkeypatch):
    """Section 6.1 step 4 order-check inputs are the contract's.

    hs = 2^-k, expected = space_order, reference_abs = max |U| + max |s0|, n_ops_hint = c3.n_steps c3.ops_per_step().
    """
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(inv_mod, "assert_convergence_order", lambda h, e, **kw: calls.append({"hs": h, "e": e, **kw}))
    e = _burgers_entry()
    CATALOG["galilean"](e, e.smoke_case())
    (o,) = calls
    c0, c3 = _burgers_case(0), _burgers_case(3)
    assert list(o["hs"]) == [1.0, 0.5, 0.25, 0.125]
    assert o["expected"] == 1.0
    assert o["n_ops_hint"] == c3.n_steps * c3.model.ops_per_step()
    want = c0.model.length / (c0.n_steps * c0.dt) + BURGERS_AMP
    assert_roundoff(o["reference_abs"] - want, scale=want, n_ops=4, dtype="float64", label="pin:galilean_ref")
    assert o["label"] == "toy.viscous_burgers1d:galilean"


def test_galilean_spectral_branch_pins_scale(monkeypatch):
    """Section 6.1 step 3 (spectral branch, space_order None) round-off inputs are the contract's.

    assert_roundoff(d_0, scale = max |run(c0, boost(s0, U))|, n_ops = c0.n_steps c0.model.ops_per_step()).
    """
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(inv_mod, "assert_roundoff", lambda d, **kw: calls.append({"d": d, **kw}))
    e = _burgers_entry(space_order=None)
    CATALOG["galilean"](e, e.smoke_case())
    (c,) = calls
    c0 = _burgers_case(0)
    u = c0.model.length / (c0.n_steps * c0.dt)
    boosted = run_case(c0, state0=c0.model.boost(c0.state0, (u,)))
    assert c["scale"] == float(jnp.max(jnp.abs(boosted)))
    assert c["n_ops"] == c0.n_steps * c0.model.ops_per_step()
    plain = run_case(c0)
    assert c["d"] == float(jnp.max(jnp.abs(c0.model.boost(boosted, (-u,)) - plain)))
    assert c["label"] == "toy.viscous_burgers1d:galilean"


# Phase 04 step H: IC-1, run_case and _record compiled once per model structure (docs/design/phase-04.md 14.1).


def test_run_case_matches_uncompiled_integrate():
    """IC-1: the compiled ``run_case`` equals an uncompiled ``integrate`` of the same case at round-off.

    Law: the compiled program evaluates the same SSPRK3 recursion; XLA fusion may reorder operations, so the
    difference is bounded by ``assert_array_roundoff`` with ``n_ops = n_steps x ops_per_step``.
    """
    from cfdlab.core.interfaces import SnapshotRecorder
    from cfdlab.time.integrate import integrate

    e = _fv_entry(_LocalEulerPC, _euler_smoke_state())
    c = e.smoke_case()
    ref, _ = integrate(
        c.model,
        c.stepper,
        c.state0,
        t0=0.0,
        dt=c.dt,
        n_snapshots=1,
        recorder=SnapshotRecorder(observables=(), every=c.n_steps),
        params=c.params,
        checkpoint_inner=False,
    )
    got = run_case(c)
    assert got.shape == ref.shape
    assert got.dtype == ref.dtype
    assert_array_roundoff(
        got, ref, n_ops=c.n_steps * c.model.ops_per_step(), dtype="float64", label="ic1:run_case_vs_integrate"
    )


def test_run_case_compiles_once_per_model_structure(monkeypatch):
    """IC-1: equal-structure cases and new initial states reuse one compiled ``run_case`` program.

    Two fresh ``smoke_case()`` builds, a rolled (translation) and a reflected initial state of the same dtype and
    weak type trace the body once (``eqx.debug.assert_max_traces(max_traces=1)`` raises on a second trace).
    """
    once = eqx.filter_jit(eqx.debug.assert_max_traces(inv_mod._run_body, max_traces=1))
    monkeypatch.setattr(inv_mod, "_run_compiled", once)
    e = _fv_entry(_LocalEulerPC, _euler_smoke_state())
    c1, c2 = e.smoke_case(), e.smoke_case()
    a = run_case(c1)
    b = run_case(c2, state0=jnp.roll(c2.state0, 1, axis=0))
    run_case(c2, state0=jnp.flip(c2.state0, axis=0))
    assert eqx.debug.get_num_traces(once) == 1
    n_ops = c1.n_steps * c1.model.ops_per_step()
    assert_array_roundoff(jnp.roll(a, 1, axis=0), b, n_ops=n_ops, dtype="float64", label="ic1:translation_reuse")


def test_record_compiles_once_per_model_structure(monkeypatch):
    """IC-1: ``_record`` (positivity, entropy) compiles once per model structure and probe set.

    Two fresh smoke cases through ``CATALOG["positivity"]`` trace the recorder body once; the entropy check's
    probe set is a different structure and may trace once more.
    """
    once = eqx.filter_jit(eqx.debug.assert_max_traces(inv_mod._record_body, max_traces=1))
    monkeypatch.setattr(inv_mod, "_record_compiled", once)
    e = _fv_entry(_LocalEulerPC, _euler_smoke_state())
    CATALOG["positivity"](e, e.smoke_case())
    CATALOG["positivity"](e, e.smoke_case())
    assert eqx.debug.get_num_traces(once) == 1


# Phase 04 build step 13 (docs/design/phase-04.md section 10): rotation_reflection through SymmetricModel.
N_SQ = 12
H_SQ = 1.0 / N_SQ
SQUARE_ACTIONS = (
    ("rotate90", lambda u: jnp.rot90(u, 1, axes=(0, 1))),
    ("rotate180", lambda u: jnp.rot90(u, 2, axes=(0, 1))),
    ("reflect0", lambda u: jnp.flip(u, axis=0)),
    ("transpose01", lambda u: jnp.swapaxes(u, 0, 1)),
)


class _SquareModel(AbstractModel[Any]):
    """Test-local periodic 12 x 12 one-component model on the unit square (outside hierarchy rule (c))."""

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return jnp.asarray(0.25 * H_SQ**2, s.dtype)

    def conserved_totals(self, s):
        return H_SQ**2 * jnp.sum(s, keepdims=True)

    def ops_per_step(self):
        return 3 * N_SQ * N_SQ * 8


class _Diffusion(_SquareModel):
    """``u_t = Laplacian u`` with the periodic five-point stencil: equivariant under the square's symmetry group."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.diffusion2d", "heat2d", {"rotation_reflection"})

    def explicit_rhs(self, s, t, params):
        lap = jnp.roll(s, 1, 0) + jnp.roll(s, -1, 0) + jnp.roll(s, 1, 1) + jnp.roll(s, -1, 1) - 4.0 * s
        return lap / H_SQ**2

    def symmetry_actions(self):
        return SQUARE_ACTIONS


class _UpwindWind10(_SquareModel):
    """First-order upwind advection with wind ``(1, 0)``: not equivariant under the axis swap (negative control)."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.upwind2d", "advection2d", {"rotation_reflection"})

    def explicit_rhs(self, s, t, params):
        return -(s - jnp.roll(s, 1, 0)) / H_SQ

    def symmetry_actions(self):
        return (("rotate01", lambda u: jnp.swapaxes(u, 0, 1)),)


class _TransposeOnly(_Diffusion):
    """Diffusion declaring only the swap of the axes (for the vacuous-action check)."""

    def symmetry_actions(self):
        return (("transpose01", lambda u: jnp.swapaxes(u, 0, 1)),)


class _NoActions(_Diffusion):
    """Diffusion declaring an empty symmetry group."""

    def symmetry_actions(self):
        return ()


def _square_state(weak=False):
    """Return generic data with no symmetry of the square (nonzero mean); ``weak`` gives a weakly typed array."""
    i = jnp.arange(N_SQ)
    x, y = jnp.meshgrid((i + 0.5) * H_SQ, (i + 0.5) * H_SQ, indexing="ij")
    f = jnp.sin(2 * jnp.pi * x + 0.4) * jnp.cos(4 * jnp.pi * y + 1.1) + 0.3 * jnp.sin(2 * jnp.pi * (x + 2 * y) + 0.2)
    if weak:
        ii, jj = jnp.meshgrid(i, i, indexing="ij")
        k = (3 * ii * ii + 5 * jj + 2 * ii * jj + ii) % 13  # int32 lattice data, no symmetry of the square
        return 1.0 + 0.05 * (jnp.full((N_SQ, N_SQ), 1.0) * k)  # weak float times strong int stays weak
    return 1.0 + 0.5 * f


def _square_entry(cls, u0=None):
    def smoke():
        s0 = _square_state() if u0 is None else u0
        return Case(cls(), SSPRK3(), s0, {}, 0.2 * H_SQ**2, 10, lambda u: jnp.sum(u**2))

    return SolverEntry(metadata=cls.metadata, factory=cls, smoke_case=smoke)


def test_rotation_reflection_passes_local_model():
    """Equivariance ``S(g u0) = g S(u0)`` of periodic diffusion under the four actions of the square (round-off)."""
    e = _square_entry(_Diffusion)
    assert isinstance(_Diffusion(), SymmetricModel)
    CATALOG["rotation_reflection"](e, e.smoke_case())


def test_rotation_reflection_detects_asymmetric_model():
    """Upwind advection with wind ``(1, 0)`` is not equivariant under the axis swap: ``ToleranceError``."""
    e = _square_entry(_UpwindWind10)
    with pytest.raises(ToleranceError, match="rotation_reflection:rotate01"):
        CATALOG["rotation_reflection"](e, e.smoke_case())


def test_rotation_reflection_requires_protocol():
    """A model without ``symmetry_actions`` (not a SymmetricModel) or with no action raises ``ValueError``."""
    e = _entry(F.Identity, U0)
    assert not isinstance(F.Identity(), SymmetricModel)
    with pytest.raises(ValueError, match="SymmetricModel"):
        CATALOG["rotation_reflection"](e, e.smoke_case())
    e0 = _square_entry(_NoActions)
    with pytest.raises(ValueError, match="at least one action"):
        CATALOG["rotation_reflection"](e0, e0.smoke_case())


def test_rotation_reflection_vacuous_action_raises():
    """An initial state invariant under the action proves nothing: ``ValueError`` (the free_stream precedent)."""
    a = _square_state()
    e = _square_entry(_TransposeOnly, u0=a + a.T)
    with pytest.raises(ValueError, match="transpose01"):
        CATALOG["rotation_reflection"](e, e.smoke_case())


def test_rotation_reflection_reuses_compiled_program(monkeypatch):
    """IC-1: the reference run and the four acted runs trace ``_run_body`` once; actions keep the weak type.

    The initial state is weakly typed; ``rot90``, ``flip`` and ``swapaxes`` keep the weak type, and the check passes
    ``g(s0)`` to ``run_case`` unchanged, so the five runs share one compiled program.
    """
    once = eqx.filter_jit(eqx.debug.assert_max_traces(inv_mod._run_body, max_traces=1))
    monkeypatch.setattr(inv_mod, "_run_compiled", once)
    s0 = _square_state(weak=True)
    assert jax.typeof(s0).weak_type
    for _, g in SQUARE_ACTIONS:
        assert jax.typeof(g(s0)).weak_type
    e = _square_entry(_Diffusion, u0=s0)
    CATALOG["rotation_reflection"](e, e.smoke_case())
    assert eqx.debug.get_num_traces(once) == 1


# Phase 10 step L: limits (contract docs/design/phase-10.md section 7.1).

N_LIM = 16
K_LIM = 0.7
LIMIT_OPS = 3 * N_LIM  # ops of one RK4 stage pair of the coupled rhs, one full step in the test's accounting


class _Coupled(AbstractModel[Any]):
    """``du/dt = -k u - v``, ``dv/dt = -v / 2 + r`` on a ``(2, n)`` state; with ``v = 0`` and ``r = 0`` it is decay.

    The ``v = 0`` limit of the coefficient row ``v`` reduces the model to ``F.LinearDecay`` (``du/dt = -k u``) on the
    ``u`` row; ``r`` is a residual source that ``_Leaky`` keeps nonzero (negative control).
    """

    metadata: ClassVar[SolverMetadata] = _local_meta("local.coupled", "decay+coupling", {"limits"})
    source: ClassVar[float] = 0.0

    def explicit_rhs(self, s, t, params):
        u, v = s[0], s[1]
        return jnp.stack([-params["k"] * u - v, -0.5 * v + self.source])

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return jnp.asarray(2.78 / params["k"], s.dtype)

    def conserved_totals(self, s):
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self):
        return LIMIT_OPS

    def limits(self) -> tuple[LimitSpec, ...]:
        u0 = jnp.linspace(0.5, 1.5, N_LIM)
        reduced = Case(F.LinearDecay(), F.RK4(), u0, {"k": K_LIM}, 999.0, 1, lambda u: jnp.sum(u**2))
        return (LimitSpec("v -> 0 (decay)", jnp.stack([u0, jnp.zeros_like(u0)]), reduced, lambda s: s[0], LIMIT_OPS),)


class _Leaky(_Coupled):
    """Coupled model whose ``v = 0`` limit keeps the source ``r = 0.3``: ``v`` leaves 0 and drives ``u``."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.leaky", "decay+source", {"limits"})
    source: ClassVar[float] = 0.3


class _NoLimits(_Coupled):
    """Coupled model declaring no limit."""

    def limits(self) -> tuple[LimitSpec, ...]:
        return ()


def _limit_entry(cls):
    def smoke():
        s0 = jnp.stack([jnp.linspace(0.5, 1.5, N_LIM), jnp.linspace(0.2, -0.1, N_LIM)])
        return Case(cls(), F.RK4(), s0, {"k": K_LIM}, 0.05, 20, lambda s: jnp.sum(s**2))

    return SolverEntry(metadata=cls.metadata, factory=cls, smoke_case=smoke)


def test_limits_passes_local_model(monkeypatch):
    """Limit consistency: ``project(S_full(s0)) = S_reduced(project(s0))`` for the ``v = 0`` limit (round-off).

    With ``v = 0`` the coupling term ``-v`` and the ``v`` equation vanish exactly, so the ``u`` row follows ``du/dt =
    -k u``, ``F.LinearDecay``. The reduced case carries ``dt = 999``, ``n_steps = 1``: the check must run it with the
    full case's ``dt = 0.05`` and ``n_steps = 20`` (otherwise the defect is O(1)), and passes ``n_ops = n_steps *
    spec.n_ops`` and the label ``key:limits:name`` to ``assert_array_roundoff``.
    """
    assert isinstance(_Coupled(), LimitModel)
    e = _limit_entry(_Coupled)
    case = e.smoke_case()
    seen = []

    def spy(a, b, *, n_ops, dtype, label):
        seen.append((n_ops, label, a.shape, b.shape))
        assert_array_roundoff(a, b, n_ops=n_ops, dtype=dtype, label=label)

    monkeypatch.setattr(inv_mod, "assert_array_roundoff", spy)
    CATALOG["limits"](e, case)
    assert seen == [(20 * LIMIT_OPS, "local.coupled:limits:v -> 0 (decay)", (N_LIM,), (N_LIM,))]


def test_limits_detects_mismatch():
    """Negative control: a residual source ``r = 0.3`` in the ``v`` equation breaks the limit (``ToleranceError``)."""
    e = _limit_entry(_Leaky)
    with pytest.raises(ToleranceError, match=r"local\.leaky:limits:v -> 0 \(decay\)"):
        CATALOG["limits"](e, e.smoke_case())


def test_limits_requires_protocol():
    """A model without ``limits`` (not a LimitModel) or with no spec cannot claim the invariant: ``ValueError``."""
    e = _entry(F.Identity, U0)
    assert not isinstance(F.Identity(), LimitModel)
    with pytest.raises(ValueError, match="LimitModel"):
        CATALOG["limits"](e, e.smoke_case())
    e0 = _limit_entry(_NoLimits)
    with pytest.raises(ValueError, match="at least one spec"):
        CATALOG["limits"](e0, e0.smoke_case())


# Phase 10 amendment 1: LimitSpec.params_override (a callable params -> params, default identity).


class _Damped(AbstractModel[Any]):
    """``du/dt = -k u - c u`` with ``c = params["c"]``; the coefficient limit ``c = 0`` is ``F.LinearDecay``."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.damped", "decay+damping", {"limits"})
    override: ClassVar[bool] = True

    def explicit_rhs(self, s, t, params):
        return -params["k"] * s - params["c"] * s

    def implicit_rhs(self, s, t, params):
        return jnp.zeros_like(s)

    def max_stable_dt(self, s, params):
        return jnp.asarray(2.78 / (params["k"] + params["c"]), s.dtype)

    def conserved_totals(self, s):
        return jnp.zeros((0,), s.dtype)

    def ops_per_step(self):
        return LIMIT_OPS

    def limits(self) -> tuple[LimitSpec, ...]:
        u0 = jnp.linspace(0.5, 1.5, N_LIM)
        reduced = Case(F.LinearDecay(), F.RK4(), u0, {"k": K_LIM}, 999.0, 1, lambda u: jnp.sum(u**2))
        if not self.override:
            return (LimitSpec("c -> 0 (decay)", u0, reduced, lambda s: s, LIMIT_OPS),)
        return (LimitSpec("c -> 0 (decay)", u0, reduced, lambda s: s, LIMIT_OPS, lambda p: {**p, "c": 0.0}),)


class _DampedNoOverride(_Damped):
    """The same model whose spec omits ``params_override``: the full run keeps ``c = 0.4``."""

    metadata: ClassVar[SolverMetadata] = _local_meta("local.damped0", "decay+damping", {"limits"})
    override: ClassVar[bool] = False


def _damped_entry(cls):
    def smoke():
        return Case(cls(), F.RK4(), jnp.linspace(0.2, 1.0, N_LIM), {"k": K_LIM, "c": 0.4}, 0.05, 20, jnp.sum)

    return SolverEntry(metadata=cls.metadata, factory=cls, smoke_case=smoke)


def test_limit_spec_params_override_default_is_identity():
    """Amendment 1: an omitted ``params_override`` returns its argument unchanged (the same object)."""
    spec = _DampedNoOverride().limits()[0]
    p = {"k": K_LIM, "c": 0.4}
    assert spec.params_override(p) is p


def test_limits_params_override_applies_coefficient_limit():
    """Coefficient limit (amendment 1): with ``c = 0`` from ``params_override`` the full model is ``du/dt = -k u``.

    The full case runs with ``params_override(case.params)`` and must equal the reduced ``F.LinearDecay`` run at
    round-off; the case's own ``params`` are not mutated.
    """
    e = _damped_entry(_Damped)
    case = e.smoke_case()
    CATALOG["limits"](e, case)
    assert case.params == {"k": K_LIM, "c": 0.4}


def test_limits_without_override_detects_coefficient():
    """Negative control: without the override the full run keeps ``c = 0.4`` and the limit check fails."""
    e = _damped_entry(_DampedNoOverride)
    with pytest.raises(ToleranceError, match=r"local\.damped0:limits:c -> 0 \(decay\)"):
        CATALOG["limits"](e, e.smoke_case())
