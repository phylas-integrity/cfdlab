"""Unit tests of `cfdlab.dg.cases`, contract docs/design/phase-07.md sections 4 and 9.

Factories, smoke cases and objectives of the five registered DG rows. The smoke totals are exact: on a uniform
periodic mesh the composite GLL (1D) or nodal triangle (2D) quadrature of a lattice-translated rule annihilates
every Fourier mode whose wavenumber is not a multiple of the element count per axis (discrete orthogonality of
the translates), so the totals equal the means of the smoke data to round-off (Hesthaven and Warburton 2008).
"""

import math
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.test_util import check_grads

from cfdlab import registry
from cfdlab.core.interfaces import Case
from cfdlab.dg import cases as C
from cfdlab.dg import models as M
from cfdlab.dg.stepping import LimitedSSPRK3
from cfdlab.testing.invariants import CATALOG, run_case
from cfdlab.testing.tolerances import assert_array_roundoff, assert_positive, assert_roundoff
from cfdlab.time.ssp import SSPRK3

pytestmark = pytest.mark.unit

TAU = 2.0 * math.pi
TVB_M = 0.2 * TAU**2
SMOKE_BUDGET_S = 10.0
# Section 4 smoke table: class -> (factory, smoke case, (K or shape, p), dt, n_steps, stepper, exact totals).
SMOKE = {
    M.DGAdvectionUpwind1D: (
        C.make_advection_upwind1d,
        C.advection_upwind1d_smoke_case,
        (8, 3),
        0.012,
        32,
        SSPRK3,
        (0.5,),
    ),
    M.DGAdvectionCentral1D: (
        C.make_advection_central1d,
        C.advection_central1d_smoke_case,
        (8, 3),
        0.006,
        32,
        SSPRK3,
        (0.5,),
    ),
    M.DGBurgersRusanovTVB1D: (
        C.make_burgers_tvb1d,
        C.burgers_tvb1d_smoke_case,
        (8, 2),
        0.015,
        32,
        LimitedSSPRK3,
        (1.0,),
    ),
    M.DGEulerHLLCTVB1D: (
        C.make_euler_tvb1d,
        C.euler_tvb1d_smoke_case,
        (4, 2),
        0.016,
        8,
        LimitedSSPRK3,
        (1.0, 0.5, 2.6275),
    ),
    M.DGAdvectionUpwind2D: (
        C.make_advection_upwind2d,
        C.advection_upwind2d_smoke_case,
        ((4, 4), 2),
        0.01,
        16,
        SSPRK3,
        (0.5,),
    ),
}
CLASSES = list(SMOKE)
DG_CLAIMS = [(e, inv) for e in C.DG_ROWS for inv in sorted(e.metadata.invariants)]


def _u0_1d(cls, x):
    """Section 4 initial data at the nodes ``x`` (conservative variables)."""
    if cls in (M.DGAdvectionUpwind1D, M.DGAdvectionCentral1D):
        return (0.5 + jnp.sin(TAU * x) + 0.3 * jnp.cos(2 * TAU * x + 0.7))[..., None]
    if cls is M.DGBurgersRusanovTVB1D:
        return (1.0 + 0.2 * jnp.sin(TAU * x))[..., None]
    rho = 1.0 + 0.2 * jnp.sin(TAU * x)
    v = 0.5 + 0.1 * jnp.cos(TAU * x)
    p = 1.0 + 0.1 * jnp.sin(TAU * x + 0.3)
    return jnp.stack([rho, rho * v, p / 0.4 + 0.5 * rho * v**2], axis=-1)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_factory_builds_row(cls):
    """Each factory returns its row class with the section 4 mesh, law and flux (defaults = smoke configuration)."""
    factory, _, (size, order), *_ = SMOKE[cls]
    model = factory()
    assert type(model) is cls
    mesh = model.operator.mesh
    assert mesh.reference.order == order
    if cls is M.DGAdvectionUpwind2D:
        assert mesh.shape == size
        assert model.operator.beta == (1.0, 0.5)
        assert model.operator.theta == 1.0
    else:
        assert (mesh.elements, mesh.lower, mesh.upper) == (size, 0.0, 1.0)
    if isinstance(model, M.DGBurgersRusanovTVB1D | M.DGEulerHLLCTVB1D):
        assert_roundoff(model.limiter.M - TVB_M, scale=TVB_M, n_ops=4, dtype="float64", label="M")
    if cls is M.DGEulerHLLCTVB1D:
        assert model.operator.law.gamma == 1.4


def test_factory_int_config_and_overrides():
    """Factories accept int configuration (stored as float) and non-default sizes."""
    adv = C.make_advection_upwind1d(elements=4, order=1, a=2)
    assert adv.operator.mesh.elements == 4
    assert adv.operator.law.a == 2.0
    assert isinstance(adv.operator.law.a, float)
    two = C.make_advection_upwind2d(shape=(2, 3), order=1, beta=(1, 2))
    assert two.operator.mesh.shape == (2, 3)
    assert two.operator.beta == (1.0, 2.0)
    lim = C.make_burgers_tvb1d(elements=4, order=1, M=3)
    assert lim.limiter.M == 3.0
    assert isinstance(lim.limiter.M, float)


INVALID = {
    "n_steps": lambda m: C.dg_objective(m, SSPRK3(), 0.01, 0, {}, checkpoint_inner=True),
    "dt": lambda m: C.dg_objective(m, SSPRK3(), 0.0, 4, {}, checkpoint_inner=True),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """dg_objective rejects n_steps < 1 and dt <= 0 (section 2.2 value-range policy)."""
    with pytest.raises(ValueError, match=rule):
        INVALID[rule](C.make_advection_upwind1d(elements=4, order=1))


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_smoke_configuration(cls):
    """Section 4 smoke cases: row class, stepper, dt, steps, params {}, nodal initial data u0(x_j)."""
    _, smoke, _, dt, n_steps, stepper, _ = SMOKE[cls]
    case = smoke()
    assert isinstance(case, Case)
    assert type(case.model) is cls
    assert type(case.stepper) is stepper
    assert (case.dt, case.n_steps, case.params) == (dt, n_steps, {})
    x = case.model.operator.mesh.coordinates("dof")
    if cls is M.DGAdvectionUpwind2D:
        xs, ys = x[..., 0], x[..., 1]
        expected = 0.5 + jnp.sin(TAU * xs) * jnp.cos(TAU * ys) + 0.3 * jnp.sin(TAU * (xs + 2 * ys) + 0.4)
        expected = expected[..., None]
    else:
        expected = _u0_1d(cls, x[..., 0])
    assert case.state0.shape == expected.shape
    assert case.state0.dtype == jnp.float64
    assert_array_roundoff(case.state0, expected, n_ops=20, dtype="float64", label=f"{cls.__name__}:u0")


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_smoke_totals_exact(cls):
    """Conserved totals of the smoke data equal the exact means (0.5, 0.5, 1, (1, 0.5, 2.6275), 0.5): non-vacuity."""
    _, smoke, *_, totals = SMOKE[cls]
    case = smoke()
    t0 = case.model.conserved_totals(case.state0)
    n = int(case.state0.size)
    assert_array_roundoff(t0, jnp.asarray(totals), n_ops=n, dtype="float64", label=f"{cls.__name__}:totals")
    assert_positive(jnp.abs(t0), scale=float(jnp.max(jnp.abs(t0))), label="nonzero totals")


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_objective_matches_direct_rollout(cls):
    """case.objective = mean(s(T)^2) through checkpointed integrate equals an unrolled run_case and dg_objective."""
    _, smoke, *_ = SMOKE[cls]
    case = smoke()
    value = case.objective(case.state0)
    assert value.shape == ()
    assert value.dtype == jnp.float64
    ref = float(jnp.mean(run_case(case) ** 2))
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_roundoff(float(value) - ref, scale=ref, n_ops=n_ops, dtype="float64", label=f"{cls.__name__}:J")
    unrolled = C.unrolled_objective(case)(case.state0)
    assert_roundoff(float(unrolled) - ref, scale=ref, n_ops=n_ops, dtype="float64", label=f"{cls.__name__}:J unrolled")


def test_limiter_inactive_on_euler_smoke_run():
    """P07-C08 on the Euler smoke data: LimitedSSPRK3 equals plain SSPRK3 bitwise, so no TVB flag fires."""
    case = C.euler_tvb1d_smoke_case()
    limited = run_case(case)
    plain = run_case(Case(case.model, SSPRK3(), case.state0, case.params, case.dt, case.n_steps, case.objective))
    assert jnp.array_equal(limited, plain)
    assert float(jnp.max(jnp.abs(limited - case.state0))) > 0.0


def test_limiter_fires_on_steepening_burgers_smoke_run():
    """Burgers steepening, u''(t) = u0''/(1 - t u0')^3: the bound M = sup|u0''| is exceeded before T = 0.48.

    The limited run therefore differs from plain SSPRK3 (a TVB flag fires, measured at step 25 of 32), while the
    limiter preserves cell means, so the totals agree to round-off (Cockburn and Shu 1989).
    """
    case = C.burgers_tvb1d_smoke_case()
    limited = run_case(case)
    plain = run_case(Case(case.model, SSPRK3(), case.state0, case.params, case.dt, case.n_steps, case.objective))
    assert not jnp.array_equal(limited, plain)
    t_lim, t_plain = case.model.conserved_totals(limited), case.model.conserved_totals(plain)
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_array_roundoff(t_lim, t_plain, n_ops=n_ops, dtype="float64", label="burgers totals")


@pytest.mark.parametrize(("entry", "inv"), DG_CLAIMS, ids=lambda v: getattr(getattr(v, "metadata", None), "key", v))
def test_smoke_case_runtime(entry, inv):
    """Section 9: each claimed CATALOG case of a DG row (build, run, check) passes in at most 10 s on CPU."""
    t0 = time.perf_counter()
    CATALOG[inv](entry, entry.smoke_case())
    elapsed = time.perf_counter() - t0
    assert_positive([SMOKE_BUDGET_S - elapsed], scale=SMOKE_BUDGET_S, label=f"{entry.metadata.key}:{inv}:runtime")


def test_rows_identity():
    """DG_ROWS: five rows in section 4 order, metadata is the class metadata, factories and smoke cases match."""
    assert [type(e.factory()) for e in C.DG_ROWS] == CLASSES
    for e, cls in zip(C.DG_ROWS, CLASSES, strict=True):
        assert e.metadata is cls.metadata
        assert e.refine is None
        assert e.smoke_case is SMOKE[cls][1]
    assert set(registry.keys(registry.select(family="dg"))) <= {e.metadata.key for e in C.DG_ROWS}


def test_float32_objective_stays_float32():
    """dtype-generic rollout: a float32 initial state gives a float32 objective close to the float64 one."""
    case = C.advection_upwind1d_smoke_case()
    j32 = case.objective(case.state0.astype(jnp.float32))
    assert j32.dtype == jnp.float32
    j64 = float(case.objective(case.state0))
    n_ops = case.n_steps * case.model.ops_per_step()
    assert_roundoff(float(j32) - j64, scale=j64, n_ops=n_ops, dtype="float32", label="J float32")


def test_vmap_objective():
    """Vmap of the objective over two initial states equals the per-state objective."""
    case = C.advection_upwind2d_smoke_case()
    batch = jnp.stack([case.state0, 2.0 * case.state0])
    out = jax.vmap(case.objective)(batch)
    assert out.shape == (2,)
    n_ops = case.n_steps * case.model.ops_per_step()
    for b in range(2):
        assert_roundoff(
            float(out[b] - case.objective(batch[b])), scale=float(out[b]), n_ops=n_ops, dtype="float64", label="vmap"
        )


def test_check_grads_objective():
    """Finite-difference check of the objective (fwd and rev) on a 4-step reduced upwind case."""
    model = C.make_advection_upwind1d(elements=4, order=2)
    x = model.operator.mesh.coordinates("dof")[..., 0]
    u0 = (0.5 + jnp.sin(TAU * x))[..., None]
    objective = C.dg_objective(model, SSPRK3(), 0.02, 4, {}, checkpoint_inner=True)
    check_grads(objective, (u0,), order=1, modes=["fwd", "rev"])


def test_no_retracing():
    """Repeated jitted objective calls with the same shapes trace once (eqx.debug.assert_max_traces)."""
    model = C.make_advection_central1d(elements=4, order=1)
    objective = C.dg_objective(model, SSPRK3(), 0.01, 4, {}, checkpoint_inner=False)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return objective(u)

    for k in range(3):
        f(jnp.full((4, 2, 1), 0.5 + 0.1 * k))
