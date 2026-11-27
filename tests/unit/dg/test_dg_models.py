"""Unit tests of `cfdlab.dg.models`, contract docs/design/phase-07.md sections 3.16 and 4.

Registered nodal DG rows (Hesthaven and Warburton 2008, eqs. 3.5 and 6.4): one final class per row whose
concrete methods delegate to the injected strong-form operator; the limited rows apply the TVB minmod limiter
(Cockburn and Shu 1989) through `AbstractLimitedModel.limit`; the upwind advection rows expose the discrete
energy as the `EntropyModel` total entropy.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from cfdlab.dg import models as M
from cfdlab.dg.fluxes import CentralFlux
from cfdlab.dg.limiters import TVBLimiter
from cfdlab.dg.mesh1d import DGMesh1D
from cfdlab.dg.mesh2d import DGTriangleMesh
from cfdlab.dg.operators import DGAdvectionOperator2D, DGOperator1D
from cfdlab.dg.stepping import AbstractLimitedModel
from cfdlab.fv.laws import Burgers, Euler1D, LinearAdvection
from cfdlab.fv.riemann.fluxes import HLLC, Rusanov
from cfdlab.testing.invariants import EntropyModel
from cfdlab.testing.tolerances import assert_array_roundoff, assert_roundoff

pytestmark = pytest.mark.unit

GAMMA = 1.4
TVB_M = 0.2 * (2.0 * math.pi) ** 2
REV = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})
FWD = frozenset({"jvp"})
# Contract section 4 table: class -> (key, equations, space_order, AD modes, invariants).
TABLE = {
    M.DGAdvectionUpwind1D: ("dg1d.advection.upwind.p3.ssprk3", "advection1d", 4, REV, {"conservation", "entropy"}),
    M.DGAdvectionCentral1D: ("dg1d.advection.central.p3.ssprk3", "advection1d", 3, REV, {"conservation"}),
    M.DGBurgersRusanovTVB1D: ("dg1d.burgers.rusanov.tvb.p2.ssprk3", "burgers1d", 3, FWD, {"conservation"}),
    M.DGEulerHLLCTVB1D: ("dg1d.euler.hllc.tvb.p2.ssprk3", "euler1d", 3, FWD, {"conservation"}),
    M.DGAdvectionUpwind2D: ("dg2d.advection.upwind.p2.ssprk3", "advection2d", 3, REV, {"conservation", "entropy"}),
}
CLASSES = list(TABLE)
HLLC_DOIS = ("10.1007/BF01414629", "10.1137/S1064827593260140", "10.1137/0725021")


def _model(cls, elements=8, order=2):
    """Build ``cls`` on a periodic unit mesh with its row's law and flux (a = 1, gamma = 1.4, M = TVB_M)."""
    if cls is M.DGAdvectionUpwind2D:
        return cls(operator=DGAdvectionOperator2D(DGTriangleMesh((2, 2), order, (0.0, 0.0), (1.0, 1.0)), (1.0, 0.5), 1))
    mesh = DGMesh1D(elements, order, 0.0, 1.0)
    if cls is M.DGAdvectionUpwind1D:
        return cls(operator=DGOperator1D(mesh, LinearAdvection(1.0), Rusanov()))
    if cls is M.DGAdvectionCentral1D:
        return cls(operator=DGOperator1D(mesh, LinearAdvection(1.0), CentralFlux()))
    if cls is M.DGBurgersRusanovTVB1D:
        return cls(operator=DGOperator1D(mesh, Burgers(), Rusanov()), limiter=TVBLimiter(TVB_M))
    return cls(operator=DGOperator1D(mesh, Euler1D(GAMMA), HLLC()), limiter=TVBLimiter(TVB_M))


def _state(model, seed=0, dtype="float64"):
    """Random admissible nodal state: scalars in [0.2, 1]; Euler from rho, p in [0.5, 1.5], v in [-0.5, 0.5]."""
    rng = np.random.default_rng(seed)
    cells = model.operator.mesh.cells
    shape = (int(cells.shape[0]), int(cells.shape[1]))
    if isinstance(model, M.DGEulerHLLCTVB1D):
        rho, v, p = rng.uniform(0.5, 1.5, shape), rng.uniform(-0.5, 0.5, shape), rng.uniform(0.5, 1.5, shape)
        s = np.stack([rho, rho * v, p / (GAMMA - 1.0) + 0.5 * rho * v**2], axis=-1)
    else:
        s = rng.uniform(0.2, 1.0, (*shape, 1))
    return jnp.asarray(s.astype(dtype))


def _rhs_scale(model, s):
    """Return the summed magnitude of the cancelling rhs terms: volume and lifted surface terms of the strong form."""
    op = model.operator
    if isinstance(op, DGAdvectionOperator2D):
        ref, geo = op.mesh.reference, op.mesh.geometric
        metric = max(float(jnp.max(jnp.abs(geo[n]))) for n in ("rx", "sx", "ry", "sy"))
        vol = metric * (float(jnp.max(jnp.sum(jnp.abs(ref.Dr), 1))) + float(jnp.max(jnp.sum(jnp.abs(ref.Ds), 1))))
        surf = float(jnp.max(geo["Fscale"])) * float(jnp.max(jnp.sum(jnp.abs(ref.lift), 1)))
        return math.hypot(*op.beta) * float(jnp.max(jnp.abs(s))) * (vol + surf)
    ref, f = op.mesh.reference, float(jnp.max(jnp.abs(op.law.flux(s))))
    norm_dr, norm_minv = float(jnp.max(jnp.sum(jnp.abs(ref.Dr), 1))), float(jnp.max(jnp.abs(ref.Minv)))
    return (2.0 / op.mesh.h()) * f * (norm_dr + 4.0 * norm_minv)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_row_metadata_matches_contract_table(cls):
    """Section 4: key, equations, design orders, AD modes, claims, float64, no GPL oracle, the cited DOIs."""
    key, equations, space_order, modes, invariants = TABLE[cls]
    m = cls.metadata
    assert (m.key, m.family, m.equations) == (key, "dg", equations)
    assert (m.space_order, m.time_order) == (space_order, 3)
    assert m.ad_modes == modes
    assert m.invariants == invariants
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert "10.1007/978-0-387-72067-8" in m.references
    assert "10.1016/0021-9991(88)90177-5" in m.references
    limited = cls in (M.DGBurgersRusanovTVB1D, M.DGEulerHLLCTVB1D)
    assert ("10.1090/S0025-5718-1989-0983311-4" in m.references) == limited
    assert ("10.1006/jcph.1998.5892" in m.references) == limited
    assert ("10.1016/0041-5553(62)90062-9" in m.references) == (cls in (M.DGAdvectionUpwind1D, M.DGBurgersRusanovTVB1D))
    assert all(d in m.references for d in HLLC_DOIS) == (cls is M.DGEulerHLLCTVB1D)
    assert len(set(m.references)) == len(m.references)


def test_protocols_and_mixins():
    """EntropyModel only for the upwind advection rows; AbstractLimitedModel only for the TVB rows."""
    for cls in CLASSES:
        model = _model(cls)
        assert isinstance(model, EntropyModel) == (cls in (M.DGAdvectionUpwind1D, M.DGAdvectionUpwind2D))
        assert isinstance(model, AbstractLimitedModel) == (cls in (M.DGBurgersRusanovTVB1D, M.DGEulerHLLCTVB1D))
        assert isinstance(model, M.AbstractDGModel1D) == (cls is not M.DGAdvectionUpwind2D)


# One case per ValueError rule of section 2.2 ("DG final models: flux or law not the row's").
INVALID = {
    "advection_law": (
        "law",
        lambda: M.DGAdvectionUpwind1D(operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), Burgers(), Rusanov())),
    ),
    "upwind_flux": (
        "flux",
        lambda: M.DGAdvectionUpwind1D(operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), LinearAdvection(1), CentralFlux())),
    ),
    "central_flux": (
        "flux",
        lambda: M.DGAdvectionCentral1D(operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), LinearAdvection(1), Rusanov())),
    ),
    "burgers_flux": (
        "flux",
        lambda: M.DGBurgersRusanovTVB1D(
            operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), Burgers(), HLLC()), limiter=TVBLimiter(1.0)
        ),
    ),
    "euler_law": (
        "law",
        lambda: M.DGEulerHLLCTVB1D(
            operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), Burgers(), HLLC()), limiter=TVBLimiter(1.0)
        ),
    ),
    "theta_2d": (
        "flux",
        lambda: M.DGAdvectionUpwind2D(
            operator=DGAdvectionOperator2D(DGTriangleMesh((1, 1), 1, (0, 0), (1, 1)), (1.0, 0.5), 0.0)
        ),
    ),
}


@pytest.mark.parametrize("rule", list(INVALID))
def test_invalid_config_raises(rule):
    """Section 2.2 (Phase 03 decision (iii) pattern): __check_init__ rejects a law or flux other than the row's."""
    field, build = INVALID[rule]
    with pytest.raises(ValueError, match=field):
        build()


def test_int_config_accepted():
    """Section 2.2: int static configuration is stored as float (TVB M, advection speed and 2D beta, theta)."""
    lim = M.DGBurgersRusanovTVB1D(
        operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), Burgers(), Rusanov()), limiter=TVBLimiter(8)
    )
    assert isinstance(lim.limiter.M, float)
    assert lim.limiter.M == 8.0
    adv = M.DGAdvectionUpwind1D(operator=DGOperator1D(DGMesh1D(4, 1, 0, 1), LinearAdvection(2), Rusanov()))
    assert isinstance(adv.operator.law.a, float)
    two = M.DGAdvectionUpwind2D(operator=DGAdvectionOperator2D(DGTriangleMesh((1, 1), 1, (0, 0), (1, 1)), (1, 2), 1))
    assert two.operator.beta == (1.0, 2.0)
    assert isinstance(two.operator.theta, float)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_methods_delegate_to_operator(cls):
    """explicit_rhs = operator.rhs, implicit_rhs = 0, conserved_totals = operator.totals, ops_per_step formula."""
    model = _model(cls)
    s = _state(model, 1)
    k, n_loc, ncomp = s.shape
    assert model.ops_per_step() == 3 * k * n_loc * ncomp * (4 * n_loc + 20)
    rhs = model.explicit_rhs(s, 0.0, {})
    assert rhs.shape == s.shape
    n_ops = 4 * n_loc + 20
    assert_array_roundoff(rhs, model.operator.rhs(s), n_ops=n_ops, dtype="float64", label=f"{cls.__name__}:rhs")
    implicit = model.implicit_rhs(s, 0.0, {})
    assert implicit.shape == s.shape
    assert not jnp.any(implicit)
    totals = model.conserved_totals(s)
    assert totals.shape == (ncomp,)
    assert_array_roundoff(totals, model.operator.totals(s), n_ops=k * n_loc, dtype="float64", label="totals")


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_constant_state_hand_values(cls):
    """Free stream and totals: a constant state has zero rhs and totals equal to the constant (unit domain)."""
    model = _model(cls)
    k, n_loc = (int(n) for n in model.operator.mesh.cells.shape)
    euler = jnp.asarray([1.0, 0.5, 1.0 / (GAMMA - 1.0) + 0.125])  # rho = 1, v = 0.5, p = 1
    c = euler if cls is M.DGEulerHLLCTVB1D else jnp.asarray([2.0])
    s = jnp.broadcast_to(c, (k, n_loc, c.size))
    rhs = model.explicit_rhs(s, 0.0, {})
    defect = float(jnp.max(jnp.abs(rhs)))
    assert_roundoff(defect, scale=_rhs_scale(model, s), n_ops=4 * n_loc + 20, dtype="float64", label="free stream")
    assert_array_roundoff(model.conserved_totals(s), c, n_ops=k * n_loc, dtype="float64", label="totals")


def test_max_stable_dt_hand_values():
    """Max_stable_dt: h / (max|lambda| (2p + 1)) in 1D, 2 / (|beta| max Fscale (2p + 1)) in 2D (Fscale = 2/h)."""
    adv = M.DGAdvectionUpwind1D(operator=DGOperator1D(DGMesh1D(4, 3, 0.0, 1.0), LinearAdvection(-2.0), Rusanov()))
    dt = adv.max_stable_dt(jnp.ones((4, 4, 1)), {})
    assert dt.shape == ()
    assert_roundoff(float(dt) - 1.0 / 56.0, scale=1.0 / 56.0, n_ops=8, dtype="float64", label="advection dt")
    euler = _model(M.DGEulerHLLCTVB1D)  # K = 8, p = 2
    u = jnp.broadcast_to(jnp.asarray([1.0, 0.5, 1.0 / (GAMMA - 1.0) + 0.125]), (8, 3, 3))
    expected = 0.125 / ((0.5 + math.sqrt(GAMMA)) * 5.0)
    assert_roundoff(
        float(euler.max_stable_dt(u, {})) - expected, scale=expected, n_ops=20, dtype="float64", label="euler"
    )
    # 2 x 2 boxes of the unit square: legs 1/2, hypotenuse sqrt(2)/2, area 1/8, so max Fscale = sJ/J = 4 sqrt(2).
    two = _model(M.DGAdvectionUpwind2D)
    expected = 2.0 / (math.sqrt(1.25) * 4.0 * math.sqrt(2.0) * 5.0)
    got = float(two.max_stable_dt(jnp.ones((8, 6, 1)), {}))
    assert_roundoff(got - expected, scale=expected, n_ops=20, dtype="float64", label="2d dt")


@pytest.mark.parametrize("cls", [M.DGAdvectionUpwind1D, M.DGAdvectionUpwind2D], ids=lambda c: c.__name__)
def test_entropy_is_discrete_energy(cls):
    """EntropyModel methods: E = (1/2) sum_K J_K u^T M u (a constant 2 on the unit domain gives E = 2) and its scale."""
    model = _model(cls)
    k, n_loc = (int(n) for n in model.operator.mesh.cells.shape)
    const = jnp.full((k, n_loc, 1), 2.0)
    e = model.total_entropy(const)
    assert e.shape == ()
    assert_roundoff(float(e) - 2.0, scale=2.0, n_ops=k * n_loc**2, dtype="float64", label="E(2)")
    s = _state(model, 4)
    assert_roundoff(
        float(model.total_entropy(s) - model.operator.energy(s)),
        scale=float(model.operator.energy_scale(s)),
        n_ops=k * n_loc**2,
        dtype="float64",
        label="energy",
    )
    scale = model.entropy_scale(s)
    assert_roundoff(
        float(scale - model.operator.energy_scale(s)),
        scale=float(scale),
        n_ops=k * n_loc**2,
        dtype="float64",
        label="scale",
    )
    assert float(scale) >= float(model.total_entropy(s)) > 0.0


@pytest.mark.parametrize("cls", [M.DGBurgersRusanovTVB1D, M.DGEulerHLLCTVB1D], ids=lambda c: c.__name__)
def test_limit_is_tvb_limiter(cls):
    """Limit = TVBLimiter(M)(s, mesh)[0]: a spike is flagged and limited, smooth data are returned bitwise."""
    model = _model(cls)
    x = model.operator.mesh.coordinates("dof")[..., 0]
    smooth = 1.0 + 0.2 * jnp.sin(2.0 * jnp.pi * x)
    if cls is M.DGEulerHLLCTVB1D:
        smooth = Euler1D(GAMMA).from_primitive(jnp.stack([smooth, 0.5 + 0 * x, 1.0 + 0 * x], axis=-1))
    else:
        smooth = smooth[..., None]
    assert jnp.array_equal(model.limit(smooth), smooth)
    spike = smooth.at[3, 1].add(1.0)
    ref, flags = TVBLimiter(TVB_M)(spike, model.operator.mesh)
    assert bool(flags[3, 0])
    out = model.limit(spike)
    assert jnp.array_equal(out, ref)
    assert not jnp.array_equal(out, spike)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_jit_eager_and_float32(cls):
    """Jit equals eager; a float32 state gives float32 rhs, dt, totals (and limit, energy where defined)."""
    model = _model(cls)
    n_loc = int(model.operator.mesh.cells.shape[1])
    for dtype in ("float64", "float32"):
        s = _state(model, 3, dtype)
        eager = model.explicit_rhs(s, 0.0, {})
        jitted = eqx.filter_jit(model.explicit_rhs)(s, 0.0, {})
        assert eager.dtype == jitted.dtype == jnp.dtype(dtype)
        assert model.max_stable_dt(s, {}).dtype == jnp.dtype(dtype)
        assert model.conserved_totals(s).dtype == jnp.dtype(dtype)
        if isinstance(model, AbstractLimitedModel):
            assert model.limit(s).dtype == jnp.dtype(dtype)
        if isinstance(model, EntropyModel):
            assert model.total_entropy(s).dtype == model.entropy_scale(s).dtype == jnp.dtype(dtype)
        assert_array_roundoff(jitted, eager, n_ops=4 * n_loc + 20, dtype=dtype, label=f"jit {dtype}")


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_vmap_over_batch(cls):
    """Batch contract: vmap of explicit_rhs over three states equals the per-state rhs."""
    model = _model(cls)
    batch = jnp.stack([_state(model, k) for k in range(3)])
    out = jax.vmap(lambda u: model.explicit_rhs(u, 0.0, {}))(batch)
    assert out.shape == batch.shape
    n_ops = 4 * int(batch.shape[2]) + 20
    for b in range(3):
        assert_array_roundoff(out[b], model.explicit_rhs(batch[b], 0.0, {}), n_ops=n_ops, dtype="float64", label="vmap")


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_check_grads_explicit_rhs(cls):
    """Finite-difference check of explicit_rhs: fwd and rev for the reverse rows, fwd for the limited rows."""
    model = _model(cls, elements=4, order=2)
    s = _state(model, 8)
    modes = ["fwd", "rev"] if "vjp_unrolled" in cls.metadata.ad_modes else ["fwd"]
    check_grads(lambda u: model.explicit_rhs(jnp.asarray(u), 0.0, {}), (s,), order=1, modes=modes)


def test_no_retracing():
    """Repeated jitted calls with the same shapes trace once (eqx.debug.assert_max_traces)."""
    model = _model(M.DGEulerHLLCTVB1D)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def f(u):
        return model.limit(u + model.explicit_rhs(u, 0.0, {}))

    for k in range(3):
        f(_state(model, 10 + k))
