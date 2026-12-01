"""Registry rows of the Phase 09 particle models (contract docs/design/phase-09.md sections 4 and 9).

Identity rule: each row's metadata is the model class's own ``metadata`` ClassVar and the row's factory builds that
class. Counts are taken per family over keys with the family prefix, never ``len(ALL)``. Append-only multi-writer
file (section 15): each Phase 09 row step appends its family's part. SPH part: build step 6.
"""

from typing import Any

import pytest

from cfdlab import registry
from cfdlab.particles.kdk import PredictorKDK
from cfdlab.sph.delta_sph import DeltaWCSPH
from cfdlab.sph.wcsph import WCSPH
from cfdlab.testing.invariants import CATALOG

pytestmark = pytest.mark.unit

# --------------------------------------------------------------------------------------------
# SPH part (step 6; steps 7 and 8 append the TVF and ISPH rows to SPH_ROWS_EXPECTED)
# --------------------------------------------------------------------------------------------

SPH_ROWS_EXPECTED = [
    ("sph.deltawcsph.wendland2.kdk", DeltaWCSPH, frozenset({"jvp"})),
    ("sph.wcsph.av.wendland2.kdk", WCSPH, frozenset({"none"})),
]


def _sph_entries():
    return [e for e in registry.select(family="sph") if e.metadata.key.startswith("sph.")]


@pytest.mark.parametrize(("key", "cls", "modes"), SPH_ROWS_EXPECTED, ids=[r[0] for r in SPH_ROWS_EXPECTED])
def test_sph_row_identity(key, cls, modes):
    """Identity rule and section 4 metadata: one row per key, metadata is cls.metadata, factory builds cls."""
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "sph", "wcsph2d", 2, None)
    assert m.ad_modes == modes
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="sph")).count(key) == 1
    assert type(entry.factory()) is cls


@pytest.mark.parametrize(("key", "cls", "modes"), SPH_ROWS_EXPECTED, ids=[r[0] for r in SPH_ROWS_EXPECTED])
def test_sph_smoke_case_parameters(key, cls, modes):
    """Section 4 smoke case: 16 x 16 periodic box, h = 1.3 dx, PredictorKDK, dt = 0.25 h / 13, 100 steps."""
    case = registry.get(key).smoke_case()
    model: Any = case.model  # row-specific fields (AbstractModel declares none)
    assert type(model) is cls
    assert isinstance(case.stepper, PredictorKDK)
    assert case.n_steps == 100
    assert case.dt == 0.25 * model.h / 13.0
    assert model.h == 1.3 / 16
    assert model.eos.c0 == 10.0
    assert model.eta == 0.01
    assert model.nu == 0.0
    assert model.ops_pair == 120
    assert model.alpha == (0.0 if cls is DeltaWCSPH else 0.1)
    assert cls is not DeltaWCSPH or model.delta == 0.1
    spec = model.spec
    assert (spec.cutoff, spec.max_per_cell, spec.max_neighbours, spec.periodic) == (2 * model.h, 16, 32, (True, True))
    assert model.wall is None
    assert case.state0.particles.positions.shape == (256, 2)
    assert model.cap == 256
    assert case.params == {}


def test_sph_row_count():
    """Per-family count over sph.* keys equals the rows landed so far (section 9; 4 when steps 7 and 8 land)."""
    assert sorted(e.metadata.key for e in _sph_entries()) == sorted(
        r[0] for r in SPH_ROWS_EXPECTED + TVF_ROWS_EXPECTED + ISPH_ROWS_EXPECTED
    )


# --------------------------------------------------------------------------------------------
# TVF part (step 7)
# --------------------------------------------------------------------------------------------

TVF_ROWS_EXPECTED = [("sph.tvf.wendland2.kdk", "TransportVelocitySPH", frozenset({"none"}))]


def test_tvf_row_identity():
    """Identity rule and section 4 metadata of the TVF row: metadata is TransportVelocitySPH.metadata."""
    from cfdlab.sph.tvf import TransportVelocitySPH

    key = TVF_ROWS_EXPECTED[0][0]
    entry = registry.get(key)
    assert entry.metadata is TransportVelocitySPH.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "sph", "wcsph2d", 2, None)
    assert m.ad_modes == TVF_ROWS_EXPECTED[0][2]
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert "10.1016/j.jcp.2013.01.043" in m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="sph")).count(key) == 1
    assert type(entry.factory()) is TransportVelocitySPH


def test_tvf_smoke_case_parameters():
    """Section 4 TVF smoke case: Taylor-Green plus (0.5, 0.2) on the 16 x 16 lattice, h = 3 dx, dense pairs, TVFKDK."""
    import jax.numpy as jnp

    from cfdlab.sph.cases import taylor_green_state
    from cfdlab.sph.tvf import TVFKDK, TransportVelocitySPH

    case = registry.get(TVF_ROWS_EXPECTED[0][0]).smoke_case()
    model: Any = case.model
    assert type(model) is TransportVelocitySPH
    assert isinstance(case.stepper, TVFKDK)
    assert case.n_steps == 20
    h = 3.0 / 16
    assert model.h == h
    assert model.spec is None
    assert (model.eos.rho0, model.eos.c0) == (1.0, 10.0)
    assert model.background_pressure == model.eos.rho0 * model.eos.c0**2
    assert (model.nu, model.eta, model.ops_pair, model.cap) == (0.01, 0.0, 160, 256)
    assert case.dt == min(0.25 * h / (10.0 + 1.0), 0.125 * h**2 / 0.01)
    s_tg, x = taylor_green_state(16, h_ratio=3.0)
    assert (case.state0.particles.positions == x).all()
    assert (case.state0.particles.velocities == s_tg.particles.velocities + jnp.asarray([0.5, 0.2])).all()
    assert case.params == {}


# --------------------------------------------------------------------------------------------
# ISPH part (step 8)
# --------------------------------------------------------------------------------------------

ISPH_ROWS_EXPECTED = [("sph.isph.wendland2.projection", "ISPH", frozenset({"none"}))]


def test_isph_row_identity():
    """Identity rule and section 4 metadata of the ISPH row: metadata is ISPH.metadata, ins2d, time order 1."""
    from cfdlab.sph.isph import ISPH

    key = ISPH_ROWS_EXPECTED[0][0]
    entry = registry.get(key)
    assert entry.metadata is ISPH.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "sph", "ins2d", 1, None)
    assert m.ad_modes == ISPH_ROWS_EXPECTED[0][2]
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert "10.1006/jcph.1999.6246" in m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="sph")).count(key) == 1
    assert type(entry.factory()) is ISPH


@pytest.mark.slow  # measured 16.2 s on the loaded laptop (amendment 1 ruling applies)
def test_isph_smoke_case_parameters():
    """Section 4 ISPH smoke case: perturbed 16 x 16 Taylor-Green plus (0.5, 0.2), h = 2 dx, dt = 0.01, 10 steps."""
    import jax.numpy as jnp
    import numpy as np

    from cfdlab.linalg.krylov import CG
    from cfdlab.sph.isph import ISPH, ISPHStepper
    from cfdlab.testing.tolerances import assert_array_roundoff

    case = registry.get(ISPH_ROWS_EXPECTED[0][0]).smoke_case()
    model: Any = case.model
    assert type(model) is ISPH
    assert isinstance(case.stepper, ISPHStepper)
    assert case.n_steps == 10
    assert case.dt == 0.01
    h = 2.0 / 16
    assert (model.h, model.nu, model.eta, model.rho0, model.cap) == (h, 0.01, 0.0, 1.0, 256)
    spec = model.spec
    assert (spec.cutoff, spec.max_per_cell, spec.max_neighbours, spec.periodic) == (2 * h, 32, 64, (True, True))
    dx = 1.0 / 16
    k = (np.arange(16) + 0.5) / 16
    lattice = np.stack(np.meshgrid(k, k, indexing="ij"), axis=-1).reshape(-1, 2)
    x = lattice + 0.1 * dx * np.random.default_rng(0).standard_normal((256, 2))
    assert np.array_equal(np.asarray(case.state0.particles.positions), x)
    tau = 2.0 * np.pi
    u = np.stack([-np.cos(tau * x[:, 0]) * np.sin(tau * x[:, 1]), np.sin(tau * x[:, 0]) * np.cos(tau * x[:, 1])], -1)
    v = np.asarray(case.state0.particles.velocities)
    assert_array_roundoff(v, u + np.asarray([0.5, 0.2]), n_ops=8, dtype="float64", label="isph_row_velocity")
    assert isinstance(model.solver, CG)
    s_b = float(model.rhs_scale(case.state0, case.state0.particles.velocities, case.dt))
    assert (model.solver.rtol, model.solver.atol) == (1e-10, 1e-10 * s_b)
    assert not bool(case.state0.nl_overflow)
    assert jnp.array_equal(case.state0.particles.volumes, jnp.full(256, dx * dx))
    assert case.params == {}


# --------------------------------------------------------------------------------------------
# vortex part (step 14)
# --------------------------------------------------------------------------------------------

_SMOOTH = frozenset({"jvp"})  # step 14: reverse modes withheld (Taylor sweep drives cores negative)
_REVERSE = frozenset({"jvp", "vjp_unrolled", "vjp_checkpointed"})  # step 26: restored (Phase 09 amendment 21)
VORTEX_ROWS_EXPECTED = [
    ("vortex.blobs.gaussian.rk4", "GaussianBlobs", "euler2d_vorticity", _REVERSE),
    ("vortex.pse.gaussian.rk4", "PSE", "ns2d_vorticity", _REVERSE),
    ("vortex.vic.m4.rk4", "VortexInCell", "euler2d_vorticity", frozenset({"none"})),
]


def _vortex_cls(name):
    from cfdlab.vortex.blobs import GaussianBlobs
    from cfdlab.vortex.pse import PSE
    from cfdlab.vortex.vic import VortexInCell

    return {"GaussianBlobs": GaussianBlobs, "PSE": PSE, "VortexInCell": VortexInCell}[name]


@pytest.mark.parametrize(("key", "name", "eq", "modes"), VORTEX_ROWS_EXPECTED, ids=[r[0] for r in VORTEX_ROWS_EXPECTED])
def test_vortex_row_identity(key, name, eq, modes):
    """Identity rule and section 4 metadata: one row per key, metadata is cls.metadata, factory builds cls."""
    cls = _vortex_cls(name)
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "vortex", eq, 4, None)
    assert m.ad_modes == modes
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="vortex")).count(key) == 1
    assert type(entry.factory()) is cls


@pytest.mark.parametrize(("key", "name", "eq", "modes"), VORTEX_ROWS_EXPECTED, ids=[r[0] for r in VORTEX_ROWS_EXPECTED])
def test_vortex_smoke_case_parameters(key, name, eq, modes):
    """Section 4 vortex smoke cases: the 8 x 8 blob lattice (default_rng(0)), dt = 0.01, FloatRK4 or the remesher."""
    import jax.numpy as jnp
    import numpy as np

    from cfdlab.vortex.stepping import FloatRK4
    from cfdlab.vortex.vic import M4Prime, VICRemeshStepper

    cls = _vortex_cls(name)
    case = registry.get(key).smoke_case()
    model: Any = case.model
    assert type(model) is cls
    assert case.dt == 0.01
    assert case.params == {}
    rng = np.random.default_rng(0)
    k = 0.2 + 0.075 * np.arange(8)
    x = np.stack(np.meshgrid(k, k, indexing="ij"), -1).reshape(-1, 2) + 0.01 * rng.standard_normal((64, 2))
    gam = 0.02 * (1.0 + 0.5 * rng.standard_normal(64))
    s = case.state0
    cap = 256 if cls.__name__ == "VortexInCell" else 64
    assert model.cap == cap
    assert s.gamma.shape == (cap,)
    assert (np.asarray(s.particles.positions)[:64] == x).all()
    assert (np.asarray(s.gamma)[:64] == gam).all()
    assert (np.asarray(s.particles.active) == (np.arange(cap) < 64)).all()
    assert (np.asarray(s.sigma2)[:64] == 0.01).all()
    assert (np.asarray(s.particles.volumes)[:64] == 0.075**2).all()
    if cls.__name__ == "VortexInCell":
        assert isinstance(case.stepper, VICRemeshStepper)
        assert isinstance(case.stepper.inner, FloatRK4)
        assert case.n_steps == 10
        assert model.remesh_every == 1
        g = model.grid
        assert (g.shape, g.lower, g.upper, g.periodic, g.halo) == ((16, 16), (0.0, 0.0), (1.0, 1.0), (True, True), 1)
        assert isinstance(model.kernel, M4Prime)
    else:
        assert type(case.stepper) is FloatRK4
        assert case.n_steps == 20
        assert model.nu == 1e-3
        assert model.sigma == 0.1 if cls.__name__ == "GaussianBlobs" else model.epsilon == 0.15
    j0 = case.objective(s)
    assert j0.shape == ()
    assert bool(jnp.isfinite(j0))


def test_vortex_row_count():
    """Per-family count over vortex.* keys: 3 rows (section 9)."""
    keys = sorted(e.metadata.key for e in registry.select(family="vortex") if e.metadata.key.startswith("vortex."))
    assert keys == sorted(r[0] for r in VORTEX_ROWS_EXPECTED)


# --------------------------------------------------------------------------------------------
# DEM part (step 17)
# --------------------------------------------------------------------------------------------

DEM_ROWS_EXPECTED = [
    ("dem.linear.kdk", "LinearDEM", "LinearSpringDashpot"),
    ("dem.hertz_mindlin.kdk", "HertzMindlinDEM", "HertzMindlin"),
]


def _dem_cls(name):
    from cfdlab.dem import contact, models

    return getattr(models, name, None) or getattr(contact, name)


@pytest.mark.parametrize(("key", "name", "law"), DEM_ROWS_EXPECTED, ids=[r[0] for r in DEM_ROWS_EXPECTED])
def test_dem_row_identity(key, name, law):
    """Identity rule and section 4 metadata: dem / dem3d, time order 2, no AD mode, conservation, one row per key."""
    cls = _dem_cls(name)
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "dem", "dem3d", 2, None)
    assert m.ad_modes == frozenset({"none"})
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert "10.1680/geot.1979.29.1.47" in m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="dem")).count(key) == 1
    model: Any = entry.factory()  # row-specific fields (AbstractModel declares none)
    assert type(model) is cls
    assert type(model.contact.normal) is _dem_cls(law)


def _cluster_reference():
    import numpy as np

    rng = np.random.default_rng(1)
    k = np.asarray([0.25, 0.75])
    x0 = np.stack(np.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
    x = 0.5 + 0.35 * (x0 - 0.5)
    v = -4.0 * (x - 0.5) + 0.5 * rng.standard_normal((8, 3))
    return x, v, rng.standard_normal((8, 3))


@pytest.mark.slow  # linear 29.0 s, hertz 10.9 s loaded (objective rollout); Phase 09 amendment 1 ruling
@pytest.mark.parametrize(("key", "name", "law"), DEM_ROWS_EXPECTED, ids=[r[0] for r in DEM_ROWS_EXPECTED])
def test_dem_smoke_case_parameters(key, name, law):
    """Section 4 DEM smoke case: 8-sphere cluster (default_rng(1)), DEMKDK, dt = t_c / 40, 100 steps, no walls."""
    import math

    import jax.numpy as jnp
    import numpy as np

    from cfdlab.dem.contact import damping_from_restitution
    from cfdlab.dem.integrators import DEMKDK
    from cfdlab.dem.models import hertz_contact_time
    from cfdlab.testing.tolerances import assert_roundoff

    case = registry.get(key).smoke_case()
    model: Any = case.model
    assert type(model) is _dem_cls(name)
    assert isinstance(case.stepper, DEMKDK)
    assert (case.n_steps, case.params, model.cap) == (100, {}, 8)
    cm = model.contact
    assert (cm.mu, cm.gamma_t, cm.mu_r, cm.walls) == (0.5, 2.0, 0.1, ())
    x, v, w = _cluster_reference()
    s = case.state0
    assert (np.asarray(s.particles.positions) == x).all()
    assert (np.asarray(s.particles.velocities) == v).all()
    assert (np.asarray(s.omega) == w).all()
    assert (np.asarray(s.radius) == 0.1).all()
    assert (np.asarray(s.mass) == 1.0).all()
    assert s.xi_wall.shape == (8, 0, 3)
    if name == "LinearDEM":
        assert (cm.normal.k_n, cm.normal.e, cm.k_t_linear) == (1e3, 0.5, 200.0)
        eta = damping_from_restitution(0.5, 1e3, 0.5)
        assert case.dt == math.pi / math.sqrt(1e3 / 0.5 - (eta / (2 * 0.5)) ** 2) / 40
    else:
        assert (cm.normal.nu_p, cm.normal.E, cm.normal.alpha_T, cm.k_t_linear) == (0.3, 2e3 * (1 - 0.3**2), 0.3, None)
        assert round(cm.normal.e_star, 9) == 1e3
        d = x[None, :, :] - x[:, None, :]
        dist = np.linalg.norm(d + np.eye(8)[..., None], axis=-1)
        approach = np.einsum("ijk,ijk->ij", v[:, None, :] - v[None, :, :], d / dist[..., None])
        v0 = float(np.max(approach[np.triu_indices(8, 1)]))
        assert v0 > 0.0
        dt = float(hertz_contact_time(cm.normal.e_star, 0.05, 0.5, v0)) / 40
        assert_roundoff(case.dt - dt, scale=dt, n_ops=8 * 28, dtype="float64", label="dem_hertz_smoke_dt")
    j0 = case.objective(s)
    assert j0.shape == ()
    assert bool(jnp.isfinite(j0))


def test_dem_row_count():
    """Per-family count over dem.* keys: 2 rows (section 9)."""
    keys = sorted(e.metadata.key for e in registry.select(family="dem") if e.metadata.key.startswith("dem."))
    assert keys == sorted(r[0] for r in DEM_ROWS_EXPECTED)


# --------------------------------------------------------------------------------------------
# CFD-DEM part (step 22)
# --------------------------------------------------------------------------------------------

CFD_DEM_ROWS_EXPECTED = [("cfd_dem.unresolved.stokes.peskin4", "UnresolvedCFDDEM")]


def _cfd_dem_cls(name):
    from cfdlab.dem.cfd_dem import unresolved

    return getattr(unresolved, name)


@pytest.mark.parametrize(("key", "name"), CFD_DEM_ROWS_EXPECTED, ids=[r[0] for r in CFD_DEM_ROWS_EXPECTED])
def test_cfd_dem_row_identity(key, name):
    """Identity rule and section 4 metadata: cfd_dem / vans3d, time order 1, no AD mode, conservation, one row."""
    cls = _cfd_dem_cls(name)
    entry = registry.get(key)
    assert entry.metadata is cls.metadata
    m = entry.metadata
    assert (m.key, m.family, m.equations, m.time_order, m.space_order) == (key, "cfd_dem", "vans3d", 1, None)
    assert m.ad_modes == frozenset({"none"})
    assert m.invariants == frozenset({"conservation"})
    assert m.invariants <= set(CATALOG)
    assert m.dtypes_verified == frozenset({"float64"})
    assert m.gpl_oracles == ()
    assert "10.1021/i160024a007" in m.references
    assert all(r.startswith("10.") for r in m.references)
    assert entry.refine is None
    assert registry.keys(registry.select(family="cfd_dem")).count(key) == 1
    assert type(entry.factory()) is cls


def _suspension_reference():
    import numpy as np

    rng = np.random.default_rng(0)
    x = rng.uniform(0.1, 0.9, (16, 3))
    v = 0.1 * rng.standard_normal((16, 3))
    modes = [(rng.standard_normal(2), rng.integers(1, 3, (2, 3)), rng.uniform(0.0, 2 * np.pi, 2)) for _ in range(3)]
    return x, v, modes


@pytest.mark.slow  # 19.1 s loaded (eager case build); Phase 09 amendment 1 ruling
@pytest.mark.parametrize(("key", "name"), CFD_DEM_ROWS_EXPECTED, ids=[r[0] for r in CFD_DEM_ROWS_EXPECTED])
def test_cfd_dem_smoke_case_parameters(key, name):
    """Section 4 CFD-DEM smoke case.

    8^3 periodic unit cube (halo 1), 16 spheres d = 0.06, rho_p = 2 and two Fourier
    modes per face component from one default_rng(0) stream, StokesDrag(0.05), VoidFraction(Peskin4, 0.05), LinearDEM
    (k_n = 1, e = 0.5, mu = 0.5, k_t = 0.5), CG(1e-10, 1e-10, 2000, non-throwing), two-way, dt = max_stable_dt,
    10 steps.
    """
    import math

    import numpy as np

    from cfdlab.dem.cfd_dem.drag import StokesDrag
    from cfdlab.dem.contact import LinearSpringDashpot
    from cfdlab.dem.models import LinearDEM
    from cfdlab.ibm.kernels import Peskin4
    from cfdlab.linalg.krylov import CG
    from cfdlab.testing.tolerances import assert_array_roundoff

    case = registry.get(key).smoke_case()
    model: Any = case.model
    assert type(model) is _cfd_dem_cls(name)
    assert type(case.stepper) is _cfd_dem_cls("CFDDEMStepper")
    assert (case.n_steps, case.params) == (10, {})
    g = model.grid
    assert (g.shape, g.lower, g.upper, g.periodic, g.halo) == ((8, 8, 8), (0.0,) * 3, (1.0,) * 3, (True,) * 3, 1)
    assert (model.rho_f, model.mu, model.two_way, model.frozen_particles) == (1.0, 0.05, True, False)
    assert type(model.drag) is StokesDrag
    assert model.drag.mu == 0.05
    assert type(model.voidage.kernel) is Peskin4
    assert model.voidage.eps_min == 0.05
    sv = model.solver
    assert type(sv) is CG
    assert (sv.rtol, sv.atol, sv.max_steps, sv.throw) == (1e-10, 1e-10, 2000, False)
    dem = model.dem
    assert type(dem) is LinearDEM
    assert dem.cap == 16
    cm = dem.contact
    assert type(cm.normal) is LinearSpringDashpot
    assert (cm.normal.k_n, cm.normal.e) == (1.0, 0.5)
    assert (cm.mu, cm.gamma_t, cm.mu_r, cm.k_t_linear, cm.walls) == (0.5, 0.0, 0.0, 0.5, ())
    x, v, modes = _suspension_reference()
    s = case.state0
    sp = s.spheres
    assert (np.asarray(sp.particles.positions) == x).all()
    assert (np.asarray(sp.particles.velocities) == v).all()
    assert (np.asarray(sp.omega) == 0.0).all()
    assert (np.asarray(sp.radius) == 0.03).all()
    assert (np.asarray(sp.mass) == 2.0 * math.pi * 0.06**3 / 6.0).all()
    for d, (a, k, phi) in enumerate(modes):
        xf = np.asarray(g.coordinates(f"face{d}"))
        u = sum(0.1 * a[i] * np.sin(2 * np.pi * (xf @ k[i]) + phi[i]) for i in range(2))
        assert_array_roundoff(s.u[d], u, n_ops=20, dtype="float64", label=f"cfd_dem_smoke_u{d}")
    assert not bool(np.any(np.asarray(s.flags)))
    assert case.dt == float(model.max_stable_dt(s, {}))


def test_cfd_dem_row_count():
    """Per-family count over cfd_dem.* keys: 1 row (section 9)."""
    keys = sorted(e.metadata.key for e in registry.select(family="cfd_dem") if e.metadata.key.startswith("cfd_dem."))
    assert keys == sorted(r[0] for r in CFD_DEM_ROWS_EXPECTED)
