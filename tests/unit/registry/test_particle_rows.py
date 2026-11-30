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
