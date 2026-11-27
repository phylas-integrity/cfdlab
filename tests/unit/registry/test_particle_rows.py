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
    assert sorted(e.metadata.key for e in _sph_entries()) == sorted(r[0] for r in SPH_ROWS_EXPECTED + TVF_ROWS_EXPECTED)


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
