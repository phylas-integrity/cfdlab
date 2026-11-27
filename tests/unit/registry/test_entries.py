"""Phase 03 registry rows (contract docs/design/phase-03.md section 9): keys, factories and smoke cases.

Counts only this phase's 1D finite-volume rows (family "fv", key prefix "fv1d."), never len(ALL),
so other phases' rows cannot change these tests
(docs/decisions/interfaces.md, shape of ALL). Smoke-case budget: under 10 s on CPU (KICKOFF D1).
"""

import time

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.fv.cases import SMOKE_LAW_PARAMS
from cfdlab.fv.models import FV1D_MODELS, AbstractFV1DModel
from cfdlab.registry import entries

pytestmark = pytest.mark.unit

KEYS = (
    "fv1d.advection.rusanov.pc.ssprk3",
    "fv1d.advection.rusanov.muscl_mc.ssprk3",
    "fv1d.advection.rusanov.eno3.ssprk3",
    "fv1d.advection.rusanov.weno5z.ssprk3",
    "fv1d.burgers.rusanov.pc.ssprk3",
    "fv1d.burgers.roe_harten.muscl_superbee.ssprk3",
    "fv1d.burgers.hll.weno5js.ssprk3",
    "fv1d.euler.rusanov.pc.ssprk3",
    "fv1d.euler.hll.muscl_minmod.ssprk3",
    "fv1d.euler.hllc.muscl_superbee.ssprk3",
    "fv1d.euler.hllc.weno5z.ssprk3",
    "fv1d.euler.roe_harten.muscl_vanleer.ssprk3",
)
SMOKE_BUDGET_S = 10.0
"""KICKOFF D1: every smoke case runs in under 10 s on CPU (a time budget, not a tolerance)."""


def _fv1d(**kw):
    """Registry rows of this phase: family "fv" with key prefix "fv1d." (Phase 05 adds 2D fv rows)."""
    return tuple(e for e in registry.select(family="fv", **kw) if e.metadata.key.startswith("fv1d."))


FV = _fv1d()


def test_fv_keys_unique_and_in_order():
    """The 12 fv rows carry the contract keys in FV1D_MODELS order, each exactly once in ALL."""
    assert registry.keys(FV) == KEYS
    assert all(registry.keys().count(k) == 1 for k in KEYS)
    assert entries.FV1D_ROWS == FV
    assert tuple(e.metadata for e in FV) == tuple(c.metadata for c in FV1D_MODELS)


def test_fv_invariant_and_ad_counts():
    """29 generated cases: 12 conservation, 12 translation, 3 positivity, 2 entropy; 7 rows declare reverse modes."""
    counts = {i: len(_fv1d(invariant=i)) for i in ("conservation", "translation")}
    counts |= {i: len(_fv1d(invariant=i)) for i in ("positivity", "entropy")}
    assert counts == {"conservation": 12, "translation": 12, "positivity": 3, "entropy": 2}
    assert len(_fv1d(ad_mode="vjp_checkpointed", dtype="float64")) == 7
    assert len(_fv1d(equations="euler1d")) == 5


@pytest.mark.parametrize("entry", FV, ids=lambda e: e.metadata.key)
def test_factory_builds(entry):
    """Factory = partial(make_model, C): builds the row class on n = 16 periodic cells."""
    cls = next(c for c in FV1D_MODELS if c.metadata is entry.metadata)
    model = entry.factory(n=16, boundary="periodic", **SMOKE_LAW_PARAMS[cls.components.law])
    assert type(model) is cls
    assert isinstance(model, AbstractFV1DModel)
    assert model.scheme.grid.shape == (16,)


@pytest.mark.parametrize("entry", FV, ids=lambda e: e.metadata.key)
def test_smoke_case_fast_and_finite(entry):
    """Smoke case (build, 16 SSPRK3 steps, objective) runs under 10 s on CPU and stays finite (KICKOFF D1)."""
    t0 = time.perf_counter()
    case = entry.smoke_case()
    value = case.objective(case.state0)
    value.block_until_ready()
    elapsed = time.perf_counter() - t0
    assert elapsed < SMOKE_BUDGET_S, f"{entry.metadata.key}: {elapsed:.2f} s"
    assert value.shape == ()
    assert bool(jnp.isfinite(value))
    assert case.state0.shape == (64, type(case.model).components.law.ncomp)
