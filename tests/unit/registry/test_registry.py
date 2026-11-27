"""Solver registry: explicit immutable tuple, select() filters, unique keys."""

import jax.numpy as jnp
import pytest

from cfdlab import config, registry
from cfdlab.core.interfaces import Case, SolverEntry
from cfdlab.registry import entries
from cfdlab.testing import fixtures as F

pytestmark = pytest.mark.unit


def _entry(cls):
    return SolverEntry(
        metadata=cls.metadata,
        factory=cls,
        smoke_case=lambda: Case(cls(), F.RK4(), jnp.ones(2), {"k": 1.0}, 0.1, 1, jnp.sum),
    )


ROWS = (_entry(F.LinearDecay), _entry(F.CubicDecay), _entry(F.Identity))


def test_registry_is_tuple_with_unique_keys():
    """ALL is an immutable tuple (no import-time side effects) and keys are unique."""
    assert isinstance(entries.ALL, tuple)
    assert registry.ALL is entries.ALL
    keys = registry.keys()
    assert len(keys) == len(set(keys))


def test_select_filters():
    """select() combines filters with AND and preserves registration order."""
    assert registry.select(entries=ROWS) == ROWS
    assert registry.keys(registry.select(family="toy", entries=ROWS)) == registry.keys(ROWS)
    assert registry.keys(registry.select(invariant="steady_state", entries=ROWS)) == ("toy.identity",)
    assert registry.keys(registry.select(equations="cubic_decay", entries=ROWS)) == ("toy.cubic_decay",)
    assert registry.select(ad_mode="vjp_implicit", entries=ROWS) == ()
    assert len(registry.select(ad_mode="vjp_checkpointed", dtype="float64", entries=ROWS)) == 3
    assert registry.select(dtype="float32", entries=ROWS) == ()


def test_get_unique():
    """get() returns the single matching entry and raises on missing or duplicate keys."""
    assert registry.get("toy.identity", ROWS) is ROWS[2]
    with pytest.raises(KeyError, match="0 registry entries"):
        registry.get("missing", ROWS)
    with pytest.raises(KeyError, match="2 registry entries"):
        registry.get("toy.identity", (*ROWS, ROWS[2]))


def test_enable_x64_roundtrip():
    """config.enable_x64 toggles jax_enable_x64 (tests run with it on, per tests/conftest.py)."""
    import jax

    assert jax.config.jax_enable_x64
    config.enable_x64(False)
    try:
        assert not jax.config.jax_enable_x64
    finally:
        config.enable_x64(True)
    assert jnp.ones(1).dtype == jnp.float64
