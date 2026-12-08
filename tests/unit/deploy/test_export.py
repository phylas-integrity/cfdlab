"""jax.export round trip of registry step maps (criterion P15-C01).

Law checked: a serialized StableHLO artifact is the same computation as the function it was traced from, so the
deserialized artifact reproduces the original outputs to round-off at float64 (Higham 2002, Lemma 3.1, through
``assert_array_roundoff``) and, having no Python source, never retraces. Reference key: none (algebraic identity).
Rows are chosen by ``exportable_entries`` (family and equations filter over ``registry.ALL``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.deploy.export import (
    DEPLOY_EQUATIONS,
    DEPLOY_FAMILIES,
    TraceCounter,
    cast_floating,
    deserialize,
    export_step_map,
    exportable_entries,
    serialize,
    step_map,
)
from cfdlab.testing.invariants import case_id
from cfdlab.testing.tolerances import assert_array_roundoff

ROWS = exportable_entries(registry.ALL)


@pytest.mark.unit
def test_exportable_entries_selects_by_family():
    """The deploy set is exactly the rows of the deploy families plus the rows of the deploy (family, equations)."""

    def chosen(e):
        return e.metadata.family in DEPLOY_FAMILIES or (e.metadata.family, e.metadata.equations) in DEPLOY_EQUATIONS

    assert len(ROWS) > 0
    assert {e.metadata.family for e in ROWS} == set(DEPLOY_FAMILIES) | {f for f, _ in DEPLOY_EQUATIONS}
    assert [e.metadata.key for e in ROWS] == [e.metadata.key for e in registry.ALL if chosen(e)]
    assert not any(e.metadata.equations == "rans1d_channel" for e in ROWS)


@pytest.mark.unit
@pytest.mark.parametrize("entry", ROWS, ids=case_id)
def test_export_round_trip_reproduces_outputs_without_retracing(entry):
    """Serialize -> deserialize -> rerun equals the live step map at float64 round-off; Python traces exactly once."""
    case = entry.smoke_case()
    sm = step_map(entry.metadata.key, case, jnp.float64)
    live = sm.fn(*sm.inputs)
    assert sm.counter.count == 1

    blob = serialize(export_step_map(sm))
    assert isinstance(blob, bytes)
    assert len(blob) > 0
    assert sm.counter.count == 1  # exporting reuses the jit cache entry traced above

    restored = deserialize(blob)
    n_ops = case.n_steps * case.model.ops_per_step()
    for rerun in range(2):  # two reruns: the second must hit the compiled cache
        out = restored.call(*sm.inputs)
        assert len(out) == len(live)
        for a, b in zip(out, live, strict=True):
            assert a.dtype == jnp.float64
            assert_array_roundoff(
                np.asarray(a),
                np.asarray(b),
                n_ops=n_ops,
                dtype=jnp.float64,
                label=f"{entry.metadata.key}:export_round_trip:{rerun}",
            )
    assert sm.counter.count == 1  # no retracing of the Python step function


@pytest.mark.unit
def test_trace_counter_counts_traces_not_calls():
    """TraceCounter increments once per jit trace: same shape reuses the cache, a new shape traces again."""
    counter = TraceCounter(lambda x: x * 2.0)
    f = jax.jit(counter)
    f(jnp.ones(3))
    f(jnp.ones(3))
    assert counter.count == 1
    f(jnp.ones(4))
    assert counter.count == 2


@pytest.mark.unit
def test_cast_floating_changes_only_floating_leaves():
    """cast_floating maps float64 -> float32 and complex128 -> complex64, leaves integers and booleans alone."""
    tree = {
        "a": jnp.ones(2),
        "c": jnp.ones(2, dtype=jnp.complex128),
        "i": jnp.arange(3),
        "b": jnp.array([True]),
        "s": 3,
    }
    out = cast_floating(tree, jnp.float32)
    assert out["a"].dtype == jnp.float32
    assert out["c"].dtype == jnp.complex64
    assert out["i"].dtype == tree["i"].dtype
    assert out["b"].dtype == jnp.bool_
    assert out["s"] == 3
    assert cast_floating(tree, jnp.float64)["a"].dtype == jnp.float64
    assert cast_floating(tree, jnp.float64)["c"].dtype == jnp.complex128


@pytest.mark.unit
def test_step_map_float32_policy_has_float32_signature():
    """At the float32 policy every input and output leaf of the exported artifact is float32."""
    entry = ROWS[0]
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    assert sm.dtype == "float32"
    assert all(s.dtype == jnp.float32 for s in sm.specs())
    restored = deserialize(serialize(export_step_map(sm)))
    assert all(o.dtype == jnp.float32 for o in restored.call(*sm.inputs))
    state = sm.unflatten(sm.inputs)
    assert jax.tree.structure(state) == sm.treedef
