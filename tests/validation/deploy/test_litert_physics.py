"""LiteRT fallback artifact passes the same smoke tests as the IREE artifact (criterion P15-C03).

Laws checked: identical to tests/validation/deploy/test_iree_physics.py. The artifact is the row's float32 step map
converted by ``jax2tf`` and ``tf.lite.TFLiteConverter`` and run by the LiteRT interpreter; (1) verification against
the float64 step map at the float32 round-off bound ``10 gamma_n(float32) max|u|``, ``n = n_steps * ops_per_step``
(Higham 2002, Lemma 3.1) and (2) the claimed state-only invariants (conservation, steady_state, translation) at the
same bound. Reference key: none. Rows come from ``exportable_entries(registry.ALL)``.
"""

import functools

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.deploy.export import exportable_entries, step_map
from cfdlab.deploy.litert_backend import convert_litert, run_litert
from cfdlab.deploy.smoke import invariant_smoke, verification_smoke
from cfdlab.testing.invariants import case_id

ROWS = exportable_entries(registry.ALL)


def litert_runner(entry):
    """Convert the row's float32 step map to TFLite and return a NumPy runner on the LiteRT interpreter."""
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    model = convert_litert(sm.fn, sm.specs())
    assert len(model) > 0
    return functools.partial(run_litert, model)


@pytest.mark.validation
@pytest.mark.float32
@pytest.mark.parametrize("entry", ROWS, ids=case_id)
def test_litert_artifact_passes_smoke_tests_at_float32_tolerance(entry):
    """LiteRT artifact matches the float64 step map and keeps the row's claimed invariants (float32 round-off)."""
    runner = litert_runner(entry)
    verification_smoke(entry, runner, label="litert")
    invariant_smoke(entry, runner, label="litert")


@pytest.mark.validation
def test_litert_runner_returns_float32_arrays_in_signature_order():
    """run_litert returns one float32 NumPy array per output leaf, shaped like the input state."""
    entry = ROWS[0]
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    out = litert_runner(entry)(*sm.inputs)
    assert len(out) == len(sm.inputs)
    assert all(o.dtype.name == "float32" and o.shape == i.shape for o, i in zip(out, sm.inputs, strict=True))
