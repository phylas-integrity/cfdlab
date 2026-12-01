"""IREE artifact reruns the invariant and verification smoke tests at float32 policy tolerances (criterion P15-C02).

Laws checked: (1) verification: the IREE ``llvm-cpu`` artifact of a row's step map, run in float32, equals the
float64 step map of the same row to the float32 round-off bound ``10 gamma_n(float32) max|u|`` with ``n = n_steps *
ops_per_step`` (Higham 2002, Lemma 3.1; ``assert_array_roundoff``); (2) invariants: the state-only invariants the row
claims (conservation, steady_state, translation) hold for the artifact at the same float32 bound. Reference key:
none (the references are the repo's own float64 step maps). Rows come from ``exportable_entries(registry.ALL)``.
"""

import functools

import jax.numpy as jnp
import pytest

from cfdlab import registry
from cfdlab.deploy.export import deserialize, export_step_map, exportable_entries, serialize, step_map
from cfdlab.deploy.iree_backend import compile_iree, run_iree
from cfdlab.deploy.smoke import invariant_smoke, verification_smoke
from cfdlab.testing.invariants import case_id

ROWS = exportable_entries(registry.ALL)


def iree_runner(entry):
    """Export the row at float32, round-trip it through bytes, compile with IREE and return a NumPy runner."""
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    vmfb = compile_iree(deserialize(serialize(export_step_map(sm))))
    assert len(vmfb) > 0
    return functools.partial(run_iree, vmfb)


@pytest.mark.validation
@pytest.mark.float32
@pytest.mark.parametrize("entry", ROWS, ids=case_id)
def test_iree_artifact_passes_smoke_tests_at_float32_tolerance(entry):
    """IREE artifact matches the float64 step map and keeps the row's claimed invariants (float32 round-off)."""
    runner = iree_runner(entry)
    verification_smoke(entry, runner, label="iree")
    invariant_smoke(entry, runner, label="iree")


@pytest.mark.validation
def test_iree_runner_returns_float32_arrays_in_signature_order():
    """run_iree returns one float32 NumPy array per output leaf, shaped like the input state."""
    entry = ROWS[0]
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)
    out = iree_runner(entry)(*sm.inputs)
    assert len(out) == len(sm.inputs)
    assert all(o.dtype.name == "float32" and o.shape == i.shape for o, i in zip(out, sm.inputs, strict=True))
