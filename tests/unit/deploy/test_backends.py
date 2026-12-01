"""Unit tests of the IREE and LiteRT wrappers, the smoke helpers and the precision report on one small row.

Law checked: a float32 artifact of the 1D advection step map agrees with the float64 step map to the float32
round-off bound (Higham 2002, Lemma 3.1); the report writer round-trips its records. Reference key: none.
"""

import functools
import json

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.deploy.export import export_step_map, step_map
from cfdlab.deploy.iree_backend import compile_iree, run_iree
from cfdlab.deploy.litert_backend import convert_litert, run_litert
from cfdlab.deploy.precision import BACKENDS, PrecisionRecord, build_report, precision_record, write_report
from cfdlab.deploy.smoke import (
    SMOKE_INVARIANTS,
    absolute_errors,
    invariant_smoke,
    reference_float64,
    verification_smoke,
)

ENTRY = registry.get("fv1d.advection.rusanov.pc.ssprk3")


@pytest.fixture(scope="module")
def sm32():
    """Float32 step map of the row."""
    return step_map(ENTRY.metadata.key, ENTRY.smoke_case(), jnp.float32)


@pytest.fixture(scope="module")
def iree(sm32):
    """IREE runner of the row."""
    return functools.partial(run_iree, compile_iree(export_step_map(sm32)))


@pytest.fixture(scope="module")
def litert(sm32):
    """LiteRT runner of the row."""
    return functools.partial(run_litert, convert_litert(sm32.fn, sm32.specs()))


@pytest.mark.unit
def test_compile_iree_target_cpu_options_both_compile(sm32):
    """compile_iree accepts target_cpu ``generic`` and ``host`` and returns a non-empty flatbuffer for each."""
    exported = export_step_map(sm32)
    assert len(compile_iree(exported, target_cpu="generic")) > 0
    assert len(compile_iree(exported, target_cpu="host")) > 0


@pytest.mark.unit
def test_run_iree_and_run_litert_agree_with_live_step_map(iree, litert, sm32):
    """Both runtimes reproduce the live float32 step map to float32 round-off (single-array outputs included)."""
    live = [np.asarray(o) for o in sm32.fn(*sm32.inputs)]
    scale = max(float(np.max(np.abs(x))) for x in live)
    for runner in (iree, litert):
        out = runner(*sm32.inputs)
        assert len(out) == len(live)
        err = max(float(np.max(np.abs(a - b))) for a, b in zip(out, live, strict=True))
        assert err <= 100 * float(np.finfo(np.float32).eps) * scale * sm32.case.n_steps


@pytest.mark.unit
def test_smoke_helpers_pass_on_both_backends_and_check_claimed_invariants(iree, litert):
    """verification_smoke passes and invariant_smoke returns exactly the claimed state-only invariants."""
    claimed = tuple(i for i in SMOKE_INVARIANTS if i in ENTRY.metadata.invariants)
    assert claimed  # the row claims at least one checkable invariant
    for name, runner in (("iree", iree), ("litert", litert)):
        verification_smoke(ENTRY, runner, label=name)
        assert invariant_smoke(ENTRY, runner, label=name) == claimed


@pytest.mark.unit
def test_reference_float64_and_absolute_errors(sm32, iree):
    """The float64 reference has float64 leaves; absolute_errors returns a finite error below its scale."""
    inputs, ref = reference_float64(ENTRY)
    assert all(x.dtype == np.float64 for x in inputs)
    assert all(x.dtype == np.float64 for x in ref)
    err, scale, n_ops = absolute_errors(sm32, iree, ref)
    assert 0.0 <= err < scale
    assert n_ops == sm32.case.n_steps * sm32.case.model.ops_per_step()


@pytest.mark.unit
def test_smoke_helpers_detect_a_wrong_artifact(sm32):
    """A runner that returns zeros (error = the field scale, far above the float32 bound) fails the smoke test."""

    def broken(*leaves):
        return tuple(np.zeros_like(np.asarray(o)) for o in sm32.fn(*leaves))

    with pytest.raises(AssertionError):
        verification_smoke(ENTRY, broken, label="broken")


@pytest.mark.unit
def test_precision_record_and_report_round_trip(iree, tmp_path):
    """precision_record fills every field; build_report covers each backend; write_report round-trips as JSON lines."""
    rec = precision_record(ENTRY, "iree", iree)
    assert isinstance(rec, PrecisionRecord)
    assert rec.ok
    assert rec.dtype == "float32"
    assert rec.abs_error <= rec.tol
    records = build_report([ENTRY], backends=("jax_export", "iree"))
    assert [r.backend for r in records] == ["jax_export", "iree"]
    path = write_report(records, tmp_path / "r.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["backend"] for r in rows] == ["jax_export", "iree"]
    assert set(BACKENDS) == {"jax_export", "iree", "litert"}
