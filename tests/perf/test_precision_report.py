"""Precision report: absolute errors against a float64 reference for every exported model (criterion P15-C04).

Law checked: each float32 artifact (jax.export round trip, IREE, LiteRT) differs from the float64 step map of its row
by at most the float32 round-off bound ``10 gamma_n(float32) max|u|`` with ``n = n_steps * ops_per_step`` (Higham
2002, Lemma 3.1; ``roundoff_atol``), and the report logs the absolute error, the reference scale and the bound of
every (model, backend) pair to a JSON-lines file. Reference key: none. Models come from
``exportable_entries(registry.ALL)``.
"""

import json
import math

import jax.numpy as jnp
import numpy as np
import pytest

from cfdlab import registry
from cfdlab.deploy.export import exportable_entries, step_map
from cfdlab.deploy.precision import BACKENDS, PrecisionRecord, build_report, precision_record, write_report
from cfdlab.testing.invariants import case_id
from cfdlab.testing.tolerances import assert_roundoff

ROWS = exportable_entries(registry.ALL)

# Disclosed acceptance check, not a round-off tolerance and not a policy value (human ruling 2026-12-08,
# docs/decisions/gates.md): measured float32 errors are at most 1.53e-6 of the reference scale, so 1e-3 passes
# with a margin of about 650 and still rejects a wrong artifact (docs/decisions/deploy.md, "Bound looseness").
# The policy tolerance ``roundoff_atol`` is unchanged.
ACCEPTANCE_REL_ERROR = 1e-3


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """Build the full report once (every exported model on every backend) and write it to a file."""
    path = tmp_path_factory.mktemp("precision") / "precision_report.jsonl"
    records = build_report(ROWS)
    write_report(records, path)
    write_report(records)  # the persistent copy, artifacts/precision_report.jsonl
    return records, path


@pytest.mark.slow  # builds the full report: 13 to 16 h on CPU (gates.md, 2026-12-24)
@pytest.mark.perf
def test_report_covers_every_exported_model_and_backend(report):
    """The file has exactly one finite record per (exported model, backend) with the absolute errors logged."""
    records, path = report
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {(r["key"], r["backend"]) for r in rows} == {(e.metadata.key, b) for e in ROWS for b in BACKENDS}
    assert len(rows) == len(ROWS) * len(BACKENDS) == len(records)
    for r in rows:
        assert r["dtype"] == "float32"
        assert all(math.isfinite(r[k]) for k in ("abs_error", "ref_abs", "tol"))
        assert r["abs_error"] >= 0.0
        assert r["ref_abs"] > 0.0
        assert r["n_ops"] > 0


@pytest.mark.slow  # builds the full report: 13 to 16 h on CPU (gates.md, 2026-12-24)
@pytest.mark.perf
@pytest.mark.float32
@pytest.mark.parametrize("entry", ROWS, ids=case_id)
def test_absolute_error_is_within_float32_roundoff_bound(entry, report):
    """Every backend's absolute error against the float64 reference is within the float32 round-off bound."""
    records, _ = report
    mine = [r for r in records if r.key == entry.metadata.key]
    assert {r.backend for r in mine} == set(BACKENDS)
    for r in mine:
        assert isinstance(r, PrecisionRecord)
        assert_roundoff(r.abs_error, scale=r.ref_abs, n_ops=r.n_ops, dtype="float32", label=f"{r.key}:{r.backend}")
        assert r.ok


def assert_within_acceptance(r: PrecisionRecord) -> float:
    """Assert ``abs_error <= ACCEPTANCE_REL_ERROR * ref_abs`` and return the relative error."""
    rel = r.abs_error / r.ref_abs
    assert rel <= ACCEPTANCE_REL_ERROR, f"{r.key}:{r.backend} relative error {rel:.3e} > {ACCEPTANCE_REL_ERROR:.0e}"
    return rel


@pytest.mark.slow  # builds the full report: 13 to 16 h on CPU (gates.md, 2026-12-24)
@pytest.mark.perf
@pytest.mark.float32
@pytest.mark.parametrize("entry", ROWS, ids=case_id)
def test_relative_error_is_within_disclosed_acceptance_check(entry, report):
    """Every backend's error is at most ``ACCEPTANCE_REL_ERROR`` of the reference scale (tighter than the bound)."""
    records, _ = report
    mine = [r for r in records if r.key == entry.metadata.key]
    assert {r.backend for r in mine} == set(BACKENDS)
    for r in mine:
        assert_within_acceptance(r)


@pytest.mark.perf
@pytest.mark.float32
def test_acceptance_check_rejects_a_zeroed_artifact():
    """Negative control: an artifact that returns zeros has relative error 1 and must fail the acceptance check."""
    entry = ROWS[0]
    sm = step_map(entry.metadata.key, entry.smoke_case(), jnp.float32)

    def zeroed(*leaves):
        return tuple(np.zeros_like(np.asarray(o)) for o in sm.fn(*leaves))

    rec = precision_record(entry, "zeroed", zeroed)
    assert rec.abs_error == pytest.approx(rec.ref_abs)
    with pytest.raises(AssertionError):
        assert_within_acceptance(rec)
