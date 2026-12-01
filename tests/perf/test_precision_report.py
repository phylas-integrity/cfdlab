"""Precision report: absolute errors against a float64 reference for every exported model (criterion P15-C04).

Law checked: each float32 artifact (jax.export round trip, IREE, LiteRT) differs from the float64 step map of its row
by at most the float32 round-off bound ``10 gamma_n(float32) max|u|`` with ``n = n_steps * ops_per_step`` (Higham
2002, Lemma 3.1; ``roundoff_atol``), and the report logs the absolute error, the reference scale and the bound of
every (model, backend) pair to a JSON-lines file. Reference key: none. Models come from
``exportable_entries(registry.ALL)``.
"""

import json
import math

import pytest

from cfdlab import registry
from cfdlab.deploy.export import exportable_entries
from cfdlab.deploy.precision import BACKENDS, PrecisionRecord, build_report, write_report
from cfdlab.testing.invariants import case_id
from cfdlab.testing.tolerances import assert_roundoff

ROWS = exportable_entries(registry.ALL)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """Build the full report once (every exported model on every backend) and write it to a file."""
    path = tmp_path_factory.mktemp("precision") / "precision_report.jsonl"
    records = build_report(ROWS)
    write_report(records, path)
    write_report(records)  # the persistent copy, artifacts/precision_report.jsonl
    return records, path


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
