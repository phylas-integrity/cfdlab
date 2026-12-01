"""Benchmark harness: every registry smoke case runs, is timed, and writes provenance JSON (criterion P13-C01)."""

import json
import math
import pathlib

import pytest

from cfdlab import registry
from cfdlab.benchmarks import runner
from cfdlab.core.interfaces import SolverEntry

pytestmark = pytest.mark.perf

ENTRIES = registry.select()
IDS = [e.metadata.key for e in ENTRIES]
REQUIRED = {"key", "git_sha", "versions", "platform", "dtype", "wall_time_s", "n_steps", "dt", "finite"}


@pytest.mark.slow
@pytest.mark.parametrize("entry", ENTRIES, ids=IDS)
def test_benchmark_case_runs_and_writes_provenance(entry: SolverEntry, tmp_path: pathlib.Path) -> None:
    """Harness contract (no reference key): the row's smoke case runs, is timed, and its JSON record is complete.

    The record carries git sha, library versions, platform, dtype and wall time; the final state is finite.
    """
    path = runner.run_and_write(entry, tmp_path)
    assert path.parent == tmp_path
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec.keys() >= REQUIRED
    assert rec["key"] == entry.metadata.key
    assert rec["finite"] is True
    assert math.isfinite(rec["wall_time_s"])
    assert rec["wall_time_s"] > 0.0
    assert rec["versions"].keys() >= {"python", "jax", "jaxlib", "equinox", "cfdlab"}
    assert rec["dtype"] in {"float64", "complex128"}  # spectral rows carry complex Fourier states
    assert rec["platform"].keys() >= {"system", "machine", "jax_backend"}


def test_run_all_writes_one_file_per_row_and_an_index(tmp_path: pathlib.Path) -> None:
    """run_all over a registry slice writes one JSON per row plus index.json listing them (no reference key)."""
    rows = registry.select(family="fv")[:2]
    paths = runner.run_all(rows, tmp_path)
    assert len(paths) == len(rows)
    assert all(p.is_file() for p in paths)
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert [r["key"] for r in index["cases"]] == [e.metadata.key for e in rows]
    assert index["provenance"]["git_sha"]


def test_run_all_rejects_duplicate_keys(tmp_path: pathlib.Path) -> None:
    """Two rows with one key would overwrite one record; run_all raises ValueError (no reference key)."""
    row = registry.select()[0]
    with pytest.raises(ValueError, match="duplicate"):
        runner.run_all((row, row), tmp_path)
