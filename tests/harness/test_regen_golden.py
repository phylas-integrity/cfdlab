"""scripts/regen_golden.py: refuses without --reason; logs per-key magnitudes (KICKOFF Appendix C6)."""

import importlib.util
import io
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "regen_golden.py"


def _mod():
    spec = importlib.util.spec_from_file_location("regen_golden", SCRIPT)
    assert spec
    assert spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _npz(**arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def test_refuses_without_reason():
    """Without --reason the script exits with a usage error before running anything."""
    r = subprocess.run([sys.executable, str(SCRIPT), "tests/x.py::t"], capture_output=True, text=True, check=False)
    assert r.returncode == 2
    assert "--reason" in r.stderr
    r = subprocess.run(
        [sys.executable, str(SCRIPT), "tests/x.py::t", "--reason", "  "], capture_output=True, text=True, check=False
    )
    assert r.returncode == 2


def test_diff_npz_magnitudes():
    """Per-key max absolute and relative changes; added or removed keys report nan."""
    m = _mod()
    old = _npz(u=np.array([1.0, 2.0]), gone=np.zeros(1))
    new = _npz(u=np.array([1.0, 2.5]), added=np.ones(1))
    d = m.diff_arrays(old, new, ".npz")
    assert d["u"] == (0.5, 0.25)
    assert all(np.isnan(v) for v in d["gone"])
    assert all(np.isnan(v) for v in d["added"])


def test_diff_csv_magnitudes():
    """CSV goldens (pytest-regressions num_regression format) diff per column."""
    m = _mod()
    old = b"a,b\n1.0,4.0\n2.0,8.0\n"
    new = b"a,b\n1.0,4.0\n2.0,6.0\n"
    d = m.diff_arrays(old, new, ".csv")
    assert d["a"] == (0.0, 0.0)
    assert d["b"] == (2.0, 0.25)


def test_entry_format_and_golden_scan(tmp_path):
    """The log entry carries reason, sha and magnitudes; only *_golden dirs under tests are scanned."""
    m = _mod()
    entry = m.format_entry(
        "tests/r.py::t", "new limiter", "abc123", {"tests/regression/_golden/r/t.npz": {"u": (0.5, 0.25)}}
    )
    assert "- Reason: new limiter" in entry
    assert "abc123" in entry
    assert "u: max_abs=5.000000e-01 max_rel=2.500000e-01" in entry
    assert "PENDING" in entry
    g = tmp_path / "tests" / "regression" / "_golden" / "r"
    g.mkdir(parents=True)
    (g / "t.npz").write_bytes(_npz(u=np.ones(2)))
    (tmp_path / "tests" / "other.npz").write_bytes(b"x")
    assert list(m.golden_files(tmp_path)) == ["tests/regression/_golden/r/t.npz"]
