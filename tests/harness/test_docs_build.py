"""Sphinx documentation builds with warnings as errors (criteria P00-C11 and P13-C05)."""

import pathlib
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.slow]

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_docs_build_warnings_as_errors(tmp_path):
    """`sphinx-build -W -b html docs <out>` exits 0 and writes index.html."""
    out = tmp_path / "html"
    r = subprocess.run(
        [sys.executable, "-m", "sphinx", "-W", "--keep-going", "-q", "-b", "html", str(ROOT / "docs"), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert (out / "index.html").is_file()
    assert (out / "decisions" / "integrate.html").is_file()
