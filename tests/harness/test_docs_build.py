"""Sphinx documentation builds with warnings as errors (criteria P00-C11 and P13-C05).

The notebooks under ``docs/book`` ship with saved outputs and are not executed by the build
(``nb_execution_mode = "off"`` in ``docs/conf.py``), so an output cell in a rendered chapter page is the saved output
of the notebook, not a result of the docs build.
"""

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

    # P13-C05: the 11 book parts render an index page and at least one chapter page with an output cell.
    parts = sorted(p.name for p in (ROOT / "docs" / "book").iterdir() if p.is_dir())
    assert len(parts) == 11, parts
    for part in parts:
        assert (out / "book" / part / "index.html").is_file(), part
        chapters = sorted((out / "book" / part).glob("[0-9][0-9]_*.html"))
        assert chapters, f"{part}: no chapter page rendered"
        assert any("cell_output" in c.read_text(encoding="utf-8") for c in chapters), f"{part}: no output cell"
