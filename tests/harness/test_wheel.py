"""The built wheel installs into a clean venv and a reduced unit tier passes against it (criterion P13-C04).

Procedure: ``uv build --wheel`` (hatchling + hatch-vcs, as configured in pyproject.toml) into a temp dir, a fresh
``uv venv``, install the wheel plus the test dependencies, then run pytest on a copy of the tests outside the
source tree so that ``import cfdlab`` can only resolve to the installed wheel.

Reduced subset (stated): tests/unit/core, tests/unit/testing, tests/unit/registry and tests/unit/benchmarks. The
registry tests import every solver family, which exercises the package layout; the full unit tier runs in the
main environment. The wall-clock smoke budgets (``test_smoke_case_fast_and_finite``, a 10 s limit that measures
machine load and cold JIT, not packaging) are deselected here and run in the main environment. No reference key.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.slow]

ROOT = pathlib.Path(__file__).resolve().parents[2]
SUBSET = ("core", "testing", "registry", "benchmarks")
TEST_DEPS = ("pytest>=9", "pytest-cov", "pytest-regressions", "hypothesis", "beartype==0.23.1", "exponax==0.2.1")


def _run(cmd: list[str], *, cwd: pathlib.Path, env: dict[str, str] | None = None, timeout: int = 280) -> str:
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False, timeout=timeout)
    assert r.returncode == 0, f"{cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Build the wheel once into a temp dir and return its path."""
    out = tmp_path_factory.mktemp("dist")
    _run(["uv", "build", "--wheel", "--out-dir", str(out), str(ROOT)], cwd=ROOT)
    wheels = list(out.glob("cfdlab-*.whl"))
    assert len(wheels) == 1, wheels
    return wheels[0]


def test_wheel_contains_package_data(wheel: pathlib.Path) -> None:
    """The wheel ships the registry, the reference CSVs and the license files, and no tests or docs."""
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
    assert "cfdlab/references/registry.toml" in names
    assert "cfdlab/references/data/mkm1999_re180.csv" in names
    assert "cfdlab/benchmarks/runner.py" in names
    assert any(n.endswith("LICENSE") for n in names)
    assert not any(n.startswith(("tests/", "docs/")) for n in names)


def test_wheel_installs_clean_and_unit_subset_passes(wheel: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Install the wheel in a fresh venv; the reduced unit subset passes importing only the installed package."""
    venv = tmp_path / "venv"
    _run(["uv", "venv", "--python", f"{sys.version_info.major}.{sys.version_info.minor}", str(venv)], cwd=tmp_path)
    py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run(["uv", "pip", "install", "--python", str(py), str(wheel), *TEST_DEPS], cwd=tmp_path)

    work = tmp_path / "work"
    for sub in SUBSET:
        shutil.copytree(ROOT / "tests" / "unit" / sub, work / "tests" / "unit" / sub)
    shutil.copy(ROOT / "tests" / "conftest.py", work / "tests" / "conftest.py")
    shutil.copy(ROOT / "pyproject.toml", work / "pyproject.toml")  # pytest configuration only
    env = {k: v for k, v in os.environ.items() if k not in {"VIRTUAL_ENV", "PYTHONPATH"}}
    env["CFDLAB_METRICS"] = str(tmp_path / "metrics.jsonl")

    where = _run([str(py), "-I", "-c", "import cfdlab, pathlib; print(pathlib.Path(cfdlab.__file__).parent)"], cwd=work)
    assert "site-packages" in where, where
    out = _run(
        [str(py), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "not smoke_case_fast_and_finite", "tests/unit"],
        cwd=work,
        env=env,
        timeout=1500,
    )
    assert " passed" in out, out[-2000:]
    assert " failed" not in out, out[-2000:]
    assert " error" not in out, out[-2000:]
