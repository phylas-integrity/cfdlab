"""Every cfdlab module imports cleanly as the first cfdlab import in a process (no import cycles).

Regression for the cycle cfdlab.bc.ghost -> cfdlab.fd (package init) -> cfdlab.fd.derivative ->
cfdlab.bc.ghost introduced at 22465a2, which passed `import cfdlab.fd` but failed `import cfdlab.bc`.
One subprocess imports each module after removing every ``cfdlab*`` entry from ``sys.modules``, so
each module sees a fresh cfdlab import graph while JAX stays loaded.
"""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

SCRIPT = """
import importlib, pkgutil, sys, traceback
import cfdlab
names = sorted(m.name for m in pkgutil.walk_packages(cfdlab.__path__, "cfdlab."))
failures = []
for name in ["cfdlab", *names]:
    for key in [k for k in sys.modules if k == "cfdlab" or k.startswith("cfdlab.")]:
        del sys.modules[key]
    try:
        importlib.import_module(name)
    except Exception:
        failures.append(name + ": " + traceback.format_exc().strip().splitlines()[-1])
print("checked", len(names) + 1)
for f in failures:
    print("FAIL", f)
sys.exit(1 if failures else 0)
"""


def test_every_module_imports_first():
    """Import graph is acyclic from every entry point: each module imports with no cfdlab module loaded."""
    r = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("checked ")
