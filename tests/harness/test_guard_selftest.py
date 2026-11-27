"""scripts/guard_tests.py detects every way of weakening a test (criterion P00-C02)."""

import importlib.util
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "guard_tests.py"


def _guard():
    spec = importlib.util.spec_from_file_location("guard_tests", SCRIPT)
    assert spec
    assert spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_self_test_passes_all_detectors():
    """--self-test exercises 14 detectors and false-positive checks; all must pass."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--self-test"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "self-test: 14 / 14 checks ok" in r.stdout


def test_registry_check_flags_verified_nan():
    """A VERIFIED registry entry with a nan value and no data file is a finding."""
    g = _guard()
    bad = '[k]\nvalue = nan\nstatus = "VERIFIED"\nquote = "q"\nlocator = "l"\n'
    assert g.check_registry(bad)
    assert not g.check_registry('[k]\nvalue = nan\nstatus = "UNVERIFIED"\nquote = ""\nlocator = "l"\n')


def test_justified_pragma_allowed():
    """A pragma or ignore carrying a '# why:' justification is not a finding."""
    g = _guard()
    base = "def test_a():\n    pass\n"
    assert not g.check_test_file("tests/t.py", base, base + "x = 1  # pragma: no cover  # why: platform branch\n")


def test_shipped_registry_clean():
    """The shipped reference registry has no VERIFIED entries without provenance."""
    g = _guard()
    text = (ROOT / "src" / "cfdlab" / "references" / "registry.toml").read_text(encoding="utf-8")
    assert g.check_registry(text) == []


def test_registry_check_accepts_derived_entry():
    """Human standing rule 1: a VERIFIED "derived" entry with locator and derivation quote passes the guard.

    The same entry without its quote or without its locator is flagged.
    """
    g = _guard()
    quote = 'quote = "Derivation: y^6 (y^2 - 8)"'
    ok = f'[k]\nvalue = 2.8284271247461903\nstatus = "VERIFIED"\nmethod = "derived"\n{quote}\nlocator = "Thm 2.2"\n'
    assert g.check_registry(ok) == []
    assert g.check_registry(ok.replace(quote, 'quote = ""'))
    assert g.check_registry(ok.replace('locator = "Thm 2.2"', 'locator = ""'))
