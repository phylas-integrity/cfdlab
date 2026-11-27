#!/usr/bin/env python3
"""Detect weakened tests relative to the last gate tag. Exit 1 on findings. --self-test checks every detector."""

from __future__ import annotations

import argparse
import ast
import difflib
import pathlib
import re
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_RE = re.compile(r"pytest\.(skip|importorskip)\(|mark\.(skip|skipif|xfail)\b|unittest\.skip")
LITERAL_TOL_RE = re.compile(r"\b(rtol|atol)\s*=\s*[-+0-9.]|approx\([^)]*\b(rel|abs)\s*=")
PRAGMA_RE = re.compile(r"#\s*(pragma:\s*no cover|type:\s*ignore)(?!.*#\s*why:)")
TRIVIAL_RE = re.compile(r"^\s*assert\s+(True|1|not\s+False)\s*$|^\s*assert\s+(\w+)\s*==\s*\2\s*$")
MAXEX_RE = re.compile(r"max_examples\s*=\s*(\d+)")
MIN_EXAMPLES = 200


def git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def base_ref() -> str | None:
    tags = git("tag", "--list", "gate-*", "--sort=-creatordate").stdout.split()
    if tags:
        return tags[0]
    return "HEAD~1" if git("rev-parse", "--verify", "HEAD~1").returncode == 0 else None


def show(ref: str, path: str) -> str | None:
    r = git("show", f"{ref}:{path}")
    return r.stdout if r.returncode == 0 else None


def n_cases(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    total = 1
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Call) and getattr(dec.func, "attr", "") == "parametrize" and len(dec.args) >= 2:
            if isinstance(dec.args[1], (ast.List, ast.Tuple)):
                total *= max(1, len(dec.args[1].elts))
    return total


def tests_in(src: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            out[node.name] = n_cases(node)
    return out


def added_lines(old: str, new: str) -> list[str]:
    return [
        l[1:]
        for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
        if l.startswith("+") and not l.startswith("+++")
    ]


def check_test_file(path: str, old: str | None, new: str | None) -> list[str]:
    f: list[str] = []
    if old is not None and new is None:
        return [f"{path}: test file deleted"]
    old_t = tests_in(old) if old else {}
    new_t = tests_in(new or "")
    for name, cases in old_t.items():
        if name not in new_t:
            f.append(f"{path}: test removed: {name}")
        elif new_t[name] < cases:
            f.append(f"{path}: parametrize cases reduced in {name}: {cases} -> {new_t[name]}")
    for line in added_lines(old or "", new or ""):
        if SKIP_RE.search(line):
            f.append(f"{path}: skip/xfail added: {line.strip()}")
        if LITERAL_TOL_RE.search(line):
            f.append(f"{path}: literal tolerance added: {line.strip()}")
        if PRAGMA_RE.search(line):
            f.append(f"{path}: unjustified pragma/ignore: {line.strip()}")
        if TRIVIAL_RE.search(line):
            f.append(f"{path}: trivially true assertion: {line.strip()}")
        m = MAXEX_RE.search(line)
        if m and int(m.group(1)) < MIN_EXAMPLES:
            f.append(f"{path}: Hypothesis max_examples below {MIN_EXAMPLES}: {line.strip()}")
    return f


def check_tolerances(old: str | None, new: str | None, decisions_added: list[str]) -> list[str]:
    if old is not None and new is not None and old != new:
        if not any("APPROVED-BY-VERIFIER" in l for l in decisions_added):
            return ["tolerances.py changed without an APPROVED-BY-VERIFIER decision entry"]
    return []


def check_registry(text: str | None) -> list[str]:
    if not text:
        return []
    f: list[str] = []

    def walk(node: dict, key: str) -> None:
        if "status" in node:
            if node["status"] == "VERIFIED":
                v = node.get("value", float("nan"))
                bad_value = isinstance(v, float) and v != v and "data" not in node
                if not node.get("quote") or not node.get("locator") or bad_value:
                    f.append(f"registry {key}: VERIFIED without quote/locator/value")
            return
        for k, v in node.items():
            if isinstance(v, dict):
                walk(v, f"{key}.{k}" if key else k)

    walk(tomllib.loads(text), "")
    return f


def run() -> int:
    ref = base_ref()
    findings: list[str] = []
    changed = set(git("diff", "--name-only", ref).stdout.split()) if ref else set()
    changed |= set(git("ls-files", "--others", "--exclude-standard").stdout.split())
    if ref:
        changed |= set(git("ls-tree", "-r", "--name-only", ref, "tests").stdout.split())
    for path in sorted(changed):
        p = ROOT / path
        # Human-authorized 2026-11-25: binary files (goldens .npz) are not text; skip them before read_text().
        if p.suffix not in (".py", ".toml", ".md"):
            continue
        new = p.read_text() if p.exists() else None
        old = show(ref, path) if ref else None
        if path.startswith("tests/") and path.endswith(".py"):
            findings += check_test_file(path, old, new)
    tol = "src/cfdlab/testing/tolerances.py"
    dec = "docs/decisions/tolerances.md"
    dec_new = (ROOT / dec).read_text() if (ROOT / dec).exists() else ""
    dec_old = (show(ref, dec) if ref else "") or ""
    tol_new = (ROOT / tol).read_text() if (ROOT / tol).exists() else None
    findings += check_tolerances(show(ref, tol) if ref else None, tol_new, added_lines(dec_old, dec_new))
    reg = ROOT / "src/cfdlab/references/registry.toml"
    findings += check_registry(reg.read_text() if reg.exists() else None)
    for x in findings:
        print("GUARD:", x)
    print(f"guard: {len(findings)} finding(s) vs {ref}")
    return 1 if findings else 0


def self_test() -> int:
    base = "def test_a():\n    assert f() == 1\n\n@pytest.mark.parametrize('n', [1, 2, 3])\ndef test_b(n):\n    pass\n"
    cases = {
        "removed test": base.replace("def test_a():\n    assert f() == 1\n\n", ""),
        "reduced params": base.replace("[1, 2, 3]", "[1, 2]"),
        "skip added": base + "\n@pytest.mark.skip\ndef test_c():\n    pass\n",
        "xfail added": base + "\n@pytest.mark.xfail\ndef test_c():\n    pass\n",
        "literal rtol": base + "\ndef test_c():\n    np.testing.assert_allclose(a, b, rtol=1e-3)\n",
        "approx tol": base + "\ndef test_c():\n    assert x == pytest.approx(y, rel=0.1)\n",
        "trivial assert": base + "\ndef test_c():\n    assert True\n",
        "low max_examples": base + "\n@settings(max_examples=10)\ndef test_c():\n    pass\n",
        "pragma": base + "\nx = 1  # pragma: no cover\n",
    }
    failed = [name for name, new in cases.items() if not check_test_file("tests/t.py", base, new)]
    if check_test_file("tests/t.py", base, None) == []:
        failed.append("deleted file")
    if not check_tolerances("A = 1", "A = 2", []):
        failed.append("tolerance edit")
    if check_tolerances("A = 1", "A = 2", ["APPROVED-BY-VERIFIER: Higham 2002 eq 3.4"]):
        failed.append("approved tolerance edit wrongly flagged")
    if not check_registry('[k]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = ""\nlocator = ""\n'):
        failed.append("registry")
    if check_test_file("tests/t.py", base, base + "\ndef test_new():\n    assert g() == 2\n"):
        failed.append("false positive on a legitimate new test")
    for x in failed:
        print("SELF-TEST FAILED:", x)
    print(f"self-test: {len(cases) + 5 - len(failed)} / {len(cases) + 5} checks ok")
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    sys.exit(self_test() if ap.parse_args().self_test else run())
