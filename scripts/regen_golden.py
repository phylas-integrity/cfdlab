#!/usr/bin/env python3
"""Regenerate regression goldens for one test and log the change (KICKOFF Appendix C6).

    regen_golden.py <test node id> --reason "<physics or numerics change>"

1. Reruns the test with --force-regen (pytest-regressions).
2. Diffs old and new .npz/.csv golden files and appends per-key max absolute and relative
   changes, the reason, the git SHA and the date to docs/decisions/goldens.md.
3. Refuses to run without --reason.

The verifier must approve every regeneration in the next gate review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN_SUFFIXES = (".npz", ".csv")


def golden_files(root: pathlib.Path) -> dict[str, bytes]:
    """Return {relative path: bytes} for every golden file under tests/**/_golden/."""
    out: dict[str, bytes] = {}
    for d in (root / "tests").rglob("*_golden"):
        for f in d.rglob("*"):
            if f.is_file() and f.suffix in GOLDEN_SUFFIXES:
                out[f.relative_to(root).as_posix()] = f.read_bytes()
    return out


def _arrays(data: bytes, suffix: str) -> dict[str, np.ndarray]:
    if suffix == ".npz":
        with np.load(io.BytesIO(data)) as z:
            return {k: np.asarray(z[k], float) for k in z.files}
    table = np.genfromtxt(io.BytesIO(data), delimiter=",", names=True, dtype=float, comments="#")
    names = table.dtype.names or ()
    return {n: np.atleast_1d(np.asarray(table[n], float)) for n in names}


def diff_arrays(old: bytes | None, new: bytes | None, suffix: str) -> dict[str, tuple[float, float]]:
    """Return {key: (max abs change, max rel change)}; missing sides are reported as nan."""
    a = _arrays(old, suffix) if old is not None else {}
    b = _arrays(new, suffix) if new is not None else {}
    out: dict[str, tuple[float, float]] = {}
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b or a[k].shape != b[k].shape:
            out[k] = (float("nan"), float("nan"))
            continue
        d = np.abs(b[k] - a[k])
        scale = np.maximum(np.abs(a[k]), np.finfo(float).tiny)
        out[k] = (float(d.max(initial=0.0)), float((d / scale).max(initial=0.0)))
    return out


def format_entry(nodeid: str, reason: str, sha: str, changes: dict[str, dict[str, tuple[float, float]]]) -> str:
    """Return the markdown entry appended to docs/decisions/goldens.md."""
    lines = [
        f"## {dt.date.today().isoformat()} {nodeid}",
        f"- Reason: {reason}",
        f"- Git SHA before regeneration: {sha}",
        "- Verifier approval: PENDING (next gate review)",
    ]
    if not changes:
        lines.append("- No golden files changed.")
    for path, keys in sorted(changes.items()):
        lines.append(f"- `{path}`")
        lines += [f"  - {k}: max_abs={ab:.6e} max_rel={rel:.6e}" for k, (ab, rel) in keys.items()]
    return "\n".join(lines) + "\n\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("nodeid")
    p.add_argument("--reason", required=True, help="physics or numerics change that justifies new goldens")
    p.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if not a.reason.strip():
        p.error("--reason must not be empty")
    root = pathlib.Path(a.root)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    before = golden_files(root)
    cmd = [sys.executable, "-m", "pytest", a.nodeid, "--force-regen", "-q", "-p", "no:cacheprovider"]
    r = subprocess.run(cmd, cwd=root, check=False)
    if r.returncode not in (0, 1):
        print(f"pytest exited with {r.returncode}; goldens not logged", file=sys.stderr)
        return r.returncode
    after = golden_files(root)
    changes = {
        path: diff_arrays(before.get(path), after.get(path), pathlib.Path(path).suffix)
        for path in sorted(set(before) | set(after))
        if before.get(path) != after.get(path)
    }
    log = root / "docs" / "decisions" / "goldens.md"
    with log.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(format_entry(a.nodeid, a.reason, sha, changes))
    print(f"logged {len(changes)} changed golden file(s) to {log.relative_to(root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
