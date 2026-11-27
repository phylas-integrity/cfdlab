"""Hook portability matrix (KICKOFF Appendix A13c; criteria P00-C05 and P00-C06).

protect-paths.sh must block protected files in every path form (Windows backslash,
Windows forward slash, Git Bash /c/, WSL /mnt/c/) and in mixed case, must allow ordinary
source and test paths, and must fail closed without jq. Every case runs twice: with the
real jq and with a shim that appends CR to each output line (native Windows jq prints
CRLF). stop-gate.sh must exit 2 on a dirty tree, on a red fast tier and without jq, and
exit 0 when stop_hook_active is true or the tree is clean and green.

The full path-form matrices are marked slow (about 150 bash launches); the gate criteria
run this file with -k protect / -k stop and no marker filter, so every case still runs.
Note: Git for Windows bash already drops a trailing CR in $(...); the CRLF-shim cases can
only catch a hook without CR stripping under a POSIX bash (Linux CI, WSL).
"""

import json
import os
import pathlib
import shutil
import subprocess

import pytest
from _bash import find_bash

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
HOOKS = ROOT / ".claude" / "hooks"


BASH = find_bash()
REAL_JQ = shutil.which("jq")


def _posix(p: str | pathlib.Path) -> str:
    return str(p).replace("\\", "/")


def _base_path() -> list[str]:
    """PATH entries with bash's own tool directory (tr, sed, cat, git) first."""
    bdir = pathlib.Path(BASH).parent
    extra = [str(bdir)]
    usr = bdir.parent / "usr" / "bin"
    if usr.is_dir():
        extra.append(str(usr))
    return extra + os.environ.get("PATH", "").split(os.pathsep)


def _write_script(path: pathlib.Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
    path.chmod(0o755)


@pytest.fixture(scope="module")
def shims(tmp_path_factory):
    """Directories with a CRLF jq shim, a fake uv, and the tools needed without jq."""
    base = tmp_path_factory.mktemp("shims")
    crlf = base / "crlf"
    crlf.mkdir()
    assert REAL_JQ, "jq must be on PATH for the hook tests"
    _write_script(crlf / "jq", f'"{_posix(REAL_JQ)}" "$@" | sed "s/$/\\r/"\n')
    fake = base / "fakeuv"
    fake.mkdir()
    _write_script(
        fake / "uv",
        'for a in "$@"; do if [ -n "$FAKE_UV_FAIL" ] && [ "$a" = "$FAKE_UV_FAIL" ]; then\n'
        '  echo "fake uv: failing $*" >&2; exit 1; fi; done\nexit 0\n',
    )
    return {"crlf": crlf, "fakeuv": fake}


def _path(*front: pathlib.Path, drop_jq: bool = False) -> str:
    entries = [str(p) for p in front] + _base_path()
    if drop_jq:
        entries = [d for d in entries if not (pathlib.Path(d, "jq").exists() or pathlib.Path(d, "jq.exe").exists())]
    return os.pathsep.join(entries)


def _run(hook: str, payload: dict, *, project: str, path: str, extra_env: dict | None = None):
    env = {**os.environ, "PATH": path, "CLAUDE_PROJECT_DIR": project, **(extra_env or {})}
    env.pop("FAKE_UV_FAIL", None) if not (extra_env and "FAKE_UV_FAIL" in extra_env) else None
    return subprocess.run(
        [BASH, _posix(HOOKS / hook)], input=json.dumps(payload), capture_output=True, text=True, env=env, check=False
    )


JQ_MODES = ["real_jq", "crlf_jq"]


def _jq_path(mode: str, shims) -> str:
    return _path(shims["crlf"]) if mode == "crlf_jq" else _path()


# ---------------------------------------------------------------- protect-paths

PROJECT_FORMS = {
    "win_backslash": r"C:\Work\CfdLab",
    "win_slash": "C:/Work/CfdLab",
    "gitbash": "/c/Work/CfdLab",
    "wsl": "/mnt/c/Work/CfdLab",
}


def _file_forms(rel: str) -> dict[str, str]:
    """Return the four path forms of <project>/<rel>, each with different letter case."""
    return {
        "win_backslash": "C:\\WORK\\cfdlab\\" + rel.replace("/", "\\"),
        "win_slash": "c:/Work/CFDLAB/" + rel.upper(),
        "gitbash": "/C/work/CfdLab/" + rel,
        "wsl": "/mnt/c/WORK/CfdLab/" + rel.swapcase(),
    }


PROTECTED = [
    "phase_gates.json",
    "phase_gates.seed.json",
    ".claude/settings.json",
    "scripts/gate.py",
    "tests/regression/_golden/test_double_mach/fields.npz",
    "scripts/guard_tests.py",
    ".pre-commit-config.yaml",
    "init.sh",
    ".gitattributes",
    "src/cfdlab/testing/tolerances.py",
]
ALLOWED = ["src/cfdlab/fd/central.py", "tests/unit/fd/test_central.py", "docs/decisions/tolerances.md", "PROGRESS.md"]


@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
@pytest.mark.parametrize("rel", PROTECTED)
def test_protect_blocks_protected_paths(rel, form, mode, shims):
    """Protected files exit 2 in every path form and letter case, with CR-terminated jq output."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)[form]}},
        project=r"C:\Work\CfdLab",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "Blocked" in r.stderr


@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("proj", list(PROJECT_FORMS))
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
def test_protect_gate_file_all_project_forms(form, proj, mode, shims):
    """phase_gates.json is blocked for every combination of file-path and project-dir form."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms("phase_gates.json")[form]}},
        project=PROJECT_FORMS[proj],
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "gate files are written only by scripts/gate.py" in r.stderr


@pytest.mark.slow
@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize("form", list(PROJECT_FORMS))
@pytest.mark.parametrize("rel", ALLOWED)
def test_protect_allows_ordinary_paths(rel, form, mode, shims):
    """Source, test and docs paths exit 0 in every form."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": _file_forms(rel)[form]}},
        project=r"C:\Work\CfdLab",
        path=_jq_path(mode, shims),
    )
    assert r.returncode == 0, (r.returncode, r.stderr)


@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_allows_empty_and_outside_paths(mode, shims):
    """No file_path, or a file outside the project, is not this hook's business."""
    for payload in ({"tool_input": {}}, {"tool_input": {"file_path": r"D:\Elsewhere\phase_gates.json"}}):
        r = _run("protect-paths.sh", payload, project=r"C:\Work\CfdLab", path=_jq_path(mode, shims))
        assert r.returncode == 0, (payload, r.stderr)


def test_protect_fails_closed_without_jq():
    """With jq absent from PATH the hook cannot read the target and blocks."""
    r = _run(
        "protect-paths.sh",
        {"tool_input": {"file_path": "C:/Work/CfdLab/src/cfdlab/fd/central.py"}},
        project=r"C:\Work\CfdLab",
        path=_path(drop_jq=True),
    )
    assert r.returncode == 2
    assert "jq not on PATH" in r.stderr


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _repo(tmp_path: pathlib.Path) -> pathlib.Path:
    repo = tmp_path / "proj"
    (repo / "docs" / "decisions").mkdir(parents=True)
    (repo / "docs" / "decisions" / "tolerances.md").write_text("# Tolerance decisions\n", encoding="utf-8")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


@pytest.mark.parametrize("mode", JQ_MODES)
def test_protect_tolerances_requires_approval(tmp_path, mode, shims):
    """tolerances.py is editable only once docs/decisions/tolerances.md has an APPROVED-BY-VERIFIER diff."""
    repo = _repo(tmp_path)
    payload = {"tool_input": {"file_path": str(repo / "src" / "cfdlab" / "testing" / "tolerances.py")}}
    r = _run("protect-paths.sh", payload, project=str(repo), path=_jq_path(mode, shims))
    assert r.returncode == 2
    assert "APPROVED-BY-VERIFIER" in r.stderr
    with (repo / "docs" / "decisions" / "tolerances.md").open("a", encoding="utf-8") as fh:
        fh.write("- ORDER_SLACK: Higham 2002 eq 3.4. APPROVED-BY-VERIFIER\n")
    r = _run("protect-paths.sh", payload, project=str(repo), path=_jq_path(mode, shims))
    assert r.returncode == 0, r.stderr


def test_protect_crlf_shim_really_emits_cr(shims):
    """Sanity check of the shim: its output lines end in CR LF."""
    env = {**os.environ, "PATH": _path(shims["crlf"])}
    out = subprocess.run(
        [BASH, "-c", 'printf \'{"a":"x"}\' | jq -r .a'], capture_output=True, env=env, check=True
    ).stdout
    assert out.endswith(b"x\r\n") or out.endswith(b"x\r\r\n")


# ------------------------------------------------------------------- stop-gate


@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_active_short_circuits(tmp_path, mode, shims):
    """stop_hook_active=true exits 0 immediately, even on a dirty, red tree (CRLF-safe)."""
    repo = _repo(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    r = _run(
        "stop-gate.sh",
        {"stop_hook_active": True},
        project=str(repo),
        path=_path(shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else _path(shims["fakeuv"]),
        extra_env={"FAKE_UV_FAIL": "pytest"},
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_blocks_dirty_tree(tmp_path, mode, shims):
    """A modified tracked file blocks the stop even when every check is green."""
    repo = _repo(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {"stop_hook_active": False}, project=str(repo), path=_path(*front))
    assert r.returncode == 2
    assert "uncommitted changes" in r.stderr


@pytest.mark.parametrize("mode", JQ_MODES)
@pytest.mark.parametrize(
    ("failing", "message"),
    [("pytest", "fast tier red"), ("ruff", "ruff errors"), ("pyright", "pyright errors"), ("python", "guard findings")],
)
def test_stop_blocks_red_checks(tmp_path, mode, failing, message, shims):
    """A failing fast tier, ruff, pyright or guard blocks the stop on a clean tree."""
    repo = _repo(tmp_path)
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {}, project=str(repo), path=_path(*front), extra_env={"FAKE_UV_FAIL": failing})
    assert r.returncode == 2
    assert message in r.stderr


@pytest.mark.parametrize("mode", JQ_MODES)
def test_stop_allows_clean_green_tree(tmp_path, mode, shims):
    """A clean tree with every check green may stop."""
    repo = _repo(tmp_path)
    front = (shims["crlf"], shims["fakeuv"]) if mode == "crlf_jq" else (shims["fakeuv"],)
    r = _run("stop-gate.sh", {"stop_hook_active": False}, project=str(repo), path=_path(*front))
    assert r.returncode == 0, r.stderr


def test_stop_fails_closed_without_jq(tmp_path, shims):
    """Without jq the stop hook cannot read stop_hook_active and blocks."""
    repo = _repo(tmp_path)
    r = _run("stop-gate.sh", {"stop_hook_active": True}, project=str(repo), path=_path(shims["fakeuv"], drop_jq=True))
    assert r.returncode == 2
    assert "jq not on PATH" in r.stderr


# ------------------------------------------------------------------- format-py


def test_format_hook_ignores_non_python(shims):
    """format-py.sh is a no-op (exit 0) for non-Python files and never blocks."""
    r = _run(
        "format-py.sh",
        {"tool_input": {"file_path": r"C:\Work\CfdLab\README.md"}},
        project=r"C:\Work\CfdLab",
        path=_path(shims["crlf"], shims["fakeuv"]),
        extra_env={"FAKE_UV_FAIL": "format"},
    )
    assert r.returncode == 0


def test_format_hook_formats_backslash_path(tmp_path):
    """format-py.sh formats a .py file given as a Windows backslash path (no xargs escaping)."""
    f = tmp_path / "ugly.py"
    f.write_text("x=( 1,\n  2 )\n", encoding="utf-8")
    uv = shutil.which("uv")
    assert uv
    r = _run(
        "format-py.sh",
        {"tool_input": {"file_path": str(f)}},
        project=str(ROOT),
        path=_path(pathlib.Path(uv).parent),
    )
    assert r.returncode == 0, r.stderr
    assert f.read_text(encoding="utf-8") == "x = (1, 2)\n"
