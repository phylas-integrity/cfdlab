"""scripts/gate.py refuses invalid transitions (criterion P00-C08).

The module is loaded from its path and pointed at a temporary seed, gate file and
artifacts directory; pytest invocations are replaced by a recorded fake.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gate.py"

SEED = {
    "schema": 1,
    "phases": [
        {
            "id": "00",
            "title": "Base",
            "depends_on": [],
            "criteria": [
                {"id": "P00-C01", "desc": "a", "test": "tests/a.py"},
                {"id": "P00-C02", "desc": "b", "test": "tests/b.py -k x", "env": "gpu"},
            ],
        },
        {
            "id": "01",
            "title": "Next",
            "depends_on": ["00"],
            "criteria": [{"id": "P01-C01", "desc": "c", "test": "tests/c.py"}],
        },
    ],
}


@pytest.fixture
def gate(tmp_path, monkeypatch):
    """Load scripts/gate.py against a temporary seed, gate file and artifacts dir, with a fake pytest runner."""
    spec = importlib.util.spec_from_file_location("gate_under_test", SCRIPT)
    assert spec
    assert spec.loader
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    (tmp_path / "phase_gates.seed.json").write_text(json.dumps(SEED))
    (tmp_path / "BLOCKERS.md").write_text("# Blockers\n")
    monkeypatch.setattr(g, "ROOT", tmp_path)
    monkeypatch.setattr(g, "GATES", tmp_path / "phase_gates.json")
    monkeypatch.setattr(g, "SEED", tmp_path / "phase_gates.seed.json")
    monkeypatch.setattr(g, "ART", tmp_path / "artifacts" / "gates")
    monkeypatch.setattr(g, "head", lambda: "deadbeef")
    g.calls = []
    g.fail_ids = set()

    def fake_run(cmd, cwd=None, capture_output=False, text=False, **kw):
        g.calls.append(cmd)
        target = cmd[-1] if "-k" not in cmd else cmd[-3]
        rc = 1 if any(target.endswith(f) for f in g.fail_ids) else 0
        return subprocess.CompletedProcess(cmd, rc, stdout=f"{target} rc={rc}\n", stderr="")

    monkeypatch.setattr(g.subprocess, "run", fake_run)
    return g


def _exit(fn, *args):
    with pytest.raises(SystemExit) as e:
        fn(*args)
    return e.value.code


def test_init_defaults_and_refuses_overwrite(gate, capsys):
    """--init adds passes/blocked/evidence and env=cpu, then refuses to overwrite the gate file."""
    gate.cmd_init()
    assert "initialized phase_gates.json with 3 criteria" in capsys.readouterr().out
    d = json.loads(gate.GATES.read_text())
    c1, c2 = d["phases"][0]["criteria"]
    assert (c1["passes"], c1["blocked"], c1["block_reason"], c1["evidence"], c1["env"]) == (
        False,
        False,
        None,
        None,
        "cpu",
    )
    assert c2["env"] == "gpu"
    assert c1["reference_keys"] == []
    assert "refusing to overwrite" in _exit(gate.cmd_init)


def test_check_runs_only_cpu_criteria(gate, capsys):
    """--check runs each CPU criterion's pytest target, writes artifacts/gates/NN.json, and passes."""
    gate.cmd_init()
    assert _exit(gate.cmd_check, "00") == 0
    assert len(gate.calls) == 1
    assert gate.calls[0][:3] == ["uv", "run", "pytest"]
    assert gate.calls[0][-1] == "tests/a.py"
    out = json.loads((gate.ART / "00.json").read_text())
    assert out["sha"] == "deadbeef"
    assert [r["id"] for r in out["results"]] == ["P00-C01"]
    assert capsys.readouterr().out.strip().endswith("GATE 00 PASS")


def test_check_fails_on_red_or_red_deps(gate, capsys):
    """A failing criterion, or unmet dependencies, make --check print GATE FAIL and exit 1."""
    gate.cmd_init()
    gate.fail_ids = {"tests/a.py"}
    assert _exit(gate.cmd_check, "00") == 1
    assert "GATE 00 FAIL" in capsys.readouterr().out
    gate.fail_ids = set()
    assert _exit(gate.cmd_check, "01") == 1
    out = capsys.readouterr().out
    assert "dependencies not green" in out
    assert "GATE 01 FAIL" in out


def test_verdict_validates(gate):
    """--verdict accepts only PASS or FAIL and records the sha."""
    assert "verdict must be PASS or FAIL" in _exit(gate.cmd_verdict, "00", "MAYBE", "")
    gate.cmd_verdict("00", "FAIL", "found a gap")
    rec = json.loads((gate.ART / "00.verifier.json").read_text())
    assert (rec["verdict"], rec["note"], rec["sha"]) == ("FAIL", "found a gap", "deadbeef")


def test_mark_refuses_invalid_transitions(gate):
    """--mark needs check results, a PASS verdict, all-green results, green deps and every criterion."""
    gate.cmd_init()
    assert "missing check results" in _exit(gate.cmd_mark, "00")
    gate.fail_ids = {"tests/a.py"}
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "check results contain failures" in _exit(gate.cmd_mark, "00")
    gate.fail_ids = set()
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "FAIL", "")
    assert "verifier verdict is not PASS" in _exit(gate.cmd_mark, "00")
    gate.cmd_verdict("00", "PASS", "")
    res = json.loads((gate.ART / "00.json").read_text())
    res["results"] = []
    (gate.ART / "00.json").write_text(json.dumps(res))
    assert "P00-C01 missing from check results" in _exit(gate.cmd_mark, "00")
    _exit(gate.cmd_check, "00")
    gate.cmd_mark("00")
    d = json.loads(gate.GATES.read_text())
    ph = d["phases"][0]
    assert ph["status"] == "passed"
    assert ph["criteria"][0]["passes"] is True
    assert ph["criteria"][0]["evidence"]["sha"] == "deadbeef"
    assert ph["criteria"][1]["passes"] is False


def test_mark_refuses_red_dependencies(gate):
    """A phase cannot be marked while a dependency has a failing CPU criterion."""
    gate.cmd_init()
    (gate.ART).mkdir(parents=True)
    (gate.ART / "01.json").write_text(
        json.dumps({"sha": "x", "results": [{"id": "P01-C01", "passed": True, "tail": ""}]})
    )
    gate.cmd_verdict("01", "PASS", "")
    assert "dependencies not green" in _exit(gate.cmd_mark, "01")


def test_block_requires_blockers_entry(gate, capsys):
    """--block refuses without a BLOCKERS.md entry naming the criterion, and unknown ids."""
    gate.cmd_init()
    assert "add a BLOCKERS.md entry for P01-C01 first" in _exit(gate.cmd_block, "01", "P01-C01", "why")
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n## P01-C01 (2026-11-16)\n## P01-C99 (2026-11-16)\n")
    assert "unknown criterion P01-C99" in _exit(gate.cmd_block, "01", "P01-C99", "why")
    gate.cmd_block("01", "P01-C01", "reference unverified")
    c = json.loads(gate.GATES.read_text())["phases"][1]["criteria"][0]
    assert (c["blocked"], c["block_reason"], c["passes"]) == (True, "reference unverified", False)


def test_ingest_only_non_cpu(gate, tmp_path):
    """--ingest marks passing gpu/openfoam criteria only; CPU criteria need --check and --mark."""
    gate.cmd_init()
    res = tmp_path / "gpu.json"
    res.write_text(
        json.dumps(
            {
                "sha": "g",
                "results": [
                    {"id": "P00-C01", "passed": True, "tail": ""},
                    {"id": "P00-C02", "passed": True, "tail": "ok"},
                ],
            }
        )
    )
    gate.cmd_ingest("00", str(res))
    c1, c2 = json.loads(gate.GATES.read_text())["phases"][0]["criteria"]
    assert c1["passes"] is False
    assert c2["passes"] is True
    assert c2["evidence"]["env"] == "gpu"


def test_all_cpu_resolved(gate):
    """--all-cpu-resolved exits 0 only when every CPU criterion passes or is blocked."""
    gate.cmd_init()
    assert _exit(gate.cmd_all_cpu_resolved) == 1
    d = json.loads(gate.GATES.read_text())
    for ph in d["phases"]:
        for c in ph["criteria"]:
            if c["env"] == "cpu":
                c["blocked"] = True
    gate.save(d)
    assert _exit(gate.cmd_all_cpu_resolved) == 0


def test_status_on_real_gate_file():
    """--status on the committed gate file lists all 17 phases with their CPU counts."""
    r = subprocess.run([sys.executable, str(SCRIPT), "--status"], capture_output=True, text=True, cwd=ROOT, check=False)
    assert r.returncode == 0, r.stderr
    rows = r.stdout.strip().splitlines()
    assert rows[0].startswith("phase")
    assert len(rows) == 18
    assert rows[1].startswith("00")


REG_UNVERIFIED = '[k1]\nvalue = nan\nstatus = "UNVERIFIED"\nquote = ""\nlocator = "l"\nsource = "s"\n'
REG_VERIFIED = '[k1]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = "q"\nlocator = "l"\nsource = "s"\n'


def _with_reference_criterion(gate, registry_text):
    """Init, add a second CPU criterion P00-C03 with reference key k1 to phase 00, and write a registry."""
    gate.cmd_init()
    d = json.loads(gate.GATES.read_text())
    d["phases"][0]["criteria"].append(
        {
            "id": "P00-C03",
            "desc": "r",
            "test": "tests/r.py",
            "env": "cpu",
            "reference_keys": ["k1"],
            "passes": False,
            "blocked": False,
            "block_reason": None,
            "evidence": None,
        }
    )
    gate.save(d)
    reg = gate.ROOT / "src" / "cfdlab" / "references" / "registry.toml"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(registry_text)
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n## P00-C03 (2026-11-19)\n## P00-C01 (2026-11-19)\n")


def test_reference_block_needs_unverified_key(gate):
    """--block --kind reference refuses a criterion without an UNVERIFIED reference key; kind is validated."""
    _with_reference_criterion(gate, REG_VERIFIED)
    assert "needs an UNVERIFIED reference key" in _exit(gate.cmd_block, "00", "P00-C03", "why", "reference")
    assert "needs an UNVERIFIED reference key" in _exit(gate.cmd_block, "00", "P00-C01", "why", "reference")
    assert "block kind must be" in _exit(gate.cmd_block, "00", "P00-C03", "why", "maybe")
    (gate.ROOT / "src" / "cfdlab" / "references" / "registry.toml").write_text(REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert (c["blocked"], c["block_kind"], c["passes"]) == (True, "reference", False)


def test_passed_with_blocks_is_green_for_dependents(gate, capsys):
    """Human rule 3: a reference-blocked criterion makes the phase passed_with_blocks and green for dependents.

    Even with its test failing, --check passes and --mark sets passed_with_blocks; the criterion stays
    unpassed and blocked.
    """
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    gate.fail_ids = {"tests/r.py"}
    assert _exit(gate.cmd_check, "00") == 0
    out = capsys.readouterr().out
    assert "P00-C03    FAIL  rc=1  (blocked: unverified reference)" in out
    assert "GATE 00 PASS" in out
    gate.cmd_verdict("00", "PASS", "")
    gate.cmd_mark("00")
    d = json.loads(gate.GATES.read_text())
    ph = d["phases"][0]
    assert ph["status"] == "passed_with_blocks"
    c1, _, c3 = ph["criteria"]
    assert (c1["passes"], c3["passes"], c3["blocked"], c3["evidence"]) == (True, False, True, None)
    assert gate.deps_green(d, d["phases"][1])
    gate.cmd_status()
    row = next(r for r in capsys.readouterr().out.splitlines() if r.startswith("00"))
    assert "1/2" in row
    assert "passed_with_blocks" in row
    assert _exit(gate.cmd_all_cpu_resolved) == 1


def test_non_reference_block_keeps_dependents_red(gate):
    """A block for any other reason fails --check if its test fails, refuses --mark, and keeps dependents red."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "bad numerics", "other")
    gate.fail_ids = {"tests/r.py"}
    assert _exit(gate.cmd_check, "00") == 1
    gate.fail_ids = set()
    assert _exit(gate.cmd_check, "00") == 0
    gate.cmd_verdict("00", "PASS", "")
    assert "blocked for a non-reference reason" in _exit(gate.cmd_mark, "00")
    d = json.loads(gate.GATES.read_text())
    d["phases"][0]["status"] = "passed_with_blocks"
    d["phases"][0]["criteria"][0]["passes"] = True
    gate.save(d)
    assert not gate.deps_green(json.loads(gate.GATES.read_text()), d["phases"][1])


def test_stale_reference_block_and_unblock(gate):
    """Once the key is VERIFIED, --mark refuses the stale block; --unblock clears it and the phase marks passed."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    (gate.ROOT / "src" / "cfdlab" / "references" / "registry.toml").write_text(REG_VERIFIED)
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "reference keys are VERIFIED; --unblock" in _exit(gate.cmd_mark, "00")
    gate.cmd_unblock("00", "P00-C03")
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert (c["blocked"], c["block_reason"], "block_kind" in c) == (False, None, False)
    assert "is not blocked" in _exit(gate.cmd_unblock, "00", "P00-C03")
    assert "unknown criterion" in _exit(gate.cmd_unblock, "00", "P00-C99")
    gate.cmd_mark("00")
    assert json.loads(gate.GATES.read_text())["phases"][0]["status"] == "passed"


def test_reference_block_needs_blockers_entry_at_mark(gate):
    """--mark refuses passed_with_blocks if the BLOCKERS.md entry for the blocked criterion is gone."""
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_block("00", "P00-C03", "k1 unverified", "reference")
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n")
    assert "P00-C03 has no BLOCKERS.md entry" in _exit(gate.cmd_mark, "00")


REG_SPLIT_PARTIAL = (
    '[k1.a]\nvalue = 1.0\nstatus = "VERIFIED"\nquote = "q"\nlocator = "l"\nsource = "s"\n'
    '[k1.b]\nvalue = nan\nstatus = "UNVERIFIED"\nquote = ""\nlocator = "l"\nsource = "s"\n'
)


def test_split_reference_key_is_verified_only_when_all_sub_keys_are(gate):
    """A reference key split into sub-keys is UNVERIFIED while any sub-key is; VERIFIED once all are."""
    _with_reference_criterion(gate, REG_SPLIT_PARTIAL)
    c = json.loads(gate.GATES.read_text())["phases"][0]["criteria"][2]
    assert gate.unverified_keys(c) == ["k1"]
    gate.cmd_block("00", "P00-C03", "k1.b unverified", "reference")
    reg = gate.ROOT / "src" / "cfdlab" / "references" / "registry.toml"
    reg.write_text(
        REG_SPLIT_PARTIAL.replace('nan\nstatus = "UNVERIFIED"\nquote = ""', '2.0\nstatus = "VERIFIED"\nquote = "q"')
    )
    assert gate.unverified_keys(c) == []
    _exit(gate.cmd_check, "00")
    gate.cmd_verdict("00", "PASS", "")
    assert "reference keys are VERIFIED; --unblock" in _exit(gate.cmd_mark, "00")
    reg.write_text("[k1]\n")
    assert gate.unverified_keys(c) == ["k1"]


def test_withdraw_needs_reason_and_blockers_entry(gate):
    """--withdraw refuses an empty reason, a criterion with no BLOCKERS.md entry, and unknown ids."""
    gate.cmd_init()
    assert "--withdraw needs --reason" in _exit(gate.cmd_withdraw, "01", "P01-C01", "")
    assert "add a BLOCKERS.md entry for P01-C01 first" in _exit(gate.cmd_withdraw, "01", "P01-C01", "ruling")
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n## P01-C01 (2026-12-01)\n## P01-C99 (2026-12-01)\n")
    assert "unknown criterion P01-C99" in _exit(gate.cmd_withdraw, "01", "P01-C99", "ruling")
    gate.cmd_withdraw("01", "P01-C01", "human ruling 2026-12-01")
    c = json.loads(gate.GATES.read_text())["phases"][1]["criteria"][0]
    assert (c["blocked"], c["block_kind"], c["block_reason"], c["passes"]) == (
        True,
        "withdrawn",
        "human ruling 2026-12-01",
        False,
    )


def test_withdrawn_criterion_is_not_run_and_marks_passed_with_blocks(gate, capsys):
    """--check does not run a withdrawn criterion and excuses it; --mark sets passed_with_blocks, green for dependents.

    --mark refuses once the criterion's BLOCKERS.md entry is gone.
    """
    _with_reference_criterion(gate, REG_UNVERIFIED)
    gate.cmd_withdraw("00", "P00-C03", "human ruling")
    gate.fail_ids = {"tests/r.py"}
    gate.calls.clear()
    assert _exit(gate.cmd_check, "00") == 0
    assert not any(cmd[-1].endswith("tests/r.py") for cmd in gate.calls)
    out = capsys.readouterr().out
    assert "P00-C03    FAIL  rc=None  (withdrawn by ruling)" in out
    assert "GATE 00 PASS" in out
    gate.cmd_verdict("00", "PASS", "")
    blockers = (gate.ROOT / "BLOCKERS.md").read_text()
    (gate.ROOT / "BLOCKERS.md").write_text("# Blockers\n")
    assert "P00-C03" in _exit(gate.cmd_mark, "00")
    (gate.ROOT / "BLOCKERS.md").write_text(blockers)
    gate.cmd_mark("00")
    d = json.loads(gate.GATES.read_text())
    ph = d["phases"][0]
    assert ph["status"] == "passed_with_blocks"
    assert ph["criteria"][2]["passes"] is False
    assert gate.deps_green(d, d["phases"][1])
