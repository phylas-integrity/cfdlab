#!/usr/bin/env python3
"""Phase gate manager. The only writer of phase_gates.json."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import shlex
import subprocess
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
GATES = ROOT / "phase_gates.json"
SEED = ROOT / "phase_gates.seed.json"
ART = ROOT / "artifacts" / "gates"


def sh(*args: str) -> str:
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def head() -> str:
    return sh("git", "rev-parse", "HEAD")


def tree_clean() -> bool:
    return sh("git", "status", "--porcelain") == ""


def load() -> dict:
    return json.loads(GATES.read_text())


def save(d: dict) -> None:
    GATES.write_text(json.dumps(d, indent=1) + "\n")


def phase(d: dict, pid: str) -> dict:
    for ph in d["phases"]:
        if ph["id"] == pid:
            return ph
    sys.exit(f"unknown phase {pid}")


def cpu(ph: dict) -> list[dict]:
    return [c for c in ph["criteria"] if c.get("env", "cpu") == "cpu"]


def unverified_keys(c: dict) -> list[str]:
    """Return the reference keys of criterion c that are missing from the registry or not VERIFIED."""
    reg = ROOT / "src" / "cfdlab" / "references" / "registry.toml"
    data = tomllib.loads(reg.read_text(encoding="utf-8")) if reg.exists() else {}
    out = []
    for key in c.get("reference_keys", []):
        node = data
        for part in key.split("."):
            node = node.get(part, {}) if isinstance(node, dict) else {}
        if not isinstance(node, dict) or not _verified(node):
            out.append(key)
    return out


def _verified(node: dict) -> bool:
    """Return True for a VERIFIED leaf, or for a container of sub-keys whose leaves are all VERIFIED."""
    if "status" in node:
        return node["status"] == "VERIFIED"
    subs = [v for v in node.values() if isinstance(v, dict)]
    return bool(subs) and all(_verified(v) for v in subs)


def ref_blocked(c: dict) -> bool:
    """Blocked solely because reference keys are UNVERIFIED (human rule 3, docs/decisions/gates.md)."""
    return bool(c.get("blocked")) and c.get("block_kind") == "reference"


def withdrawn(c: dict) -> bool:
    """Withdrawn from the gate by a human ruling (--withdraw, human-authorized 2026-12-01, docs/decisions/gates.md)."""
    return bool(c.get("blocked")) and c.get("block_kind") == "withdrawn"


def excused(c: dict) -> bool:
    """Return True when a criterion need not pass for its gate: reference-blocked or withdrawn by ruling."""
    return ref_blocked(c) or withdrawn(c)


def phase_green(ph: dict) -> bool:
    """Every CPU criterion passes, or the phase is passed_with_blocks and the rest are excused."""
    pwb = ph.get("status") == "passed_with_blocks"
    return all(c["passes"] or (pwb and excused(c)) for c in cpu(ph))


def deps_green(d: dict, ph: dict) -> bool:
    return all(phase_green(phase(d, dep)) for dep in ph["depends_on"])


def cmd_init() -> None:
    if GATES.exists():
        sys.exit("phase_gates.json exists; refusing to overwrite")
    seed = json.loads(SEED.read_text())
    for ph in seed["phases"]:
        for c in ph["criteria"]:
            c.setdefault("env", "cpu")
            c.setdefault("reference_keys", [])
            c.update(passes=False, blocked=False, block_reason=None, evidence=None)
    save(seed)
    print(f"initialized {GATES.name} with {sum(len(p['criteria']) for p in seed['phases'])} criteria")


def cmd_status() -> None:
    d = load()
    print(f"{'phase':<6}{'title':<44}{'cpu pass':>9}{'blocked':>9}{'deferred':>10}  deps   state")
    for ph in d["phases"]:
        c = cpu(ph)
        npass = sum(x["passes"] for x in c)
        nblk = sum(x["blocked"] and not x["passes"] for x in c)
        ndef = sum(1 for x in ph["criteria"] if x.get("env", "cpu") != "cpu" and not x["passes"])
        dg = "green" if deps_green(d, ph) else "red"
        st = ph.get("status", "-")
        print(f"{ph['id']:<6}{ph['title'][:43]:<44}{npass:>4}/{len(c):<4}{nblk:>9}{ndef:>10}  {dg:<6} {st}")


def run_criterion(c: dict) -> dict:
    cmd = ["uv", "run", "pytest", "-q", "-p", "no:cacheprovider", *shlex.split(c["test"])]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-15:])
    return {"id": c["id"], "cmd": " ".join(cmd), "returncode": r.returncode, "passed": r.returncode == 0, "tail": tail}


def cmd_check(pid: str) -> None:
    d = load()
    ph = phase(d, pid)
    # Withdrawn criteria (human ruling) are not re-run: their measured result is recorded in BLOCKERS.md.
    results = [
        {
            "id": c["id"],
            "cmd": "",
            "returncode": None,
            "passed": False,
            "tail": "withdrawn: " + str(c.get("block_reason")),
        }
        if withdrawn(c)
        else run_criterion(c)
        for c in cpu(ph)
    ]
    ART.mkdir(parents=True, exist_ok=True)
    out = {"phase": pid, "sha": head(), "time": dt.datetime.now(dt.UTC).isoformat(), "results": results}
    (ART / f"{pid}.json").write_text(json.dumps(out, indent=1) + "\n")
    by_id = {c["id"]: c for c in cpu(ph)}
    for r in results:
        c = by_id[r["id"]]
        note = (
            "  (blocked: unverified reference)"
            if ref_blocked(c)
            else ("  (withdrawn by ruling)" if withdrawn(c) else "")
        )
        print(f"{r['id']:<10} {'PASS' if r['passed'] else 'FAIL'}  rc={r['returncode']}{note}")
        if not r["passed"]:
            print("    " + r["tail"].replace("\n", "\n    "))
    ok = all(r["passed"] or excused(by_id[r["id"]]) for r in results) and deps_green(d, ph)
    if not deps_green(d, ph):
        print("dependencies not green")
    print(f"GATE {pid} {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


def cmd_verdict(pid: str, verdict: str, note: str) -> None:
    if verdict not in {"PASS", "FAIL"}:
        sys.exit("verdict must be PASS or FAIL")
    ART.mkdir(parents=True, exist_ok=True)
    rec = {"phase": pid, "verdict": verdict, "note": note, "sha": head(), "time": dt.datetime.now(dt.UTC).isoformat()}
    (ART / f"{pid}.verifier.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec))


def cmd_mark(pid: str) -> None:
    d = load()
    ph = phase(d, pid)
    res_p, ver_p = ART / f"{pid}.json", ART / f"{pid}.verifier.json"
    if not res_p.exists() or not ver_p.exists():
        sys.exit("missing check results or verifier verdict")
    res, ver = json.loads(res_p.read_text()), json.loads(ver_p.read_text())
    if ver["verdict"] != "PASS":
        sys.exit("verifier verdict is not PASS")
    for c in cpu(ph):
        if c.get("blocked") and not excused(c):
            sys.exit(f"{c['id']} is blocked for a non-reference reason")
        if withdrawn(c) and c["id"] not in (ROOT / "BLOCKERS.md").read_text():
            sys.exit(f"{c['id']} has no BLOCKERS.md entry")
        if ref_blocked(c):
            if not unverified_keys(c):
                sys.exit(f"{c['id']}: its reference keys are VERIFIED; --unblock it and rerun --check")
            if c["id"] not in (ROOT / "BLOCKERS.md").read_text():
                sys.exit(f"{c['id']} has no BLOCKERS.md entry")
    blocked = {c["id"] for c in cpu(ph) if excused(c)}
    if not all(r["passed"] for r in res["results"] if r["id"] not in blocked):
        sys.exit("check results contain failures")
    if not deps_green(d, ph):
        sys.exit("dependencies not green")
    by_id = {r["id"]: r for r in res["results"]}
    for c in cpu(ph):
        if c["id"] not in by_id:
            sys.exit(f"{c['id']} missing from check results")
        if c["id"] in blocked:
            c["passes"], c["evidence"] = False, None
            continue
        c["passes"], c["evidence"] = True, {"sha": res["sha"], "tail": by_id[c["id"]]["tail"]}
    ph["status"] = "passed_with_blocks" if blocked else "passed"
    save(d)
    print(f"phase {pid} marked {ph['status']}; commit phase_gates.json and tag gate-{pid}")


def cmd_block(pid: str, cid: str, reason: str, kind: str = "other") -> None:
    """Block a criterion. kind "reference": blocked solely because its reference keys are UNVERIFIED."""
    if kind not in {"reference", "other"}:
        sys.exit("block kind must be reference or other")
    if cid not in (ROOT / "BLOCKERS.md").read_text():
        sys.exit(f"add a BLOCKERS.md entry for {cid} first")
    d = load()
    for c in phase(d, pid)["criteria"]:
        if c["id"] == cid:
            if kind == "reference" and not unverified_keys(c):
                sys.exit(f"{cid}: kind reference needs an UNVERIFIED reference key")
            c["blocked"], c["block_reason"], c["block_kind"] = True, reason, kind
            save(d)
            print(f"{cid} blocked ({kind}): {reason}")
            return
    sys.exit(f"unknown criterion {cid}")


def cmd_unblock(pid: str, cid: str) -> None:
    """Lift a block (e.g. after its reference keys became VERIFIED); the criterion must then pass --check."""
    d = load()
    for c in phase(d, pid)["criteria"]:
        if c["id"] == cid:
            if not c.get("blocked"):
                sys.exit(f"{cid} is not blocked")
            c["blocked"], c["block_reason"] = False, None
            c.pop("block_kind", None)
            save(d)
            print(f"{cid} unblocked")
            return
    sys.exit(f"unknown criterion {cid}")


def cmd_withdraw(pid: str, cid: str, reason: str) -> None:
    """Withdraw a criterion from its gate by human ruling (human-authorized 2026-12-01, docs/decisions/gates.md).

    The criterion stays in phase_gates.json with passes False, its reason and block_kind "withdrawn"; it needs a
    BLOCKERS.md entry and a reason that cites the ruling or amendment.
    """
    if not reason:
        sys.exit("--withdraw needs --reason citing the human ruling or amendment")
    if cid not in (ROOT / "BLOCKERS.md").read_text():
        sys.exit(f"add a BLOCKERS.md entry for {cid} first")
    d = load()
    for c in phase(d, pid)["criteria"]:
        if c["id"] == cid:
            c["blocked"], c["block_reason"], c["block_kind"] = True, reason, "withdrawn"
            save(d)
            print(f"{cid} withdrawn: {reason}")
            return
    sys.exit(f"unknown criterion {cid}")


def cmd_add_key(pid: str, cid: str, key: str) -> None:
    """Append a reference key to a criterion (human-authorized 2026-11-25, docs/decisions/gates.md)."""
    d = load()
    for c in phase(d, pid)["criteria"]:
        if c["id"] == cid:
            keys = c.setdefault("reference_keys", [])
            if key in keys:
                sys.exit(f"{key} already listed for {cid}")
            keys.append(key)
            save(d)
            print(f"{cid}: added reference key {key}")
            return
    sys.exit(f"unknown criterion {cid}")


def cmd_ingest(pid: str, path: str) -> None:
    """Ingest gpu/openfoam results: JSON {"sha": ..., "results": [{"id", "passed", "tail"}]} produced by scripts/vast/run_queue.sh."""
    d = load()
    res = json.loads(pathlib.Path(path).read_text())
    by_id = {r["id"]: r for r in res["results"]}
    for c in phase(d, pid)["criteria"]:
        if c.get("env", "cpu") != "cpu" and c["id"] in by_id and by_id[c["id"]]["passed"]:
            c["passes"], c["evidence"] = True, {"sha": res["sha"], "tail": by_id[c["id"]]["tail"], "env": c["env"]}
    save(d)


def cmd_all_cpu_resolved() -> None:
    d = load()
    ok = all(c["passes"] or c["blocked"] for ph in d["phases"] for c in cpu(ph))
    sys.exit(0 if ok else 1)


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--check", metavar="NN")
    g.add_argument("--verdict", nargs=2, metavar=("NN", "PASS|FAIL"))
    g.add_argument("--mark", metavar="NN")
    g.add_argument("--block", nargs=2, metavar=("NN", "CID"))
    g.add_argument("--unblock", nargs=2, metavar=("NN", "CID"))
    g.add_argument("--ingest", nargs=2, metavar=("NN", "RESULTS_JSON"))
    g.add_argument("--add-key", nargs=3, metavar=("NN", "CID", "KEY"))
    g.add_argument("--withdraw", nargs=2, metavar=("NN", "CID"))
    g.add_argument("--all-cpu-resolved", action="store_true")
    p.add_argument("--note", default="")
    p.add_argument("--reason", default="")
    p.add_argument("--kind", default="other", choices=["reference", "other"])
    a = p.parse_args()
    if a.init:
        cmd_init()
    elif a.status:
        cmd_status()
    elif a.check:
        cmd_check(a.check)
    elif a.verdict:
        cmd_verdict(a.verdict[0], a.verdict[1], a.note)
    elif a.mark:
        cmd_mark(a.mark)
    elif a.block:
        cmd_block(a.block[0], a.block[1], a.reason, a.kind)
    elif a.unblock:
        cmd_unblock(*a.unblock)
    elif a.ingest:
        cmd_ingest(*a.ingest)
    elif a.add_key:
        cmd_add_key(*a.add_key)
    elif a.withdraw:
        cmd_withdraw(a.withdraw[0], a.withdraw[1], a.reason)
    elif a.all_cpu_resolved:
        cmd_all_cpu_resolved()


if __name__ == "__main__":
    main()
