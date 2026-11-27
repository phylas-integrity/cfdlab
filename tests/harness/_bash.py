"""Locate the bash that runs the Claude Code hooks (Git Bash on Windows, never the WSL launcher)."""

import os
import pathlib
import shutil
import sys


def find_bash() -> str:
    """Return the bash executable: $CFDLAB_BASH, else Git Bash on Windows, else bash on PATH."""
    if os.environ.get("CFDLAB_BASH"):
        return os.environ["CFDLAB_BASH"]
    if sys.platform == "win32":
        # Never the WSL launcher in System32 or the WindowsApps alias: Git Bash runs the hooks.
        for d in os.environ.get("PATH", "").split(os.pathsep):
            cand = pathlib.Path(d) / "bash.exe"
            low = str(cand).lower()
            if cand.is_file() and "system32" not in low and "windowsapps" not in low:
                return str(cand)
        for cand in (r"C:\Program Files\Git\usr\bin\bash.exe", r"C:\Program Files\Git\bin\bash.exe"):
            if pathlib.Path(cand).is_file():
                return cand
        raise RuntimeError("Git Bash not found; set CFDLAB_BASH")
    found = shutil.which("bash")
    if not found:
        raise RuntimeError("bash not found; set CFDLAB_BASH")
    return found
