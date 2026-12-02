#!/usr/bin/env python3
"""CLI regressions: the decision-exit report reads the one verification registry."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from _repo import REPO_ROOT as ROOT


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts/decision_exit_report.py"), *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    retained = run("--list-tests")
    selected = run("--capability", "assurance/support/capability_records.toml", "--list-tests")
    assert retained.returncode == selected.returncode == 0, retained.stderr + selected.stderr
    assert retained.stdout == selected.stdout
    unknown = run("--capability", "assurance/support/capability_records.toml", "--unrecognized")
    assert unknown.returncode == 2 and "unrecognized arguments" in unknown.stderr
    missing = run("--capability")
    assert missing.returncode == 2 and "expected one argument" in missing.stderr
    with tempfile.TemporaryDirectory() as temporary:
        alternate = Path(temporary) / "different.toml"
        alternate.write_text(
            (ROOT / "assurance/support/capability_records.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
            newline="\n",
        )
        refused = run("--capability", str(alternate))
        assert refused.returncode == 2 and "assurance/support/capability_records.toml" in refused.stderr
    checked = run("--self-test")
    assert checked.returncode == 0, checked.stderr
    assert "decision_exit_report self-test: ok" in checked.stdout
    print("decision_exit_report CLI self-test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
