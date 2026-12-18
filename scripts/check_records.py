#!/usr/bin/env python3
"""Currency of the verification and measurement records. Executes nothing.

    python3 scripts/check_records.py [--write-current PATH]

Fails when:
  * a verification record is flagged, names no exact test, or stored evidence is unreachable;
  * a measurement record is malformed or owed (`measurement_status.cmd_check`, without the
    generated-file comparison);
  * a unit reviewed in two platforms' Nix registries has two review states;
  * the verification ledger is not stored in its canonical rendering;
  * a unit or product that owes verification or measurement evidence has no runnable earning
    definition (`earning_plan.check_definitions`).

`--write-current PATH` writes the current verification assertions as JSON
`[[evidence_test, evidence_assertion], ...]` when every verification record is current.
Records are earned on a development machine; this check only requires them to be current.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import _paths  # noqa: F401
from _repo import REPO_ROOT as ROOT


def verification_ledger():
    """The verification ledger module, under its current or its earlier file name."""
    try:
        return importlib.import_module("verification_records")
    except ModuleNotFoundError:
        return importlib.import_module("verification_records")


def verification(write_current: Path | None = None) -> int:
    from evidence_fingerprint import UnresolvedInput

    records = verification_ledger()
    rows = getattr(records, "all_verification_rows", None) or records.all_verification_rows
    try:
        owed, current = records.classify(ROOT, rows(ROOT))
    except UnresolvedInput as problem:
        # An input the fingerprint cannot account for owes its record; it is never silently current.
        print(f"FAIL: a verification assertion has an undeclared input: {problem}")
        return 1
    status = records.report_status(ROOT, owed, current, check=True)
    if not status and write_current is not None:
        write_current.write_text(
            json.dumps([(row["evidence_test"], row["evidence_assertion"]) for row in current]),
            encoding="utf-8",
        )
    return status


def measurement() -> int:
    import measurement_status

    return measurement_status.cmd_check(argparse.Namespace(check_support_docs=False))


def earning_definitions() -> int:
    import earning_plan

    return earning_plan.check_definitions()


def nix_registries() -> int:
    import evidence_platforms

    problems = evidence_platforms.registry_agreement_problems(ROOT)
    for problem in problems:
        print(f"FAIL: {problem}")
    return 1 if problems else 0


def ledger_rendering(root: Path = ROOT) -> int:
    """The verification ledger is stored in the form `write_records` renders it."""
    import tempfile

    records = verification_ledger()
    path = root / records.RECORDS
    if not path.is_file():
        return 0
    stored = path.read_text(encoding="utf-8")
    if "\ncarry = [" in stored:
        print("FAIL: the verification ledger holds chain-shaped carries: run carry_spans.py migrate")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        records.write_records(scratch, records.load_records(root))
        rendered = (scratch / records.RECORDS).read_text(encoding="utf-8")
    marker = "\n[[record]]"
    if marker not in stored:
        same = marker not in rendered
    else:
        same = marker in rendered and rendered[rendered.index(marker):] == stored[stored.index(marker):]
    if not same:
        print(f"FAIL: {records.RECORDS} is not in its canonical rendering")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-current", type=Path, metavar="PATH",
                        help="write the current verification assertions when they are all current")
    args = parser.parse_args(argv)
    from _source_cache import verified_source_snapshot

    with verified_source_snapshot():
        status = verification(args.write_current)
        status |= measurement()
        status |= earning_definitions()
        status |= nix_registries()
        status |= ledger_rendering()
    print("evidence records: current" if not status else "evidence records: not current")
    return status


if __name__ == "__main__":
    sys.exit(main())
