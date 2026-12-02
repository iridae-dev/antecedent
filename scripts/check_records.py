#!/usr/bin/env python3
"""Currency of the verification and measurement records. Executes nothing.

    python3 scripts/check_records.py [--write-current PATH]

Fails when:
  * a verification record is flagged, names no exact test, or stored evidence is unreachable;
  * a measurement record is malformed or owed (`measurement_status.cmd_check`, without the
    generated-file comparison);
  * a unit or product that owes verification or measurement evidence has no runnable earning
    definition (`earning_plan.check_definitions`).

`--write-current PATH` writes the current verification assertions as JSON
`[[evidence_test, evidence_assertion], ...]` when every verification record is current.
Records are earned on a development machine; this check only requires them to be current.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import argparse
import importlib
import json
import sys
from pathlib import Path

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
    print("evidence records: current" if not status else "evidence records: not current")
    return status


if __name__ == "__main__":
    sys.exit(main())
