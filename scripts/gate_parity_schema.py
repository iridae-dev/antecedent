#!/usr/bin/env python3
"""Schema gate for what remains of parity after the capability catalogs.

The pending/done inventories are retired. A ``[[capabilities]]`` table in
``contract/``, ``release/``, ``engineering/`` or ``assurance/support`` is a
stale catalog, not a support decision. Support lives in ``assurance/support``;
evidence lives in the verification and measurement records. This gate still
checks generated dictionary tables and refuses a catalog that has been put back.
"""

import re
import sys
from pathlib import Path

root = Path(".")

problems = []
for base in ("contract", "release", "engineering", "assurance/support"):
    for path in sorted(root.glob(f"{base}/*.toml")):
        if re.search(r"^\[\[capabilities\]\]", path.read_text(encoding="utf-8"), re.M):
            problems.append(
                f"{path.as_posix()}: capability inventories are retired; "
                "support is assurance/support and evidence is a verification record"
            )

import generate_dictionary_tables  # noqa: E402

problems.extend(generate_dictionary_tables.staleness())

if problems:
    print("parity manifest schema violations:")
    for problem in problems:
        print(" -", problem)
    sys.exit(1)

print("parity manifest schema: ok")
