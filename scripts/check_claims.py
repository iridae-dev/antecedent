#!/usr/bin/env python3
"""Every reachable unit has a claim composed from the statements of the operations it runs
(ADR 0032, 0034).

A claim is not written per unit. Each operation the compiler lowers states what it computes
with `support::statement!`, beside its code; `scripts/operation_statements.py` reads the
statements and composes a unit's claim from the statements of the operations its recipe runs,
with the scope generated from the recipe and the refusal prose from the typed refusals. A
claim never decides support: support is a recipe plus a current verification pass.

    python3 scripts/check_claims.py      # exit 1 on any problem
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


import sys
from pathlib import Path

import derived_units as du
import operation_statements as ops

ROOT = du.ROOT
STATEMENTS = Path("crates/antecedent/src")


def claim_of(root: Path = ROOT) -> dict[tuple[str, str], dict]:
    """Unit -> its composed claim."""
    return ops.composition(root)[0]


def unstated(root: Path = ROOT) -> dict[tuple[str, str], tuple[str, ...]]:
    """Unit -> the operations its recipe runs that state nothing (only units that run one)."""
    return ops.composition(root)[1]


def capability_claims(root: Path = ROOT) -> dict[str, dict]:
    """Capability unit id -> its composed claim."""
    return {ident: claim for (kind, ident), claim in claim_of(root).items() if kind == "capability"}


def problems(root: Path = ROOT) -> list[str]:
    return ops.problems(root)


def main() -> int:
    found = problems()
    for problem in found:
        print(problem)
    if found:
        print(f"operation statements: {len(found)} problem(s)", file=sys.stderr)
        return 1
    print(f"operation statements: every reachable unit's claim is composed "
          f"({len(claim_of())} units, {len(ops.statements())} statements)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
