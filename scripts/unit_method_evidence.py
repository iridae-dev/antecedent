#!/usr/bin/env python3
"""Check that the tests a support unit's claim names execute that unit's method.

A matrix cell names its evidence test and its checked executions; a graphless row names its
known-truth test, its independent check and its retained-route test. Capability records name
their fixtures by role and are checked by scripts/check_capability_records.py. For the cells and
rows, every named test must be concrete:

  fixtures   path[::test] tokens. Each path exists, a registered Cargo target, python test,
             gate script or evidence record runs it, and a named test is a real test function.
             At least one fixture file mentions the method it accepts (an estimator id, the
             query, or the row's family, design or method) so a test cannot be borrowed from
             an unrelated method.
  consumer   optional path[::symbol] tokens. Each path exists and mentions its symbol, and at
             least one is a non-test source: the code that reads the artifact.

A placeholder (`unlisted`, `none` or an empty value) fails.

    python3 scripts/unit_method_evidence.py

Library use: `findings(Evidence(ROOT), claim_units(ROOT))`.
"""

from __future__ import annotations

import re
import sys
import tomllib
from collections.abc import Iterable
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from method_evidence import TOKEN, UNLISTED, Evidence, fixture_problem
from test_evidence import rust_test_declaration_problems, static_python_test

CELLS = "assurance/support/support_cells.toml"
GRAPHLESS = "assurance/support/support_graphless.toml"
ROUTES = "assurance/support/supported_routes.toml"
WORD = re.compile(r"[A-Za-z][A-Za-z0-9_.]{4,}")


def _anchors(*values: object) -> set[str]:
    """Method names a test of the unit may mention: each id, its long parts, and a query's snake case."""
    found: set[str] = set()
    for value in values:
        for item in value if isinstance(value, list) else [value]:
            for word in WORD.findall(str(item or "")):
                if word in UNLISTED:
                    continue
                found.add(word)
                found |= {part for part in re.split(r"[._]", word) if len(part) > 5}
                found.add(re.sub(r"(?<!^)(?=[A-Z])", "_", word).lower())
    return found


def fixture_findings(ev: Evidence, token: str) -> list[str]:
    """A named test exists and is run; a scientific test may be ignored, since its records earn it."""
    if not TOKEN.match(token):
        return [f"fixture {token!r} is not a path[::test] token"]
    path, name = ev.split(token)
    if problem := fixture_problem(ev.repo, token):
        return [problem]
    if name and path.endswith(".rs") and rust_test_declaration_problems(ev.root / path, name, allow_ignored=True):
        return [f"fixture {path}::{name} is not a test function"]
    if name and path.endswith(".py") and static_python_test(ev.root / path, name):
        return [f"fixture {path}::{name} is not a test function"]
    return []


def claim_units(root: Path = ROOT) -> list[dict]:
    """The matrix cells and graphless rows with the tests their claims name."""

    def load(rel: str) -> dict:
        return tomllib.loads((root / rel).read_text(encoding="utf-8"))

    identifiers = {r["coordinate"]: r.get("identifier") for r in load(ROUTES).get("route", [])}
    units: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for cell in load(CELLS).get("cell", []):
        fixtures = [f"{cell.get('evidence_test', '')}::{cell.get('evidence_assertion', '')}"]
        fixtures += [
            f"{c['test']}::{c['assertion']}" if c.get("assertion") else c["test"]
            for c in cell.get("checked_execution", [])
        ]
        ident = ":".join(str(cell[k]) for k in ("query", "graph_class", "structure", "inference", "validation"))
        anchors = _anchors(cell.get("estimators", []), cell.get("query"), identifiers.get(ident))
        key = (*fixtures, *sorted(anchors))
        if key in seen:  # cells sharing their tests and method are checked once
            continue
        seen.add(key)
        units.append({"id": f"matrix:{ident}", "fixtures": fixtures, "anchors": anchors})
    for row in load(GRAPHLESS).get("support", []):
        fixtures = [row.get(k) for k in ("known_truth_test", "independent_check", "retained_route_test")]
        units.append({
            "id": f"graphless:{row['family']}:{row['design']}:{row['method']}:{row['inference_claim']}",
            "fixtures": [f for f in fixtures if f],
            "anchors": _anchors(row.get("estimators", []), row["family"], row["design"], row["method"]),
        })
    return units


def unit_findings(ev: Evidence, unit: dict) -> list[str]:
    uid = unit["id"]
    out: list[str] = []
    fixtures = ev.tokens(unit.get("fixtures", []))
    if not fixtures or any(f in UNLISTED or f.endswith("::") for f in fixtures):
        out.append(f"{uid}: no concrete test is named")
    for token in fixtures:
        if token not in UNLISTED and not token.endswith("::"):
            out.extend(f"{uid}: {p}" for p in fixture_findings(ev, token))
    if "consumer" in unit:
        consumers = ev.tokens(unit["consumer"])
        if not consumers or any(c in UNLISTED for c in consumers):
            out.append(f"{uid}: no artifact consumer is named")
        for token in consumers:
            if token not in UNLISTED:
                out.extend(f"{uid}: {p}" for p in ev.consumer_findings(token))
        if consumers and all(ev.is_test_path(ev.split(t)[0]) for t in consumers if t not in UNLISTED):
            out.append(f"{uid}: every consumer is a test; name the source that reads the artifact")
    anchors = set(unit.get("anchors", ()))
    sources = {ev.split(t)[0] for t in fixtures if ev.split(t)[0].endswith((".rs", ".py"))}
    if sources and anchors and not any(ev.mentions(s, anchors) for s in sources):
        out.append(f"{uid}: no named test file mentions the method it accepts (looked for {sorted(anchors)[:4]})")
    return out


def findings(ev: Evidence, units: Iterable[dict]) -> list[str]:
    out: list[str] = []
    for unit in units:
        out.extend(unit_findings(ev, unit))
    return out


def main() -> int:
    units = claim_units(ROOT)
    out = findings(Evidence(ROOT), units)
    for line in out:
        print(f"FAIL: {line}")
    print(f"unit method evidence: {len(units)} units checked, {len(out)} finding(s)")
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main())
