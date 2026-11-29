"""Resolve registry citations without executing tests."""

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import route_behaviour
from _repo import load_toml
from test_evidence import registered_rust_assertions, static_python_test

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("ledger", type=Path)
parser.add_argument("table")
parser.add_argument("gate")
args = parser.parse_args()
root, ledger, table, gate = args.root.resolve(), args.ledger, args.table, args.gate
failures: list[str] = []

rows = load_toml(root / ledger).get(table, [])
if table == "routes" and ledger.name == "transport_stages.toml":
    # A record-owned route's stage, status and reason code are generated, not in the row.
    rows = route_behaviour.load_stage_routes(root, root / ledger)
    # A record-owned route that cites no test of its own is evidenced by its record's executed
    # fixtures (scripts/check_capability_records.py), as in scripts/gate_support.py.
    _owned = {
        r["route"]
        for entry in (route_behaviour.load(root / route_behaviour.GENERATED) or {}).values()
        for r in entry["routes"]
    }
    rows = [r for r in rows if not (r.get("route") in _owned and not r.get("evidence_test"))]
if not rows:
    print(f"FAIL: {ledger} has no [[{table}]] rows")
    sys.exit(1)

started = time.monotonic()
python_nodes: dict[str, list[str]] = defaultdict(list)
rust_cited: list[tuple[str, str, list[str]]] = []  # (evidence_test, assertion, labels)
for row in rows:
    cid = row.get("id") or row.get("route") or "<no id>"
    if row.get("status") == "closed" and not row.get("evidence_test"):
        continue
    test_rel = row.get("evidence_test")
    assertion = row.get("evidence_assertion")
    if not test_rel or not assertion:
        failures.append(cid)
        print(f"FAIL: {cid}: no evidence_test/evidence_assertion; every open {gate} row must cite a test")
        continue
    if row.get("composition_filter") is not None:
        failures.append(cid)
        print(f"FAIL: {cid}: composition_filter is not supported; cite each test as its own row")
        continue

    if test_rel.endswith(".py"):
        if not test_rel.startswith("python/"):
            failures.append(cid)
            print(f"FAIL: {cid}: Python evidence {test_rel} is not under python/")
            continue
        problems = static_python_test(root / test_rel, assertion)
        if problems:
            failures.append(cid)
            print(f"FAIL: {cid}: {'; '.join(problems)}")
            continue
        python_nodes[f"{test_rel.removeprefix('python/')}::{assertion}"].append(cid)
        continue

    if not re.fullmatch(r"crates/([^/]+)/(tests|src)/(.+)\.rs", test_rel):
        failures.append(cid)
        print(f"FAIL: {cid}: evidence_test {test_rel} is not a known layout")
        continue
    rust_cited.append((test_rel, assertion, [cid]))

# Resolve every Rust citation to its exact libtest identity; attribute a problem to its row.
expected: dict[tuple[str, str, str], list[str]] = defaultdict(list)
if rust_cited:
    scientific = frozenset(
        (test, assertion) for test, assertion, labels in rust_cited
        if table == "fixture_evidence"
        and all(label.endswith((".truth", ".parity")) for label in labels)
    )
    try:
        resolved = registered_rust_assertions(
            [(t, a) for t, a, _ in rust_cited], root, isolated=scientific,
        )
        by_assertion = {(r["evidence_test"], r["evidence_assertion"]): r for r in resolved}
        groups = [(t, a, labels, [by_assertion[t, a]])
                  for t, a, labels in rust_cited]
    except ValueError:
        groups = []
        for t, a, labels in rust_cited:
            try:
                groups.append((t, a, labels, registered_rust_assertions(
                    [(t, a)], root, isolated=scientific,
                )))
            except ValueError as problem:
                failures.extend(labels)
                print(f"FAIL: {', '.join(labels)}: {problem}")
    for _t, _a, labels, found in groups:
        for r in found:
            expected[(r["crate"], r["cargo_target"], r["libtest_name"])].extend(labels)

print(
    f"{gate}: resolved {len(rows)} rows into {len(expected)} exact Rust tests "
    f"and {len(python_nodes)} Python nodes in {time.monotonic() - started:.1f}s",
    flush=True,
)

if failures:
    print(f"{gate}: {len(failures)} invalid row(s): {', '.join(failures)}")
    sys.exit(1)
print(f"{gate} rows: ok ({len(rows)} rows, resolved only)")
