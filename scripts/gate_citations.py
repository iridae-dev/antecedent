#!/usr/bin/env python3
"""Every cited test exists, is compiled and is not ignored.

The citations come from the one support model:

  matrix cells       evidence_test/evidence_assertion of assurance/support/support_cells.toml, and
                     each cell's checked_execution citations
  graphless rows     known_truth_test and retained_route_test (scripts/generate_graphless_support.py)
  capabilities       every fixture, input exception and closed-route refusal a capability record
                     cites (scripts/check_capability_records.py --emit-evidence)
  transport stages   [[fixture_evidence]], route and conformance citations of
                     assurance/support/transport_stages.toml
  GCM conformance    [[conformance]] rows of assurance/verification/gcm_conformance.toml (static
                     mode; the engineering lane runs them)

Two modes, the same citations:

  static      (default) source reading, no build: each citation names an existing test function
              in a file compiled into its registered cargo target (or a collected pytest node), not
              ignored; a verification truth or parity fixture may be an isolated (ignored) test.
  cargo-list  every citation is listed by `cargo test -- --list` and not by `--list --ignored`
              (builds test binaries, runs nothing). The matrix is split in eight shards; the
              graphless, transport and capability citations ride with shard 0.

    python3 scripts/gate_citations.py                                # static
    python3 scripts/gate_citations.py --cargo-list                   # every shard
    python3 scripts/gate_citations.py --cargo-list --shard 3/8       # one shard
    python3 scripts/gate_citations.py --cargo-list --shard 3/8 --release-receipts DIR

With --release-receipts, a citation counts as listed when the candidate's verification lane
recorded it current (DIR/current.json, the current verification records), when the engineering lane passed it (DIR/rust-*.xml), or when an engineering
binary lists it (DIR/binaries-*.json); the capability citations are those the static support
check resolved (DIR/capabilities.toml). Executing the tests stays with the evidence lanes.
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


import inspect  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import _repo  # noqa: E402
import route_behaviour  # noqa: E402
from _repo import REPO_ROOT as ROOT  # noqa: E402
from test_evidence import registered_rust_assertions, static_python_test  # noqa: E402

TRANSPORT = "assurance/support/transport_stages.toml"
GCM_CONFORMANCE = "assurance/verification/gcm_conformance.toml"
CELLS = "assurance/support/support_cells.toml"
VERIFICATION_ROLES = (".truth", ".parity")
SHARDS = 8


# --------------------------------------------------------------------------- static resolution
def resolve_rows(root: Path, rows: list[dict], group: str, *, verification_roles: bool = False) -> list[str]:
    """Problems of one group of cited rows, resolved by source reading.

    A row is `{id, evidence_test, evidence_assertion}`. Python citations must be collectable
    pytest functions under python/; Rust citations must be one runnable test in a file of the
    cargo target its test registry row (or crate manifest) names. With `verification_roles`, a
    row whose id ends in `.truth` or `.parity` may cite an isolated (ignored) test."""
    found: list[str] = []
    if not rows:
        return [f"{group}: no cited rows"]
    started = time.monotonic()
    python_nodes: set[str] = set()
    rust_cited: list[tuple[str, str, list[str]]] = []
    for row in rows:
        cid = row.get("id") or row.get("route") or "<no id>"
        if row.get("status") == "closed" and not row.get("evidence_test"):
            continue
        test_rel = row.get("evidence_test")
        assertion = row.get("evidence_assertion")
        if not test_rel or not assertion:
            found.append(f"{cid}: no evidence_test/evidence_assertion; every open {group} row must cite a test")
            continue
        if row.get("composition_filter") is not None:
            found.append(f"{cid}: composition_filter is not supported; cite each test as its own row")
            continue
        if test_rel.endswith(".py"):
            if not test_rel.startswith("python/"):
                found.append(f"{cid}: Python evidence {test_rel} is not under python/")
                continue
            problems = static_python_test(root / test_rel, assertion)
            if problems:
                found.append(f"{cid}: {'; '.join(problems)}")
                continue
            python_nodes.add(f"{test_rel}::{assertion}")
            continue
        if not re.fullmatch(r"crates/([^/]+)/(tests|src)/(.+)\.rs", test_rel):
            found.append(f"{cid}: evidence_test {test_rel} is not a known layout")
            continue
        rust_cited.append((test_rel, assertion, [cid]))

    # Resolve every Rust citation to its exact libtest identity; attribute a problem to its row.
    exact: set[tuple[str, str, str]] = set()
    if rust_cited:
        isolated = frozenset(
            (test, assertion) for test, assertion, labels in rust_cited
            if verification_roles and all(label.endswith(VERIFICATION_ROLES) for label in labels)
        )
        try:
            resolved = registered_rust_assertions([(t, a) for t, a, _ in rust_cited], root, isolated=isolated)
        except ValueError:
            resolved = []
            for t, a, labels in rust_cited:
                try:
                    resolved += registered_rust_assertions([(t, a)], root, isolated=isolated)
                except ValueError as problem:
                    found.append(f"{', '.join(labels)}: {problem}")
        exact = {(r["crate"], r["cargo_target"], r["libtest_name"]) for r in resolved}
    print(
        f"{group}: resolved {len(rows)} rows into {len(exact)} exact Rust tests and "
        f"{len(python_nodes)} Python nodes in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return [f"{group}: {problem}" for problem in found]


def matrix_rows(root: Path = ROOT) -> list[dict]:
    from gate_support import cell_ident

    return [
        {"id": f"cell {cell_ident(cell)}", "evidence_test": cell["evidence_test"],
         "evidence_assertion": cell["evidence_assertion"]}
        for cell in _repo.load_toml(root / CELLS).get("cell", [])
        if cell.get("evidence_test") and cell.get("evidence_assertion")
    ]


def checked_execution_rows(root: Path = ROOT) -> list[dict]:
    from gate_support import cell_ident

    return [
        {"id": f"cell {cell_ident(cell)} checked_execution[{entry.get('estimator')}]",
         "evidence_test": entry.get("test"), "evidence_assertion": entry.get("assertion")}
        for cell in _repo.load_toml(root / CELLS).get("cell", [])
        for entry in cell.get("checked_execution") or []
        if isinstance(entry, dict)
    ]


def checked_execution_citation_problems(root: Path = ROOT) -> list[str] | None:
    """The per-cell checked-execution citations through their owning gate, or None when that
    gate does not offer `citation_problems(root)`."""
    import gate_checked_execution

    resolve = getattr(gate_checked_execution, "citation_problems", None)
    if resolve is None:
        return None
    parameters = [p for p in inspect.signature(resolve).parameters.values() if p.default is p.empty]
    if len(parameters) != 1:
        return None
    return list(resolve(root))


def graphless_rows(root: Path = ROOT) -> tuple[list[dict], list[str]]:
    """The graphless citations, and the ones that are calibration simulations: those are
    excluded from the software lane, so they cannot be cited as executing evidence."""
    import test_evidence
    from gate_support import graphless_cited

    excluded = (
        set()
        if os.environ.get("ANTECEDENT_RUN_CALIBRATION_SIMULATIONS") == "1"
        else {(r["evidence_test"], r["evidence_assertion"]) for r in test_evidence.registered_calibration_simulations(root)}
    )
    rows, problems = [], []
    for path, function in graphless_cited():
        relative = path.relative_to(root).as_posix()
        if (relative, function) in excluded:
            problems.append(f"graphless: {relative}::{function}: calibration simulation is excluded from the software lane")
            continue
        rows.append({"id": f"graphless {relative}::{function}", "evidence_test": relative, "evidence_assertion": function})
    return rows, problems


def transport_rows(root: Path = ROOT, registry: Path | None = None) -> dict[str, list[dict]]:
    path = registry or root / TRANSPORT
    stages = _repo.load_toml(path)
    routes = route_behaviour.load_stage_routes(root, path)
    # A record-owned route that cites no test of its own is evidenced by its record's executed
    # fixtures, which the capability citations cover.
    owned = {
        r["route"]
        for entry in (route_behaviour.load(root / route_behaviour.GENERATED) or {}).values()
        for r in entry["routes"]
    }
    routes = [r for r in routes if not (r.get("route") in owned and not r.get("evidence_test"))]
    conformance = [
        {"id": f"{r['route']}.conformance", "evidence_test": r["conformance_test"],
         "evidence_assertion": r.get("conformance_assertion")}
        for r in routes if r.get("conformance_test")
    ]
    return {
        "transport fixture families": stages.get("fixture_evidence", []),
        "transport stage routes": routes,
        **({"transport conformance": conformance} if conformance else {}),
    }


def start_capability_rows(destination: Path) -> subprocess.Popen:
    """Emit the capability citations with the capability record checker (static resolution)."""
    return subprocess.Popen(
        [sys.executable, str(ROOT / "scripts" / "check_capability_records.py"),
         "--static-evidence", "--emit-evidence", str(destination)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )


def capability_rows(proc: subprocess.Popen, destination: Path) -> tuple[list[dict], list[str]]:
    output, _ = proc.communicate()
    if not destination.is_file() or not destination.stat().st_size:
        tail = [line for line in output.splitlines() if line.strip()][-5:]
        return [], ["capabilities: check_capability_records.py emitted no citations: " + " | ".join(tail)]
    # The record contract itself is the support check's; here only the citations count.
    return _repo.load_toml(destination).get("fixture_evidence", []), []


def static_problems(root: Path = ROOT) -> list[str]:
    with tempfile.TemporaryDirectory() as scratch:
        emitted = Path(scratch) / "capabilities.toml"
        checker = start_capability_rows(emitted)
        found = resolve_rows(root, matrix_rows(root), "support matrix")
        checked = checked_execution_citation_problems(root)
        if checked is None:
            print("checked execution: gate_checked_execution.citation_problems(root) is not available; "
                  "resolving the cited tests here", flush=True)
            found += resolve_rows(root, checked_execution_rows(root), "checked execution")
        else:
            found += [f"checked execution: {p}" for p in checked]
        rows, excluded = graphless_rows(root)
        found += excluded + resolve_rows(root, rows, "graphless")
        for group, group_rows in transport_rows(root).items():
            found += resolve_rows(root, group_rows, group)
        found += resolve_rows(root, _repo.load_toml(root / GCM_CONFORMANCE).get("conformance", []), "GCM conformance")
        rows, problems = capability_rows(checker, emitted)
        found += problems + (resolve_rows(root, rows, "capabilities", verification_roles=True) if rows else [])
    return found


# --------------------------------------------------------------------------- cargo listing
def cargo_list_problems(shard: str, receipts: Path | None) -> list[str]:
    """Every cited test resolves to a compiled, non-ignored test (builds test binaries to list
    them; runs nothing)."""
    import gate_support
    import test_evidence

    found = []
    whole = shard in ("all", "0")  # the graphless, transport and capability citations ride with shard 0
    capabilities: list[tuple[Path, str]] = []
    verification: set[tuple[Path, str]] = set()
    if receipts is not None:
        test_evidence.release_passes = test_evidence.ReleasePasses(receipts)
        test_evidence.release_passes.collect_python()
    if whole:
        if receipts is not None:
            rows = _repo.load_toml(receipts / "capabilities.toml")["fixture_evidence"]
        else:
            with tempfile.TemporaryDirectory() as scratch:
                emitted = Path(scratch) / "capabilities.toml"
                rows, problems = capability_rows(start_capability_rows(emitted), emitted)
                found += problems
        capabilities = sorted({(ROOT / row["evidence_test"], row["evidence_assertion"]) for row in rows})
        verification = {(ROOT / row["evidence_test"], row["evidence_assertion"])
                      for row in rows if row["id"].endswith(VERIFICATION_ROLES)}
        cited = gate_support.graphless_cited()
        test_evidence.prefetch_rust_listings(cited)
        print(f"== resolving {len(cited)} graphless evidence citation(s) via cargo test -- --list", flush=True)
        excluded = (
            set()
            if os.environ.get("ANTECEDENT_RUN_CALIBRATION_SIMULATIONS") == "1"
            else {(r["evidence_test"], r["evidence_assertion"]) for r in test_evidence.registered_calibration_simulations()}
        )
        found += gate_support.graphless_cited_problems(cited, excluded)
    matrix, summary = gate_support.matrix_problems(shard, resolve=True)
    found += [f"support matrix: {p}" for p in matrix]
    if whole:
        found += [f"transport stages: {p}" for p in gate_support.transport_problems(resolve=True)]
    test_evidence.prefetch_rust_listings(capabilities)
    for path, name in capabilities:
        problems = (test_evidence.resolve_rust_test(path, name, scientific=(path, name) in verification)[1]
                    if path.suffix == ".rs" else test_evidence.resolve_python_test(path, name))
        found.extend(f"capability {path.relative_to(ROOT)}::{name}: {problem}" for problem in problems)
    if test_evidence.release_passes:
        for lane, used in test_evidence.release_passes.used.items():
            print(f"{len(used)} distinct citations resolved from {lane}")
    if not found:
        print(f"cited support evidence: ok ({summary})")
    return found


def parse_shard(text: str) -> str:
    index, _, total = text.partition("/")
    if total != str(SHARDS) or not index.isdigit() or not 0 <= int(index) < SHARDS:
        raise SystemExit(f"--shard takes N/{SHARDS} with N in 0..{SHARDS - 1}, not {text!r}")
    return index


def main(argv: list[str]) -> int:
    def value(flag: str) -> str | None:
        if flag not in argv:
            return None
        at = argv.index(flag)
        if at + 1 >= len(argv):
            raise SystemExit(f"{flag} needs a value")
        return argv[at + 1]

    known = {"--cargo-list", "--shard", "--release-receipts", value("--shard"), value("--release-receipts")}
    unknown = [arg for arg in argv if arg not in known]
    if unknown:
        raise SystemExit(f"usage: gate_citations.py [--cargo-list [--shard N/{SHARDS}] [--release-receipts DIR]]; "
                         f"unrecognised {unknown}")
    if "--cargo-list" in argv:
        shard = parse_shard(value("--shard")) if "--shard" in argv else "all"
        receipts = value("--release-receipts")
        found = cargo_list_problems(shard, Path(receipts) if receipts else None)
    else:
        if "--shard" in argv or "--release-receipts" in argv:
            raise SystemExit("--shard and --release-receipts apply to --cargo-list")
        found = static_problems()
    for problem in found:
        print(f"FAIL: {problem}", file=sys.stderr)
    if not found:
        print("gate_citations: ok")
    return 1 if found else 0


if __name__ == "__main__":
    from _source_cache import verified_source_snapshot

    with verified_source_snapshot():
        result = main(sys.argv[1:])
    sys.exit(result)
