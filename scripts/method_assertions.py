"""Exact lower-layer scientific propositions, scoped to their own reviewed source."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import re
from collections import defaultdict
from pathlib import Path

from _repo import load_toml
from _source_cache import source_cache
from evidence_audit import claim_rows
from evidence_fingerprint import locate
from evidence_kinds import (
    KNOWN_TRUTH_KINDS,
    fixture_kind_problems,
    inline_reference_problems,
    load_fixture,
)
from provenance_links import method_review_problems, non_algorithm_review_problems
from test_evidence import rust_items, static_rust_test

PUBLIC_CLAIMS = {
    "assurance/support/support_cells.toml",
    "assurance/support/support_graphless.toml",
    "assurance/support/capability_records.toml",
    "assurance/support/supported_routes.toml",
}


@source_cache
def exact_selector(root: Path, source: str, name: str) -> str | None:
    """Resolve a unique executing Rust assertion below the public facade."""
    path = root / source
    if not source.startswith("crates/") or source.startswith("crates/antecedent/"):
        return None
    if (path.suffix != ".rs" or not path.resolve().is_relative_to(root.resolve())
            or not path.is_file() or static_rust_test(path, name, features=True).problems):
        return None
    try:
        return locate(root, {"evidence_test": source, "evidence_assertion": name})["selector"]
    except (OSError, ValueError, KeyError):
        return None


def fixture_names_assertion(root: Path, row: dict) -> bool:
    """Require an exact source declaration or a reachable load of the named fixture."""
    source, name = row["evidence_test"], row["evidence_assertion"]
    fixture = row["known_truth_fixture"]
    path = root / fixture
    fixture_path = (path / "expected.json" if path.is_dir() else path).resolve()
    doc = load_fixture(root, fixture_path)
    oracle = doc.get("oracle", {})
    if oracle.get("executing_assertion") == f"{source}::{name}":
        return True
    for item in oracle.get("reference_review", {}).get("artifacts", []):
        functions = [item_name for item_name in item.get("items", []) if item_name.startswith("fn ")]
        if (item.get("role") == "assertion_source" and item.get("path") == source
                and functions == [f"fn {name}"]):
            return True
    source_path = root / source
    masked, declarations = rust_items(source_path)
    code_items = defaultdict(list)
    constants = set()
    for item in declarations:
        if item.kind in ("fn", "const"):
            code_items[item.name].append(item)
        if item.kind == "const":
            constants.add(item.name)
    visited = set()
    reachable = {}
    todo = [name]
    while todo:
        function = todo.pop()
        if function in visited:
            continue
        visited.add(function)
        matches = code_items[function]
        if len(matches) != 1:
            continue
        body = slice(*matches[0].body)
        reachable[function] = masked.code[body]
        tokens = masked.skeleton[body]
        todo.extend(re.findall(r"(?<![:.])\b([A-Za-z_]\w*)\s*\(", tokens))
        todo.extend(constants.intersection(re.findall(r"(?<![:.])\b[A-Z_][A-Z_0-9]*\b", tokens)))

    stem = fixture.removesuffix("/expected.json").removesuffix(".json")
    crate_dir = root / Path(source).parts[0] / Path(source).parts[1]
    for body in reachable.values():
        paths = re.findall(
            r'(?:include_(?:str|bytes)!|read_to_string|load_expected_json)\s*\(\s*'
            r'"([^"\n]*assurance/verification/conformance/[^"\n]+)"',
            body,
        )
        for bound in re.finditer(
            r'\blet\s+(\w+)\s*=\s*[^;]+?\.join\(\s*"([^"\n]*assurance/verification/conformance/[^"\n]+)"\s*\);',
            body,
        ):
            if re.search(r'\b(?:read_to_string|load_expected_json)\s*\(\s*&?\s*'
                         + re.escape(bound[1]) + r'\b', body[bound.end():]):
                paths.append(bound[2])
        for rel in paths:
            for base in (root, source_path.parent, crate_dir):
                candidate = (base / rel).resolve()
                if candidate == fixture_path or candidate / "expected.json" == fixture_path:
                    return True
    directory, _, leaf = stem.rpartition("/")
    if stem.startswith("assurance/verification/conformance/"):
        resolver = (
            r'\bconformance_dir\(\s*"' + re.escape(stem.removeprefix("assurance/verification/conformance/")) + r'"\s*\)'
        )
        loaders = r'\b(?:read_to_string|load_expected_json)\s*\('
        for caller, body in reachable.items():
            if re.search(loaders + r'\s*&?\s*' + resolver, body):
                return True
            if not re.search(resolver, body):
                continue
            # Most conformance tests isolate fixture_dir() and pass it to
            # load_expected_json or a file read within the exact test call graph.
            call = r'\b' + re.escape(caller) + r'\s*\(\s*\)'
            binding = re.search(r'\blet\s+([A-Za-z_]\w*)\s*=\s*' + resolver, body)
            if binding and re.search(loaders + r'\s*&?\s*' + re.escape(binding[1]) + r'\b', body):
                return True
            if any(re.search(loaders + r'\s*&?\s*' + call, child)
                   for child in reachable.values()):
                return True
    for caller, body in reachable.items():
        for helper, rel in re.findall(
            r'\b([A-Za-z_]\w*)\(\s*"([^"\n]+)"\s*\)', body,
        ):
            if rel != leaf or helper == caller or helper not in reachable:
                continue
            for base in re.findall(
                r'\.join\("([^"\n]+)"\)\s*\.join\([A-Za-z_]+\)\s*\.join\("expected\.json"\)',
                reachable[helper],
            ):
                if (crate_dir / base).resolve() == (root / directory).resolve():
                    return True
    return False


def owners(root: Path, selectors: set[str]) -> dict[str, dict]:
    """Resolve selected checks to explicit lower-layer propositions.

    A named parity proposition with its own independent reference or a digest-bound
    assertion in a formal source review can own a test. This grants no ownership to
    facade routes sharing its algorithm.
    """
    selected_names = {name.rsplit("::", 1)[-1] for name in selectors}
    found: dict[str, dict] = {}

    def add(scope: str, registry: str, source: str, assertion: str, description: str) -> None:
        selector = exact_selector(root, source, assertion)
        if selector not in selectors:
            return
        entry = found.setdefault(scope, {"id": scope, "source": registry, "claim": description,
                                         "assertions": {}})
        entry["assertions"][selector] = {"evidence_test": source, "evidence_assertion": assertion}

    for path in sorted((root / "assurance/verification/provenance").glob("*.toml")):
        record = load_toml(path)
        method = record.get("method_review")
        review = method or record.get("non_algorithm_review")
        if not isinstance(review, dict) or (method is None and review.get("kind") == "unsupported_variant"):
            continue
        artifacts = review.get("artifacts")
        if not isinstance(artifacts, list):
            continue
        named = [
            (artifact["path"], item.removeprefix("fn "))
            for artifact in artifacts
            if isinstance(artifact, dict) and artifact.get("role") == "assertion"
            and isinstance(artifact.get("path"), str) and isinstance(artifact.get("items"), list)
            for item in artifact.get("items", [])
            if isinstance(item, str) and item.startswith("fn ") and item.removeprefix("fn ") in selected_names
        ]
        bound_paths = {item.get("path") for item in artifacts if isinstance(item, dict)}
        for test in record.get("test_sources", []):
            if not isinstance(test, str):
                continue
            exact = re.match(r"^(crates/[^:]+\.rs)::([A-Za-z_]\w*)(?:\s|$)", test)
            if exact and exact[1] in bound_paths and exact[2] in selected_names:
                named.append(exact.groups())
        named = [(source, name) for source, name in named if exact_selector(root, source, name) in selectors]
        if not named:
            continue
        problems = method_review_problems(root, record) if method else non_algorithm_review_problems(root, record)
        if problems:
            continue
        registry = path.relative_to(root).as_posix()
        for source, name in named:
            add(path.stem, registry, source, name, review.get("scope") or review["rationale"])

    closure = "assurance/verification/oracle_closure.toml"
    supplementary = {
        child["id"] for row in load_if_present(root / closure).get("method", [])
        if row.get("status") == "closed" and row.get("exit_disposition") == "validated_with_limits"
        for child in row.get("additional_evidence", []) if isinstance(child.get("id"), str)
    }
    for row in claim_rows(root):
        registry = row["registry"]
        source, name = row.get("evidence_test"), row.get("evidence_assertion")
        accepted = row.get("status") in ("done", "supported") or (
            registry == closure and (row.get("status") == "closed" or row.get("id") in supplementary))
        if (registry in PUBLIC_CLAIMS or (
                Path(registry).parent != Path("parity")
                and registry not in {
                    "assurance/support/support_cells.toml",
                    "assurance/support/capability_records.toml",
                    "assurance/verification/oracle_closure.toml",
                })
                or not row.get("id") or not source or name not in selected_names
                or not accepted
                or row.get("evidence_kind") not in KNOWN_TRUTH_KINDS
                or "scientific" not in row["roles"] or row.get("calibration_simulation")
                or row.get("evidence_activity") == "calibration_acceptance"):
            continue
        if exact_selector(root, source, name) not in selectors:
            continue
        inline = row.get("known_truth_reference")
        fixture = row.get("known_truth_fixture")
        if not (inline or fixture) or inline_reference_problems(row):
            continue
        if not inline and Path(fixture).suffix in (".rs", ".py"):
            continue
        if (fixture and Path(fixture).suffix not in (".rs", ".py")
                and (fixture_kind_problems(root, row) or not fixture_names_assertion(root, row))):
            continue
        description = inline["proposition"] if inline else (
            row.get("limitations") or f"Proposition checked against {fixture}"
        )
        add(f"{registry}::{row['id']}", registry, source, name, description)

    # Some scoped checks name a construction or a known-truth conformance clause
    # inside a larger capability. Their exact independently registered statement
    # belongs to the clause rather than the capability's public result.
    registered = {
        (row["evidence_test"], row["evidence_assertion"]): row["why"]
        for row in load_if_present(root / "assurance/verification/scientific_tests.toml").get("test", [])
        if row.get("evidence_assertion") in selected_names and row.get("why")
        and row.get("kind") in ("known_truth", "reference", "posterior", "simulation")
    }
    capabilities = "assurance/support/capability_records.toml"
    constructions = (fixture for cap in load_if_present(root / capabilities).get("record", [])
                     if cap.get("status") == "supported" for fixture in cap.get("fixtures", [])
                     if fixture.get("role") == "construction")
    gcm = "assurance/verification/gcm_conformance.toml"
    clauses = (item for item in load_if_present(root / gcm).get("conformance", [])
               if item.get("clause") == "mechanism_selection_known_truth")
    for registry, rows in ((capabilities, constructions), (gcm, clauses)):
        for row in rows:
            source, name = row.get("evidence_test"), row.get("evidence_assertion")
            if row.get("id") and (description := registered.get((source, name))):
                add(f"{registry}::{row['id']}", registry, source, name, description)
    return found


def load_if_present(path: Path) -> dict:
    return load_toml(path) if path.is_file() else {}


def by_selector(scopes: dict[str, dict]) -> dict[str, list[str]]:
    """Scientific pass selector -> all exact scopes this assertion establishes."""
    selected: dict[str, list[str]] = defaultdict(list)
    for scope, row in sorted(scopes.items()):
        for selector in row["assertions"]:
            selected[selector].append(scope)
    return dict(selected)
