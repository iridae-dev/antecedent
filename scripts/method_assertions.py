"""Exact lower-layer scientific propositions, scoped to their own reviewed source."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from _repo import load_toml
from _source_cache import source_cache
from evidence_audit import cited_test_text, claim_rows, fixture_load_problems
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
    "parity/support_cells.toml",
    "parity/support_graphless.toml",
    "parity/capability_records.toml",
    "parity/supported_routes.toml",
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
    """Check complete fixture identities, including relative Rust include paths."""
    if not fixture_load_problems(root, row):
        return True
    source, name = row["evidence_test"], row["evidence_assertion"]
    fixture = row["known_truth_fixture"]
    path = root / fixture
    doc = load_fixture(root, path / "expected.json" if path.is_dir() else path)
    oracle = doc.get("oracle", {})
    if oracle.get("executing_assertion") == f"{source}::{name}":
        return True
    for item in oracle.get("reference_review", {}).get("artifacts", []):
        if (item.get("role") == "assertion_source" and item.get("path") == source
                and f"fn {name}" in item.get("items", [])):
            return True
    stem = fixture.removesuffix("/expected.json").removesuffix(".json")
    source_text = cited_test_text(root, source)
    if re.search(r'"(?:\.\./)+' + re.escape(stem) + r'(?:/|\.json")', source_text):
        return True
    parent, _, leaf = stem.rpartition("/")
    joined = (r'\.join\("(?:\.\./)+' + re.escape(parent)
              + r'"\)\s*\.join\([A-Za-z_]+\)\s*\.join\("expected\.json"\)')
    if re.search(joined, source_text):
        masked, declarations = rust_items(root / source)
        assertion = next(item for item in declarations if item.kind == "fn" and item.name == name)
        if re.search(r'\bfixture\(\s*"' + re.escape(leaf) + r'"\s*\)',
                     masked.code[slice(*assertion.body)]):
            return True
    if stem.startswith("conformance/"):
        relative = stem.removeprefix("conformance/")
        return re.search(r'\bconformance_dir\(\s*"' + re.escape(relative) + r'"\s*\)', source_text) is not None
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

    for path in sorted((root / "provenance").glob("*.toml")):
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

    closure = "parity/oracle_closure.toml"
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
        if (registry in PUBLIC_CLAIMS or Path(registry).parent != Path("parity")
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
        if fixture and (fixture_kind_problems(root, row) or not fixture_names_assertion(root, row)):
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
        for row in load_if_present(root / "parity/scientific_tests.toml").get("test", [])
        if row.get("evidence_assertion") in selected_names and row.get("why")
        and row.get("kind") in ("known_truth", "reference", "posterior", "simulation")
    }
    capabilities = "parity/capability_records.toml"
    constructions = (fixture for cap in load_if_present(root / capabilities).get("record", [])
                     if cap.get("status") == "supported" for fixture in cap.get("fixtures", [])
                     if fixture.get("role") == "construction")
    gcm = "parity/gcm_conformance.toml"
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
