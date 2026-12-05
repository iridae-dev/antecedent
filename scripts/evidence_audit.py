#!/usr/bin/env python3
"""Join existing test, claim, fixture and provenance registries without support.

report is source/metadata inspection, never execution verification. --strict fails
on every reported gap.

The test lanes are derived from the registries, never listed by hand:

  verification-filter       nextest expression of the Rust verification assertions
  rust-engineering-filter   `not (measurement) and not (verification)`: every other Rust test.
                            It is the nextest default-filter; --write regenerates
                            .config/nextest.toml and --check fails on drift.
  rust-engineering-targets  The cargo target selection of the engineering lane for the given
                            `--workspace [--exclude P]` or `-p P` and `--features`: lib,
                            bins, examples, and every integration target holding a test that
                            default-filter keeps. Read live from source on every run, so it
                            cannot drift; --junit REPORT fails when a target that ran a test
                            in that nextest report would be dropped.

Verification assertions run only through `assurance/verification/verification_records.py run` (owed
only); this module executes nothing. No command runs a measurement, a replay or
a performance acceptance measurement.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import argparse
import bisect
import functools
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

import _repo
import check_evidence_ledger
from _repo import REPO_ROOT, load_toml
from evidence_kinds import (
    EVIDENCE_KINDS,
    KNOWN_TRUTH_KINDS,
    evidence_roles,
    fixture_review_problems,
    inline_reference_problems,
    kind_problems,
    load_fixture,
    software_only_roles,
)
from provenance_links import method_review_problems, non_algorithm_review_problems
from route_behaviour import load_stage_routes
from test_evidence import (
    measurement_discovery_problems,
    nextest_selection,
    python_test_declarations,
    python_test_markers,
    registered_measurement_acceptance,
    registered_measurement_simulations,
    registered_rust_assertions,
    rust_test_declaration_problems,
    static_python_test,
)
from verify_provenance_citations import CACHE as CITATION_CACHE
from verify_provenance_citations import verdict as citation_verdict

AXES = ("query", "graph_class", "structure", "inference", "validation", "estimators")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tables(value: object, location: str = ""):
    """Walk nested TOML tables, retaining the exact registry coordinate."""
    if isinstance(value, dict):
        yield location, value
        for key, child in value.items():
            yield from tables(child, f"{location}.{key}".lstrip("."))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from tables(child, f"{location}[{index}]")


def in_repo(root: Path, rel: str) -> Path | None:
    path = (root / rel).resolve()
    return path if path.is_relative_to(root.resolve()) else None


def fixture_report(root: Path, path: Path) -> dict:
    root, path = root.resolve(), path.resolve()
    data = load_fixture(root, path)
    oracle = data.get("oracle")
    oracle = oracle if isinstance(oracle, dict) else {}
    references = [
        v
        for loc, v in tables(data)
        if isinstance(v.get("command"), str) and not loc.startswith("historical")
    ]
    # Only explicit retained file paths count. Nearby scripts alone do not prove
    # that a frozen output can be reproduced, and a command is never executed here.
    candidates = set()
    for block in [oracle, *references, data.get("generation", {})]:
        for field in ("generator", "script", "command"):
            for name in re.findall(
                r"(?:[\w.-]+/)+[\w.-]+\.(?:py|R)\b", str(block.get(field, ""))
            ):
                candidate = in_repo(root, name)
                if candidate and candidate.is_file():
                    candidates.add(candidate)
    gaps = []
    gaps.extend(fixture_review_problems(root, data))
    roles = data.get("evidence_roles")
    if roles is not None and (
        not isinstance(roles, list)
        or not roles
        or any(
            role not in ("software", "verification", "statistical_smoke", "process")
            for role in roles
        )
    ):
        gaps.append("invalid_fixture_evidence_roles")
    software_only = software_only_roles(roles)
    if software_only:
        source, _, assertion = str(data.get("evidence_source", "")).partition("::")
        source_path = in_repo(root, source)
        if not source_path or not source_path.is_file() or not assertion:
            gaps.append("software_fixture_missing_exact_assertion")
        else:
            gaps.extend(
                rust_test_declaration_problems(source_path, assertion)
                if source_path.suffix == ".rs"
                else static_python_test(source_path, assertion)
            )
        for field in ("evidence_proposition", "limitations"):
            if not isinstance(data.get(field), str) or not data[field].strip():
                gaps.append(f"software_fixture_missing_{field}")
    if not oracle.get("kind") and not software_only:
        gaps.append("oracle_origin_unrecorded")
    if oracle.get("kind") == "external_package" and not candidates:
        gaps.append("external_generator_not_retained")
    if any(b.get("generator_retained") is False for b in references):
        gaps.append("historical_generator_deleted")
    return {
        "path": (path.parent if path.name == "expected.json" else path)
        .relative_to(root)
        .as_posix(),
        "sha256": digest(path),
        "oracle": oracle,
        "evidence_roles": roles,
        "evidence_kind": data.get("evidence_kind"),
        "evidence_source": data.get("evidence_source"),
        "evidence_proposition": data.get("evidence_proposition"),
        "limitations": data.get("limitations"),
        "reference": data.get("reference"),
        "generation": data.get("generation"),
        "historical_reference": data.get("historical_reference"),
        "tolerances": {
            f"{location}.{key}".lstrip("."): v
            for location, row in tables(data)
            for key, v in row.items()
            if "tolerance" in key or key in {"atol", "rtol"}
        },
        "generators": {
            p.relative_to(root).as_posix(): digest(p) for p in sorted(candidates)
        },
        "independence_review": (
            "recorded_generator_and_assertion_review_with_limits_not_a_method_certification"
            if oracle.get("reference_review")
            and not fixture_review_problems(root, data)
            else "pending_source_and_transitive_helper_review"
        ),
        "gaps": gaps,
    }


def claim_rows(root: Path) -> list[dict]:
    claims = []
    paths = []
    for pattern in (
        "assurance/support/**/*.toml",
        "assurance/verification/*.toml",
    ):
        paths.extend(root.glob(pattern))
    for path in sorted(set(paths)):
        if path.name == "coverage_records.toml":
            continue
        # A claim row has an `evidence_kind` key; a file that never names one holds no
        # claims, and parsing the large registries that do not is most of the cost.
        if b"evidence_kind" not in path.read_bytes():
            continue
        data = _repo.load_toml(path)
        for loc, row in tables(data):
            if "evidence_kind" not in row:
                continue
            claims.append(
                {
                    "key": f"{path.relative_to(root).as_posix()}::{loc}",
                    "registry": path.relative_to(root).as_posix(),
                    "table": loc,
                    "id": row.get("id", row.get("route")),
                    **{
                        k: row[k]
                        for k in (
                            "status",
                            "evidence_kind",
                            "evidence_test",
                            "evidence_assertion",
                            "known_truth_fixture",
                            "external_oracle",
                            "limitations",
                            "coverage_records",
                            "measurement",
                            "measurement_reason",
                            "measurement_evidence",
                            "known_truth_reference",
                            "evidence_fields",
                            "evidence_activity",
                            "units",
                            *AXES,
                        )
                        if k in row
                    },
                    "roles": evidence_roles(
                        row["evidence_kind"], row.get("evidence_activity")
                    ),
                }
            )
    claims.extend(composed_claim_rows(root))
    measurement_acceptance = {
        (path.relative_to(root).as_posix(), name)
        for path in root.glob("python/tests/test_*.py")
        for name, markers in python_test_markers(path).items()
        if "requires_measurement" in markers
    }
    measurement_acceptance.update(
        (r["evidence_test"], r["evidence_assertion"])
        for r in registered_measurement_acceptance(root)
    )
    measurement_simulations = {
        (r["evidence_test"], r["evidence_assertion"])
        for r in registered_measurement_simulations(root)
    }
    measurement_simulations.update(
        (path.relative_to(root).as_posix(), name)
        for path in root.glob("python/tests/test_*.py")
        for name, markers in python_test_markers(path).items()
        if "measurement_simulation" in markers
    )
    for claim in claims:
        if (claim.get("evidence_test"), claim.get("evidence_assertion")) in measurement_simulations:
            claim["measurement_simulation"] = True
        if (
            claim.get("evidence_test"),
            claim.get("evidence_assertion"),
        ) in measurement_acceptance:
            claim["evidence_activity"] = "measurement_acceptance"
            claim["roles"] = evidence_roles(claim["evidence_kind"], "measurement_acceptance")
    return claims


def cited_test_text(root: Path, test: str) -> str:
    """Cited test source plus its same-named nested Rust module."""
    path = in_repo(root, test)
    if not path or not path.is_file():
        return ""
    files = {path}
    if path.suffix == ".rs" and path.with_suffix("").is_dir():
        files.update(path.with_suffix("").glob("**/*.rs"))
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in sorted(files))


def fixture_load_problems(root: Path, claim: dict) -> list[str]:
    """A known-truth claim's cited test must actually name the fixture it cites."""
    fixture, test = claim.get("known_truth_fixture"), claim.get("evidence_test")
    if (
        claim.get("evidence_kind") not in KNOWN_TRUTH_KINDS
        or not isinstance(fixture, str)
        or not test
        or fixture.endswith((".rs", ".py"))
    ):
        return []
    fixture = fixture.removesuffix("/expected.json").removesuffix(".json")
    text = cited_test_text(root, test)
    if not text:
        return []
    if re.search(r"(?<![A-Za-z0-9_./-])" + re.escape(fixture) + r"(?=$|[/\"'\s])", text):
        return []
    return ["known_truth_fixture_not_named_by_cited_test"]


def software_claim_problems(claim: dict) -> list[str]:
    """A claim without a verification role must say what its evidence does not show."""
    if (
        "verification" not in claim["roles"]
        and claim["evidence_kind"] != "process_attested"
        and not str(claim.get("limitations", "")).strip()
    ):
        return ["software_claim_missing_limitations"]
    return []


def software_fixture_claim_problems(claim: dict, fixture: dict) -> list[str]:
    """A known-truth claim must not rest on a fixture declared software-only."""
    if claim.get("evidence_kind") in KNOWN_TRUTH_KINDS and software_only_roles(
        fixture.get("evidence_roles")
    ):
        return ["software_only_fixture_cannot_back_known_truth"]
    return []


# The claims composed from operation statements (ADR 0034) are audited under this registry name.
MATRIX_CLAIMS = "operation statements"


def composed_claim_rows(root: Path) -> list[dict]:
    """A row per matrix unit's composed claim, keyed by the unit and carrying its cell."""
    import check_claims
    import derived_units as du

    if not (root / du.RECIPES).is_file():
        return []
    rows = []
    for (kind, ident), claim in sorted(check_claims.claim_of(root).items()):
        if kind != "matrix" or "evidence_kind" not in claim:
            continue
        rows.append({
            "key": f"{MATRIX_CLAIMS}::{kind}:{ident}",
            "registry": MATRIX_CLAIMS,
            "table": f"{kind}:{ident}",
            "id": ident,
            "evidence_kind": claim["evidence_kind"],
            "limitations": claim.get("limitations", ""),
            "cell": du.cell_of(ident),
            "roles": evidence_roles(claim["evidence_kind"], None),
        })
    return rows


def axis_coverage(claims: list[dict]) -> dict[str, dict[str, int]]:
    """Supported rows per graph class and inference, split by evidence role.

    A cell with no verification row is software coverage only; this is a map of
    where evidence is thin, not a verdict on any row."""
    table: dict[str, dict[str, int]] = {}
    for claim in claims:
        if claim["registry"] != MATRIX_CLAIMS:
            continue
        cell = claim.get("cell") or {}
        keys = {f"{cell.get('graph_class', '*')}/{cell.get('inference', '*')}"}
        for key in sorted(keys):
            row = table.setdefault(key, {"rows": 0, "verification": 0, "software_only": 0})
            row["rows"] += 1
            row["verification" if "verification" in claim["roles"] else "software_only"] += 1
    return dict(sorted(table.items()))


def build_report(root: Path) -> dict:
    root = root.resolve()
    claims = claim_rows(root)
    measurement_acceptance = {
        (path.relative_to(root).as_posix(), name)
        for path in root.glob("python/tests/test_*.py")
        for name, markers in python_test_markers(path).items()
        if "requires_measurement" in markers
    }
    measurement_acceptance.update(
        (r["evidence_test"], r["evidence_assertion"])
        for r in registered_measurement_acceptance(root)
    )
    fixture_paths = set(root.glob("assurance/verification/conformance/**/expected.json"))
    for claim in claims:
        rel = claim.get("known_truth_fixture")
        if isinstance(rel, str) and rel.endswith(".json"):
            path = in_repo(root, rel)
            if path and path.is_file():
                fixture_paths.add(path)
    fixtures = [fixture_report(root, p) for p in sorted(fixture_paths)]
    fixture_by_path = {r["path"]: r for r in fixtures}
    claims_by_test = defaultdict(list)
    for claim in claims:
        problems = inline_reference_problems(claim)
        fixture = claim.get("known_truth_fixture")
        info = fixture_by_path.get(str(fixture).removesuffix("/expected.json"))
        if fixture and not info:
            source = in_repo(root, str(fixture))
            if source and source.is_file() and source.suffix in {".rs", ".py"}:
                claim["inline_reference"] = str(fixture)
                claim["reference_review"] = (
                    "source_inline_truth_requires_independence_review"
                )
            else:
                problems.append("missing_or_unrecognized_fixture")
        problems.extend(fixture_load_problems(root, claim))
        problems.extend(software_claim_problems(claim))
        if fixture and info:
            problems.extend(software_fixture_claim_problems(claim, info))
        if fixture and info:
            problems.extend(
                kind_problems(
                    claim["evidence_kind"],
                    info["oracle"],
                    claim.get("inference"),
                    claim.get("evidence_fields"),
                )
            )
        elif claim["evidence_kind"] not in EVIDENCE_KINDS:
            problems.append("unknown_evidence_kind")
        if "verification" in claim["roles"]:
            for field in ("evidence_test", "evidence_assertion"):
                if not claim.get(field):
                    problems.append(f"missing_{field}")
            if claim.get("evidence_test"):
                path = in_repo(root, claim["evidence_test"])
                if not path or not path.is_file():
                    problems.append("missing_evidence_source")
                elif claim.get("evidence_assertion"):
                    if path.suffix == ".rs":
                        problems.extend(
                            rust_test_declaration_problems(
                                path, claim["evidence_assertion"]
                            )
                        )
                    elif path.suffix == ".py":
                        problems.extend(
                            static_python_test(path, claim["evidence_assertion"])
                        )
            if (
                claim["evidence_kind"] in KNOWN_TRUTH_KINDS
                and not fixture
                and not claim.get("known_truth_reference")
            ):
                problems.append("independent_reference_not_explicitly_linked")
        claim["gaps"] = problems
        claim["execution_verified"] = False
        if claim.get("evidence_test"):
            claims_by_test[claim["evidence_test"]].append(claim["key"])
    registry = root / "engineering/test_registry.toml"
    registered = load_toml(registry).get("test", [])
    tests = []
    roles_by_test = defaultdict(set)
    for claim in claims:
        roles_by_test[claim.get("evidence_test")].update(claim["roles"])
    manifests = {}
    for row in registered:
        rel = row["path"]
        path = in_repo(root, rel)
        crate = (
            root / "python"
            if row["crate"] == "python"
            else root / "crates" / row["crate"]
        )
        if crate not in manifests:
            manifest = crate / "Cargo.toml"
            manifests[crate] = (
                load_toml(manifest)
                if manifest.is_file()
                else {}
            )
        manifest = manifests[crate]
        target = row["cargo_target"]
        features = [
            f
            for t in manifest.get("test", [])
            if t.get("name") == target
            for f in t.get("required-features", [])
        ]
        tests.append(
            {
                **row,
                "source_sha256": digest(path) if path and path.is_file() else None,
                "claims": claims_by_test.get(rel, []),
                "roles": sorted(roles_by_test[rel] | {"software"}),
                "required_target_features": features,
                "assertion_declarations": (
                    python_test_declarations(path)
                    if path and path.suffix == ".py" and path.is_file()
                    else []
                ),
                "discovery_verified": False,
            }
        )
    provenance = []
    cache_path = root / CITATION_CACHE
    citation_cache = (
        json.loads(cache_path.read_text(encoding="utf-8"))
        if cache_path.is_file()
        else {}
    )
    for path in sorted(root.glob("assurance/verification/provenance/*.toml")):
        if path.name == "_template.toml":
            continue
        data = _repo.load_toml(path)
        provenance.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": digest(path),
                "feature_id": data.get("feature_id"),
                "modules": data.get("modules", []),
                "papers": data.get("papers", []),
                "test_sources": data.get("test_sources", []),
                "implementation_deviations": data.get("implementation_deviations"),
                "exposure": data.get("upstream_implementations_observed", []),
                "citation_identity": [
                    citation_verdict(p, citation_cache) for p in data.get("papers", [])
                ],
                "algorithm_section_review": (
                    "reviewed_with_limits"
                    if isinstance(data.get("method_review"), dict)
                    and not method_review_problems(root, data)
                    else "justified_non_algorithm_mapping"
                    if isinstance(data.get("non_algorithm_review"), dict)
                    and not non_algorithm_review_problems(root, data)
                    else "pending_or_stale_implementation_correspondence_review"
                ),
                "non_algorithm_review": data.get("non_algorithm_review"),
                "non_algorithm_review_findings": non_algorithm_review_problems(root, data),
                "method_review": data.get("method_review"),
                "method_review_findings": method_review_problems(root, data),
            }
        )
    routes_path = root / "assurance/support/supported_routes.toml"
    route_data = load_toml(routes_path) if routes_path.is_file() else {}
    route_rows = route_data.get("route", [])
    routes = {"supported." + ".".join(str(r["coordinate"]).split(":")[:2]) for r in route_rows}
    for claim in claims:
        route = f"supported.{claim.get('query')}.{claim.get('graph_class')}"
        claim["route_registry_links"] = [route] if route in routes else []
        claim["link_basis"] = (
            "registry_coordinate_join; not independent source verification"
        )
    doctests = []
    for path in sorted(root.glob("crates/*/src/**/*.rs")):
        text = path.read_text(encoding="utf-8")
        blocks = re.findall(r"(?m)^\s*//[!/]\s*```([^\n]*)", text)
        rust_blocks = [
            label
            for label in blocks
            if label.strip()
            and label.strip().split(",")[0]
            in {"rust", "no_run", "compile_fail", "ignore"}
        ]
        # Unlabelled opening/closing fences need rustdoc to distinguish them.
        if blocks:
            doctests.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "labelled_rust_fences": len(rust_blocks),
                    "fence_count": len(blocks),
                    "discovery_verified": False,
                    "runner": "bash scripts/test.sh docs",
                }
            )
    proc = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    def verification_assertions():
        return {
            (c.get("evidence_test"), c.get("evidence_assertion"))
            for c in claims
            if "verification" in c["roles"]
            and c.get("evidence_activity") != "measurement_acceptance"
            and c.get("evidence_test")
            and c.get("evidence_assertion")
        }

    partition = {
        # Each count answers one question; none is derived from another.
        "software_coverage": {
            "claims_with_software_role": sum("software" in c["roles"] for c in claims),
            "software_only_fixtures": sum(
                software_only_roles(f.get("evidence_roles")) for f in fixtures
            ),
        },
        "verification_propositions": {
            "distinct_cited_assertions": len(verification_assertions()),
            "claims_with_verification_role": sum(
                "verification" in c["roles"]
                and c.get("evidence_activity") != "measurement_acceptance"
                for c in claims
            ),
        },
        "supported_claims": {
            "registry": MATRIX_CLAIMS,
            "claims": sum(c["registry"] == MATRIX_CLAIMS for c in claims),
        },
        "supported_axis_coverage": axis_coverage(claims),
        "pending_measurement": {
            "acceptance_assertions": len(measurement_acceptance),
            "status": "pending_frozen_candidate",
        },
        "evidence_gaps": {
            "claims_with_gaps": sum(bool(c["gaps"]) for c in claims),
            "fixtures_with_gaps": sum(bool(f["gaps"]) for f in fixtures),
            "oracle_origin_unrecorded": sum(
                "oracle_origin_unrecorded" in f["gaps"] for f in fixtures
            ),
        },
    }
    return {
        "schema": 1,
        "report_kind": "source_evidence_audit",
        "partition": partition,
        "commit": proc.stdout.strip(),
        "worktree_changes": status.stdout.splitlines(),
        "execution_verified": False,
        "measurement": {
            "branch_measurement": "pending_frozen_candidate",
            "measurements_run": False,
            "attestation_verified": False,
        },
        "release_certified": False,
        "calibration_acceptance_assertions": [
            {
                "evidence_test": path,
                "evidence_assertion": name,
                "status": "requires_attesting_frozen_branch_measurements",
            }
            for path, name in sorted(measurement_acceptance)
        ],
        "tests": tests,
        "claims": claims,
        "fixtures": fixtures,
        "provenance": provenance,
        "route_registry": route_rows,
        "doctest_sources": doctests,
        "verification_test_registry_findings": scientific_test_problems(root),
        "route_evidence_ledger_findings": (
            check_evidence_ledger.problems(
                load_toml(root / "assurance/verification/evidence_ledger.toml").get("cell", []),
                load_toml(root / "assurance/support/capability_records.toml").get("record", []),
                load_stage_routes(root),
            )
            if root == REPO_ROOT.resolve()
            else []
        ),
    }


def render(report: dict) -> str:
    lines = [
        "# Evidence and provenance audit",
        "",
        (
            "Source inventory only: execution, source independence, citations and measurement "
            "are not certified by this report."
        ),
        "",
        f"Commit: `{report['commit']}`; checkout changes: {len(report['worktree_changes'])}.",
        "",
        (
            f"Registered test sources: {len(report['tests'])}; claims: {len(report['claims'])}; "
            f"fixtures: {len(report['fixtures'])}; provenance records: {len(report['provenance'])}."
        ),
        "",
        "Measurement is pending the frozen candidate. No measurements or replays run.",
        "",
        "## Evidence kinds (registry declarations; execution is separate)",
        "",
        "| Evidence kind | Claims |",
        "| --- | ---: |",
    ]
    for kind, count in sorted(
        Counter(c["evidence_kind"] for c in report["claims"]).items()
    ):
        lines.append(f"| {kind} | {count} |")
    lines += ["", "| Evidence roles / activity | Claims |", "| --- | ---: |"]
    for classification, count in sorted(
        Counter(
            (", ".join(c["roles"]), c.get("evidence_activity", "ordinary"))
            for c in report["claims"]
        ).items()
    ):
        roles, activity = classification
        lines.append(f"| {roles} / {activity} | {count} |")
    partition = report["partition"]
    lines += [
        "",
        "## Evidence partition (separate questions; none implies another)",
        "",
        f"- Software coverage: {partition['software_coverage']['claims_with_software_role']} claims with a software role; "
        f"{partition['software_coverage']['software_only_fixtures']} software-only fixtures.",
        f"- Verification propositions: {partition['verification_propositions']['distinct_cited_assertions']} distinct cited assertions "
        f"({partition['verification_propositions']['claims_with_verification_role']} claims); declarations, not verified execution or independence.",
        f"- Supported claims: {partition['supported_claims']['claims']} rows in {partition['supported_claims']['registry']}; a supported row is not measurement.",
        f"- Pending measurement: {partition['pending_measurement']['acceptance_assertions']} acceptance assertions; "
        f"{partition['pending_measurement']['status']}; no measurements or attestations are made here.",
        f"- Evidence gaps: {partition['evidence_gaps']['claims_with_gaps']} claims and "
        f"{partition['evidence_gaps']['fixtures_with_gaps']} fixtures with gaps; "
        f"{partition['evidence_gaps']['oracle_origin_unrecorded']} with unrecorded oracle origin.",
    ]
    thin = [
        f"{key} ({v['software_only']} of {v['rows']})"
        for key, v in partition["supported_axis_coverage"].items()
        if v["verification"] == 0
    ]
    lines.append(
        "- Supported graph-class/inference cells with no verification row: "
        + (", ".join(thin) if thin else "none")
        + "."
    )
    software_fixtures = [
        f for f in report["fixtures"] if software_only_roles(f.get("evidence_roles"))
    ]
    reviewed = [
        f
        for f in report["fixtures"]
        if f["independence_review"].startswith("recorded_")
    ]
    lines += [
        "",
        "## Software-only fixture propositions",
        "",
        "These declarations supply no independent numerical truth or measurement support.",
        "",
    ]
    for f in software_fixtures:
        lines.append(
            f"- `{f['path']}` → `{f['evidence_source']}`: {f['evidence_proposition']} {f['limitations']}"
        )
    lines += [
        "",
        f"Retained generator/assertion reviews with current digests: {len(reviewed)} of {len(report['fixtures'])} fixtures. This is separate from primary theorem correspondence.",
        "",
        f"Measured-record acceptance assertions: {len(report.get('calibration_acceptance_assertions', []))}; pending frozen-branch measurements.",
    ]
    primary = [
        p
        for p in report["provenance"]
        if p["algorithm_section_review"] == "reviewed_with_limits"
    ]
    lines += [
        "",
        f"Bounded primary implementation reviews: {len(primary)} of {len(report['provenance'])} provenance records.",
        "",
        "Justified non-algorithm mappings (records with no primary paper mapped to the reviewed records and modules that carry their numerics, with digests): "
        f"{sum(1 for p in report['provenance'] if p['algorithm_section_review'] == 'justified_non_algorithm_mapping')} of {len(report['provenance'])}. "
        "A mapping is not an implementation review of a primary source.",
        "",
    ]
    for p in primary:
        lines.append(
            f"- `{p['path']}`: {p['method_review']['scope']} Limits: {p['method_review']['limitations']}"
        )
    lines += ["", "## Claim-link findings", ""]
    for c in report["claims"]:
        if c["gaps"]:
            lines.append(f"- `{c['key']}`: {'; '.join(c['gaps'])}")
    lines += ["", "## Fixture reproducibility findings", ""]
    for f in report["fixtures"]:
        if f["gaps"]:
            lines.append(f"- `{f['path']}`: {', '.join(f['gaps'])}")
    lines += ["", "## Route-to-evidence ledger findings", ""]
    lines += [
        f"- {finding}" for finding in report.get("route_evidence_ledger_findings", [])
    ]
    lines += [
        "",
        "## Required review",
        "",
        (
            "Bibliographic identity is reported separately from algorithm-section verification. "
            "Every oracle requires input, assertion, redistribution and transitive-helper "
            "independence review. A present generator is a reproducibility lead, not a completed review."
        ),
    ]
    return "\n".join(lines) + "\n"


VERIFICATION_TESTS = "assurance/verification/generated/verification_tests.toml"
VERIFICATION_BASES = ("declares", "returns")


PYTHON_NOT_VERIFICATION = "verification assertions must exercise the Rust producer in a Rust test"


def scientific_test_problems(root: Path) -> list[str]:
    """Findings in the derived verification tests (scripts/verification_tests.py)."""
    path = root / VERIFICATION_TESTS
    if not path.is_file():
        return []
    problems, seen = [], set()
    for i, row in enumerate(_repo.load_toml(path).get("test", [])):
        where = f"{VERIFICATION_TESTS}[{i}]"
        test, name = row.get("evidence_test"), row.get("evidence_assertion")
        if not isinstance(test, str) or not test or not isinstance(name, str) or not name:
            problems.append(f"{where}: evidence_test and evidence_assertion are required")
            continue
        where = f"{where} {test}::{name}"
        if (test, name) in seen:
            problems.append(f"{where}: duplicate row")
        seen.add((test, name))
        basis = row.get("basis")
        if not isinstance(basis, list) or not basis or not set(basis) <= set(VERIFICATION_BASES):
            problems.append(f"{where}: basis must name {' or '.join(VERIFICATION_BASES)}")
        fixtures = row.get("fixtures", [])
        if not isinstance(fixtures, list) or not all(isinstance(f, str) and f for f in fixtures):
            problems.append(f"{where}: fixtures must be a list of paths")
        else:
            for fixture in fixtures:
                located = in_repo(root, fixture)
                if not located or not (
                    located.exists() or located.with_name(located.name + ".json").exists()
                ):
                    problems.append(f"{where}: fixture {fixture} does not exist")
        source = in_repo(root, test)
        if not source or not source.is_file():
            problems.append(f"{where}: test file does not exist")
        elif source.suffix == ".rs":
            problems.extend(f"{where}: {p}" for p in rust_test_declaration_problems(
                source, name, True, allow_ignored=True))
        elif source.suffix == ".py":
            problems.append(f"{where}: {PYTHON_NOT_VERIFICATION}")
        else:
            problems.append(f"{where}: only Rust tests can be verification")
    return problems


def registered_verification_tests(root: Path) -> list[dict]:
    """The derived verification tests; any finding raises."""
    problems = scientific_test_problems(root)
    if problems:
        raise ValueError("invalid derived verification tests:\n" + "\n".join(problems))
    path = root / VERIFICATION_TESTS
    if not path.is_file():
        return []
    return [
        {
            "id": f"{VERIFICATION_TESTS}::{row['evidence_test']}::{row['evidence_assertion']}",
            "evidence_test": row["evidence_test"],
            "evidence_assertion": row["evidence_assertion"],
            "roles": ["verification"],
            "fixtures": sorted(set(row.get("fixtures", []))),
            "basis": list(row["basis"]),
        }
        for row in _repo.load_toml(path).get("test", [])
    ]


def verification_rows(claims: list[dict], registered: list[dict] | tuple = ()) -> list[dict]:
    """Deduplicate assertions, not claims; each claim retains its own audit links.

    `registered` are the derived verification tests: verification exactly like a cited
    assertion, with the fixtures their sources name."""
    found = {}
    incomplete, python = [], []
    for row in registered:
        if not row["evidence_test"].endswith(".rs"):
            raise ValueError(f"{PYTHON_NOT_VERIFICATION}: {row['evidence_test']}")
        entry = found.setdefault(
            (row["evidence_test"], row["evidence_assertion"]),
            {**row, "roles": [], "fixtures": []},
        )
        entry["roles"] = sorted(set(entry["roles"]) | {"verification"})
        entry["fixtures"] = sorted(set(entry["fixtures"]) | set(row.get("fixtures", [])))
    for row in claims:
        if "verification" not in row["roles"]:
            continue
        if row.get("measurement_simulation"):
            incomplete.append(f"{row.get('evidence_test')}::{row.get('evidence_assertion')}")
            continue
        if row.get("evidence_activity") == "measurement_acceptance":
            continue
        path, assertion = row.get("evidence_test"), row.get("evidence_assertion")
        if path and assertion and not path.endswith(".rs"):
            python.append(f"{row['key']}: {path}::{assertion}")
            continue
        if path and assertion:
            entry = found.setdefault(
                (path, assertion),
                {
                    "id": row["key"],
                    "evidence_test": path,
                    "evidence_assertion": assertion,
                    "roles": [],
                    "fixtures": [],
                },
            )
            # Every claim citing the assertion contributes its roles and its
            # declared fixtures/oracles; verification_records fingerprints them.
            entry["roles"] = sorted(set(entry["roles"]) | set(row["roles"]))
            declared = {
                f for f in (row.get("known_truth_fixture"), row.get("external_oracle"))
                if isinstance(f, str) and f
            }
            entry["fixtures"] = sorted(set(entry["fixtures"]) | declared)
    if python:
        raise ValueError(f"{PYTHON_NOT_VERIFICATION}: " + ", ".join(sorted(python)))
    if incomplete:
        raise ValueError("verification evidence incomplete: measurement simulations were not run: "
                         + ", ".join(sorted(set(incomplete))))
    if not found:
        raise ValueError("verification selection is empty")
    return list(found.values())


NEXTEST_CONFIG = ".config/nextest.toml"
_DEFAULT_FILTER = re.compile(r'(?ms)^default-filter = """.*?"""\n')


def grouped_selection(rows: list[dict]) -> list[str]:
    """One compact nextest clause per cargo target, listing its exact test names."""
    by_target: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        by_target[(row["crate"], row["cargo_target"])].add(row["libtest_name"])
    clauses = []
    for (crate, target), names in sorted(by_target.items()):
        where = "kind(lib)" if target == "lib" else f"binary(={target})"
        if len(names) == 1:
            test = f"test(={next(iter(names))})"
        else:
            test = "test(/^(?:" + "|".join(re.escape(n) for n in sorted(names)) + ")$/)"
        clauses.append(f"(package(={crate}) and {where} and {test})")
    return clauses


def calibration_rows(root: Path) -> list[dict]:
    from measurement_source_groups import source_groups

    source_rows = [
        {"crate": group["package"], "cargo_target": group["target"], "libtest_name": test}
        for group in source_groups(root).values()
        for test in group["tests"]
    ]
    return registered_measurement_acceptance(root) + registered_measurement_simulations(root) + source_rows


def all_verification_rows(root: Path) -> list[dict]:
    """The deduplicated Rust assertions eligible for scientific standing."""
    import gate_support

    cited = [row for row in gate_support.cited_checks(root.resolve()) if row["evidence_test"].endswith(".rs")]
    operation_file = root / "assurance" / "operation_records.toml"
    operations = _repo.load_toml(operation_file).get("operations", []) if operation_file.is_file() else []
    operation_checks = []
    for operation in operations:
        for test in operation.get("scientific_tests", []):
            path, _, name = test.removeprefix("unit:").rpartition("::")
            operation_checks.append({"id": operation["id"], "evidence_test": path,
                                     "evidence_assertion": name, "roles": ["verification"]})
    registered = registered_verification_tests(root) + cited + operation_checks
    return verification_rows(claim_rows(root.resolve()), registered)


def verification_rust_rows(root: Path) -> list[dict]:
    rows = all_verification_rows(root)
    selected = [(r["evidence_test"], r["evidence_assertion"])
                for r in rows if r["evidence_test"].endswith(".rs")]
    rust = registered_rust_assertions(selected, root, isolated=frozenset(selected))
    if not rust:
        raise ValueError("verification Rust selection is empty")
    return rust


def recorded_verification_rows(root: Path) -> list[dict]:
    """Every Rust test that holds a verification record, from its `crate::target::path` selector.

    A recorded pass is verification evidence whether or not a claim currently cites the test."""
    path = root / "assurance" / "verification" / "records.toml"
    rows = []
    for record in (_repo.load_toml(path).get("record", []) if path.is_file() else []):
        crate, target, *rest = record["test"].split("::")
        if rest:
            name = "::".join(rest)
            if target == "lib":
                name = _recorded_lib_libtest_name(root, crate, rest) or name
            else:
                name = _recorded_target_libtest_name(root, crate, target, rest) or name
            rows.append({"crate": crate, "cargo_target": target, "libtest_name": name})
    return rows


def _recorded_target_libtest_name(root: Path, crate: str, target: str, parts: list[str]) -> str | None:
    """The libtest name of a recorded integration-test selector `module::…::name`.

    As for a lib selector, the runner's name adds any inline module around the function, so it
    is resolved from the file whose module path inside the target is the selector's."""
    from test_evidence import libtest_name, module_path

    tests = root / "crates" / crate / "tests"
    root_file = tests / f"{target}.rs"
    if not root_file.is_file():
        return None
    *modules, name = parts
    prefix = "".join(f"{module}::" for module in modules)
    for candidate in _test_files_defining(tests.resolve()).get(name, ()):
        if not _has_inline_module(candidate):
            # Without an inline module the selector already is the runner's name.
            continue
        try:
            if module_path(candidate, root_file) != prefix:
                continue
        except ValueError:
            continue
        resolved = libtest_name(candidate, name, root_file)
        return resolved if resolved.endswith(name) else None
    return None


@functools.cache
def _test_files_defining(tests: Path) -> dict[str, list[Path]]:
    """Each function name defined under a crate's `tests/` directory, with the files defining it."""
    found: dict[str, list[Path]] = {}
    for path in sorted(tests.rglob("*.rs")):
        for name in re.findall(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]", path.read_text(encoding="utf-8")):
            files = found.setdefault(name, [])
            if path not in files:
                files.append(path)
    return found


@functools.cache
def _has_inline_module(path: Path) -> bool:
    return re.search(r"\bmod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{", path.read_text(encoding="utf-8")) is not None


def _recorded_lib_libtest_name(root: Path, crate: str, parts: list[str]) -> str | None:
    """The libtest name of a recorded lib selector `module::…::name`.

    A selector names the test by its source module; libtest adds any enclosing inline module
    (`mod tests`), so the name the runner reports is resolved from the source."""
    from test_evidence import libtest_name

    src = root / "crates" / crate / "src"
    lib = src / "lib.rs"
    *modules, name = parts
    for count in range(len(modules), -1, -1):
        stem = src.joinpath(*modules[:count]) if count else None
        for candidate in ([lib] if stem is None else [stem.with_suffix(".rs"), stem / "mod.rs"]):
            if candidate.is_file() and f"fn {name}(" in candidate.read_text(encoding="utf-8"):
                resolved = libtest_name(candidate, name, lib)
                return resolved if resolved.endswith(name) else None
    return None


ENGINEERING_FILE_SUFFIX = "_engineering"
ENGINEERING_BINARY_PREFIX = "suite_engineering_"


def engineering_lane_verification_problems(rows: list[dict]) -> list[str]:
    """Verification rows that sit in the engineering lane.

    Engineering tests are never verification tests: a test in an engineering file
    (`crates/*/tests/<stem>_engineering.rs`) or compiled by a `suite_engineering_NN` binary
    must not be a derived, cited or recorded verification test."""
    problems = []
    for row in rows:
        target = row.get("cargo_target", "")
        path = row.get("evidence_test") or ""
        parts = path.split("/")
        in_file = (len(parts) >= 4 and parts[0] == "crates" and parts[2] == "tests"
                   and parts[3].removesuffix(".rs").endswith(ENGINEERING_FILE_SUFFIX))
        module = row.get("libtest_name", "").split("::")[0]
        in_binary = (target.startswith(ENGINEERING_BINARY_PREFIX) or target.endswith(ENGINEERING_FILE_SUFFIX)
                     or (target != "lib" and module.endswith(ENGINEERING_FILE_SUFFIX)))
        if in_file or in_binary:
            where = f"{path}::{row.get('evidence_assertion')}" if path else (
                f"{row.get('crate')}::{target}::{row.get('libtest_name')}")
            problems.append(
                f"{where}: a verification test in the engineering lane ({target}); engineering tests are "
                "never verification tests: declare the unit in an assurance test, or run "
                "scripts/verification_tests.py --write and scripts/consolidate_tests.py --write"
            )
    return sorted(set(problems))


def engineering_filter_lines(root: Path) -> list[str]:
    """The nextest default-filter: every Rust test that is neither measurement nor verification.

    Verification covers the cited and registered assertions and every test holding a verification record.
    It raises when a verification test sits in the engineering lane."""
    measurement = grouped_selection(calibration_rows(root))
    rows = verification_rust_rows(root) + recorded_verification_rows(root)
    problems = engineering_lane_verification_problems(rows)
    if problems:
        raise ValueError("verification tests in the engineering lane:\n" + "\n".join(problems))
    verification = grouped_selection(rows)
    if not measurement:
        raise ValueError("measurement selection is empty")

    def block(clauses: list[str]) -> list[str]:
        return ["not ("] + [f"  {c}{' or' if i < len(clauses) - 1 else ''}" for i, c in enumerate(clauses)] + [")"]

    lines = block(measurement)
    lines[-1] = ") and"
    return lines + block(verification)


def engineering_filter(root: Path) -> str:
    return " ".join(" ".join(engineering_filter_lines(root)).split())


def render_default_filter(root: Path) -> str:
    return 'default-filter = """\n' + "\n".join(engineering_filter_lines(root)) + '\n"""\n'


def engineering_filter_drift(root: Path) -> str | None:
    """None when .config/nextest.toml carries the generated default-filter."""
    config = root / NEXTEST_CONFIG
    text = config.read_text(encoding="utf-8")
    match = _DEFAULT_FILTER.search(text)
    if match is None:
        return f"{NEXTEST_CONFIG} has no default-filter"
    expected = engineering_filter(root)
    actual = " ".join(tomllib.loads(text)["profile"]["default"]["default-filter"].split())
    if actual != expected:
        return (
            f"{NEXTEST_CONFIG} default-filter is stale; regenerate it with "
            "`python3 scripts/evidence_audit.py rust-engineering-filter --write`"
        )
    return None


# ------------------------------------------------- engineering-lane target selection
#
# Nextest compiles every selected test target before it applies the default-filter, so
# a target whose every test the filter excludes is built for nothing. The engineering
# lane names the integration targets that hold at least one engineering test instead:
# a non-ignored `#[test]` compiled under the lane's features that the generated
# default-filter does not exclude. Lib, bin and example targets stay selected as before.

_FILTER_CLAUSE = re.compile(
    r"\(package\(=([^)\s]+)\) and (?:kind\(lib\)|binary\(=([^)\s]+)\)) and "
    r"test\((?:=([^)\s]+)|/(.+?)/)\)\)"
)
_TEST_ATTR = re.compile(r"#\[\s*(?:tokio\s*::\s*)?test\s*(?:\(|\])")
_IGNORE_ATTR = re.compile(r"#\[\s*ignore\b")
# A test attribute other than `#[test]`/`#[tokio::test]` (`#[rstest]`, `#[test_case(..)]`):
# this reader does not expand it, so its target is kept.
_OTHER_TEST_ATTR = re.compile(r"#\[\s*((?:\w+\s*::\s*)*\w*test\w*)\s*[\](]")
ENGINEERING_TARGET_KINDS = ("--lib", "--bins", "--examples")


def default_filter_exclusions(root: Path) -> dict[tuple[str, str], list[re.Pattern]]:
    """The (package, target) -> excluded libtest names of the committed default-filter.

    The default-filter is generated from the registries and drift-checked, so reading
    it applies exactly the rows nextest applies."""
    text = (root / NEXTEST_CONFIG).read_text(encoding="utf-8")
    expression = tomllib.loads(text)["profile"]["default"]["default-filter"]
    excluded: dict[tuple[str, str], list[re.Pattern]] = defaultdict(list)
    clauses = 0
    for match in _FILTER_CLAUSE.finditer(expression):
        package, binary, exact, pattern = match.groups()
        excluded[(package, binary or "lib")].append(
            re.compile(re.escape(exact) + r"\Z" if exact else pattern)
        )
        clauses += 1
    if clauses != expression.count("package("):
        raise ValueError(f"{NEXTEST_CONFIG}: default-filter has a clause this reader cannot parse")
    return excluded


def _cfg_value(predicate: str, features: set[str]) -> bool | None:
    """Evaluate a cfg predicate (whitespace removed); None when it depends on more than features."""
    if predicate == "test":
        return True
    if m := re.fullmatch(r'feature="([^"]*)"', predicate):
        return m[1] in features
    m = re.fullmatch(r"(all|any|not)\((.*)\)", predicate)
    if not m:
        return None
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(m[2]):
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            parts.append(m[2][start:i])
            start = i + 1
    parts.append(m[2][start:])
    values = [_cfg_value(part, features) for part in parts if part]
    if m[1] == "not":
        return None if len(values) != 1 or values[0] is None else not values[0]
    if m[1] == "all":
        return False if False in values else (None if None in values else True)
    return True if True in values else (None if None in values else False)


def _attrs_compiled(attrs: list[str], features: set[str]) -> bool | None:
    """False when a `cfg` compiles the item out, None when that depends on more than features."""
    result: bool | None = True
    for attr in attrs:
        inner = re.sub(r"\s+", "", attr)
        if m := re.fullmatch(r"#!?\[cfg\((.*)\)\]", inner):
            value = _cfg_value(m[1], features)
            if value is False:
                return False
            if value is None:
                result = None
    return result


def _attrs_ignored(attrs: list[str], features: set[str]) -> bool | None:
    result: bool | None = False
    for attr in attrs:
        inner = re.sub(r"\s+", "", attr)
        if _IGNORE_ATTR.match(inner):
            return True
        if (m := re.fullmatch(r"#\[cfg_attr\((.*)\)\]", inner)) and "ignore" in m[1]:
            predicate = m[1].split(",", 1)[0]
            value = _cfg_value(predicate, features)
            if value:
                return True
            if value is None:
                result = None
    return result


def _member_manifests(root: Path) -> dict[str, tuple[Path, dict]]:
    workspace = load_toml(root / "Cargo.toml")
    members = {}
    for member in workspace["workspace"]["members"]:
        manifest = load_toml(root / member / "Cargo.toml")
        members[manifest["package"]["name"]] = (root / member, manifest)
    return members


def _member_dependencies(manifest: dict, workspace: dict, members: set[str], *, dev: bool):
    """(dependency key, member name, optional, default features, features) per member dependency."""
    tables = [manifest.get("dependencies", {}), manifest.get("build-dependencies", {})]
    if dev:
        tables.append(manifest.get("dev-dependencies", {}))
    for target in manifest.get("target", {}).values():
        tables += [target.get("dependencies", {}), target.get("build-dependencies", {})]
        if dev:
            tables.append(target.get("dev-dependencies", {}))
    shared = workspace.get("workspace", {}).get("dependencies", {})
    for table in tables:
        for key, spec in table.items():
            spec = spec if isinstance(spec, dict) else {"version": spec}
            base = shared.get(key, {}) if spec.get("workspace") else {}
            base = base if isinstance(base, dict) else {}
            name = spec.get("package", base.get("package", key))
            if name not in members:
                continue
            yield (
                key,
                name,
                bool(spec.get("optional", False)),
                bool(base.get("default-features", spec.get("default-features", True))),
                [*base.get("features", []), *spec.get("features", [])],
            )


def lane_features(root: Path, selected: list[str], requested: list[str]) -> dict[str, set[str]]:
    """The features Cargo enables on each workspace member for one lane, without Cargo.

    Selected members build with their defaults, the requested features, and the features
    their normal, build and dev dependencies ask of other members; reached members add
    what their own normal and build dependencies ask. Over-approximation only selects a
    target Cargo then skips, so optional dependencies count once anything names them."""
    members = _member_manifests(root)
    workspace = load_toml(root / "Cargo.toml")
    enabled: dict[str, set[str]] = defaultdict(set)
    todo: list[tuple[str, str]] = [(package, "default") for package in selected]
    for feature in requested:
        package, _, name = feature.rpartition("/")
        todo.extend((package, name) for package in ([package] if package else selected))
    reached: set[str] = set()
    pending = list(selected)
    while todo or pending:
        while pending:
            package = pending.pop()
            if package in reached or package not in members:
                continue
            reached.add(package)
            for _, dependency, _, default, features in _member_dependencies(
                members[package][1], workspace, set(members), dev=package in selected
            ):
                pending.append(dependency)
                todo.extend((dependency, f) for f in (["default"] if default else []) + features)
        if not todo:
            break
        package, feature = todo.pop()
        if package not in members or feature in enabled[package]:
            continue
        enabled[package].add(feature)
        manifest = members[package][1]
        keys = {key: name for key, name, *_ in _member_dependencies(manifest, workspace, set(members), dev=True)}
        for entry in manifest.get("features", {}).get(feature, []):
            if entry.startswith("dep:"):
                continue
            if "/" in entry:
                key, _, name = entry.partition("/")
                key = key.rstrip("?")
                if key in keys:
                    todo.append((keys[key], name))
                    pending.append(keys[key])
            else:
                todo.append((package, entry))
    return {package: enabled.get(package, set()) for package in members}


def _package_test_targets(directory: Path, manifest: dict) -> list[tuple[str, Path, list[str]]]:
    """(name, root file, required features) of every `cargo test` integration target."""
    entries = [entry for entry in manifest.get("test", []) if entry.get("test", True)]
    if manifest.get("package", {}).get("autotests", True):
        explicit = {entry["name"] for entry in entries}
        tests = directory / "tests"
        found = sorted(tests.glob("*.rs")) + sorted(tests.glob("*/main.rs"))
        for path in found:
            name = path.stem if path.name != "main.rs" else path.parent.name
            if name not in explicit:
                entries.append({"name": name, "path": path.relative_to(directory).as_posix()})
    targets = []
    for entry in entries:
        path = entry.get("path")
        if path is None:
            single = directory / "tests" / f"{entry['name']}.rs"
            path = single if single.is_file() else directory / "tests" / entry["name"] / "main.rs"
        targets.append((entry["name"], directory / path, list(entry.get("required-features", []))))
    return targets


def target_engineering_tests(
    root_file: Path, package: str, target: str, features: set[str],
    excluded: dict[tuple[str, str], list[re.Pattern]],
) -> tuple[list[str], list[str]]:
    """(engineering test names, reasons the static reading is unsure) for one test target.

    An unsure reading (a test a macro generates, an `include!`, a cfg beyond features,
    an unresolvable name) is reported so the caller keeps the target."""
    from test_evidence import libtest_name, rust_file_attrs, rust_items, target_modules

    patterns = excluded.get((package, target), [])
    root_attrs = rust_file_attrs(rust_items(root_file)[0])
    engineering, unsure = [], []
    for path in target_modules(root_file.resolve(), root_file.resolve().parent.parent):
        masked, items = rust_items(path)
        skel = masked.skeleton
        if re.search(r"\binclude!\s*\(", skel):
            unsure.append(f"{path.name}: include!")
        file_attrs = [*root_attrs, *rust_file_attrs(masked)]
        for other in _OTHER_TEST_ATTR.finditer(skel):
            if re.sub(r"\s+", "", other[1]) not in ("test", "tokio::test"):
                unsure.append(f"{path.name}: #[{other[1]}] is not read")
        if _attrs_compiled(file_attrs, features) is False:
            continue
        macros = [it.body for it in items if it.kind == "macro"]
        fns = {it.start: it for it in items if it.kind == "fn"}
        starts = sorted(fns)
        blocks = [it for it in items if it.kind == "mod"]
        for marker in _TEST_ATTR.finditer(skel):
            if any(start < marker.start() < end for start, end in macros):
                # A test a macro generates: it is ignored only when the template says so.
                run = re.match(r"(?:\s*#\[[^\]]*\]|\s*\$\(\s*#\[\$\w+\]\s*\)\*)*", skel[marker.end():])
                before = skel[max(0, marker.start() - 200):marker.start()]
                if not (_IGNORE_ATTR.search(run[0]) or re.search(r"#\[\s*ignore\b[^\]]*\]\s*\Z", before)):
                    unsure.append(f"{path.name}: a macro generates a non-ignored #[test]")
                continue
            index = bisect.bisect_right(starts, marker.start())
            item = fns[starts[index]] if index < len(starts) else None
            if item is None or not any(_TEST_ATTR.match(re.sub(r"\s+", "", a)) for a in item.attrs):
                unsure.append(f"{path.name}: #[test] on an item this reader does not resolve")
                continue
            attrs = [*file_attrs, *item.attrs]
            attrs += [a for b in blocks if b.body[0] < item.start < b.body[1] for a in b.attrs]
            compiled, ignored = _attrs_compiled(attrs, features), _attrs_ignored(item.attrs, features)
            if compiled is False or ignored is True:
                continue
            if compiled is None or ignored is None:
                unsure.append(f"{path.name}::{item.name}: cfg beyond features")
            try:
                name = libtest_name(path, item.name, root_file)
            except ValueError:
                unsure.append(f"{path.name}::{item.name}: unresolved module path")
                continue
            if not any(p.fullmatch(name) for p in patterns):
                engineering.append(name)
    return engineering, unsure


def engineering_targets(root: Path, packages: list[str], features: list[str]) -> dict:
    """Per selected package, the integration targets the engineering lane must build."""
    members = _member_manifests(root)
    unknown = sorted(set(packages) - members.keys())
    if unknown:
        raise ValueError(f"not workspace members: {', '.join(unknown)}")
    enabled = lane_features(root, packages, features)
    excluded = default_filter_exclusions(root)
    report = {}
    for package in packages:
        directory, manifest = members[package]
        rows = []
        for name, root_file, required in _package_test_targets(directory, manifest):
            row = {"target": name, "selected": False, "engineering": 0, "unsure": []}
            if not set(required) <= enabled[package]:
                row["skipped"] = f"requires features {sorted(set(required) - enabled[package])}"
            elif not root_file.is_file():
                row["unsure"] = [f"{root_file} is missing"]
            else:
                tests, row["unsure"] = target_engineering_tests(
                    root_file, package, name, enabled[package], excluded
                )
                row["engineering"] = len(tests)
            row["selected"] = bool(row["engineering"] or row["unsure"]) and "skipped" not in row
            rows.append(row)
        report[package] = rows
    return report


def engineering_target_args(report: dict, shard: tuple[int, int] = (1, 1)) -> list[str]:
    """Cargo target selection: lib, bins, examples and each selected integration target once.

    `--test NAME` selects that name in every selected package, so a name a package needs
    must not name, in another selected package, a target whose features are missing.
    Shard K of N takes every Nth integration target in name order, starting at the Kth;
    shard 1 also takes lib, bins and examples."""
    selected = {row["target"] for rows in report.values() for row in rows if row["selected"]}
    clashes = sorted(
        f"{package}::{row['target']}" for package, rows in report.items()
        for row in rows if row["target"] in selected and "skipped" in row
    )
    if clashes:
        raise ValueError(
            "a selected target name also names a target whose required features are off: "
            + ", ".join(clashes)
        )
    index, count = shard
    args = list(ENGINEERING_TARGET_KINDS) if index == 1 else []
    for name in sorted(selected)[index - 1 :: count]:
        args += ["--test", name]
    return args


def _cargo_selection(argv: list[str], root: Path) -> tuple[list[str], list[str], argparse.Namespace]:
    """(packages, features) from the package and feature arguments of a cargo command."""
    parser = argparse.ArgumentParser(prog="evidence_audit.py rust-engineering-targets")
    parser.add_argument("--workspace", action="store_true")
    parser.add_argument("-p", "--package", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("-F", "--features", action="append", default=[])
    parser.add_argument("--junit", type=Path, help="fail when a target that ran tests in this nextest JUnit report is dropped")
    parser.add_argument("--report", action="store_true", help="print the per-target reading instead of arguments")
    parser.add_argument("--shard", default="1/1", help="K/N: the Kth of N disjoint selections (shard 1 adds lib, bins, examples)")
    args = parser.parse_args(argv)
    members = list(_member_manifests(root))
    if args.workspace:
        packages = [m for m in members if m not in set(args.exclude)]
    else:
        packages = args.package
    if not packages:
        parser.error("select packages with --workspace [--exclude P] or -p P")
    features = [f for value in args.features for f in re.split(r"[\s,]+", value) if f]
    return packages, features, args


def junit_dropped(report: dict, junit: Path) -> list[str]:
    """`package::target` suites that ran a test in `junit` but the selection drops."""
    import xml.etree.ElementTree as ET

    dropped = []
    rows = {(p, row["target"]): row for p, rs in report.items() for row in rs}
    for suite in ET.parse(junit).getroot().iter("testsuite"):
        package, _, target = suite.attrib["name"].partition("::")
        row = rows.get((package, target))
        if row is not None and not row["selected"] and int(suite.attrib.get("tests", 0)):
            dropped.append(suite.attrib["name"])
    return sorted(dropped)


def rust_engineering_targets_main(argv: list[str], root: Path = REPO_ROOT) -> int:
    packages, features, args = _cargo_selection(argv, root)
    report = engineering_targets(root, packages, features)
    if args.junit:
        dropped = junit_dropped(report, args.junit)
        if dropped:
            print("dropped targets that ran tests: " + ", ".join(dropped), file=sys.stderr)
            return 1
    if args.report:
        print(json.dumps(report, indent=2))
        return 0
    match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", args.shard)
    if match is None or int(match[1]) > int(match[2]):
        print(f"--shard {args.shard}: expected K/N with 1 <= K <= N", file=sys.stderr)
        return 2
    print(" ".join(engineering_target_args(report, (int(match[1]), int(match[2])))))
    return 0


def main() -> int:
    if sys.argv[1:2] == ["rust-engineering-targets"]:
        return rust_engineering_targets_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command",
        choices=(
            "report",
            "rust-measurement-filter",
            "rust-measurement-simulation-filter",
            "rust-engineering-filter",
            "verification-filter",
        ),
    )
    parser.add_argument("--listing", type=Path, help="Verify classified assertions in a nextest JSON listing")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--check", action="store_true", help="rust-engineering-filter: fail when nextest.toml has drifted")
    parser.add_argument("--write", action="store_true", help="rust-engineering-filter: regenerate nextest.toml")
    args = parser.parse_args()
    if args.command == "rust-engineering-filter":
        if args.write:
            config = REPO_ROOT / NEXTEST_CONFIG
            text = config.read_text(encoding="utf-8")
            if _DEFAULT_FILTER.search(text) is None:
                raise ValueError(f"{NEXTEST_CONFIG} has no default-filter to replace")
            config.write_text(
                _DEFAULT_FILTER.sub(lambda _: render_default_filter(REPO_ROOT), text, count=1),
                encoding="utf-8",
                newline="\n",
            )
            return 0
        if args.check:
            drift = engineering_filter_drift(REPO_ROOT)
            if drift:
                print(drift, file=sys.stderr)
            return int(bool(drift))
        print(engineering_filter(REPO_ROOT))
        return 0
    if args.command in ("rust-measurement-filter", "rust-measurement-simulation-filter"):
        rows = (
            registered_measurement_acceptance(REPO_ROOT)
            if args.command == "rust-measurement-filter"
            else registered_measurement_simulations(REPO_ROOT)
        )
        if not rows:
            raise ValueError("measurement selection is empty")
        if args.listing:
            problems = measurement_discovery_problems(rows, json.loads(args.listing.read_text(encoding="utf-8")))
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
        print(nextest_selection(rows))
        return 0
    if args.command == "verification-filter":
        rust_rows = verification_rust_rows(REPO_ROOT)
        if args.listing:
            problems = measurement_discovery_problems(rust_rows, json.loads(args.listing.read_text(encoding="utf-8")))
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return 1
        print(nextest_selection(rust_rows))
        return 0
    report = build_report(REPO_ROOT)
    print(json.dumps(report, indent=2) if args.json else render(report), end="\n")
    return int(
        args.strict
        and (
            any(c["gaps"] for c in report["claims"])
            or any(f["gaps"] for f in report["fixtures"])
            or any(
                p["algorithm_section_review"]
                not in ("reviewed_with_limits", "justified_non_algorithm_mapping")
                for p in report["provenance"]
            )
            or bool(report["route_evidence_ledger_findings"])
            or bool(report["verification_test_registry_findings"])
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
