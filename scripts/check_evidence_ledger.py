#!/usr/bin/env python3
"""Audit the route-to-evidence ledger.

Frozen cells may allocate pending evidence. Implemented cells may not.
"""

from __future__ import annotations

import sys

from _repo import REPO_ROOT as ROOT
from _repo import load_toml
from route_behaviour import load_stage_routes, route_status

LEDGER = ROOT / "assurance/verification/evidence_ledger.toml"
RECORDS = ROOT / "assurance/support/capability_records.toml"
STAGES = ROOT / "assurance/support/transport_stages.toml"

ORACLE_KINDS = {
    "semantic_contract",
    "enumerated_finite_law",
    "closed_form",
    "paper_example",
    "external_package",
    "pending_independent_oracle",
}


def problems(cells: list[dict], records: list[dict], stages: list[dict],
             lowered: set[str] | None = None) -> list[str]:
    """`lowered`: the capability units a compiled route runs under (default: the derived units);
    a ledger cell of one of them must not be pending."""
    if lowered is None:
        import derived_units

        lowered = derived_units.lowered()
    errors: list[str] = []
    expected = {
        (record["id"], route["name"]): (record, route)
        for record in records
        for route in record["routes"]
    }
    stage_by_route: dict[str, list[dict]] = {}
    for stage in stages:
        stage_by_route.setdefault(stage["route"], []).append(stage)
    seen: set[tuple[str, str]] = set()
    for cell in cells:
        key = (cell.get("id"), cell.get("route"))
        if key in seen:
            errors.append(f"{key}: duplicate ledger row")
            continue
        seen.add(key)
        if key not in expected:
            errors.append(f"{key}: no matching capability route")
            continue
        record, route = expected[key]
        prefix = f"{record['id']} {route['name']}"
        if cell.get("parity_registry") != "assurance/support/capability_records.toml":
            errors.append(f"{prefix}: parity_registry must be assurance/support/capability_records.toml")
        for field in ("support_registry", "executing_gate"):
            if field in cell:
                errors.append(f"{prefix}: {field} is a constant of the gate, not of the cell")
        matches = stage_by_route.get(route["name"], [])
        if not any(
            stage.get("stage") == route["stage"]
            and stage.get("status") == route_status(route)
            and (route_status(route) != "closed" or stage.get("reason_code") == route["reason_code"])
            for stage in matches
        ):
            errors.append(f"{prefix}: no matching stage status and reason code")
        fixtures = {(fixture["id"], fixture["role"]) for fixture in record["fixtures"]}
        if (cell.get("positive_fixture"), "positive") not in fixtures:
            errors.append(f"{prefix}: positive_fixture is not owned by record")
        if (cell.get("artifact_consumer_fixture"), "artifact") not in fixtures:
            errors.append(f"{prefix}: artifact_consumer_fixture is not owned by record")
        provenance = cell.get("algorithm_provenance")
        if (
            not isinstance(provenance, list)
            or not provenance
            or any(
                not isinstance(path, str)
                or not path.startswith("assurance/verification/provenance/")
                and not path.startswith("pending:assurance/verification/provenance/")
                for path in provenance
            )
        ):
            errors.append(f"{prefix}: algorithm_provenance must list record paths or pending paths")
            provenance = []
        for path in provenance:
            if not path.startswith("pending:") and not (ROOT / path).is_file():
                errors.append(f"{prefix}: missing algorithm provenance {path}")
        if cell.get("oracle_kind") not in ORACLE_KINDS:
            errors.append(f"{prefix}: unknown oracle_kind")
        for field in (
            "oracle_inputs",
            "expected_values",
            "tolerance",
            "calibration",
            "provider_trust",
            "exact_request_verification",
        ):
            if not isinstance(cell.get(field), str) or not cell[field].strip():
                errors.append(f"{prefix}: {field} is required")
        coverage = record.get("coverage_records", [])
        if coverage and any(item not in cell.get("calibration", "") for item in coverage):
            errors.append(f"{prefix}: calibration omits a capability coverage coordinate")
        if not coverage and cell.get("calibration", "").startswith("cov."):
            errors.append(f"{prefix}: undeclared calibration coordinate")
        if record["id"] in lowered:
            if any(path.startswith("pending:") for path in provenance):
                errors.append(f"{prefix}: implemented cell has pending provenance")
            for field in ("oracle_kind", "oracle_inputs", "expected_values", "tolerance"):
                if str(cell.get(field, "")).startswith("pending"):
                    errors.append(f"{prefix}: implemented cell has pending {field}")
            if cell.get("provider_trust") == "native_route_pending_evidence":
                errors.append(f"{prefix}: implemented cell has pending provider trust")
    scoped = {cell.get("id") for cell in cells}
    for key in expected.keys() - seen:
        if not cells or key[0] in scoped:
            errors.append(f"{key}: supported route missing from evidence ledger")
    return errors


def self_test() -> None:
    record = {
        "id": "distribution.test",
        "capability": "distribution.test",
        "routes": [
            {
                "name": "test.route",
                "stage": "consume",
                "status": "closed",
                "reason_code": "not_supported",
            }
        ],
        "fixtures": [
            {"id": "test.positive", "role": "positive"},
            {"id": "test.artifact", "role": "artifact"},
        ],
    }
    stage = {
        "route": "test.route",
        "stage": "consume",
        "status": "closed",
        "reason_code": "not_supported",
    }
    cell = {
        "id": "distribution.test",
        "route": "test.route",
        "algorithm_provenance": ["pending:assurance/verification/provenance/test.toml"],
        "parity_registry": "assurance/support/capability_records.toml",
        "positive_fixture": "test.positive",
        "oracle_kind": "pending_independent_oracle",
        "oracle_inputs": "pending inputs",
        "expected_values": "pending values",
        "tolerance": "pending tolerance",
        "calibration": "point_only_no_interval",
        "artifact_consumer_fixture": "test.artifact",
        "provider_trust": "native_route_pending_evidence",
        "exact_request_verification": "not_applicable_no_external_provider",
    }
    assert not problems([cell], [record], [stage], set())
    assert any("duplicate" in item for item in problems([cell, cell], [record], [stage], set()))
    assert any("missing from evidence ledger" in item for item in problems([], [record], [stage], set()))
    assert any("no matching stage" in item for item in problems([cell], [record], [], set()))
    assert any(
        "pending provenance" in item
        for item in problems([cell], [record], [stage], {"distribution.test"})
    )
    print("evidence ledger self-test: ok")


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    if len(sys.argv) != 1:
        raise SystemExit("usage: check_evidence_ledger.py [--self-test]")
    ledger = load_toml(LEDGER)
    if ledger.get("version") != 1 or "release" in ledger:
        print("evidence ledger: unsupported header", file=sys.stderr)
        return 1
    records = load_toml(RECORDS)["record"]
    stages = load_stage_routes(ROOT, STAGES)
    errors = problems(ledger["cell"], records, stages)
    if errors:
        print("\n".join(f"FAIL: {error}" for error in errors), file=sys.stderr)
        return 1
    print(f"evidence ledger: {len(ledger['cell'])} owned routes checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
