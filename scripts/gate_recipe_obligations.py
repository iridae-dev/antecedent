#!/usr/bin/env python3
"""Cross-check checked-recipe obligations with the support matrix.

A checked recipe owes a route obligation and a test obligation. Identification
and calibration stay on the explicit support in ``support_cells.toml``. Refusal reasons describe a coordinate after its applicability and earned standing are known. Obligations for a supported cell are that
cell's estimators and checked-execution citations. An estimator the support
matrix does not list is not support. A matrix estimator that is only the
calibration join is not a recipe obligation.

``scripts/gate_checked_execution.py`` still fails when a supported route bypasses
its retained program, and ``scripts/gate_compiled_path.py`` owns the lowering checks.
This script does not replace either check.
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


import json
import tomllib
from pathlib import Path

AXIS = ("query", "graph_class", "structure", "inference", "validation")
RULE_AXES = (
    ("queries", "query"),
    ("graph_classes", "graph_class"),
    ("structures", "structure"),
    ("inferences", "inference"),
    ("validations", "validation"),
)
IDENTIFICATION = (
    "evidence_kind",
    "evidence_test",
    "evidence_assertion",
    "known_truth_fixture",
)
CALIBRATION = ("calibration", "calibration_reason", "calibration_estimators")
OBLIGATION_KEYS = frozenset({"routes", "tests"})


def coordinate(cell: dict) -> str:
    return ":".join(str(cell.get(key)) for key in AXIS)


def rule_values(rule: dict, name: str) -> tuple:
    raw = rule.get(name)
    if not raw:
        return ()
    return tuple(raw)


def rule_key(rule: dict) -> tuple:
    return tuple(rule_values(rule, name) for name, _cell in RULE_AXES) + (rule.get("reason"),)


def rule_matches(rule: dict, cell: dict) -> bool:
    for rule_key_name, cell_key in RULE_AXES:
        allowed = rule.get(rule_key_name)
        if not allowed:
            continue
        if cell.get(cell_key) not in allowed:
            return False
    return True


def standing(cell: dict, closed_rules: list[dict], na_rules: list[dict], supported: set[str]) -> str:
    """Follow compiler applicability and support before looking up an explanation."""
    if any(rule_matches(rule, cell) for rule in na_rules):
        return "not_applicable"
    if coordinate(cell) in supported:
        return "supported"
    if any(rule_matches(rule, cell) for rule in closed_rules):
        return "closed"
    return "unsupported"


def emit_obligations(row: dict) -> dict:
    """Route and test obligations copied from a supported row.

    Identification and calibration fields on ``row`` are not copied.
    """
    routes = []
    for estimator in row.get("estimators") or []:
        routes.append({key: row.get(key) for key in AXIS} | {"estimator": estimator})
    tests = []
    for entry in row.get("checked_execution") or []:
        if not isinstance(entry, dict):
            tests.append(entry)
            continue
        tests.append(
            {
                "estimator": entry.get("estimator"),
                "test": entry.get("test"),
                "assertion": entry.get("assertion"),
            }
        )
    return {"routes": routes, "tests": tests}


def _strings(values) -> list[str] | None:
    if not isinstance(values, list) or not values:
        return None
    if not all(isinstance(value, str) and value.strip() for value in values):
        return None
    return values


def cross_check(
    supported_rows: list[dict],
    matrix_supported: list[dict],
    closed_rules: list[dict],
    na_rules: list[dict],
    *,
    closed_snapshot: list[dict] | None = None,
    na_snapshot: list[dict] | None = None,
    axes: dict[str, list[str]] | None = None,
    cite=None,
) -> list[str]:
    """Problems in the obligation cross-check. Empty means the records agree."""
    problems: list[str] = []
    if closed_snapshot is not None and [rule_key(rule) for rule in closed_rules] != [
        rule_key(rule) for rule in closed_snapshot
    ]:
        problems.append("support_refusal_reasons.toml does not match support_matrix.json closed_rules")
    if na_snapshot is not None and [rule_key(rule) for rule in na_rules] != [
        rule_key(rule) for rule in na_snapshot
    ]:
        problems.append("support_n_a.toml does not match support_matrix.json na_rules")

    matrix_by: dict[str, dict] = {}
    for cell in matrix_supported:
        key = coordinate(cell)
        if key in matrix_by:
            problems.append(f"{key}: support matrix lists this supported coordinate twice")
        matrix_by[key] = cell
    supported_keys = {coordinate(row) for row in supported_rows}
    if len(supported_keys) != len(supported_rows):
        problems.append("support_cells.toml lists a coordinate twice")
    missing = sorted(set(matrix_by) - supported_keys)
    extra = sorted(supported_keys - set(matrix_by))
    for key in missing:
        problems.append(f"{key}: support matrix supports a route the support table does not")
    for key in extra:
        query = key.split(":", 1)[0]
        problems.append(f"{query}: support table names {key}, which the support matrix does not")

    for row in supported_rows:
        key = coordinate(row)
        query = str(row.get("query"))
        label = f"{query} ({key})"
        status = standing(row, closed_rules, na_rules, supported_keys)
        if status == "not_applicable":
            problems.append(f"{label} is not_applicable and is not support")
            continue
        matrix = matrix_by.get(key)
        if matrix is None:
            continue
        estimators = _strings(row.get("estimators"))
        matrix_estimators = _strings(matrix.get("estimators"))
        route_estimator = matrix.get("route_estimator")
        if estimators is None or matrix_estimators is None or not isinstance(route_estimator, str):
            problems.append(f"{label}: supported obligations need estimators and a route estimator")
            continue
        obligations = emit_obligations(row)
        if set(obligations) != OBLIGATION_KEYS:
            problems.append(
                f"{label}: a recipe emitted something other than route and test obligations"
            )
        for field in IDENTIFICATION + CALIBRATION:
            if field in obligations:
                problems.append(f"{label}: recipe obligations include explicit {field}")
        named = [item.get("estimator") for item in obligations["routes"]]
        if named != estimators:
            problems.append(f"{label} is supported for {estimators}")
        if route_estimator not in estimators:
            problems.append(f"{label} is supported for route estimator {route_estimator}")
        invented = [item for item in estimators if item not in matrix_estimators]
        if invented:
            problems.append(f"{label} is supported on the support matrix for {matrix_estimators}")
        tests = obligations["tests"]
        test_names = []
        for entry in tests:
            if not isinstance(entry, dict):
                problems.append(f"{label}: checked execution entry is not a citation")
                continue
            estimator, test_rel, assertion = (
                entry.get("estimator"),
                entry.get("test"),
                entry.get("assertion"),
            )
            if not all(
                isinstance(value, str) and value.strip()
                for value in (estimator, test_rel, assertion)
            ):
                problems.append(f"{label} is supported for {estimators}")
                continue
            test_names.append(estimator)
            if estimator not in matrix_estimators:
                problems.append(
                    f"{label} is supported on the support matrix for {matrix_estimators}"
                )
            if cite is not None:
                for problem in cite(test_rel, assertion):
                    problems.append(f"{label}::estimator={estimator}: {problem}")
        if sorted(test_names) != sorted(estimators):
            problems.append(f"{label} is supported for {estimators}")
        extras = [item for item in matrix_estimators if item not in estimators]
        for estimator in extras:
            if any(
                isinstance(entry, dict) and entry.get("estimator") == estimator for entry in tests
            ):
                problems.append(
                    f"{label} is supported for {estimators}; {estimator} stays on the matrix record"
                )

    if axes:
        # Derive the expected standing directly from the recorded predicates,
        # independently of standing() and rule_matches(). Probe every coordinate,
        # including overlaps, rather than selecting witnesses with the code under test.
        from itertools import product

        expected_closed = closed_snapshot if closed_snapshot is not None else closed_rules
        expected_na = na_snapshot if na_snapshot is not None else na_rules

        def applies(rule, cell):
            return all(not rule.get(plural) or cell[axis] in rule[plural]
                       for plural, axis in RULE_AXES)

        for values in product(*(axes[key] for key in AXIS)):
            cell = dict(zip(AXIS, values, strict=True))
            if any(applies(rule, cell) for rule in expected_na):
                expected = "not_applicable"
            elif coordinate(cell) in supported_keys:
                expected = "supported"
            elif any(applies(rule, cell) for rule in expected_closed):
                expected = "closed"
            else:
                expected = "unsupported"
            actual = standing(cell, closed_rules, na_rules, supported_keys)
            if actual != expected:
                problems.append(f"{coordinate(cell)}: expected {expected}, standing {actual}")
    return problems


def matrix_alignment_problems(root: Path, cite=None) -> list[str]:
    """Load the records the support-matrix gate already reads and cross-check them."""
    supported_rows = tomllib.loads(
        (root / "assurance" / "support" / "support_cells.toml").read_text(encoding="utf-8")
    ).get("cell", [])
    closed_rules = tomllib.loads(
        (root / "assurance" / "support" / "support_refusal_reasons.toml").read_text(encoding="utf-8")
    ).get("closed", [])
    na_rules = tomllib.loads(
        (root / "assurance" / "support" / "support_n_a.toml").read_text(encoding="utf-8")
    ).get("n_a", [])
    axes_doc = tomllib.loads((root / "assurance" / "support" / "support_axes.toml").read_text(encoding="utf-8"))
    matrix = json.loads(
        (root / "crates" / "antecedent" / "data" / "support_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    axes = {
        "query": list(axes_doc["queries"]),
        "graph_class": list(axes_doc["graph_classes"]),
        "structure": list(axes_doc["structures"]),
        "inference": list(axes_doc["inferences"]),
        "validation": list(axes_doc["validations"]),
    }
    return cross_check(
        supported_rows,
        matrix.get("supported") or [],
        closed_rules,
        na_rules,
        closed_snapshot=matrix.get("closed_rules") or [],
        na_snapshot=matrix.get("na_rules") or [],
        axes=axes,
        cite=cite,
    )


def main() -> None:
    from _repo import REPO_ROOT, ensure_scripts_on_path

    ensure_scripts_on_path()
    import test_evidence  # noqa: E402

    problems = matrix_alignment_problems(
        REPO_ROOT, cite=test_evidence.checked_execution_citation_problems
    )
    if problems:
        print(f"FAIL: recipe obligations: {len(problems)} cross-check failure(s)", flush=True)
        for problem in problems:
            print(f"FAIL: {problem}", flush=True)
        raise SystemExit(1)
    print("recipe obligations match the support matrix", flush=True)


if __name__ == "__main__":
    main()
