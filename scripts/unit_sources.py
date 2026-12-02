#!/usr/bin/env python3
"""The claim sources of evidence units and how an execution link credits them (ADR 0031, 0032).

A unit exists because the compiler lowers it (`derived_units`, the generated unit files). Its
claim source is that derived row merged with the text of the one claim that selects it
(`assurance/support/claims.toml`) and, for a capability unit, the engineering fields of its
`assurance/support/capability_records.toml` row and the native publication it declares in Rust.
The claim digest of a unit covers that row without its record attachments: execution links, not
rows, attach records.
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


import hashlib
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPABILITIES = "assurance/support/capability_records.toml"
CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
# Record attachments a claim row may still carry. They are excluded from the claim digest and
# never read as calibration: a unit's records are the ones its execution links name.
ATTACHMENTS = frozenset({
    "calibration",
    "measurement_suite",
    "historical_coverage_records",
    "coverage_records",
    "allocated_coverage_records",
    "inherited_coverage_records",
    "candidate_coverage_records",
})
# The selector of a claim is how it reaches the unit, not part of what the unit states.
CLAIM_SELECTORS = frozenset({"units"})
INDEPENDENT_ROLES = frozenset({"truth", "parity", "positive"})
REACHED = ("executed", "returned", "cited", "declared")


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def cell_ident(cell: dict) -> str:
    return "/".join(str(cell.get(axis)) for axis in CELL_AXES)


def graphless_ident(row: dict) -> str:
    return f"{row['family']}:{row['design']}:{row['method']}:{row['inference_claim']}"


def claim_sources() -> dict[tuple[str, str], dict]:
    """(kind, id) -> the claim-source row of every unit the compiler lowers."""
    import check_claims
    import derived_units as du

    claims = check_claims.claim_of(ROOT)

    def text(key: tuple[str, str]) -> dict:
        claim = claims.get(key, {})
        return {k: v for k, v in claim.items() if k not in CLAIM_SELECTORS}

    rows: dict[tuple[str, str], dict] = {}
    for ident, row in du.matrix(ROOT).items():
        rows[("matrix", ident)] = {**row, **text(("matrix", ident))}
    for ident, row in du.graphless(ROOT).items():
        rows[("graphless", ident)] = {**row, **text(("graphless", ident))}
    records = {
        str(record["id"]): record
        for record in tomllib.loads((ROOT / CAPABILITIES).read_text(encoding="utf-8")).get("record", [])
    }
    from gate_support import raw_native_claims

    raw = raw_native_claims(ROOT)
    for ident in du.capabilities(ROOT):
        key = ("capability", ident)
        record = {**raw.get(key, {}), **records.get(ident, {}), **text(key)}
        rows[key] = {"id": ident, **record}
    return rows


def unit_key(text: str) -> tuple[str, str]:
    kind, _, ident = text.partition(":")
    return kind, ident


def claim(row: dict) -> dict:
    """A claim source without its record attachments, which execution links replace."""
    kept = {k: v for k, v in row.items() if k not in ATTACHMENTS}
    if isinstance(kept.get("inference_outputs"), list):
        kept["inference_outputs"] = [
            {k: v for k, v in output.items() if k not in ATTACHMENTS} if isinstance(output, dict) else output
            for output in kept["inference_outputs"]]
    return kept


def unit_digest(sources: dict[tuple[str, str], dict], unit: tuple[str, str]) -> str | None:
    if unit[0] == "construction":
        from unit_index import construction_binding

        cell, _, key = unit[1].partition("#")
        row = sources.get(("matrix", cell))
        if row is None or not key:
            return None
        binding = construction_binding(row, key)
        if binding is None:
            return None
        return digest({"construction": unit[1], "cell": claim(row), "definition": binding})
    row = sources.get(unit)
    return digest(claim(row)) if row is not None else None


def capability_checks(record: dict) -> list[str]:
    """The `path::name` checks a capability record's independent fixtures cite."""
    checks = []
    for fixture in record.get("fixtures") or []:
        if fixture.get("role") in INDEPENDENT_ROLES and fixture.get("evidence_test"):
            if fixture.get("evidence_assertion"):
                checks.append(f"{fixture['evidence_test']}::{fixture['evidence_assertion']}")
    return checks


def reached_units(entry: dict) -> list[tuple[str, str]]:
    """The units a link entry reaches: executed by its test, cited by a claim source, or named
    by a record below the facade (a declaration above it names an executed unit)."""
    return list(dict.fromkeys(tuple(u) for field in REACHED for u in entry.get(field, [])))


def is_alias(key: tuple[str, str], row: dict) -> bool:
    """A capability record standing for cells or rows, whose evidence is theirs."""
    return key[0] == "capability" and bool(row.get("matrix_units") or row.get("graphless_units"))


def credits(entry: dict, key: tuple[str, str]) -> bool:
    """A returned result or an assertion selects its own unit across all unit kinds."""
    chosen = {tuple(u) for u in entry.get("declared", [])}
    if chosen:
        return key in chosen
    witnessed = {tuple(u) for field in ("returned", "cited") for u in entry.get(field, [])}
    if witnessed:
        return key in witnessed
    ran = {tuple(u) for u in entry.get("executed", [])}
    refused = {tuple(u) for u in entry.get("refused", [])}
    return ran == {key} and not refused
