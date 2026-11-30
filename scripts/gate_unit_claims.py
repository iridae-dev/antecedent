#!/usr/bin/env python3
"""Every publisher the compiler can reach owes a scientific check and a calibration declaration.

A publisher is an `EstimatorId`, a `PlanRoute` the lowering table or a program family
introduces, a support-matrix cell, a graphless row, or an `owner` row of
assurance/support/compiled_path.toml. The declaration is a calibration list, a coverage record the
unit names or the unit index (assurance/unit_index.json) links to it, or an explicit
`no_interval_reported` / `estimator_grid_not_measured` reason. A unit that publishes no
sampling interval declares nothing. A name with neither is a missing publisher: the claim
is owed. The declaration is an annotation; it never decides whether a unit runs. A flagged
pass is a different failure and is not decided here.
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


import functools
import json
import re
import sys
from pathlib import Path

import gate_support
import unit_index
from _repo import load_toml
from calibration_source_groups import source_groups

ROOT = Path(__file__).resolve().parents[1]
NO_INTERVAL = "no_interval_reported"
UNMEASURED = "estimator_grid_not_measured"
REASONS = {NO_INTERVAL, UNMEASURED}
# A structural envelope or an assumption range is deterministic; it has no coverage.
INTERVAL_ROUTES = {"interval"}
MEASURED_KEYS = (
    "calibration",
    "calibration_records",
    "coverage_records",
    "allocated_coverage_records",
    "inherited_coverage_records",
    "candidate_coverage_records",
)
FAMILY_ROW = re.compile(r'^\s+([A-Z][A-Za-z0-9]*) => \w+, unit "([^"]*)";', re.M)
LOWERING_ROW = re.compile(r"^\s+([A-Z][A-Za-z0-9]*) => (\w+) as \w+,", re.M)
OWED = "claim is owed"
INTERVAL_WORD = re.compile(
    r"(?<![a-z])(intervals?|bands?|quantiles?|(confidence|credible)[ _](sets?|regions?))(?![a-z])"
)


def publishes_interval(row: dict) -> bool:
    claims = " ".join(str(row.get(key) or "") for key in ("inference_claim", "claim")).lower()
    if INTERVAL_WORD.search(claims):
        return True
    return any(route.get("claim") in INTERVAL_ROUTES for route in row.get("routes") or [])


@functools.cache
def _index(root: Path) -> dict[tuple[str, str], int]:
    """(kind, id) -> how many coverage records the unit index links to the unit."""
    path = root / "assurance" / "unit_index.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(u["kind"], u["id"]): len(u["calibration"]) for u in data["units"]}


def claim_measured(root: Path, kind: str, ident: str) -> bool:
    """A coverage record measures the unit (assurance/unit_index.json)."""
    return bool(_index(root).get((kind, ident)))


def contradicted(root: Path, kind: str, ident: str, row: dict) -> str | None:
    """A unit that states it measured nothing while a coverage record measures it."""
    if row.get("calibration_reason") != UNMEASURED:
        return None
    count = _index(root).get((kind, ident), 0)
    if not count:
        return None
    return f"{kind} {ident}: states {UNMEASURED} but {count} coverage record(s) measure it"


def _declaration(row: dict, measured: bool = False) -> bool:
    if measured or any(row.get(key) for key in MEASURED_KEYS):
        return True
    if row.get("calibration_reason") in REASONS or row.get("interval") == ["none"]:
        return True
    return not publishes_interval(row)


def _check(row: dict) -> bool:
    if row.get("evidence_test") and row.get("evidence_assertion"):
        return True
    if row.get("fixtures"):
        return True
    return bool(row.get("known_truth_test") or row.get("independent_check"))


def unit_claim_problems(root: Path = ROOT) -> list[str]:
    problems = gate_support.raw_native_publication_problems(root)
    cells = load_toml(root / "assurance/support/support_cells.toml").get("cell", [])
    graphless = load_toml(root / "assurance/support/support_graphless.toml").get("support", [])
    records = {
        record["id"]: record
        for record in load_toml(root / "assurance/support/capability_records.toml").get("record", [])
    }
    source_declared = {
        owner
        for group in source_groups(root).values()
        for owner, _, _ in group.get("assays", ())
    }

    def declared(kind: str, ident: str, row: dict) -> bool:
        return (
            f"{kind}:{ident}" in source_declared
            or _declaration(row, claim_measured(root, kind, ident))
        )

    def publisher(unit: str) -> bool:
        record = records.get(unit)
        return record is not None and _check(record) and declared("capability", unit, record)

    named: set[str] = set()
    for ident in sorted(gate_support.standalone_capability_publishers(root, problems=problems)):
        if not publisher(ident):
            problems.append(f"standalone capability {ident}: {OWED}")
    for cell in cells:
        named.update(cell.get("estimators") or [])
        ident = gate_support.cell_ident(cell)
        if not _check(cell) or not declared("matrix", ident, cell):
            problems.append(f"cell {ident}: {OWED}")
        problems.extend(filter(None, [contradicted(root, "matrix", ident, cell)]))
    # A graphless route an owner may name: one with a row that holds its claim.
    claimed_routes: set[str] = set()
    for row in graphless:
        named.update(row.get("estimators") or [])
        ident = gate_support.graphless_ident(row)
        if not _check(row) or not declared("graphless", ident, row):
            problems.append(f"graphless {ident}: {OWED}")
        elif isinstance(row.get("route"), str):
            claimed_routes.add(row["route"])
        problems.extend(filter(None, [contradicted(root, "graphless", ident, row)]))
    text = (root / "crates/antecedent/src/strategy_table/ids.rs").read_text(encoding="utf-8")
    for wire in gate_support.parse_estimators(text):
        if wire not in named:
            problems.append(f"estimator {wire}: {OWED}")
    families = (root / "crates/antecedent/src/analysis/lowering/program_families.rs").read_text(
        encoding="utf-8"
    )
    family_names = {name for name, _unit in FAMILY_ROW.findall(families)}
    for name, unit in FAMILY_ROW.findall(families):
        if not publisher(unit):
            problems.append(f"route {name}: {OWED}")
    lowering = (root / "crates/antecedent/src/analysis/lowering/registry.rs").read_text(
        encoding="utf-8"
    )
    bound = {
        row["lowering"]
        for row in load_toml(root / "assurance/support/supported_routes.toml").get("route", [])
    }
    graphless_routes = {row.get("route") for row in graphless if isinstance(row.get("route"), str)}
    emitted = set(bound) | graphless_routes | family_names
    for ident, record in records.items():
        problems.extend(filter(None, [contradicted(root, "capability", ident, record)]))
        if publisher(ident):
            emitted.update(record.get("plan_routes") or [])
    modalities = unit_index.temporal_modality_checks(root)
    checked_constructions = {
        ident.partition("#")[2] for (kind, ident), check in unit_index.construction_units({
            ("matrix", gate_support.cell_ident(cell)): cell for cell in cells
        }, root=root).items() if kind == "construction" and check is not None
    }
    declared_lowerings = {name for name, _ in LOWERING_ROW.findall(lowering)}
    for route, (key, _, references) in modalities.items():
        if (route not in declared_lowerings or key not in checked_constructions
                or any(gate_support.test_problems(*check.rsplit("::", 1)) for check, _ in references)):
            problems.append(f"temporal modality route {route}: {OWED}")
    emitted.update(modalities.keys())
    for name in sorted(declared_lowerings):
        if name in emitted:
            continue
        problems.append(f"route {name}: {OWED}")
    manifest = load_toml(root / "assurance/support/compiled_path.toml")
    for section in ("row", "python", "verdict"):
        for row in manifest.get(section, []):
            if row.get("disposition") != "owner":
                continue
            unit = str(row.get("unit") or "")
            if unit in family_names or unit in bound or unit in claimed_routes:
                continue
            if not publisher(unit):
                problems.append(f"owner {row.get('path') or row.get('key')}: {OWED}")
    return problems


def _self_test() -> None:
    interval = {"inference_claim": "95% interval"}
    assert not _declaration(interval)
    assert _declaration(interval, measured=True)
    assert _declaration({**interval, "calibration_reason": UNMEASURED})
    assert _declaration({**interval, "calibration_reason": NO_INTERVAL})
    for key in MEASURED_KEYS:
        assert _declaration({**interval, key: ["cov.x"]}), key
    assert _declaration({"interval": ["none"], "inference_claim": "interval"})
    assert _declaration({"inference_claim": "point estimate"})
    assert _declaration({"inference_claim": "identified set of offsets on the dataset"})
    assert not _declaration({"inference_claim": "a credible set"})
    assert not _declaration({"inference_claim": "effect_pointwise_95_student_interval"})
    assert not _declaration({"routes": [{"claim": "interval"}]})
    assert _declaration({"routes": [{"claim": "assumption_range"}]})
    assert _declaration({"routes": [{"claim": "structural_envelope"}]})
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "parity").mkdir()
        (root / "assurance" / "unit_index.json").write_text(json.dumps({"units": [
            {"kind": "graphless", "id": "a:b", "calibration": [0]},
            {"kind": "graphless", "id": "a:c", "calibration": []},
        ]}), encoding="utf-8")
        unmeasured = {"calibration_reason": UNMEASURED}
        assert contradicted(root, "graphless", "a:b", unmeasured)
        assert not contradicted(root, "graphless", "a:c", unmeasured)
        assert not contradicted(root, "graphless", "a:b", {"calibration_reason": NO_INTERVAL})
        assert not contradicted(root, "graphless", "a:d", unmeasured)
    print("unit claim gate self-test ok")


def main() -> int:
    if "--self-test" in sys.argv:
        _self_test()
        return 0
    found = unit_claim_problems()
    if found:
        print(f"unit claims: {len(found)} publisher(s) owe a claim", file=sys.stderr)
        for problem in found:
            print(f"FAIL: {problem}", file=sys.stderr)
        return 1
    print("unit claims: compiler publishers declare ownership and evidence obligations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
