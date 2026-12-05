#!/usr/bin/env python3
"""Project the checked unit index into Rust test work without invoking Cargo.

Verify the committed index with gate_evidence_closure.py before using this plan
for a release. Planning does not grant evidence or write either ledger.

A unit owes a measured product only when the committed index says it publishes:
a unit every traced return of which carried no scorable product does not
(`unit_index.traced_no_product`).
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


import argparse
import json
from collections import defaultdict
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import scientific_target_feature_args
from measurement_groups import calibration_test
from measurement_runner import build_features, load_groups
from measurement_status import load_records
from collect_coverage_records import measurement_product
from verification_records import all_verification_rows, locate, rust_execution_info
from test_evidence import rust_items, rust_test_declaration_problems, rust_test_features
from unit_index import OUT


def science_selectors(root: Path) -> dict:
    selectors = defaultdict(list)
    for row in all_verification_rows(root):
        path = root / row["evidence_test"]
        name = row["evidence_assertion"]
        if rust_test_declaration_problems(path, name, features=True, allow_ignored=True):
            continue
        try:
            selector = locate(root, row)["selector"]
            exact = rust_execution_info(root, row)
        except ValueError:
            continue
        cargo = root / "crates" / exact["crate"] / "Cargo.toml"
        extra = scientific_target_feature_args(cargo, exact["target"])
        features = sorted(set(extra[1].split(","))) if extra else []
        if not set(rust_test_features(path, name)).issubset(features):
            continue
        declaration = next(item for item in rust_items(path)[1]
                           if item.kind == "fn" and item.name == name)
        item = {
            "package": exact["crate"], "target_args": exact["target"],
            "features": features, "libtest": exact["libtest"],
            "ignored": any("".join(attr.split()).startswith("#[ignore")
                           for attr in declaration.attrs),
        }
        if item not in selectors[selector]:
            selectors[selector].append(item)
    for selector, item in recorded_selectors(root).items():
        if selector not in selectors:
            selectors[selector].append(item)
    return {key: values[0] for key, values in selectors.items() if len(values) == 1}


def recorded_selectors(root: Path) -> dict:
    """Exact runs of recorded Rust passes by their `crate::target::path` selector.

    A method unit owns recorded passes that no claim row cites, so its assertions are known
    only by the record's selector. The run is the record's own target."""
    import tomllib
    from evidence_audit import _recorded_lib_libtest_name

    path = root / "assurance/verification/records.toml"
    if not path.is_file():
        return {}
    out = {}
    for record in tomllib.loads(path.read_text(encoding="utf-8")).get("record", []):
        crate, target, *rest = record["test"].split("::")
        if not rest:
            continue
        libtest = "::".join(rest)
        if target == "lib":
            libtest = _recorded_lib_libtest_name(root, crate, rest) or libtest
        target_args = ["--lib"] if target == "lib" else ["--test", target]
        extra = scientific_target_feature_args(root / "crates" / crate / "Cargo.toml", target_args)
        out[record["test"]] = {
            "package": crate, "target_args": target_args,
            "features": sorted(set(extra[1].split(","))) if extra else [],
            "libtest": libtest, "ignored": False,
        }
    return out


def assay_selectors(root: Path, records: list[dict]) -> dict:
    groups_by_target = defaultdict(list)
    groups = load_groups(root)
    flags = build_features(root, groups)
    for group in groups:
        groups_by_target[group.package, group.target].append(group)
    result = {}
    for record in records:
        definition = calibration_test(record["test"], root)
        if definition is None:
            continue
        package, target, full = definition.selector
        matching = [group for group in groups_by_target[package, target]
                    if group.ignored == definition.ignored
                    and set(definition.features).issubset(group.features)]
        exact = [g for g in matching if full in (g.tests or ())]
        if not exact:
            exact = [g for g in matching if g.tests is None]
        if len(exact) == 1 and not exact[0].assays:
            group = exact[0]
            result[record["id"]] = {
                "package": package,
                "target_args": ["--lib"] if target == "lib" else ["--test", target],
                "features": flags[group.build_target],
                "libtest": full,
                "ignored": group.ignored,
                "group": group.label,
                "grid": group.grid,
            }
    recorded = {row["id"]: row for row in records}
    for group in groups:
        if not group.assays:
            continue
        assert group.tests is not None and len(group.tests) == 1
        test = group.tests[0]
        for unit, product, assay in group.assays:
            name = f"{group.source}::{test}"
            if (old := recorded.get(assay)) is not None and (
                old["test"] != name or measurement_product(old) != product
                or old.get("result_unit") not in (None, unit.split(":", 1))
            ):
                raise ValueError(f"{assay}: source declaration differs from its recorded measurement")
            result[assay] = {
                "package": group.package, "target_args": ["--test", group.target],
                "features": flags[group.build_target], "libtest": test,
                "ignored": group.ignored, "group": group.label, "grid": group.grid,
                "declared_unit": unit, "declared_product": product,
            }
    return result


def unpublished_assay_units(assays: dict, publishers: set[str]) -> dict[str, list[str]]:
    """Declared capability assay owners that no production code publishes, with their assays.

    `publishers` is the compiler's own capability inventory
    (`gate_support.compiled_capability_publishers`: the compiled route table, the static
    `UnitId` owners used at a standalone `begin_publication` boundary, and the raw native
    products). A capability outside it never returns a result naming it, so its assay can
    only be rejected by the collector ("names a unit without executing it"). Matrix,
    graphless and construction units publish through the main compiler by row.
    """
    out: dict[str, list[str]] = defaultdict(list)
    for assay, selector in sorted(assays.items()):
        kind, _, ident = selector.get("declared_unit", "").partition(":")
        if kind == "capability" and ident not in publishers:
            out[f"{kind}:{ident}"].append(assay)
    return dict(out)


def plan(index: dict, assertions: dict, assays: dict, *,
         publishers: set[str] | None = None) -> dict:
    unpublished = unpublished_assay_units(assays, publishers) if publishers is not None else {}
    work = []
    by_build = defaultdict(set)
    declared = defaultdict(dict)
    for assay, selector in assays.items():
        if owner := selector.get("declared_unit"):
            declared[owner][assay] = selector["declared_product"]

    def add(unit, lane, state, record=None, product=None, historical=()):
        unit_id = f"{unit['kind']}:{unit['id']}"
        exact = (assertions if lane == "verification" else assays).get(record)
        if exact is not None and lane == "measurement" and "declared_unit" in exact and (
            exact["declared_unit"], exact["declared_product"]
        ) != (unit_id, product):
            exact = None
        item = {
            "unit": unit_id,
            "lane": lane,
            "state": state,
            "record": record,
            "product": product,
            "status": "runnable" if exact is not None else "missing_definition",
            "selector": exact,
        }
        if exact is not None:
            item["reason"] = "flagged_evidence" if state == "flagged" else "evidence_owed"
            if exact.get("declared_unit") in unpublished:
                # The collector will reject this tally unless the unit really publishes: the
                # definitions check and the earn readiness report fail on it.
                item["publisher_inventory"] = "absent"
        elif lane == "verification":
            item["reason"] = (
                "unresolved_assertion_selector" if record and "::" in record
                else "missing_independent_assertion"
            )
        elif historical:
            item["reason"] = "historical_assays_lack_eligible_return"
            item["historical_assays"] = [
                {"record": ident, "selector": assays.get(ident)} for ident in historical
            ]
        elif record is not None:
            item["reason"] = "unresolved_assay_selector"
        elif product is not None:
            item["reason"] = "missing_assay_declaration"
        else:
            item["reason"] = "missing_product_declaration"
        work.append(item)
        if exact is not None:
            config = (lane, exact["package"], tuple(exact["target_args"]), tuple(exact.get("features", ())))
            by_build[config].add(exact["libtest"])

    for unit in index["units"]:
        if unit["claim"] is None:
            continue
        science = unit["state"]["verification"]
        if science in {"owed", "flagged"}:
            for assertion in unit["verification_owed"] or [None]:
                add(unit, "verification", science, assertion)
        if not unit["publishes_product"]:
            # The unit is in the index. Every traced return carried no scorable product, so
            # it owes no product of its own. An assay whose source names it still runs.
            owner_id = f"{unit['kind']}:{unit['id']}"
            performance_assays = unit.get("performance_assays", {})
            for assay, product in declared.pop(owner_id, {}).items():
                state = performance_assays.get(assay, "owed")
                if state in {"owed", "flagged"}:
                    add(unit, "measurement", state, assay, product)
            continue
        unbound = declared.pop(f"{unit['kind']}:{unit['id']}", {})
        products = {
            product: {"assays": list(state["assays"]), "state": state["state"]}
            for product, state in unit.get("performance_products", {}).items()
        }
        owners = {assay: product for product, state in products.items() for assay in state["assays"]}
        for assay, product in unbound.items():
            if assay in owners and owners[assay] != product:
                raise ValueError(f"{assay}: source declaration names a different performance product")
            owned = products.setdefault(product, {"assays": [], "state": "owed"})["assays"]
            if assay not in owned:
                owned.append(assay)
        performance = unit["state"]["measurement_evidence"]
        performance_assays = unit.get("performance_assays", {})
        assigned = set()
        for product, obligation in products.items():
            assigned.update(obligation["assays"])
            for assay in obligation["assays"]:
                state = performance_assays.get(assay, "owed")
                if state in {"owed", "flagged"}:
                    add(unit, "measurement", state, assay, product)
            if not obligation["assays"] and obligation["state"] in {"owed", "flagged"}:
                add(unit, "measurement", obligation["state"], product=product)
        for assay, state in performance_assays.items():
            if assay not in assigned and state in {"owed", "flagged"}:
                add(unit, "measurement", state, assay)
        if not products and not performance_assays and performance in {"owed", "flagged"}:
            # A record whose assay names another unit is that unit's return, not a
            # historical assay of this one.
            owner_id = f"{unit['kind']}:{unit['id']}"
            historical = []
            for slot in unit.get("measurement", ()):
                ident = index["records"][slot]
                owner = (assays.get(ident) or {}).get("declared_unit")
                if owner not in (None, owner_id):
                    continue
                historical.append(ident)
            add(unit, "measurement", performance, historical=historical)
    if declared:
        raise ValueError(f"source assays name unknown publishing units: {sorted(declared)}")
    builds = [
        {"lane": lane, "package": package, "target_args": args, "features": features,
         "libtests": sorted(selectors)}
        for (lane, package, args, features), selectors in sorted(by_build.items())
    ]
    document = {"work": work, "builds": builds}
    if publishers is not None:
        document["unpublished_assay_units"] = unpublished
    return document


def current_plan() -> dict:
    from gate_support import compiled_capability_publishers

    index = json.loads(OUT.read_bytes())
    return plan(index, science_selectors(ROOT), assay_selectors(ROOT, load_records()),
                publishers=compiled_capability_publishers(ROOT))


def check_definitions(document: dict | None = None) -> int:
    """1 when an owed unit or product lacks an exact runnable definition, or a declared assay
    names a capability absent from the compiler's publisher inventory (its tally would be
    rejected by the collector after the measurement was spent)."""
    document = current_plan() if document is None else document
    unpublished = document.get("unpublished_assay_units", {})
    for unit, assays in sorted(unpublished.items()):
        print(f"measurement {unit}: absent from the compiler's publisher inventory; "
              f"{len(assays)} declared assay(s), e.g. {assays[0]}")
    missing = [row for row in document["work"] if row["status"] == "missing_definition"]
    for row in missing[:20]:
        print(f"{row['lane']} {row['unit']}: {row['reason']} for "
              f"{row['record'] or row['product'] or 'unit'}")
    print(f"Earning definitions: {len(missing)} unresolved, {len(unpublished)} unit(s) absent from the "
          f"publisher inventory, {len(document['builds'])} runnable build groups")
    return int(bool(missing or unpublished))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-definitions", action="store_true",
                        help="fail when an owed unit or product lacks an exact runnable definition")
    args = parser.parse_args()
    document = current_plan()
    if not args.check_definitions:
        print(json.dumps(document, sort_keys=True))
        return 0
    return check_definitions(document)


if __name__ == "__main__":
    raise SystemExit(main())
