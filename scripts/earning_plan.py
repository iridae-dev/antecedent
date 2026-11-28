#!/usr/bin/env python3
"""Project the checked unit index into Rust test work without invoking Cargo.

Verify the committed index with unit_index.py --check before using this plan
for a release. Planning does not grant evidence or write either ledger.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from _repo import REPO_ROOT as ROOT
from _repo import cargo_target_feature_args
from calibration_groups import calibration_selector
from calibration_runner import load_groups
from calibration_status import load_records
from scientific_records import all_scientific_rows, locate, rust_execution_info
from test_evidence import rust_test_declaration_problems, rust_test_features
from unit_index import OUT


def science_selectors(root: Path) -> dict:
    selectors = defaultdict(list)
    for row in all_scientific_rows(root):
        path = root / row["evidence_test"]
        if rust_test_declaration_problems(path, row["evidence_assertion"], features=True):
            continue
        try:
            selector = locate(root, row)["selector"]
            exact = rust_execution_info(root, row)
        except ValueError:
            continue
        cargo = root / "crates" / exact["crate"] / "Cargo.toml"
        extra = cargo_target_feature_args(cargo, exact["target"])
        target_features = extra[1].split(",") if extra else []
        features = sorted(set(target_features) | set(rust_test_features(path, row["evidence_assertion"])))
        item = {
            "package": exact["crate"], "target_args": exact["target"],
            "features": features, "libtest": exact["libtest"],
        }
        if item not in selectors[selector]:
            selectors[selector].append(item)
    return {key: values[0] for key, values in selectors.items() if len(values) == 1}


def assay_selectors(root: Path, records: list[dict]) -> dict:
    groups_by_target = defaultdict(list)
    for group in load_groups(root):
        groups_by_target[group.package, group.target].append(group)
    result = {}
    for record in records:
        selector = calibration_selector(record["test"])
        if selector is None:
            continue
        package, target, full = selector
        groups = groups_by_target[package, target]
        exact = [g for g in groups if full in (g.tests or ())]
        if not exact:
            exact = [g for g in groups if g.tests is None]
        if len(exact) == 1:
            group = exact[0]
            result[record["id"]] = {
                "package": package,
                "target_args": ["--lib"] if target == "lib" else ["--test", target],
                "features": list(group.features),
                "libtest": full,
                "ignored": group.ignored,
                "group": group.label,
                "grid": group.grid,
            }
    return result


def plan(index: dict, assertions: dict, assays: dict) -> dict:
    work = []
    by_build = defaultdict(set)

    def add(unit, lane, state, record=None, product=None):
        exact = (assertions if lane == "scientific" else assays).get(record)
        item = {
            "unit": f"{unit['kind']}:{unit['id']}",
            "lane": lane,
            "state": state,
            "record": record,
            "product": product,
            "status": "runnable" if exact is not None else "missing_definition",
            "selector": exact,
        }
        work.append(item)
        if exact is not None:
            config = (lane, exact["package"], tuple(exact["target_args"]), tuple(exact.get("features", ())))
            by_build[config].add(exact["libtest"])

    for unit in index["units"]:
        if unit["claim"] is None:
            continue
        science = unit["state"]["scientific"]
        if science in {"owed", "flagged"}:
            for assertion in unit["scientific_owed"] or [None]:
                add(unit, "scientific", science, assertion)
        if not unit["publishes_product"]:
            continue
        performance = unit["state"]["calibration_evidence"]
        assigned = set()
        for product, obligation in unit.get("performance_products", {}).items():
            assigned.update(obligation["assays"])
            for assay in obligation["assays"]:
                state = unit["performance_assays"].get(assay, "owed")
                if state in {"owed", "flagged"}:
                    add(unit, "calibration", state, assay, product)
            if not obligation["assays"] and obligation["state"] in {"owed", "flagged"}:
                add(unit, "calibration", obligation["state"], product=product)
        for assay, state in unit.get("performance_assays", {}).items():
            if assay not in assigned and state in {"owed", "flagged"}:
                add(unit, "calibration", state, assay)
        if (not unit.get("performance_products") and not unit.get("performance_assays")
                and performance in {"owed", "flagged"}):
            add(unit, "calibration", performance)
    builds = [
        {"lane": lane, "package": package, "target_args": args, "features": features,
         "libtests": sorted(selectors)}
        for (lane, package, args, features), selectors in sorted(by_build.items())
    ]
    return {"work": work, "builds": builds}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-definitions", action="store_true",
                        help="fail when an owed unit or product lacks an exact runnable definition")
    args = parser.parse_args()
    index = json.loads(OUT.read_bytes())
    document = plan(index, science_selectors(ROOT), assay_selectors(ROOT, load_records()))
    if not args.check_definitions:
        print(json.dumps(document, sort_keys=True))
        return 0
    missing = [row for row in document["work"] if row["status"] == "missing_definition"]
    for row in missing[:20]:
        print(f"{row['lane']} {row['unit']}: missing exact definition for {row['record'] or row['product'] or 'unit'}")
    print(f"Earning definitions: {len(missing)} unresolved, {len(document['builds'])} runnable build groups")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
