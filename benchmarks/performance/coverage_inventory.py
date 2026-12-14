#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Audit exact benchmark unit labels against Antecedent's published unit inventory."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
INVENTORY = HERE.parents[1] / "assurance" / "unit_index.json"
SAMPLES = (
    "reference-run-ddc24cabb2.json",
    "route-stage-samples-ddc24cabb2.json",
    "survival-samples-ddc24cabb2.json",
    "capability-gap-samples-ddc24cabb2.json",
)


def scientific_labels(value):
    """Yield the labels emitted by the benchmark, without inferring route identities."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "scientific_unit" and isinstance(child, str):
                yield child
            else:
                yield from scientific_labels(child)
    elif isinstance(value, list):
        for child in value:
            yield from scientific_labels(child)


def family(unit):
    separator = {"matrix": "/", "construction": "/", "graphless": ":", "capability": "."}
    return unit["id"].partition(separator[unit["kind"]])[0]


def main():
    units = json.loads(INVENTORY.read_text(encoding="utf-8"))["units"]
    sources = {}
    for filename in SAMPLES:
        data = json.loads((HERE / filename).read_text(encoding="utf-8"))
        sources[filename] = set(scientific_labels(data))
    labels = set().union(*sources.values())

    index = {f"{unit['kind']}:{unit['id']}": unit for unit in units}
    by_id = Counter(unit["id"] for unit in units)
    matches = set()
    for unit_key, unit in index.items():
        unambiguous = by_id[unit["id"]] == 1
        if unit_key in labels or (unambiguous and unit["id"] in labels):
            matches.add(unit_key)

    products = Counter()
    units_with_ids = Counter()
    for key, unit in index.items():
        group = (unit["kind"], family(unit))
        products[group] += int(unit["publishes_product"])
        units_with_ids[group] += int(key in matches)

    print("| Inventory group | Product-publishing units | Raw benchmark unit IDs |")
    print("| --- | ---: | ---: |")
    for group, total in sorted(products.items()):
        kind, name = group
        print(f"| {kind} / `{name}` | {total:,} | {units_with_ids[group]:,} |")
    print(f"| **Total** | **{sum(products.values()):,}** | **{len(matches):,}** |\n")
    for key in sorted(matches):
        print(f"- `{key}`")
    matchable_labels = set(matches) | {
        index[key]["id"] for key in matches if by_id[index[key]["id"]] == 1
    }
    for label in sorted(labels - matchable_labels):
        print(f"- Unmatched raw label `{label}`")


if __name__ == "__main__":
    main()
