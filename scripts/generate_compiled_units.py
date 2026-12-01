#!/usr/bin/env python3
"""Generate the unit constants of the compiled routes and the direct Python statuses.

Writes crates/antecedent/src/support/units_generated.rs: one `pub(crate) const` per capability
unit a compiled route runs under, read from the Rust tables that bind routes to units: the
`unit "..."` of every `program_families!` row and `ROUTE_UNITS` in the lowering registry.
`unit_of` reads the same tables at run time (`capability_route_units`).

Writes assurance/support/generated/capability_units.toml: every capability unit derived from
code. A unit is the unit of a compiled route above; a raw native product (`raw_products!`); a
capability owner of assurance/support/compiled_path.toml; or a Rust publication site
(`support_units.publication_units`: `UnitId::new("…")`, a publication helper called with a unit,
a `("unit", "antecedent.…")` unit and entry pair). The routes and raw products are checked
against the Rust tables by crates/antecedent/tests/matrix_recipes.rs.

Writes python/antecedent/_direct_status.py: one constant per `[[direct_status]]` row of
assurance/support/compiled_units.toml, the support verdict a direct (uncompiled) Python result
reports, so no Python module carries a verdict literal of its own.

    python3 scripts/generate_compiled_units.py           # write the files
    python3 scripts/generate_compiled_units.py --check   # fail when a file is not current
"""

from __future__ import annotations

import re
import sys

from _repo import REPO_ROOT as ROOT
from _repo import load_toml

SOURCE = ROOT / "assurance/support/compiled_units.toml"
FAMILIES = ROOT / "crates/antecedent/src/analysis/lowering/program_families.rs"
REGISTRY = ROOT / "crates/antecedent/src/analysis/lowering/registry.rs"
RUST = ROOT / "crates/antecedent/src/support/units_generated.rs"
UNITS = ROOT / "assurance/support/generated/capability_units.toml"
RAW_NATIVE = ROOT / "crates/antecedent/src/support/raw_native.rs"
COMPILED_PATH = ROOT / "assurance/support/compiled_path.toml"
PYTHON = ROOT / "python/antecedent/_direct_status.py"
_STATUS = re.compile(r"^[a-z][A-Za-z0-9_]*$")
_RESULT = re.compile(r"^python/antecedent/[\w/]+\.py::[A-Z]\w*$")
_FAMILY_ROW = re.compile(r'^\s*(\w+) => \w+, unit "([^"]*)";', re.M)
_ROUTE_UNITS = re.compile(r"pub\(crate\) const ROUTE_UNITS: &\[\(&str, &str\)\] = &\[(.*?)\n\];", re.S)
_PAIR = re.compile(r'\("(\w+)", "([^"]+)"\)')


def const_name(unit: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", unit).strip("_").upper()


def route_units(root=ROOT) -> dict[str, str]:
    """`PlanRoute::as_str` name -> capability unit, from `program_families!` and `ROUTE_UNITS`."""
    families = (root / FAMILIES.relative_to(ROOT)).read_text(encoding="utf-8")
    registry = (root / REGISTRY.relative_to(ROOT)).read_text(encoding="utf-8")
    bound: dict[str, str] = {}
    for route, unit in _FAMILY_ROW.findall(families):
        if not unit:
            sys.exit(f"{FAMILIES.name}: program family {route} names no unit")
        bound[route] = unit
    table = _ROUTE_UNITS.search(registry)
    if table is None:
        sys.exit(f"{REGISTRY.name}: ROUTE_UNITS not found")
    for route, unit in _PAIR.findall(table.group(1)):
        if route in bound:
            sys.exit(f"{REGISTRY.name}: {route} is bound twice")
        bound[route] = unit
    return bound


def render(routes: dict[str, str]) -> str:
    units = sorted(set(routes.values()))
    names = {unit: const_name(unit) for unit in units}
    if len(set(names.values())) != len(units):
        sys.exit("two unit ids map to one constant name")
    lines = [
        "//! The capability unit constants of the compiled routes, generated from the unit keys of",
        "//! `program_families!` and `ROUTE_UNITS` (crates/antecedent/src/analysis/lowering) by",
        "//! `scripts/generate_compiled_units.py`. Do not edit.",
        "//",
        "// SPDX-License-Identifier: MIT OR Apache-2.0",
        "",
        "#![allow(dead_code, reason = \"a unit constant is read once a module binds its route\")]",
        "",
        "use super::unit::UnitId;",
        "",
    ]
    for unit in units:
        one = f'pub(crate) const {names[unit]}: UnitId = UnitId::new("{unit}");'
        if len(one) <= 100:  # the width rustfmt leaves on one line
            lines.append(one)
        else:
            lines.append(f"pub(crate) const {names[unit]}: UnitId =")
            lines.append(f'    UnitId::new("{unit}");')
    lines += [
        "",
        "/// The unit whose support status gates the compiled route `route`, by its",
        "/// `PlanRoute::as_str` name.",
        "#[must_use]",
        "pub(crate) fn unit_of(route: &str) -> Option<UnitId> {",
        "    crate::analysis::lowering::capability_route_units()",
        "        .find(|(name, _)| *name == route)",
        "        .map(|(_, unit)| UnitId::new(unit))",
        "}",
        "",
    ]
    return "\n".join(lines)


def load_direct_statuses() -> list[dict]:
    """Fixed labels for direct results that have no support decision."""
    rows = load_toml(SOURCE).get("direct_status") or []
    seen: set[str] = set()
    for row in rows:
        status = row.get("status")
        if not isinstance(status, str) or not _STATUS.match(status):
            sys.exit(f"{SOURCE.name}: a [[direct_status]] row needs an identifier-like `status`: {row}")
        if status == "supported" or status.startswith("supported_"):
            sys.exit(f"{SOURCE.name}: fixed direct status {status!r} cannot grant support")
        if status in seen:
            sys.exit(f"{SOURCE.name}: direct status {status!r} is listed twice")
        seen.add(status)
        if not str(row.get("meaning") or "").strip():
            sys.exit(f"{SOURCE.name}: direct status {status!r} needs a `meaning`")
        results = row.get("results")
        if not results or not all(isinstance(r, str) and _RESULT.match(r) for r in results):
            sys.exit(
                f"{SOURCE.name}: direct status {status!r} needs `results`, each "
                "`python/antecedent/<module>.py::<ResultClass>`"
            )
    if len({const_name(row["status"]) for row in rows}) != len(rows):
        sys.exit("two direct statuses map to one constant name")
    return sorted(rows, key=lambda row: row["status"])


def render_python(rows: list[dict]) -> str:
    lines = [
        '"""Support verdicts of the direct (uncompiled) Python results.',
        "",
        "Generated from ``assurance/support/compiled_units.toml`` (``[[direct_status]]``) by",
        "``scripts/generate_compiled_units.py``. Do not edit.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
    ]
    for row in rows:
        meaning = " ".join(str(row["meaning"]).split())
        results = ", ".join(sorted(r.split("::", 1)[1] for r in row["results"]))
        lines.append(f"# {row['status']}: {meaning}")
        lines.append(f"# Reported by: {results}.")
        lines.append(f'{const_name(row["status"])} = "{row["status"]}"')
        lines.append("")
    return "\n".join(_wrap_comments(lines)).rstrip("\n") + "\n"


def _wrap_comments(lines: list[str], width: int = 100) -> list[str]:
    out: list[str] = []
    for line in lines:
        if not line.startswith("# ") or len(line) <= width:
            out.append(line)
            continue
        words = line[2:].split(" ")
        current = "#"
        for word in words:
            if len(current) + 1 + len(word) > width and current != "#":
                out.append(current)
                current = "#  "
            current += " " + word
        out.append(current)
    return out


def raw_product_units(root=ROOT) -> list[str]:
    """The unit of every `raw_products!` row."""
    text = (root / RAW_NATIVE.relative_to(ROOT)).read_text(encoding="utf-8")
    body = text[text.index("raw_products! {"):]
    return sorted(set(re.findall(r'^\s*\w+ => "([^"]+)",', body, re.M)))


def compiled_path_owners(routes: dict[str, str], root=ROOT) -> list[str]:
    """The capability units the owner rows of compiled_path.toml name; an owner naming a
    compiled route stands for that route's unit."""
    owners = set()
    for row in load_toml(root / COMPILED_PATH.relative_to(ROOT)).get("row", []):
        unit = row.get("unit")
        if row.get("disposition") != "owner" or not unit:
            continue
        if "." in unit:
            owners.add(unit)
        elif unit in routes:
            owners.add(routes[unit])
    return sorted(owners)


def render_units(routes: dict[str, str]) -> str:
    from support_units import publication_units

    raw = raw_product_units()
    owners = compiled_path_owners(routes)
    sites = sorted(publication_units(ROOT))
    units = sorted({*routes.values(), *raw, *owners, *sites})

    def array(name: str, values: list[str]) -> list[str]:
        return [f"{name} = [", *(f'  "{value}",' for value in values), "]"]

    return "\n".join([
        "# Generated by scripts/generate_compiled_units.py from code; never edited.",
        "#",
        "# raw_products: the units of raw_products! (crates/antecedent/src/support/raw_native.rs).",
        "# owners: the capability units the owner rows of assurance/support/compiled_path.toml name.",
        "# publication_sites: the units a Rust publication site names (scripts/support_units.py).",
        "# units: every capability unit, the union of the routes and the three lists.",
        "# [routes]: each compiled route outside the support matrix and the graphless rows (its",
        "# PlanRoute::as_str name) with the capability unit it runs under: program_families! and",
        "# ROUTE_UNITS in crates/antecedent/src/analysis/lowering.",
        "",
        *array("raw_products", raw),
        *array("owners", owners),
        *array("publication_sites", sites),
        *array("units", units),
        "",
        "[routes]",
        *(f'{route} = "{unit}"' for route, unit in sorted(routes.items())),
        "",
    ])


def main(argv: list[str]) -> int:
    routes = route_units()
    outputs = (
        (RUST, render(routes)),
        (UNITS, render_units(routes)),
        (PYTHON, render_python(load_direct_statuses())),
    )
    if "--check" in argv:
        stale = False
        for path, text in outputs:
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != text:
                print(f"{path.relative_to(ROOT)} is not current; run scripts/generate_compiled_units.py")
                stale = True
        if stale:
            return 1
        print("generated compiled units: current")
        return 0
    for path, text in outputs:
        path.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
