#!/usr/bin/env python3
"""Generate the unit constants of the compiled routes and the direct Python statuses.

Writes crates/antecedent/src/support/units_generated.rs: one `pub(crate) const` per capability
unit a compiled route runs under, derived from the lowering registry execution dispatches
through: every `program_families!` row, every `route_lowerings!` row marked `in capability` and
the string-carrying routes, each under `<RouteFamily name>.<route in snake_case>` (ADR 0032,
`canonical_unit!`). `unit_of` reads the same rows at run time (`capability_route_units`).

Writes assurance/support/generated/capability_units.toml: every capability unit derived from
code, the units of the compiled routes above and of the raw native products (`raw_products!`).
The routes and raw products are checked against the Rust tables by
crates/antecedent/tests/matrix_recipes.rs.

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
PYTHON = ROOT / "python/antecedent/_direct_status.py"
_STATUS = re.compile(r"^[a-z][A-Za-z0-9_]*$")
_RESULT = re.compile(r"^python/antecedent/[\w/]+\.py::[A-Z]\w*$")
_FAMILY_ROW = re.compile(r"^\s*(\w+) => (\w+);", re.M)
_CELL_ROW = re.compile(r"^\s*(\w+) => \w+ as (\w+) in capability,", re.M)
_STRING_ROUTE = re.compile(r'^\s*\("(\w+)", (\w+_UNIT)\),', re.M)
_UNIT_CONST = re.compile(
    r'^const (\w+_UNIT): &str =\s*canonical_unit!\(RouteFamily::(\w+), "(\w+)"\);', re.M
)
_FAMILY_NAME = re.compile(r'^\s*Self::(\w+) => "([a-z_]+)",', re.M)
PLAN_VIEW = ROOT / "crates/antecedent/src/planner/plan_view.rs"


def const_name(unit: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", unit).strip("_").upper()


def canonical_unit(route: str, family: str) -> str:
    """`canonical_capability_unit` of the lowering registry: `<family>.<route in snake_case>`."""
    return family + "." + re.sub(r"(?<!^)([A-Z])", r"_\1", route).lower()


def route_units(root=ROOT) -> dict[str, str]:
    """`PlanRoute::as_str` name -> capability unit, derived from the lowering registry rows: the
    route's name and the `RouteFamily` that lowers it (ADR 0032; no row writes a unit)."""
    families = (root / FAMILIES.relative_to(ROOT)).read_text(encoding="utf-8")
    registry = (root / REGISTRY.relative_to(ROOT)).read_text(encoding="utf-8")
    plan_view = (root / PLAN_VIEW.relative_to(ROOT)).read_text(encoding="utf-8")
    body = plan_view[plan_view.index("impl RouteFamily {"):]
    names = dict(_FAMILY_NAME.findall(body[: body.index("\n}\n")]))
    table = families[families.index("macro_rules! program_families"):]
    rows = _FAMILY_ROW.findall(table)
    if not rows:
        sys.exit(f"{FAMILIES.name}: no program-family row")
    consts = {name: (route, kind) for name, kind, route in _UNIT_CONST.findall(registry)}
    rows += _CELL_ROW.findall(registry)
    for route, name in _STRING_ROUTE.findall(registry):
        if consts.get(name, ("", ""))[0] != route:
            sys.exit(f"{REGISTRY.name}: {name} is not the canonical unit of {route}")
        rows.append((route, consts[name][1]))
    bound: dict[str, str] = {}
    for route, kind in rows:
        if route in bound:
            sys.exit(f"{REGISTRY.name}: {route} is bound twice")
        if kind not in names:
            sys.exit(f"{route}: RouteFamily::{kind} has no stable name")
        bound[route] = canonical_unit(route, names[kind])
    return bound


def render(routes: dict[str, str]) -> str:
    units = sorted(set(routes.values()))
    names = {unit: const_name(unit) for unit in units}
    if len(set(names.values())) != len(units):
        sys.exit("two unit ids map to one constant name")
    lines = [
        "//! The capability unit constants of the compiled routes, generated from the units the",
        "//! lowering registry rows name (crates/antecedent/src/analysis/lowering) by",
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
            head = f"pub(crate) const {names[unit]}: UnitId ="
            if len(head) > 100:  # rustfmt breaks the type onto its own line
                lines.append(f"pub(crate) const {names[unit]}:")
                lines.append("    UnitId =")
            else:
                lines.append(head)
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


def render_units(routes: dict[str, str]) -> str:
    raw = raw_product_units()
    units = sorted({*routes.values(), *raw})

    def array(name: str, values: list[str]) -> list[str]:
        return [f"{name} = [", *(f'  "{value}",' for value in values), "]"]

    return "\n".join([
        "# Generated by scripts/generate_compiled_units.py from code; never edited.",
        "#",
        "# raw_products: the units of raw_products! (crates/antecedent/src/support/raw_native.rs).",
        "# units: every capability unit, the units of the routes and the raw products.",
        "# [routes]: each compiled route outside the support matrix and the graphless rows (its",
        "# PlanRoute::as_str name) with the capability unit its lowering-registry row names",
        "# (crates/antecedent/src/analysis/lowering).",
        "",
        *array("raw_products", raw),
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
