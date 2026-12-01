#!/usr/bin/env python3
"""Compare the generated matrix recipes with the hand-classified support matrix.

`assurance/support/generated/matrix_recipes.toml` is what `support::recipe` returns for every
coordinate of the Rust support axes. Today's classification is hand-written:
`support_cells.toml` (supported coordinates; their estimators as the runtime reads them from
`crates/antecedent/data/support_matrix.json`, the hand list joined with the recorded routes), `support_n_a.toml` (typed
impossibilities) and `support_refusal_reasons.toml` (closed coordinates); every other coordinate
of `support_axes.toml` is refused by default. `supported_routes.toml` records the route cell each
supported coordinate's execution compiled for.

Every difference is printed by unit id, grouped:

* widening: a recipe for a coordinate that is not listed as supported;
* narrowing: a listed coordinate the recipe refuses;
* estimators: a listed coordinate whose recipe admits other estimators than it lists;
* routes: a listed coordinate whose recipe route differs from the recorded lowering;
* refusal kind: a coordinate both refuse, one as not applicable and the other as closed;
* outside the listed axes: coordinates of the Rust axes that `support_axes.toml` does not name.

The derived capability and graphless unit lists (`generated/capability_units.toml`,
`generated/graphless_units.toml`) are compared with today's lists: the record ids of
`capability_records.toml` and the claim rows of `support_graphless.toml`. Every unit derived and
not listed, or listed and not derived, is printed by unit id.

The construction and method units of `assurance/unit_index.json` are compared the same way,
against the lists Rust would emit (`generated/construction_units.toml`,
`generated/method_units.toml`, each `units = [...]`). No Rust generator emits them today, so
every listed unit of those kinds is reported as listed and not derived; this script never
reconstructs them from Rust source.

    python3 scripts/recipe_equivalence.py            # report
    python3 scripts/recipe_equivalence.py --strict   # exit 1 on any difference
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import json

from _repo import load_toml

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = Path("assurance/support")
RECIPES = SUPPORT / "generated" / "matrix_recipes.toml"
AXES = SUPPORT / "support_axes.toml"
CELLS = SUPPORT / "support_cells.toml"
N_A = SUPPORT / "support_n_a.toml"
CLOSED = SUPPORT / "support_refusal_reasons.toml"
ROUTES = SUPPORT / "supported_routes.toml"
CAPABILITY_RECORDS = SUPPORT / "capability_records.toml"
CAPABILITY_UNITS = SUPPORT / "generated" / "capability_units.toml"
GRAPHLESS_CLAIMS = SUPPORT / "support_graphless.toml"
GRAPHLESS_UNITS = SUPPORT / "generated" / "graphless_units.toml"
UNIT_INDEX = Path("assurance/unit_index.json")
INDEXED_KINDS = {
    "construction": SUPPORT / "generated" / "construction_units.toml",
    "method": SUPPORT / "generated" / "method_units.toml",
}
NO_GENERATOR = "no Rust generator emits {kind} units"
UNIT_KINDS = ("capability", "graphless", "construction", "method")
GRAPHLESS_KEYS = ("family", "design", "method", "inference_claim")
# The estimator lists the runtime reads: each cell's hand list joined with its recorded routes.
RUNTIME = Path("crates/antecedent/data/support_matrix.json")

AXIS_KEYS = ("queries", "graph_classes", "structures", "inferences", "validations")

# Today's state of a coordinate.
SUPPORTED = "supported"
NOT_APPLICABLE = "not_applicable"
CLOSED_STATE = "closed"
DEFAULT_REFUSED = "refused_by_default"


def unit_id(coordinate: Iterable[str]) -> str:
    return "/".join(coordinate)


def rule_matches(rule: dict, coordinate: tuple[str, ...]) -> bool:
    return all(
        rule.get(key) is None or value in rule[key]
        for key, value in zip(AXIS_KEYS, coordinate, strict=True)
    )


@dataclass
class Listed:
    """Today's hand classification."""

    states: dict[str, str] = field(default_factory=dict)
    estimators: dict[str, list[str]] = field(default_factory=dict)
    routes: dict[str, str] = field(default_factory=dict)


@dataclass
class Generated:
    """The recipe file."""

    recipes: dict[str, dict] = field(default_factory=dict)
    not_applicable: dict[str, str] = field(default_factory=dict)
    refused: dict[str, str] = field(default_factory=dict)

    def state(self, unit: str) -> str | None:
        if unit in self.recipes:
            return SUPPORTED
        if unit in self.not_applicable:
            return NOT_APPLICABLE
        if unit in self.refused:
            return CLOSED_STATE
        return None

    def refusal(self, unit: str) -> str:
        return self.not_applicable.get(unit) or self.refused.get(unit) or ""

    def units(self) -> list[str]:
        return [*self.recipes, *self.not_applicable, *self.refused]


def load_listed(root: Path) -> Listed:
    axes = load_toml(root / AXES)
    n_a = load_toml(root / N_A).get("n_a", [])
    closed = load_toml(root / CLOSED).get("closed", [])
    cells = {
        (c["query"], c["graph_class"], c["structure"], c["inference"], c["validation"]): c
        for c in load_toml(root / CELLS).get("cell", [])
    }
    listed = Listed()
    for coordinate in itertools.product(*(axes[key] for key in AXIS_KEYS)):
        unit = unit_id(coordinate)
        if any(rule_matches(rule, coordinate) for rule in n_a):
            listed.states[unit] = NOT_APPLICABLE
        elif coordinate in cells:
            listed.states[unit] = SUPPORTED
            listed.estimators[unit] = sorted(set(cells[coordinate].get("estimators", [])))
        elif any(rule_matches(rule, coordinate) for rule in closed):
            listed.states[unit] = CLOSED_STATE
        else:
            listed.states[unit] = DEFAULT_REFUSED
    runtime = root / RUNTIME
    if runtime.is_file():
        for row in json.loads(runtime.read_text(encoding="utf-8")).get("supported", []):
            unit = unit_id(row[key] for key in ("query", "graph_class", "structure", "inference", "validation"))
            if unit in listed.estimators:
                listed.estimators[unit] = sorted(set(row.get("estimators", [])))
    routes_path = root / ROUTES
    if routes_path.is_file():
        for route in load_toml(routes_path).get("route", []):
            listed.routes[route["coordinate"].replace(":", "/")] = route["lowering"]
    return listed


def load_generated(root: Path) -> Generated:
    data = load_toml(root / RECIPES)
    return Generated(
        recipes=dict(data.get("recipes", {})),
        not_applicable=dict(data.get("not_applicable", {})),
        refused=dict(data.get("refused", {})),
    )


@dataclass
class UnitLists:
    """Derived unit ids against today's listed ids, per unit kind."""

    derived: dict[str, set[str]] = field(default_factory=dict)
    listed: dict[str, set[str]] = field(default_factory=dict)
    # Why a listed capability record has no derived unit: `unbuilt` (status not_supported),
    # `no product` (it publishes no result: a contract, ledger, fixture or boundary whose claim
    # cites a check) or `no publication site` (it claims a published result that no Rust
    # publication site names: a path outside the compiler).
    why: dict[str, str] = field(default_factory=dict)

    def only_derived(self, kind: str) -> list[str]:
        return sorted(self.derived.get(kind, set()) - self.listed.get(kind, set()))

    def only_listed(self, kind: str) -> list[str]:
        return sorted(
            f"{unit} ({self.why.get(unit, 'unexplained')})"
            for unit in self.listed.get(kind, set()) - self.derived.get(kind, set())
        )


def _optional(path: Path) -> dict:
    return load_toml(path) if path.is_file() else {}


def load_unit_lists(root: Path) -> UnitLists:
    def graphless_ids(rows: list[dict]) -> set[str]:
        return {":".join(str(row[key]) for key in GRAPHLESS_KEYS) for row in rows}

    records = _optional(root / CAPABILITY_RECORDS).get("record", [])
    # A raw native product's claim is declared beside it in Rust (gate_support.raw_native_claims).
    from gate_support import raw_native_claims

    raw = {ident for _, ident in raw_native_claims(root)} if (root / "crates").is_dir() else set()

    def why(record: dict) -> str:
        if record.get("status") != "supported":
            return "unbuilt"
        claims = any(route.get("claim") not in (None, "none") for route in record.get("routes", []))
        if record.get("inference_claim", "none") == "none" and not claims:
            return "no product"
        return "no publication site"

    indexed: dict[str, set[str]] = {kind: set() for kind in INDEXED_KINDS}
    index_path = root / UNIT_INDEX
    if index_path.is_file():
        for row in json.loads(index_path.read_text(encoding="utf-8")).get("units", []):
            if row.get("kind") in indexed:
                indexed[row["kind"]].add(str(row["id"]))
    emitted = {
        kind: set(_optional(root / path).get("units", [])) for kind, path in INDEXED_KINDS.items()
    }
    absent = {
        str(unit): NO_GENERATOR.format(kind=kind)
        for kind, units in indexed.items()
        if not (root / INDEXED_KINDS[kind]).is_file()
        for unit in units
    }

    return UnitLists(
        why={**absent, **{str(record["id"]): why(record) for record in records}},
        derived={**emitted,
            "capability": set(_optional(root / CAPABILITY_UNITS).get("units", [])),
            "graphless": graphless_ids(_optional(root / GRAPHLESS_UNITS).get("unit", [])),
        },
        listed={
            **indexed,
            "capability": {str(r["id"]) for r in records} | raw,
            "graphless": graphless_ids(_optional(root / GRAPHLESS_CLAIMS).get("support", [])),
        },
    )


@dataclass
class Report:
    widening: dict[str, list[str]] = field(default_factory=dict)
    narrowing: dict[str, list[str]] = field(default_factory=dict)
    estimators: list[str] = field(default_factory=list)
    routes: list[str] = field(default_factory=list)
    refusal_kind: list[str] = field(default_factory=list)
    outside: dict[str, int] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    units: UnitLists = field(default_factory=UnitLists)

    def empty(self) -> bool:
        return not (
            any(self.units.only_derived(kind) or self.units.only_listed(kind)
                for kind in UNIT_KINDS)
            or self.widening
            or self.narrowing
            or self.estimators
            or self.routes
            or self.refusal_kind
            or self.missing
            or self.outside.get(SUPPORTED)
        )


def compare(listed: Listed, generated: Generated) -> Report:
    report = Report()
    for unit, today in listed.states.items():
        state = generated.state(unit)
        if state is None:
            report.missing.append(unit)
            continue
        if state == SUPPORTED and today != SUPPORTED:
            report.widening.setdefault(today, []).append(unit)
        elif today == SUPPORTED and state != SUPPORTED:
            report.narrowing.setdefault(generated.refusal(unit), []).append(unit)
        elif state == SUPPORTED:
            recipe = generated.recipes[unit]
            admitted = sorted(recipe.get("estimators", []))
            listed_estimators = listed.estimators.get(unit, [])
            if admitted != listed_estimators:
                added = [e for e in admitted if e not in listed_estimators]
                dropped = [e for e in listed_estimators if e not in admitted]
                report.estimators.append(
                    f"{unit}: recipe adds {added or '[]'}, drops {dropped or '[]'}"
                )
            recorded = listed.routes.get(unit)
            if recorded is not None and recorded != recipe.get("route"):
                report.routes.append(f"{unit}: recipe {recipe.get('route')}, recorded {recorded}")
        else:
            today_na = today == NOT_APPLICABLE
            recipe_na = state == NOT_APPLICABLE
            if today_na != recipe_na:
                report.refusal_kind.append(
                    f"{unit}: listed {today}, recipe {state} ({generated.refusal(unit)})"
                )
    for unit in generated.units():
        if unit not in listed.states:
            state = generated.state(unit) or ""
            report.outside[state] = report.outside.get(state, 0) + 1
    return report


def render(report: Report) -> str:
    lines: list[str] = []

    def section(title: str, rows: list[str]) -> None:
        lines.append(f"{title}: {len(rows)}")
        lines.extend(f"  {row}" for row in sorted(rows))

    for today, units in sorted(report.widening.items()):
        section(f"widening (recipe, listed {today})", units)
    if not report.widening:
        section("widening", [])
    for refusal, units in sorted(report.narrowing.items()):
        section(f"narrowing (listed supported, recipe refuses with {refusal})", units)
    if not report.narrowing:
        section("narrowing", [])
    section("estimator differences", report.estimators)
    section("route differences", report.routes)
    section("not applicable versus closed", report.refusal_kind)
    section("listed coordinates missing from the recipe file", report.missing)
    outside = ", ".join(f"{state} {count}" for state, count in sorted(report.outside.items()))
    lines.append(f"outside the listed axes: {outside or 'none'}")
    for kind in UNIT_KINDS:
        section(f"{kind} units derived and not listed", report.units.only_derived(kind))
        section(f"{kind} units listed and not derived", report.units.only_listed(kind))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--strict", action="store_true", help="exit 1 on any difference")
    args = parser.parse_args(argv)
    report = compare(load_listed(args.root), load_generated(args.root))
    report.units = load_unit_lists(args.root)
    sys.stdout.write(render(report))
    return 1 if args.strict and not report.empty() else 0


if __name__ == "__main__":
    sys.exit(main())
