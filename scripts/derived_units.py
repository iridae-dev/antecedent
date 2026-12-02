#!/usr/bin/env python3
"""The units the compiler lowers, read from the generated unit files (ADR 0032).

No list of units is written by hand. The files under `assurance/support/generated/` are written
by `crates/antecedent/tests/matrix_recipes.rs` and `scripts/generate_compiled_units.py` from the
compiler's own tables, and are the only unit source the scripts read:

  matrix        matrix_recipes.toml `[recipes]`: a coordinate with a compile recipe, its route
                cell and the estimators whose declared target covers it
  construction  construction_units.toml: `<coordinate>#<key>` for every construction the builder
                attaches to a coordinate with a recipe
  graphless     graphless_units.toml: a graphless route's key and the thresholds it admits under
  capability    capability_units.toml `units`: the unit of every compiled route outside the matrix
                and of every raw native product

A coordinate without a recipe has a typed refusal (`[not_applicable]` or `[refused]`) whose text
is `contract/reason_details.toml`, family `support_recipe`.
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


import tomllib
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = Path("assurance/support/generated")
RECIPES = GENERATED / "matrix_recipes.toml"
CONSTRUCTIONS = GENERATED / "construction_units.toml"
GRAPHLESS = GENERATED / "graphless_units.toml"
CAPABILITIES = GENERATED / "capability_units.toml"
IDENTITY = GENERATED / "unit_identity.toml"
CELL_AXES = ("query", "graph_class", "structure", "inference", "validation")
GRAPHLESS_KEY = ("family", "design", "method", "inference_claim")
KINDS = ("matrix", "construction", "graphless", "capability")


@cache
def _read(root: Path, rel: Path) -> dict:
    return tomllib.loads((root / rel).read_text(encoding="utf-8"))


def cell_ident(cell: dict) -> str:
    return "/".join(str(cell.get(axis)) for axis in CELL_AXES)


def cell_of(ident: str) -> dict[str, str]:
    """The five axes of a matrix unit id."""
    return dict(zip(CELL_AXES, ident.split("/"), strict=True))


def graphless_ident(row: dict) -> str:
    return ":".join(str(row[key]) for key in GRAPHLESS_KEY)


def matrix(root: Path = ROOT) -> dict[str, dict]:
    """Matrix unit id -> its cell axes, route cell and admissible estimators, in axis order."""
    return {
        ident: {**cell_of(ident), "route": recipe["route"], "estimators": list(recipe["estimators"])}
        for ident, recipe in _read(root, RECIPES).get("recipes", {}).items()
    }


def not_applicable(root: Path = ROOT) -> dict[str, str]:
    """Coordinate -> refusal detail id of every coordinate that does not denote."""
    return dict(_read(root, RECIPES).get("not_applicable", {}))


def refused(root: Path = ROOT) -> dict[str, str]:
    """Coordinate -> refusal detail id of every coordinate that denotes and has no recipe."""
    return dict(_read(root, RECIPES).get("refused", {}))


def constructions(root: Path = ROOT) -> list[str]:
    return list(_read(root, CONSTRUCTIONS).get("units", []))


def graphless(root: Path = ROOT) -> dict[str, dict]:
    """Graphless unit id -> its route row (route cell, key and thresholds)."""
    return {graphless_ident(row): dict(row) for row in _read(root, GRAPHLESS).get("unit", [])}


def capabilities(root: Path = ROOT) -> list[str]:
    return list(_read(root, CAPABILITIES).get("units", []))


def lowered(root: Path = ROOT) -> set[str]:
    """The capability units a compiled route or a raw native product runs under. A capability
    record whose id is not here is not a unit."""
    return set(capabilities(root))


def raw_products(root: Path = ROOT) -> list[str]:
    return list(_read(root, CAPABILITIES).get("raw_products", []))


def capability_routes(root: Path = ROOT) -> dict[str, str]:
    """Route name -> the capability unit it runs under."""
    return dict(_read(root, CAPABILITIES).get("routes", {}))


def identities(root: Path = ROOT) -> dict[str, dict[str, str]]:
    """Capability route -> {canonical, current}: the id derived from its lowered program."""
    return dict(_read(root, IDENTITY).get("capability", {}))


def units(root: Path = ROOT) -> set[tuple[str, str]]:
    """Every reachable unit as `(kind, id)`."""
    return {
        *(("matrix", ident) for ident in matrix(root)),
        *(("construction", ident) for ident in constructions(root)),
        *(("graphless", ident) for ident in graphless(root)),
        *(("capability", ident) for ident in capabilities(root)),
    }
