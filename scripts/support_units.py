"""The capability units derived from code, read from the file the unit generator writes.

`scripts/generate_compiled_units.py` writes `assurance/support/generated/capability_units.toml`
from the Rust tables execution dispatches through: each compiled route outside the support
matrix with the unit its lowering-registry row names (`route_lowerings!`, `program_families!`)
and the raw native products (`raw_products!`). `crates/antecedent/tests/matrix_recipes.rs`
checks the file against those tables.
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPABILITY_UNITS = "assurance/support/generated/capability_units.toml"


def _read(root: Path, rel: str) -> dict:
    path = root / rel
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def capability_routes(root: Path = ROOT) -> dict[str, str]:
    """`PlanRoute::as_str` name -> the capability unit the compiled route runs under."""
    return dict(_read(root, CAPABILITY_UNITS).get("routes", {}))


def capability_units(root: Path = ROOT) -> list[str]:
    """Every capability unit derived from code."""
    return list(_read(root, CAPABILITY_UNITS).get("units", []))
