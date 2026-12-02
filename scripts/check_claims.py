#!/usr/bin/env python3
"""Every reachable unit matches exactly one claim; every claim matches a unit (ADR 0032).

`assurance/support/claims.toml` is the one hand-authored file of claims. A `[[claim]]` names the
units it is about with `units`, a list of selectors:

  { kind = "matrix", query = [...], ... }   a matrix unit whose every named axis is listed; an
                                            axis left out matches every value
  { kind = "construction", key = "..." }    every construction with that key
  { kind = "graphless", family = "...", design = "...", method = "...", inference_claim = "..." }
  { kind = "capability", id = "..." }

`composes` uses the same selectors. A claim never decides support: support is a recipe plus a
current verification pass.

    python3 scripts/check_claims.py      # exit 1 on any problem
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


import sys
import tomllib
from collections import defaultdict
from functools import cache
from pathlib import Path

import derived_units as du

ROOT = du.ROOT
CLAIMS = Path("assurance/support/claims.toml")
REQUIRED = ("units", "estimand", "scope", "limitations")
TEXT = ("estimand", "scope", "limitations", "theorem", "reference", "guarantee", "question",
        "graph_class", "evidence_kind", "closed_question", "known_truth_test", "retained_route_test")
SELECTOR_KEYS = {
    "matrix": set(du.CELL_AXES),
    "construction": {"key"},
    "graphless": set(du.GRAPHLESS_KEY),
    "capability": {"id"},
}


def load(root: Path = ROOT) -> list[dict]:
    return tomllib.loads((root / CLAIMS).read_text(encoding="utf-8")).get("claim", [])


def selector_problems(selector: object) -> list[str]:
    if not isinstance(selector, dict):
        return [f"selector {selector!r} is not a table"]
    kind = selector.get("kind")
    if kind not in SELECTOR_KEYS:
        return [f"selector {selector!r}: kind must be one of {sorted(SELECTOR_KEYS)}"]
    extra = set(selector) - SELECTOR_KEYS[kind] - {"kind"}
    problems = [f"selector {selector!r}: unknown key(s) {sorted(extra)}"] if extra else []
    if kind == "matrix":
        for axis in du.CELL_AXES:
            values = selector.get(axis)
            if values is not None and (not isinstance(values, list) or not values
                                       or not all(isinstance(v, str) for v in values)):
                problems.append(f"selector {selector!r}: {axis} must be a non-empty list of strings")
    else:
        missing = SELECTOR_KEYS[kind] - set(selector)
        if missing:
            problems.append(f"selector {selector!r}: missing {sorted(missing)}")
    return problems


def selects(selector: dict, kind: str, ident: str, root: Path = ROOT) -> bool:
    if selector.get("kind") != kind:
        return False
    if kind == "matrix":
        cell = du.cell_of(ident)
        return all(cell[axis] in selector[axis] for axis in du.CELL_AXES if axis in selector)
    if kind == "construction":
        return ident.partition("#")[2] == selector["key"]
    if kind == "graphless":
        return ident == du.graphless_ident(selector)
    return ident == selector["id"]


def _selected(selector: dict, by_kind: dict[str, list[str]]) -> list[str]:
    kind = selector["kind"]
    if kind == "graphless":
        ident = du.graphless_ident(selector)
        return [ident] if ident in by_kind.get(kind, ()) else []
    if kind == "capability":
        return [selector["id"]] if selector["id"] in by_kind.get(kind, ()) else []
    return [ident for ident in by_kind.get(kind, ()) if selects(selector, kind, ident)]


def match(claims: list[dict], units: set[tuple[str, str]]) -> tuple[dict[tuple[str, str], list[int]], list[str]]:
    """Unit -> the indices of the claims that select it, and the problems of the claims."""
    by_kind: dict[str, list[str]] = defaultdict(list)
    for kind, ident in sorted(units):
        by_kind[kind].append(ident)
    matched: dict[tuple[str, str], list[int]] = defaultdict(list)
    problems: list[str] = []
    for index, claim in enumerate(claims):
        label = f"claim {index + 1}"
        for field in REQUIRED:
            if not claim.get(field):
                problems.append(f"{label}: {field} is missing or empty")
        for field in set(claim) - set(TEXT) - {"units", "composes"}:
            problems.append(f"{label}: unknown field {field!r}")
        for field in TEXT:
            if field in claim and not isinstance(claim[field], str):
                problems.append(f"{label}: {field} must be a string")
        hits: set[tuple[str, str]] = set()
        for selector in claim.get("units") or []:
            found = selector_problems(selector)
            if found:
                problems.extend(f"{label}: {why}" for why in found)
                continue
            selected = _selected(selector, by_kind)
            if not selected:
                problems.append(f"{label}: selector {selector!r} matches no unit")
            hits.update((selector["kind"], ident) for ident in selected)
        if claim.get("units") and not hits and not any(selector_problems(s) for s in claim["units"]):
            problems.append(f"{label}: matches no unit")
        for key in hits:
            matched[key].append(index)
        for selector in claim.get("composes") or []:
            found = selector_problems(selector)
            if found:
                problems.extend(f"{label}: composes {why}" for why in found)
            elif not _selected(selector, by_kind):
                problems.append(f"{label}: composes {selector!r}, which matches no unit")
    for key in sorted(units):
        claimed = matched.get(key, [])
        if not claimed:
            problems.append(f"{key[0]}:{key[1]}: matches no claim")
        elif len(claimed) > 1:
            problems.append(f"{key[0]}:{key[1]}: matches claims {', '.join(str(i + 1) for i in claimed)}")
    return dict(matched), problems


@cache
def claim_of(root: Path = ROOT) -> dict[tuple[str, str], dict]:
    """Unit -> the one claim that selects it (units with no claim, or several, are left out)."""
    claims = load(root)
    matched, _ = match(claims, du.units(root))
    return {key: claims[found[0]] for key, found in matched.items() if len(found) == 1}


def capability_claims(root: Path = ROOT) -> dict[str, dict]:
    """Capability unit id -> the text of the claim that selects it, read without the unit set
    (a capability selector names one id)."""
    path = root / CLAIMS
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    for claim in tomllib.loads(path.read_text(encoding="utf-8")).get("claim", []):
        text = {k: v for k, v in claim.items() if k in TEXT}
        for selector in claim.get("units") or []:
            if isinstance(selector, dict) and selector.get("kind") == "capability":
                out[str(selector.get("id"))] = text
    return out


def problems(root: Path = ROOT) -> list[str]:
    _, found = match(load(root), du.units(root))
    return found


def main() -> int:
    found = problems()
    for problem in found:
        print(problem)
    if found:
        print(f"{CLAIMS}: {len(found)} problem(s)", file=sys.stderr)
        return 1
    print(f"{CLAIMS}: every reachable unit matches exactly one claim")
    return 0


if __name__ == "__main__":
    sys.exit(main())
