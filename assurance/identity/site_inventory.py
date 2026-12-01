#!/usr/bin/env python3
"""Site inventories: the production functions where identity or standing is decided.

Two inventories sit side by side in assurance/identity, each listing production functions
(sites) and the checks that cover them on production code:

* `identity` (`identity_sites.toml`): every place a collection is canonicalized into an
  identity, the collections it canonicalizes and how (`ordered`, `set`, `multiset`);
* `standing` (`standing_sites.toml`): every place a claim's standing is set, transformed,
  composed, carried or restored, the standing facets it touches and what it does to them.

    python3 assurance/identity/site_inventory.py check [identity|standing]  # sites resolve, checks exist
    python3 assurance/identity/site_inventory.py summary identity|standing  # counts by status and class

A site's `item` must name a Rust item in its `file` (scripts/rust_items.py locators). A
`checked` site names at least one check, each of which must exist (assurance/formal_index.py):
`adversarial:<case id>`, `kani:<harness>`, `assurance:<record id>`, `unit:<file>::<test fn>`
and, for a standing site, `aeneas:<theorem>`. A `listed` site has no checks and says why.
`assurance/proofs.py check` runs both inventories; scripts/test_site_inventory.py shows that
deliberately broken inventories are rejected.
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
from dataclasses import dataclass
from pathlib import Path

from _repo import REPO_ROOT, load_toml
from formal_index import Index

STATUSES = {"checked", "listed"}
CLASSES = {"ordered", "set", "multiset"}
FACETS = {
    "kind", "identification", "domains", "support", "trust", "calibration", "revalidation", "obligations",
}
ACTIONS = {"set", "transform", "compose", "carry", "restore", "check"}
COLLECTION_KEYS = {"name", "class", "canonical", "concern"}


@dataclass(frozen=True)
class Inventory:
    name: str
    path: Path
    site_keys: frozenset[str]
    optional_keys: frozenset[str]
    kinds: tuple[str, ...]
    unique_item: bool


INVENTORIES = {
    "identity": Inventory(
        "identity", Path("assurance/identity/identity_sites.toml"),
        frozenset({"id", "file", "item", "feeds", "released", "status", "checks", "collections"}),
        frozenset({"reason", "note"}),
        ("adversarial", "assurance", "kani", "unit"), unique_item=False,
    ),
    "standing": Inventory(
        "standing", Path("assurance/identity/standing_sites.toml"),
        frozenset({"id", "file", "item", "facets", "action", "released", "status", "checks"}),
        frozenset({"reason", "note", "concern"}),
        ("adversarial", "aeneas", "assurance", "kani", "unit"), unique_item=True,
    ),
}


def _kind_specific(inventory: Inventory, site: dict) -> list[str]:
    sid = site["id"]
    errors: list[str] = []
    if inventory.name == "identity":
        if not site["collections"]:
            errors.append(f"{sid}: no collections")
        for collection in site["collections"]:
            if set(collection) != COLLECTION_KEYS:
                errors.append(f"{sid}: collection fields must be exactly {sorted(COLLECTION_KEYS)}")
            elif collection["class"] not in CLASSES:
                errors.append(f"{sid}: class {collection['class']!r} is not one of {sorted(CLASSES)}")
    else:
        if not site["facets"] or set(site["facets"]) - FACETS:
            errors.append(f"{sid}: facets must be a nonempty subset of {sorted(FACETS)}")
        if site["action"] not in ACTIONS:
            errors.append(f"{sid}: action must be one of {sorted(ACTIONS)}")
        if not isinstance(site["released"], bool):
            errors.append(f"{sid}: released is true or false")
    return errors


def validate(root: Path, inventory: Inventory, data: dict, index: Index | None = None) -> list[str]:
    """Why `data` (the parsed inventory) does not hold against the tree at `root`."""
    index = index or Index(root)
    errors: list[str] = []
    seen: set[str] = set()
    located: set[tuple[str, str]] = set()
    sites = data.get("sites", [])
    if not sites:
        errors.append(f"no {inventory.name} sites")
    for site in sites:
        sid = site.get("id", "<no id>")
        missing = inventory.site_keys - set(site)
        extra = set(site) - inventory.site_keys - inventory.optional_keys
        if missing or extra:
            errors.append(f"{sid}: missing {sorted(missing)} unexpected {sorted(extra)}")
            continue
        if sid in seen:
            errors.append(f"{sid}: duplicate id")
        seen.add(sid)
        if inventory.unique_item:
            if (site["file"], site["item"]) in located:
                errors.append(f"{sid}: {site['file']} {site['item']} is listed twice")
            located.add((site["file"], site["item"]))
        if problem := index.item_problem(site["file"], site["item"]):
            errors.append(f"{sid}: {problem}")
        errors += _kind_specific(inventory, site)
        if site["status"] not in STATUSES:
            errors.append(f"{sid}: status must be one of {sorted(STATUSES)}")
        if site["status"] == "checked" and not site["checks"]:
            errors.append(f"{sid}: a checked site names its checks")
        if site["status"] == "listed" and (site["checks"] or not site.get("reason")):
            errors.append(f"{sid}: a listed site has no checks and gives a reason")
        for check in site["checks"]:
            if problem := index.problem(check, inventory.kinds):
                errors.append(f"{sid}: check {check!r} {problem}")
    return errors


def load(root: Path, inventory: Inventory) -> dict:
    return load_toml(root / inventory.path)


def errors(root: Path = REPO_ROOT, names: tuple[str, ...] = tuple(INVENTORIES)) -> list[str]:
    """Every problem of the named inventories, each prefixed with its inventory."""
    index = Index(root)
    return [f"{name} sites: {error}" for name in names
            for error in validate(root, INVENTORIES[name], load(root, INVENTORIES[name]), index)]


def check(root: Path = REPO_ROOT, names: tuple[str, ...] = tuple(INVENTORIES)) -> int:
    problems = errors(root, names)
    for problem in problems:
        print(f"site_inventory: {problem}", file=sys.stderr)
    if not problems:
        for name in names:
            sites = load(root, INVENTORIES[name])["sites"]
            checked = sum(site["status"] == "checked" for site in sites)
            print(f"site_inventory: {name}: {len(sites)} sites resolve; {checked} checked "
                  f"({100 * checked // len(sites)}%), {len(sites) - checked} listed")
    return 1 if problems else 0


def _count(sites: list[dict], key) -> dict[str, int]:
    out: dict[str, int] = {}
    for site in sites:
        for value in key(site):
            out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def summary(name: str, root: Path = REPO_ROOT) -> int:
    sites = load(root, INVENTORIES[name])["sites"]
    print(f"sites by status: {_count(sites, lambda s: [s['status']])}")
    if name == "identity":
        collections = [c for s in sites for c in s["collections"]]
        print(f"collections by class: {_count(collections, lambda c: [c['class']])}; "
              f"with a concern: {sum(bool(c['concern']) for c in collections)}")
        return 0
    print(f"released by status: {_count(sites, lambda s: [s['status']] if s['released'] else [])}")
    print(f"by action: {_count(sites, lambda s: [s['action']])}")
    print(f"by facet: {_count(sites, lambda s: s['facets'])}")
    print(f"by check kind: {_count(sites, lambda s: sorted({c.partition(':')[0] for c in s['checks']}))}")
    print(f"with a concern: {sum(bool(s.get('concern')) for s in sites)}; "
          f"fixed: {sum(bool(s.get('note', '').startswith('Fixed')) for s in sites)}")
    return 0


def main(argv: list[str]) -> int:
    names = argv[1:2]
    if argv[:1] == ["check"] and (not names or names[0] in INVENTORIES):
        return check(names=tuple(names) or tuple(INVENTORIES))
    if argv[:1] == ["summary"] and names and names[0] in INVENTORIES:
        return summary(names[0])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
