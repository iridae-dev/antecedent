#!/usr/bin/env python3
"""Site inventories: the production functions where identity or standing is decided.

Review annotations describe scientific meaning only. Source discovery finds
candidate items independently. Direct proof dependencies and exact execution
profiles supply the links reported at each annotated location.

* `identity` (`identity_sites.toml`): records where a collection is canonicalized into an
  identity, the collections it canonicalizes and how (`ordered`, `set`, `multiset`);
* `standing` (`standing_sites.toml`): records where a claim's standing is set, transformed,
  composed, carried or restored, the standing facets it touches and what it does to them.

    python3 assurance/identity/site_inventory.py check [identity|standing]  # sites resolve, checks exist
    python3 assurance/identity/site_inventory.py summary identity|standing  # counts by evidence and class
    python3 assurance/identity/site_inventory.py audit identity|standing [site-id]  # evidence and follow-up

An observed item has an exact test hit or a direct formal dependency.
Neither is a verdict about the scientific property. Unobserved items remain
explicit review obligations.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

# scripts/_paths.py holds the import path of the tooling; find it, then import it.
_assurance_sys.path.insert(
    0,
    str(next(p for p in _assurance_path(__file__).resolve().parents if (p / "scripts" / "_paths.py").is_file()) / "scripts"),
)
import sys
from dataclasses import dataclass
from pathlib import Path

import _paths  # noqa: E402, F401
import site_coverage as coverage
import site_links
from _repo import REPO_ROOT, load_toml
from formal_index import Index

STATUSES = {"observed", "unobserved"}
CLASSES = {"ordered", "set", "multiset"}
FACETS = {
    "kind", "identification", "domains", "support", "trust", "statement", "calibration", "revalidation", "obligations",
}
ACTIONS = {"set", "transform", "compose", "carry", "restore", "check"}
COLLECTION_KEYS = {"name", "class", "canonical", "concern"}
COLLECTION_OPTIONAL = {"bound", "combiner"}
COMBINER_KEYS = {"file", "item", "reason"}


def bound_errors(sid, bound):
    import limitation_entries
    import limitations

    return [f"{sid}: {problem}" for problem in
            limitation_entries.bound_problems(bound, limitations.OPEN_WORK, limitations.EVIDENCE_OWNERS)]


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
        frozenset({"reason", "note", "bound"}),
        ("adversarial", "assurance", "kani", "unit"), unique_item=False,
    ),
    "standing": Inventory(
        "standing", Path("assurance/identity/standing_sites.toml"),
        frozenset({"id", "file", "item", "facets", "action", "released", "status", "checks"}),
        frozenset({"reason", "note", "concern", "bound"}),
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
            if not COLLECTION_KEYS <= set(collection) <= COLLECTION_KEYS | COLLECTION_OPTIONAL:
                errors.append(f"{sid}: collection fields must be exactly {sorted(COLLECTION_KEYS)} and optionally a bound")
            elif collection["class"] not in CLASSES:
                errors.append(f"{sid}: class {collection['class']!r} is not one of {sorted(CLASSES)}")
            elif "bound" in collection:
                errors += bound_errors(f"{sid}/{collection['name']}", collection["bound"])
    else:
        if not site["facets"] or set(site["facets"]) - FACETS:
            errors.append(f"{sid}: facets must be a nonempty subset of {sorted(FACETS)}")
        if site["action"] not in ACTIONS:
            errors.append(f"{sid}: action must be one of {sorted(ACTIONS)}")
    if not isinstance(site["released"], bool):
        errors.append(f"{sid}: released is true or false")
    if "bound" in site:
        errors += bound_errors(sid, site["bound"])
    return errors


def _combiner_errors(site: dict, index: Index) -> list[str]:
    """Problems of the reviewed commutative combiners a site's collections name."""
    errors = []
    for collection in site["collections"]:
        if "combiner" not in collection:
            continue
        where = f"{site['id']}/{collection['name']}"
        combiner = collection["combiner"]
        if not isinstance(combiner, dict) or set(combiner) != COMBINER_KEYS:
            errors.append(f"{where}: a combiner names exactly {sorted(COMBINER_KEYS)}")
        elif collection["class"] not in ("set", "multiset"):
            errors.append(f"{where}: only a set or multiset is realized by a commutative combiner")
        elif not str(combiner["reason"]).strip():
            errors.append(f"{where}: a combiner states the reason it is commutative")
        elif problem := index.item_problem(combiner["file"], combiner["item"]):
            errors.append(f"{where}: combiner {problem}")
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
        else:
            src = index.parsed(site["file"])
            if (not coverage.production_file(Path(site["file"])) or
                    not coverage._production(src, src.by_locator[site["item"]])):
                errors.append(f"{sid}: review annotation points to a test-only item")
        errors += _kind_specific(inventory, site)
        errors += _combiner_errors(site, index) if inventory.name == "identity" else []
        if site["status"] not in STATUSES:
            errors.append(f"{sid}: status must be one of {sorted(STATUSES)}")
        if site["status"] == "observed" and not site["checks"]:
            errors.append(f"{sid}: an observed item needs a link")
        if site["status"] == "unobserved" and (site["checks"] or not site.get("reason")):
            errors.append(f"{sid}: an unobserved item needs a reason and no links")
        for check in site["checks"]:
            if problem := index.problem(check, inventory.kinds):
                errors.append(f"{sid}: check {check!r} {problem}")
    if not errors:
        pinned = load_toml(root / coverage.DIRECTORY / "site_bindings.toml")
        errors += coverage.evidence_errors(sites, pinned[inventory.name], index)
    return errors


def checked_snapshot(root, index):
    snapshot = load_toml(root / site_links.BINDINGS)
    problems = site_links.snapshot_errors(index, snapshot, site_links.execution.Capture(root))
    if problems:
        raise ValueError("\n".join(problems))
    return snapshot


def load(root: Path, inventory: Inventory, snapshot=None) -> dict:
    bindings = checked_snapshot(root, Index(root)) if snapshot is None else snapshot
    return site_links.attach(load_toml(root / inventory.path), Index(root).records["records"],
                             bindings["execution"])


def checked_inventories(root, index, snapshot, names=tuple(INVENTORIES)):
    """Reconcile the same source, annotation and evidence inputs for every caller."""
    candidates = coverage.discover(root, index)
    review = load_toml(root / coverage.DIRECTORY / "site_candidates.toml")
    if set(review) != set(INVENTORIES):
        raise ValueError("unexpected or missing site candidate inventories")
    inventories = {}
    problems = []
    for name in names:
        spec = INVENTORIES[name]
        data = load(root, spec, snapshot)
        found = validate(root, spec, data, index)
        if not found:
            found = coverage.reconcile(name, data["sites"], candidates[name], review[name], index)
        problems += [f"{name} sites: {error}" for error in found]
        inventories[name] = data
    if problems:
        raise ValueError("\n".join(problems))
    return inventories, candidates, review


def errors(root: Path = REPO_ROOT, names: tuple[str, ...] = tuple(INVENTORIES)) -> list[str]:
    """Every problem of the named inventories, each prefixed with its inventory."""
    index = Index(root)
    problems = []
    try:
        # Class correspondence reads source only, so a stale execution snapshot never hides it.
        if "identity" in names:
            raw = load_toml(root / site_links.BINDINGS)
            problems += [f"identity class correspondence: {error}" for error in coverage.correspondence_errors(
                load(root, INVENTORIES["identity"], raw)["sites"], index, raw)]
    except (ValueError, KeyError, OSError, TypeError, IndexError, RuntimeError) as exc:
        problems.append(f"cannot check identity class correspondence: {exc}")
    try:
        snapshot = checked_snapshot(root, index)
        if set(names) == set(INVENTORIES):
            import limitations
            return problems + [f"formal limitations: {error}" for error in
                               limitations._checked_errors(root, index, snapshot)]
        checked_inventories(root, index, snapshot, names)
        return problems
    except (ValueError, KeyError, OSError, TypeError, IndexError, RuntimeError) as exc:
        return problems + [f"cannot reconcile site inventories: {exc}"]


def check(root: Path = REPO_ROOT, names: tuple[str, ...] = tuple(INVENTORIES)) -> int:
    problems = errors(root, names)
    for problem in problems:
        print(f"site_inventory: {problem}", file=sys.stderr)
    if not problems:
        for name in names:
            sites = load(root, INVENTORIES[name])["sites"]
            print(f"site_inventory: {name}: {len(sites)} sites resolve, evidence bindings current")
            print(f"open candidates and exclusions: {candidate_counts(root, name)}")
    return 1 if problems else 0


def _count(sites: list[dict], key) -> dict[str, int]:
    out: dict[str, int] = {}
    for site in sites:
        for value in key(site):
            out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def candidate_counts(root, name):
    review = load_toml(root / coverage.DIRECTORY / "site_candidates.toml")[name]
    return {reason: sum(map(len, files.values())) for reason, files in review.items()}


def audit(name, sid=None, root=REPO_ROOT):
    index = Index(root)
    pinned = load_toml(root / coverage.DIRECTORY / "site_bindings.toml")[name]
    sites = load(root, INVENTORIES[name])["sites"]
    if sid and not any(s["id"] == sid for s in sites):
        print(f"unknown {name} site {sid}", file=sys.stderr)
        return 1
    for site in sites:
        if sid and sid != site["id"]:
            continue
        binding, checks = coverage.evidence(site, index)
        print(f'{site["id"]}  {site["file"]} {site["item"]}')
        print(f"  property: {coverage.property_of(site)}")
        for selector, scope in checks.items():
            print(f"  {scope}: {selector}")
        print(f"  limit and follow-up: {coverage.follow_up(site, checks)}")
        if pinned.get(site["id"]) != binding:
            print(f'  changed binding: "{site["id"]}" = "{binding}"')
    return 0


def summary(name: str, root: Path = REPO_ROOT) -> int:
    index = Index(root)
    snapshot = checked_snapshot(root, index)
    sites = load(root, INVENTORIES[name], snapshot)["sites"]
    print(f"open candidates and exclusions: {candidate_counts(root, name)}")
    sources = set(coverage.discover(root, index)[name])
    hits = {tuple(loc) for run in snapshot["execution"].values() for loc in run}
    direct = set(site_links.formal_links(index.records["records"]))
    print(f"source candidates: {len(sources)}, entered: {len(sources & hits)}, "
          f"without an execution hit: {len(sources - hits)}, direct formal dependencies: {len(sources & direct)}")
    labels = [set(scope.split(" / ")[0].split(" laws ")[0]
                  for scope in coverage.evidence(site, index)[1].values()) for site in sites]
    print(f"link classifications by review annotation (overlap allowed, no verification credit): {_count(labels, lambda labels: labels)}")
    print(f"review annotations by link status: {_count(sites, lambda s: [s['status']])}")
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
    if argv[:1] == ["audit"] and names and names[0] in INVENTORIES:
        return audit(names[0], argv[2] if len(argv) == 3 else None)
    if argv[:1] == ["summary"] and names and names[0] in INVENTORIES:
        return summary(names[0])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
