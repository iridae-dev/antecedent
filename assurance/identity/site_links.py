"""Generate review bindings from observed Rust entries and direct proof bindings.

The execution index is diagnostic. An entry records reachability of a function,
never assertion of a scientific property or eligibility of a compiled unit.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import _paths  # noqa: E402,F401
from _repo import REPO_ROOT, load_toml
from formal_index import Index
import site_coverage as coverage
import site_execution as execution

BINDINGS = coverage.DIRECTORY / "site_bindings.toml"


def formal_links(records):
    """Only direct locators, including model dependencies as such."""
    links = defaultdict(set)
    for record in records:
        for check in record["checks"]:
            for field in ("model_items", "rust_items"):
                for binding in check.get(field, []):
                    for item in binding["items"]:
                        links[binding["file"], item].add("assurance:" + record["id"])
    return links


def attach(data, records, runs):
    links = formal_links(records)
    for ref, locations in runs.items():
        for file, item in locations:
            links[file, item].add(ref)
    for site in data["sites"]:
        if {"checks", "status", "reason"} & site.keys():
            raise ValueError(f"{site['id']}: review annotations cannot prescribe evidence or status")
        refs = sorted(links.get((site["file"], site["item"]), ()))
        site.update(checks=refs, status="observed" if refs else "unobserved")
        if not refs:
            site["reason"] = "No exact production hit or direct proof binding in this snapshot."
    return data


def validate_observation(index, row, capture):
    ref = row["selector"]
    if row["entered"] is not True or not ref.startswith("unit:") or (
        row["test"].split("::")[-1] != ref.split("::")[-1]
    ):
        raise ValueError(f"{ref}: no exact execution")
    tests = coverage.unit_items(index, ref)
    if len(tests) != 1:
        raise ValueError(f"{ref}: no unique test")
    src, fn = tests[0]
    if src.digest(fn.locator, "full") != row.get("test_source"):
        raise ValueError(f"{ref}: test changed since execution")
    crate, suite, _, _ = execution.target(ref)
    if capture.key(execution.test_member(crate, suite)) != row.get("target_key"):
        raise ValueError(f"{ref}: build inputs changed since execution")
    target = index.parsed(row["file"])
    if target is None or target.digest(row["item"], "full") != row["source"]:
        raise ValueError(f"{ref}: production item changed since execution")


def observations(index, files, relevant, capture):
    runs = defaultdict(set)
    executed = set()
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = row["file"], row["item"]
                ref = row["selector"]
                if ref not in executed or key in relevant:
                    validate_observation(index, row, capture)
                    executed.add(ref)
                if key in relevant:
                    runs[ref].add(key)
    capture.inputs.check_unchanged()
    return runs, executed


def member_for(ref):
    crate, suite, _, _ = execution.target(ref)
    return execution.test_member(crate, suite)


def attribution_key(root):
    files = ("assurance/identity/site_execution.py", "assurance/identity/site_coverage.py",
             "scripts/evidence_capture.py", "scripts/coverage_mapping.py", "assurance/formal_index.py", "scripts/rust_items.py")
    return hashlib.sha256(b"".join(hashlib.sha256((root / p).read_bytes()).digest()
                                   for p in files)).hexdigest()


def snapshot_errors(index, snapshot, capture):
    errors = []
    if snapshot.get("attribution") != attribution_key(capture.root):
        errors.append("execution attribution code changed, reprofile")
    members = set()
    for ref, locations in snapshot["execution"].items():
        if not ref.startswith("unit:") or not execution.target(ref) or len(coverage.unit_items(index, ref)) != 1:
            errors.append(f"{ref}: no unique Rust test")
            continue
        members.add(member_for(ref))
        if not locations or list(map(tuple, locations)) != sorted(set(map(tuple, locations))):
            errors.append(f"{ref}: missing, duplicate or unsorted hits")
        for file, item in locations:
            src = index.parsed(file)
            if src is None or item not in src.by_locator or not coverage._production(src, src.by_locator[item]):
                errors.append(f"{ref}: missing production target {file} {item}")
    for member in sorted(members | snapshot["targets"].keys()):
        if member not in members or snapshot["targets"].get(member) != capture.key(member):
            errors.append(f"{member}: stale or unmatched execution target, reprofile")
    capture.inputs.check_unchanged()
    return errors


def generate(root, profiles):
    import site_inventory as inventory

    index = Index(root)
    reviews = {k: load_toml(root / spec.path) for k, spec in inventory.INVENTORIES.items()}
    discovered = coverage.discover(root, index)
    relevant = {key for group in discovered.values() for key in group}
    relevant.update((s["file"], s["item"]) for data in reviews.values() for s in data["sites"])
    capture = execution.Capture(root)
    runs, executed = observations(index, profiles, relevant, capture)
    if not runs:
        raise ValueError("no observed production entries")
    previous = root / BINDINGS
    if previous.exists():
        lost = set(load_toml(previous).get("execution", {})) - executed
        missing = sorted(ref for ref in lost if coverage.unit_items(index, ref))
        if missing:
            raise ValueError(f"incomplete profile set: {len(missing)} prior selectors absent, first {missing[0]}")
    lines = ["# Generated by site_links.py from exact profiles. Never edit by hand.",
             "# A hit is not a property assertion or support decision.", f'attribution = "{attribution_key(root)}"', "", "[execution]"]
    for ref, locations in sorted(runs.items()):
        lines.append(f"{json.dumps(ref)} = {json.dumps(sorted(locations))}")
    lines.extend(["", "[targets]"])
    for member in sorted({member_for(ref) for ref in runs}):
        lines.append(f"{json.dumps(member)} = {json.dumps(capture.key(member))}")
    for kind, data in reviews.items():
        lines.extend(["", f"[{kind}]"])
        for site in sorted(attach(data, index.records["records"], runs)["sites"], key=lambda s: s["id"]):
            binding = coverage.evidence(site, index)[0]
            lines.append(f'{json.dumps(site["id"])} = "{binding}"')
    capture.inputs.check_unchanged()
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 assurance/identity/site_links.py DISCOVERY.jsonl ...")
    (REPO_ROOT / BINDINGS).write_text(generate(REPO_ROOT, [Path(p) for p in sys.argv[1:]]))
