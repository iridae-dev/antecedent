#!/usr/bin/env python3
"""Diff the support matrix against the published predecessor tag, coordinate by coordinate.

Every coordinate of the cartesian product of the support axes (query x graph class x structure x
inference x validation) is classified at the predecessor tag and in the working tree as
`supported`, `n_a` or `not_supported`. At the tag the hand-classified registries decide, with a
supported cell first, then an n/a rule, then a closed rule. In the working tree the compiler's
recipes decide (`derived_units`): a coordinate with a compile recipe runs (its release standing is
its records'), a typed impossibility is n/a, and every other coordinate is refused with its recipe
refusal. A route that is not supported refuses in release builds.

* A lost capability is a coordinate that was supported at the predecessor and is not supported now. The release condition is zero of them.
* A graphless support entry (family, design, method) at the predecessor that is absent now is a lost
  capability too.
* A changed refusal is a coordinate refused or n/a at the predecessor whose refusal class changed
  (refused to n/a or the reverse) while it still does not run; the reasons are listed so a
  reviewer reads each class change.
* A gained capability is a coordinate that did not run at the predecessor and does now.

`--require-zero` exits non-zero on any lost capability. The report is read-only and runs no test.
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
import tomllib
from collections import Counter

from _repo import REPO_ROOT

TAG = "v2.4.1"
SUPPORTED, N_A, REFUSED = "supported", "n_a", "not_supported"
RUNS = (SUPPORTED,)
AXES = ("query", "graph_class", "structure", "inference", "validation")
RULE_AXES = {
    "queries": "query",
    "graph_classes": "graph_class",
    "structures": "structure",
    "inferences": "inference",
    "validations": "validation",
}
FILES = {
    "axes": "assurance/support/generated/support_axes.toml",
    "supported": "assurance/support/support_cells.toml",
    "closed": "assurance/support/support_refusal_reasons.toml",
    "n_a": "assurance/support/support_n_a.toml",
    "graphless": "assurance/support/support_graphless.toml",
}
"""The registries at a tag before the units were derived from the compiler."""
#: The registry file names at a published tag that predates the support vocabulary. A historical
#: ref is read by the name the file had at that ref; the working tree by its current name.
HISTORICAL_FILES = {
    "axes": "parity/support_axes.toml",
    "supported": "parity/support_licensed.toml",
    "closed": "parity/support_closed.toml",
    "n_a": "parity/support_n_a.toml",
    "graphless": "parity/support_graphless.toml",
}


def _tag_text(path: str, tag: str) -> str:
    return subprocess.run(
        ["git", "show", f"{tag}:{path}"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout


def _historical_path(name: str, path: str, tag: str) -> str:
    """The file's name at `tag`: the current name when the tag has it, else the older one."""
    old = HISTORICAL_FILES.get(name)
    if old is None:
        return path
    probe = subprocess.run(
        ["git", "cat-file", "-e", f"{tag}:{path}"], cwd=REPO_ROOT, capture_output=True, check=False
    )
    return path if probe.returncode == 0 else old


def load_registries(tag: str | None = None) -> dict:
    """The support registries at a tag, or the working tree's derived from the recipes."""
    if tag is None:
        return derived_registries()
    return {
        name: tomllib.loads(_tag_text(_historical_path(name, path, tag), tag))
        for name, path in FILES.items()
    }


def derived_registries() -> dict:
    """The working tree in the registries' shape: one exact rule per refused coordinate."""
    import derived_units
    import unit_index

    text = unit_index.recipe_refusal_text()

    def rules(refusals: dict[str, str]) -> list[dict]:
        out = []
        for coordinate, detail in refusals.items():
            cell = derived_units.cell_of(coordinate)
            out.append({**{key: [cell[axis]] for key, axis in RULE_AXES.items()},
                        "reason": text.get(detail, detail)})
        return out

    return {
        "axes": tomllib.loads((REPO_ROOT / FILES["axes"]).read_text(encoding="utf-8")),
        "supported": {"cell": [derived_units.cell_of(ident) for ident in derived_units.matrix()]},
        "closed": {"closed": rules(derived_units.refused())},
        "n_a": {"n_a": rules(derived_units.not_applicable())},
        "graphless": {"support": list(derived_units.graphless().values())},
    }


def coordinates(axes: dict) -> list[tuple]:
    values = {
        "query": axes["queries"],
        "graph_class": axes["graph_classes"],
        "structure": axes["structures"],
        "inference": axes["inferences"],
        "validation": axes["validations"],
    }
    return list(itertools.product(*(values[a] for a in AXES)))


def _matches(rule: dict, coord: tuple) -> bool:
    by_axis = dict(zip(AXES, coord, strict=False))
    return all(by_axis[axis] in rule[key] for key, axis in RULE_AXES.items() if key in rule)


def classify(registries: dict, coord: tuple) -> tuple[str, str]:
    """(class, reason) of one coordinate; the reason is empty for a supported coordinate."""
    if coord in registries["_supported_keys"]:
        return SUPPORTED, ""
    for rule in registries["n_a"].get("n_a", []):
        if _matches(rule, coord):
            return N_A, rule.get("reason", "")
    for rule in registries["closed"].get("closed", []):
        if _matches(rule, coord):
            return REFUSED, rule.get("reason", "")
    return REFUSED, "not supported by default"


def _prepare(registries: dict) -> dict:
    registries["_supported_keys"] = {
        tuple(cell[a] for a in AXES) for cell in registries["supported"].get("cell", [])
    }
    return registries


def _graphless_keys(registries: dict) -> set[tuple]:
    return {
        (row.get("family"), row.get("design"), row.get("method"))
        for row in registries.get("graphless", {}).get("support", [])
    }


def diff(old: dict, new: dict) -> dict:
    old, new = _prepare(old), _prepare(new)
    lost, changed, gained, counts = [], [], [], Counter()
    for key in sorted(_graphless_keys(old) - _graphless_keys(new), key=str):
        lost.append({"coordinate": key, "before": "graphless_support", "after": "absent", "reason": ""})
    for coord in coordinates(new["axes"]):
        before, reason_before = classify(old, coord)
        after, reason_after = classify(new, coord)
        counts[(before, after)] += 1
        if before in RUNS and after not in RUNS:
            lost.append({"coordinate": coord, "before": before, "after": after, "reason": reason_after})
        elif before not in RUNS and after in RUNS:
            gained.append({"coordinate": coord, "before": before, "after": after})
        elif before != after:
            changed.append(
                {
                    "coordinate": coord, "before": before, "after": after,
                    "reason_before": reason_before, "reason_after": reason_after,
                }
            )
    return {
        "tag": TAG,
        "coordinates": sum(counts.values()),
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(counts.items())},
        "lost": lost,
        "changed_refusals": changed,
        "gained": gained,
    }


def build(tag: str = TAG) -> dict:
    return diff(load_registries(tag), load_registries())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--require-zero", action="store_true")
    args = parser.parse_args(argv)
    result = build(args.tag)
    print(f"coordinates {result['coordinates']} against {args.tag}")
    for transition, n in result["transitions"].items():
        print(f"  {transition}: {n}")
    for entry in result["lost"]:
        print(f"LOST {entry['coordinate']}: {entry['before']} -> {entry['after']}: {entry['reason'][:160]}")
    for entry in result["changed_refusals"]:
        print(f"CHANGED {entry['coordinate']}: {entry['before']} -> {entry['after']}")
    print(
        f"{len(result['lost'])} lost capabilities, {len(result['changed_refusals'])} changed "
        f"refusals, {len(result['gained'])} gained"
    )
    return 1 if args.require_zero and result["lost"] else 0


if __name__ == "__main__":
    sys.exit(main())
