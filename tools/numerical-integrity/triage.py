#!/usr/bin/env python3
"""Rank NSan review leads using the reported binary64 result and shadow."""

import argparse
from collections import defaultdict
from itertools import chain
import csv
import json
from pathlib import Path
import re
import shlex
import sys


NATIVE_HEX = re.compile(r"\(native\):[^\n]*?\bhex:\s*(\S+)")
TRUNCATED_HEX = re.compile(r"shadow truncated to double\s*:[^\n]*?\bhex:\s*(\S+)")
FRAME = re.compile(r"\bin ((?:\w+::)+\w+)(?=\s|$)")


def rank_warning(kind, example):
    native = NATIVE_HEX.search(example)
    rounded = TRUNCATED_HEX.search(example)
    if native and rounded:
        try:
            actual = float.fromhex(native[1])
            expected = float.fromhex(rounded[1])
        except (ValueError, OverflowError):
            pass
        else:
            if abs(expected) < float("inf") and not abs(actual) < float("inf"):
                return 0, "finite binary64 result lost"
            if actual == 0.0 and 0.0 < abs(expected) < float("inf"):
                return 1, "representable nonzero rounded to zero"
    if kind.startswith("floating-point comparison results depend on precision"):
        return 2, "precision-dependent branch"
    if "return value" in kind:
        return 3, "return value divergence"
    if "checking store" in kind:
        return 4, "stored value divergence"
    return 5, "intermediate divergence"


def stack_frames(example, libraries):
    frames = [frame[1] for frame in FRAME.finditer(example)]
    workspace = [frame for frame in frames if frame.partition("::")[0] in libraries]
    test = next((frame for frame in workspace if "::tests::" in frame), "")
    function = workspace[0] if workspace else ""
    return test, function


def triage(report):
    workload = report["unit_test_baseline"]
    packages = {name.replace("-", "_"): name for name in report["packages"]}
    packages.update({library: name for name, library in report.get("package_libraries", {}).items()})
    known_libraries = packages.keys() | workload["unit_tests"].keys()
    groups = []
    for lead in workload.get("shadow_review_leads", []):
        example = lead.get("example", "")
        priority, reason = rank_warning(lead["kind"], example)
        stack_test, function = stack_frames(example, known_libraries)
        library, _, stack_case = stack_test.partition("::")
        replay_case = lead.get("test") or stack_case
        package = packages.get(lead.get("replay_library") or library)
        if package is None and len(lead["cases"]) == 1:
            package = packages.get(lead["cases"][0])
        command = ["python3", "tools/numerical-integrity/run.py", "--shadow-unit-tests",
                   "--shadow-clang", report.get("shadow_clang", "clang")]
        if package:
            command.extend(["-p", package])
        if replay_case:
            command.extend(["--unit-test", replay_case])
        groups.append({"priority": priority, "reason": reason, "location": lead["location"],
                       "function": function, "test": replay_case, "package": package,
                       "binaries": lead["cases"],
                       "warning": lead["kind"], "occurrences": lead["count"], "replay": shlex.join(command),
                       "example": example})
    return sorted(groups, key=rank_order)


def rank_order(lead):
    return (lead["priority"], not lead["location"], lead["location"] or lead["function"], lead["test"])


def triage_batches(reports):
    unique = {}
    for report in reports:
        for lead in triage(report):
            place = lead["location"] or lead["function"] or lead["package"] or tuple(lead["binaries"])
            key = place, lead["warning"]
            earlier = unique.get(key)
            if earlier is None:
                unique[key] = lead
                continue
            representative = min((lead, earlier), key=lambda row: (row["priority"], not row["test"]))
            unique[key] = {**representative,
                           "occurrences": lead["occurrences"] + earlier["occurrences"],
                           "binaries": sorted(set(lead["binaries"]) | set(earlier["binaries"]))}
    return sorted(unique.values(), key=rank_order)


def batch_replays(ranked, clang, limit):
    groups = defaultdict(list)
    selected = set()
    for lead in ranked:
        package, test = lead["package"], lead["test"]
        if not (package and test) or (package, test) in selected:
            continue
        groups[package].append(test)
        selected.add((package, test))
        if len(selected) == limit:
            break
    return [shlex.join(["python3", "tools/numerical-integrity/run.py", "--shadow-unit-tests",
                        "--shadow-clang", clang, "-p", package,
                        *(arg for test in tests for arg in ("--unit-test", test))])
            for package, tests in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="JSON from one or more --shadow-unit-tests runs")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="retain representative warning stacks")
    output.add_argument("--replays", metavar="COUNT", type=int, help="print package-batched exact replays")
    args = parser.parse_args()
    reports = (json.loads(path.read_bytes()) for path in args.reports)
    first = next(reports)
    ranked = triage_batches(chain((first,), reports))
    if args.json:
        print(json.dumps(ranked, indent=2))
    elif args.replays is not None:
        if args.replays <= 0:
            parser.error("--replays requires a positive count")
        commands = batch_replays(ranked, first.get("shadow_clang", "clang"), args.replays)
        print(*commands, sep="\n")
    else:
        writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        columns = ("priority", "reason", "location", "function", "test", "occurrences", "replay")
        writer.writerow(columns)
        writer.writerows([item[column] for column in columns] for item in ranked)


if __name__ == "__main__":
    main()
