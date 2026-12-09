#!/usr/bin/env python3
"""Audit the exact Rust publishers and scores of a selected set of compiled measurement tests.

This emits a JSON line per case for wiring and diagnosis. The short runs are
never statistical measurements and do not open or update evidence ledgers.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import tempfile

from _repo import REPO_ROOT
from measurement_groups import calibration_test
from measurement_runner import GroupSpec, libtest_args, load_groups, log_lines
from collect_coverage_records import (
    measurement_owner,
    measurement_product,
    owned_attempts_problem,
    study_record_lines,
)
from evidence_trace_receipts import observations


def audited_scores(
    group: GroupSpec,
    output: str,
    trace: Path,
    binary: Path,
    replicates: int,
    point: int = 1,
) -> dict:
    """Require a completed exact test, its actual return, and its owned scored tally."""
    (test,) = group.tests
    output = log_lines(output)
    if not any(
        line.startswith("test result: ok. 1 passed;") for line in output.splitlines()
    ):
        raise ValueError("the requested Rust test did not pass exactly once")
    facts = observations(trace, binary.stem, {test})["tests"][test]
    returned = set(facts.get("returned", ()))
    source = group.source or f"crates/{group.package}/tests/{group.target}.rs"
    tested = f"{source}::{test}"
    rows = []
    declarations = []
    seen = set()
    for record in study_record_lines(output):
        assay = record["id"]
        if assay in seen:
            raise ValueError(f"duplicate tally {assay}")
        seen.add(assay)
        owner = measurement_owner(record)
        product = measurement_product(record)
        exact = (
            owner is not None
            and owner in returned
            and facts.get("record_owners", {}).get(assay) == owner
            and record["test"] == tested
            and record.get("smoke") is True
            and record["grid_point"] == point
            and record["replicates"] == replicates
            and owned_attempts_problem(record) is None
        )
        rows.append(
            {
                key: record.get(key)
                for key in (
                    "id",
                    "result_unit",
                    "functional",
                    "interval_method",
                    "nominal",
                    "role",
                    "query",
                    "graph_class",
                    "inference",
                    "structure",
                    "validation",
                    "estimator",
                    "dgp",
                )
            }
            | {"exact": exact, "product": product}
        )
        if exact and product is not None and record.get("role") != "named_boundary":
            kind, unit = record["result_unit"]
            declarations.append((f"{kind}:{unit}", product, assay))
    return {
        "returned": sorted(returned),
        "rows": rows,
        "assay_declarations": sorted(declarations),
    }


def run_case(
    root: Path,
    group: GroupSpec,
    binary: Path,
    env: dict[str, str],
    replicates: int,
    timeout: int,
) -> dict:
    (test,) = group.tests
    identity = {"target": group.target, "test": test, "group": group.index}
    with tempfile.TemporaryDirectory(
        prefix="antecedent-calibration-case-"
    ) as temporary:
        trace = Path(temporary) / "publication.tsv"
        try:
            completed = subprocess.run(
                [binary, *libtest_args(group)],
                cwd=root / "crates" / group.package,
                env={**env, "ANTECEDENT_EVIDENCE_TRACE": str(trace)},
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
            if completed.returncode:
                raise ValueError(
                    f"Rust exited {completed.returncode}\n{completed.stdout[-3000:]}"
                )
            point = int(env.get("ANTECEDENT_MEASUREMENT_GRID_POINT", "1"))
            return (
                identity
                | {"error": None}
                | audited_scores(
                    group,
                    completed.stdout,
                    trace,
                    binary,
                    replicates,
                    point,
                )
            )
        except (
            OSError,
            subprocess.TimeoutExpired,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            return identity | {"error": str(error), "rows": []}


def declaration_problem(group: GroupSpec, result: dict) -> str | None:
    expected = set(group.assays)
    actual = {tuple(row) for row in result["assay_declarations"]}
    if expected != actual or len(result["rows"]) != len(expected):
        return (
            f"Rust declarations did not match scored publications. "
            f"Missing {sorted(expected - actual)}, extra {sorted(actual - expected)}, "
            f"emitted tallies {len(result['rows'])} of {len(expected)} declared."
        )
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "binary_root",
        type=Path,
        help="isolated build output with targets/<crate>/test/<target>/bin/test",
    )
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--grid-point", type=int, choices=range(3), default=1)
    parser.add_argument(
        "--check-definitions",
        action="store_true",
        help="check each source-declared assay against its exact scored publication",
    )
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if min(args.jobs, args.replicates, args.timeout) < 1:
        parser.error("jobs, replicates and timeout must be positive")
    root = REPO_ROOT
    groups = [group for group in load_groups(root) if group.target in args.target]
    if args.check_definitions:
        groups = [group for group in groups if group.assays]
    if {group.target for group in groups} != set(args.target):
        parser.error("every target must have scheduled Rust cases")
    binaries = {}
    for group in groups:
        if group.tests is None or len(group.tests) != 1:
            parser.error(f"{group.label} requires one exact case")
        (test,) = group.tests
        source = group.source or f"crates/{group.package}/tests/{group.target}.rs"
        definition = calibration_test(f"{source}::{test}", root)
        if definition is None or definition.selector != (
            group.package,
            group.target,
            test,
        ):
            parser.error(f"{group.label} has no exact Rust case definition")
        key = group.package, group.target
        binary = (
            args.binary_root.resolve()
            / "targets"
            / group.package
            / "test"
            / group.target
            / "bin"
            / "test"
        )
        if not binary.is_file():
            parser.error(f"{group.label} has no compiled test at {binary}")
        binaries[key] = binary

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("ANTECEDENT_MEASUREMENT_", "ANTECEDENT_EVIDENCE_"))
    }
    env.update(
        ANTECEDENT_MEASUREMENT_SMOKE="1",
        ANTECEDENT_MEASUREMENT_GRID_POINT=str(args.grid_point),
        ANTECEDENT_MEASUREMENT_NSIM=str(args.replicates),
        ANTECEDENT_MEASUREMENT_THREADS="1",
        RUST_TEST_THREADS="1",
    )
    failed = False
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(
                run_case,
                root,
                group,
                binaries[group.package, group.target],
                env,
                args.replicates,
                args.timeout,
            ): group
            for group in groups
        }
        for job in as_completed(futures):
            result = job.result()
            if args.check_definitions and result["error"] is None:
                result["error"] = declaration_problem(futures[job], result)
            failed |= bool(result["error"])
            print(json.dumps(result, sort_keys=True), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
