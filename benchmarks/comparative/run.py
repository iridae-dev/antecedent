"""Compare fresh and retained Antecedent execution and labeled standalone operations with external libraries."""

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from importlib import metadata
from itertools import permutations
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from antecedent import _native
from cases import CASES, SEED
from prepared import Bound, Fresh, Retained, python_path
from rust_worker import worker

ROOT = Path(__file__).resolve().parents[2]


def measure(factory, n, repeats, *, case=None, rust=None):
    random.seed(SEED)
    np.random.seed(SEED)
    left, right, check, *fixture = factory(n)
    context = worker(rust, case, n, SEED, *fixture[0]) if rust else nullcontext()
    pairs = []
    with context as direct:
        calls = {"antecedent": left, "external": right}
        if direct:
            calls["rust"] = direct
            if getattr(direct, "path_kind", None) in {"study", "nowcast"}:
                calls["prepared_rust"] = lambda: direct(prepared=True)
        if isinstance(left, (Bound, Retained)):
            calls["antecedent"] = left.fresh
            calls["prepared_python"] = left
        orders = list(permutations(calls))
        for i in range(-2, repeats):
            outputs = {}
            elapsed = {}
            for name in orders[i % len(orders)]:
                if name in {"rust", "prepared_rust"}:
                    elapsed[name], outputs[name] = calls[name]()
                    continue
                random.seed(SEED)
                np.random.seed(SEED)
                call = calls[name]
                if isinstance(call, Fresh):
                    call = call.prepare()
                start = time.perf_counter_ns()
                result = call()
                elapsed[name] = time.perf_counter_ns() - start
                outputs[name] = result
                del result
            for name in calls:
                if name != "external":
                    check(outputs[name], outputs["external"])
            if i >= 0:
                pairs.append(elapsed)
    report = {
        "python_path": "fresh study"
        if isinstance(left, Retained)
        else python_path(case),
        "python_setup_ms": getattr(left, "setup_ms", None),
        "rust_path": getattr(direct, "path_kind", None),
        "rust_setup_ms": getattr(direct, "setup_ms", None),
        "pairs_ns": pairs,
        "median_ms": {
            key: statistics.median(p[key] for p in pairs) / 1e6 for key in calls
        },
    }
    for key in calls:
        if key != "external":
            report[f"median_external_over_{key}"] = statistics.median(
                p["external"] / p[key] for p in pairs
            )
    return report


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--rows", nargs="+", type=int, default=[1000, 10000])
    parser.add_argument("--repeats", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rust", type=Path, help="Path to the optimized comparative Rust example"
    )
    args = parser.parse_args()
    if args.repeats < 1 or min(args.rows) < 100:
        parser.error("Use positive repeats and at least 100 rows")
    if not getattr(_native, "__build_optimized__", False):
        parser.error("Install an optimized Antecedent wheel")
    if _native.build_flavor() != "development":
        parser.error("Build with --release --features development")
    report = {
        "build_flavor": _native.build_flavor(),
        "optimized": _native.__build_optimized__,
        "protocol": "five-v2",
        "checkout": git("rev-parse", "HEAD"),
        "changes": git("status", "--short").splitlines(),
        "native_sha256": hashlib.sha256(
            Path(_native.__file__).read_bytes()
        ).hexdigest(),
        "platform": platform.platform(),
        "started_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "seed": SEED,
        "warmups": 2,
        "repeats": args.repeats,
        "thread_limit": 1,
        "order": "all permutations cycled in insertion order",
        "cpu": platform.machine(),
        "versions": {p.metadata["Name"]: p.version for p in metadata.distributions()},
        "results": [],
    }
    if args.rust:
        report["rustc"] = subprocess.check_output(
            ["rustc", "--version"], text=True
        ).strip()
        report["rust_sha256"] = hashlib.sha256(args.rust.read_bytes()).hexdigest()
    failed = False
    for case in args.cases:
        external, factory = CASES[case]
        for n in args.rows:
            row = {
                "case": case,
                "external": external,
                "rows": n,
                "comparison": {
                    "adjustment": "reference",
                    "mediation": "reference",
                    "posterior": "summary",
                }.get(case, "workflow"),
            }
            report["results"].append(row)
            print(case, external, n, end=" ", flush=True)
            try:
                row.update(measure(factory, n, args.repeats, case=case, rust=args.rust))
            except Exception as exc:  # noqa: BLE001 - preserve independent case results
                failed = True
                row["error"] = f"{type(exc).__name__}: {exc}"
                print(row["error"])
            else:
                print("median ms", row["median_ms"])
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
