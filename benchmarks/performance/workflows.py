#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Measure one public workflow at a time, with an isolated process per repeat."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CASES = (
    "parquet-answer",
    "resident-answer",
    "parquet-read",
    "refresh",
    "artifact-save",
    "artifact-replay",
)
SEED = 37
CHUNK_ROWS = 8192
BOOTSTRAP = 199
COLUMNS = ("t", "y", "z")
GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def orders(rows):
    import numpy as np

    rng = np.random.default_rng(SEED)
    z = rng.normal(size=rows)
    t = (rng.random(rows) < 1 / (1 + np.exp(-z))).astype(float)
    y = 2 * t + z + rng.normal(scale=0.4, size=rows)
    return {"t": t, "y": y, "z": z}


def write_fixture(path, rows):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = orders(rows)
    mask = np.arange(rows) % 8 == 0
    columns["signal"] = pa.array(columns["z"], mask=mask)
    rng = np.random.default_rng(SEED + 1)
    for index in range(12):
        columns[f"extra_{index}"] = rng.normal(size=rows)
    pq.write_table(pa.table(columns), path, row_group_size=CHUNK_ROWS, compression="zstd")


def peak_rss():
    # ru_maxrss is a lifetime high-water mark, including fixture setup and imports.
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value * (1024 if sys.platform == "linux" else 1)


def inspect_answer(outcome, bootstrap, *, refute=False):
    from antecedent.outcomes import require_success

    result = require_success(outcome)
    perf = result.performance
    effect = outcome.answer.value
    require(
        effect is not None and math.isfinite(effect) and abs(effect - 2) < 0.25,
        "known-truth ATE check failed",
    )
    require(not perf.cancelled and not perf.early_stopped, "incomplete numerical work")
    if bootstrap:
        require(
            perf.bootstrap_replicates_requested == bootstrap
            and perf.bootstrap_replicates_ok == bootstrap
            and result.estimate.se_bootstrap is not None
            and math.isfinite(result.estimate.se_bootstrap),
            "incomplete bootstrap",
        )
    if refute:
        require(
            result.validation.ran
            and result.validation.count > 0
            and not result.validation.computation_failures,
            "incomplete refutation",
        )
    else:
        require(not result.validation.ran, "unexpected refutation")
    return {
        "effect": effect,
        "plan_id": perf.plan_id,
        "scientific_unit": result.measurement.unit,
        "native_wall_ns": perf.wall_time_ns,
        "native_peak_memory_bytes": perf.peak_memory_bytes,
        "borrowed_bytes": perf.bytes_borrowed,
        "native_stage_ns": dict(perf.stage_timings or {}),
        "bootstrap_requested": perf.bootstrap_replicates_requested,
        "bootstrap_completed": perf.bootstrap_replicates_ok,
        "bootstrap_se": result.estimate.se_bootstrap,
        "refutations": result.validation.count,
        "would_refuse": [dict(entry) for entry in result.would_refuse],
    }


def file_case(args, folder, execution):
    import antecedent as ant
    import numpy as np

    def open_source(columns):
        return ant.data.from_parquet(
            folder / "orders.parquet",
            columns,
            chunk_rows=CHUNK_ROWS,
            execution=execution,
        )

    if args.case == "parquet-read":
        columns = (*COLUMNS, "signal")

        def check(data):
            require(tuple(data) == columns, "projection changed")
            require(all(len(column) == args.rows for column in data.values()), "incomplete read")
            nulls = int(np.isnan(data["signal"]).sum())
            require(nulls == (args.rows + 7) // 8, "validity mask changed")
            return {
                "rows_read": args.rows,
                "nulls": nulls,
                "columns": list(columns),
                "array_bytes": sum(column.nbytes for column in data.values()),
            }

        return lambda: open_source(columns).read(), check

    options = dict(
        graph=GRAPH,
        query=ant.AverageEffect("t", "y"),
        execution=execution,
        inference=ant.Frequentist(bootstrap=BOOTSTRAP),
        refute=args.refute,
        estimator="linear.adjustment.ate",
    )

    def check_answer(value):
        return inspect_answer(value, BOOTSTRAP, refute=args.refute == "full")

    if args.case == "resident-answer":
        resident = ant.data.table(open_source(COLUMNS).read())
        return lambda: ant.analyze(resident, **options), check_answer
    return lambda: ant.analyze(open_source(COLUMNS), **options), check_answer


def refresh_case(args, execution, data):
    import antecedent as ant
    import numpy as np
    from antecedent.state import RefreshMutation, RefreshObservation, RetainedRefresh

    split = args.rows - args.rows // 10
    study = ant.prepare(
        {name: column[:split] for name, column in data.items()},
        graph=GRAPH,
        query=ant.AverageEffect("t", "y"),
        estimator="linear.adjustment.ate",
        inference=ant.Frequentist(bootstrap=0),
        refute=False,
        execution=execution,
    )
    design = np.column_stack((np.ones(args.rows), data["t"], data["z"]))
    rows = [
        RefreshObservation(i, tuple(row), float(y))
        for i, (row, y) in enumerate(zip(design, data["y"], strict=True))
    ]
    refresh = RetainedRefresh.start(study, source="orders", width=3, rows=rows[:split])
    append = RefreshMutation.append("orders", rows[split:])
    correction = RefreshMutation.set_mask(5, True)

    def call():
        started = time.perf_counter_ns()
        appended = refresh.apply(append)
        first = refresh.result()
        append_done = time.perf_counter_ns()
        corrected = refresh.apply(correction)
        second = refresh.result()
        stages = {"append": append_done - started, "correct": time.perf_counter_ns() - append_done}
        return appended, first, corrected, second, stages

    def check(value):
        appended, first, corrected, second, stages = value
        require(appended == "updated" and corrected == "recomputed", "refresh path changed")
        keep = np.arange(args.rows) != 5
        for result, x, y in ((first, design, data["y"]), (second, design[keep], data["y"][keep])):
            expected = np.linalg.lstsq(x, y, rcond=None)[0]
            require(
                result["n"] == len(y) and np.allclose(result["beta"], expected, atol=1e-9),
                "refresh disagrees with a full refit",
            )
        refresh.verify()
        return {
            "appended_rows": args.rows - split,
            "active_rows": second["n"],
            "retained_rows": second["rows"],
            "refresh_frame_admission_bytes": refresh.frame_bytes,
            "stage_ns": stages,
        }

    return call, check


def artifact_case(args, folder, execution):
    import antecedent as ant
    from antecedent import compiled_study
    from antecedent.artifacts import artifact_identity

    path = folder / "compiled-study.causal"
    manifest = folder / "compiled-study.json"
    if args.case == "artifact-replay":
        expected = json.loads(manifest.read_text())

        def replay():
            data = path.read_bytes()
            return compiled_study.open_study(
                data,
                expected["program_identity"],
                retained_identity=expected["artifact_identity"],
            )

        def check(opened):
            require(
                opened.resumable
                and opened.claim_intact
                and not opened.unresolved
                and opened.estimate == opened.claim_estimate == expected["effect"],
                "compiled study replay disagrees with the verified claim",
            )
            return expected

        return replay, check

    outcome = ant.prepare(
        orders(args.rows),
        graph=GRAPH,
        query=ant.AverageEffect("t", "y"),
        estimator="linear.adjustment.ate",
        inference=ant.Frequentist(bootstrap=0),
        refute=False,
        execution=execution,
    ).estimate()
    observed = inspect_answer(outcome, 0)

    def save():
        started = time.perf_counter_ns()
        saved = outcome.study.save_compiled_study()
        encoded = time.perf_counter_ns()
        size = path.write_bytes(saved.data)
        return saved, size, {"encode": encoded - started, "write": time.perf_counter_ns() - encoded}

    def check(value):
        saved, size, stages = value
        require(
            size == len(saved.data) > 0 and path.read_bytes() == saved.data,
            "incomplete artifact write",
        )
        identity = artifact_identity(saved.data)
        opened = compiled_study.open_study(
            saved.data, saved.expected_identity, retained_identity=identity
        )
        require(
            opened.resumable
            and opened.claim_intact
            and not opened.unresolved
            and opened.estimate == opened.claim_estimate == observed["effect"],
            "saved study does not replay the verified claim",
        )
        expected = {
            "artifact_bytes": size,
            "artifact_identity": identity,
            "program_identity": saved.expected_identity,
            "effect": observed["effect"],
        }
        manifest.write_text(json.dumps(expected))
        return {**expected, "stage_ns": stages, "would_refuse": observed["would_refuse"]}

    return save, check


def worker(args):
    import antecedent as ant
    import numpy as np
    from antecedent import _native
    from antecedent.errors import CausalResourceError

    limit = args.memory_mib * 1024**2 if args.memory_mib else None
    execution = ant.Execution(
        seed=SEED, threads=args.threads, device="cpu", limits=ant.ResourceLimits(memory_bytes=limit)
    )
    folder = args.worker
    if args.case.startswith(("parquet-", "resident-")):
        call, check = file_case(args, folder, execution)
    elif args.case == "refresh":
        call, check = refresh_case(args, execution, orders(args.rows))
    else:
        call, check = artifact_case(args, folder, execution)

    before = peak_rss()
    started = time.perf_counter_ns()
    try:
        value = call()
    except CausalResourceError as error:
        finished = time.perf_counter_ns()
        peak = peak_rss()
        sample = {"status": "resource_refused", "detail": str(error)}
    else:
        finished = time.perf_counter_ns()
        peak = peak_rss()
        sample = {"status": "completed", "observed": check(value)}

    sample.update(
        elapsed_ns=finished - started,
        setup_peak_rss_bytes=before,
        peak_rss_bytes=peak,
    )
    if peak is None:
        sample["peak_rss_unsupported"] = f"no ru_maxrss conversion for {sys.platform}"
    with Path(_native.__file__).open("rb") as native_file:
        native_digest = hashlib.file_digest(native_file, "sha256").hexdigest()
    return {
        "finished_ns": finished,
        "sample": sample,
        "build": {
            "package": ant.__file__,
            "native": _native.__file__,
            "native_sha256": native_digest,
            "flavor": ant.build_flavor(),
            "numpy": np.__version__,
        },
    }


def run_worker(args, case, folder):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        case,
        "--worker",
        str(folder),
        "--rows",
        str(args.rows),
        "--threads",
        str(args.threads),
    ]
    if args.memory_mib:
        cmd.extend(("--memory-mib", str(args.memory_mib)))
    if args.refute is not None:
        cmd.extend(("--refute", args.refute))
    started = time.perf_counter_ns()
    process = subprocess.run(cmd, check=False, capture_output=True, text=True)
    total = time.perf_counter_ns() - started
    if process.returncode:
        # A signal alone cannot establish that the OS killed the worker for OOM.
        return {
            "sample": {
                "status": "worker_signalled" if process.returncode < 0 else "worker_failed",
                "returncode": process.returncode,
                "stderr": process.stderr,
                "worker_round_trip_ns": total,
            }
        }
    result = json.loads(process.stdout)
    result["sample"]["launch_to_operation_end_ns"] = result.pop("finished_ns") - started
    result["sample"]["worker_round_trip_ns"] = total
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--memory-mib", type=int, help="engine admission limit for Parquet cases")
    parser.add_argument(
        "--refute",
        choices=("full", "none"),
        help="validation for complete answer cases (default: full)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 512 or min(args.threads, args.repeats) < 1:
        parser.error("rows must be at least 512, and threads and repeats must be positive")
    if args.memory_mib is not None and (
        args.memory_mib < 1 or not args.case.startswith("parquet-")
    ):
        parser.error("--memory-mib is positive and applies to the Parquet cases")
    if args.case in ("parquet-answer", "resident-answer"):
        args.refute = args.refute or "full"
    elif args.refute is not None:
        parser.error("--refute applies to the complete answer cases")
    if args.worker is not None:
        print(json.dumps(worker(args), allow_nan=False))
        return
    if args.output is None:
        parser.error("--output is required to retain the samples")

    script = Path(__file__).resolve()
    root = script.parents[2]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
        )
    )
    report = {
        "schema": 1,
        "case": args.case,
        "revision": revision,
        "working_tree_dirty": dirty,
        "seed": SEED,
        "harness_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "host": platform.node(),
        "python": sys.version,
        "rows": args.rows,
        "threads": args.threads,
        "memory_mib": args.memory_mib,
        "refute": args.refute,
        "warmups_per_worker": 0,
        "samples": [],
    }
    with tempfile.TemporaryDirectory(prefix="antecedent-workflows-") as directory:
        folder = Path(directory)
        if args.case.startswith(("parquet-", "resident-")):
            import pyarrow

            path = folder / "orders.parquet"
            write_fixture(path, args.rows)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            report["fixture"] = {
                "bytes": path.stat().st_size,
                "sha256": digest,
                "pyarrow": pyarrow.__version__,
                "row_group_rows": CHUNK_ROWS,
                "chunk_rows": CHUNK_ROWS,
                "compression": "zstd",
                "columns": 16,
            }
        if args.case == "artifact-replay":
            setup = run_worker(args, "artifact-save", folder)
            if setup["sample"]["status"] != "completed":
                report["fixture_failure"] = setup["sample"]
            else:
                report["artifact_producer"] = setup
        if "fixture_failure" not in report:
            for repeat in range(args.repeats):
                response = run_worker(args, args.case, folder)
                report["samples"].append({"repeat": repeat, **response["sample"]})
                if "build" in response:
                    first_build = report.setdefault("build", response["build"])
                    require(first_build == response["build"], "worker build changed during run")

    completed = [sample for sample in report["samples"] if sample["status"] == "completed"]
    if completed:
        report["median_elapsed_ns"] = statistics.median(s["elapsed_ns"] for s in completed)
        resident_peaks = [s["peak_rss_bytes"] for s in completed if s["peak_rss_bytes"] is not None]
        if resident_peaks:
            report["median_peak_rss_bytes"] = statistics.median(resident_peaks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{args.case}: {len(completed)}/{args.repeats} completed. {args.output}")
    if len(completed) != args.repeats:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
