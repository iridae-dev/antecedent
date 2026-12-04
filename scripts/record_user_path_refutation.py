#!/usr/bin/env python3
"""Re-record the `user_path_refutation` baseline from a Criterion run.

    python3 scripts/record_user_path_refutation.py            # read target/criterion, rewrite the record
    python3 scripts/record_user_path_refutation.py --run      # bench first, then record
    BENCH_RUNNER="path/to/lock.sh" python3 scripts/record_user_path_refutation.py --run

The record covers `user_path_refutation/<route>/<full|cheap>/n_<rows>/threads_<t>` of
`crates/antecedent/benches/user_path.rs`: one analysis per route at library defaults with the
Full and the Cheap refutation suite, at the base row count of the route's measurement test.

`--run` benches one core (`USER_PATH_THREADS=1`) with `--features development`, a build whose
routes with owed verification records still run. `BENCH_RUNNER` is a command prefix for the
cargo invocation (a build-slot lock, for instance). Without `--run` the script reads the
estimates a previous run left under `target/criterion` (or `CRITERION_DIR`).

The rewrite replaces the whole `user_path_refutation` record in
`benches/baselines/baselines.toml` (machine class, commit, date, narrative, timings and gates)
and regenerates `benches/baselines/user_path_refutation.md`. Each gate is the recorded mean plus
the 25 % budget `scripts/bench_regression.py` fails on. The marker `reestablish` is dropped: the
numbers describe the code at the recorded commit. Re-run it after a speed change lands, then
commit the two files.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from _repo import REPO_ROOT

REGISTRY = REPO_ROOT / "benches" / "baselines" / "baselines.toml"
NOTE = REPO_ROOT / "benches" / "baselines" / "user_path_refutation.md"
GROUP = "user_path_refutation"
RECORD_ID = "user_path_refutation"
BUDGET = 1.25
HEADER = "[[baseline]]"


def run_benches() -> None:
    command = shlex.split(os.environ.get("BENCH_RUNNER", "")) + [
        "cargo", "bench", "-p", "antecedent", "--features", "development",
        "--bench", "user_path", "--", GROUP,
    ]
    env = dict(os.environ, USER_PATH_THREADS="1")
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def fmt_time(ns: float) -> tuple[str, str]:
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.3g}", unit
    return f"{ns / 1e3:.3g}", "µs"


def collect(criterion: Path) -> list[dict]:
    rows = []
    for estimates in sorted((criterion / GROUP).glob("**/new/estimates.json")):
        meta = json.loads((estimates.parent / "benchmark.json").read_text(encoding="utf-8"))
        full_id = meta["full_id"]
        parts = full_id.split("/")
        if parts[0] != GROUP or len(parts) != 5:
            continue
        mean = json.loads(estimates.read_text(encoding="utf-8"))["mean"]
        rows.append(
            {
                "id": full_id,
                "route": parts[1],
                "suite": parts[2],
                "rows": parts[3].removeprefix("n_"),
                "threads": parts[4].removeprefix("threads_"),
                "mean": mean["point_estimate"],
                "lower": mean["confidence_interval"]["lower_bound"],
                "upper": mean["confidence_interval"]["upper_bound"],
            }
        )
    return rows


def machine_class() -> str:
    brand = ""
    memory = ""
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
        size = int(subprocess.run(
            ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
        ).stdout)
        memory = f"{size // 2**30} GB"
    except (OSError, subprocess.CalledProcessError, ValueError):
        brand = platform.processor() or platform.machine()
    return f"{brand} ({platform.machine()}), {memory}".replace(", )", ")").rstrip(", ")


def head_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short=10", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
        check=True,
    ).stdout.strip()


def render(rows: list[dict]) -> str:
    established = datetime.date.today().isoformat()
    machine = machine_class()
    commit = head_commit()
    threads = sorted({row["threads"] for row in rows})
    table = []
    timings = []
    gates = []
    for row in rows:
        mean_v, mean_u = fmt_time(row["mean"])
        lo_v, lo_u = fmt_time(row["lower"])
        hi_v, hi_u = fmt_time(row["upper"])
        gate_v, gate_u = fmt_time(row["mean"] * BUDGET)
        cell = (
            f"| `{row['route']}` | {row['suite']} | {row['rows']} | **{mean_v} {mean_u}** | "
            f"{lo_v} {lo_u} / {hi_v} {hi_u} | ≤ **{gate_v} {gate_u}** |"
        )
        table.append(cell)
        timings.append(
            f'[[baseline.timings]]\nvalue = "{mean_v}"\nunit = "{mean_u}"\nkind = "measurement"\n'
            f"context = {json.dumps(cell, ensure_ascii=False)}\n"
        )
        gates.append(
            f'[[baseline.gates]]\nworkload = "{GROUP}/{row["route"]}/{row["suite"]}/n_{row["rows"]}"\n'
            f'value = "{gate_v}"\nunit = "{gate_u}"\n'
        )
    narrative = f"""# User-path latency with refutation

Commit: {commit}

Workload: `{GROUP}/<route>/<full|cheap>/n_<rows>/threads_<t>` in
`crates/antecedent/benches/user_path.rs`. One analysis per route at library defaults (the default
inference configuration, the default bootstrap and refutation replicate counts) with the Full
and the Cheap refutation suite, at the base row count of the route's measurement test
(`rows` is the cluster count for `interference_cluster_neyman`). The latency a user sees from
`Study::run` includes refutation; the `user_path_*` jobs of the `user_path` record skip it and
do not bound it.

Established: {established}
Machine class: {machine}

Threads: {", ".join(threads)} (`USER_PATH_THREADS`). Criterion sample size: 10.
Regression budget: 25 % over the recorded mean, the budget `scripts/bench_regression.py` applies.

## Accepted measurement

| Route | Suite | Rows | Mean wall time | CI (lower / upper) | Gate |
|-------|-------|------|----------------|--------------------|------|
""" + "\n".join(table) + """

## How to re-record

Other work changes these numbers. Re-record after it lands, on a quiet machine, and commit the
registry and the generated note:

```bash
python3 scripts/record_user_path_refutation.py --run
python3 scripts/gate_hot_path_baselines.py --write
```

`--run` benches one core with `--features development`; without it the script reads the
estimates under `target/criterion`.
"""
    record = (
        f"{HEADER}\nid = \"{RECORD_ID}\"\ntitle = \"User-path latency with refutation\"\n"
        f"required = false\nestablished = \"{established}\"\n"
        f"machine_class = {json.dumps(machine, ensure_ascii=False)}\ncommit = \"{commit}\"\n"
        f"waiver = \"\"\nnarrative = '''\n{narrative}'''\n\n"
        + "\n".join(gates)
        + "\n"
        + "\n".join(timings)
    )
    return record


def splice(registry: str, record: str) -> str:
    marker = f'{HEADER}\nid = "{RECORD_ID}"\n'
    start = registry.find(marker)
    if start < 0:
        return registry.rstrip("\n") + "\n\n" + record
    end = registry.find(f"\n{HEADER}\n", start + len(marker))
    tail = registry[end + 1 :] if end >= 0 else ""
    head = registry[:start]
    return head + record + ("\n" + tail if tail else "")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--run"]):
        print("usage: record_user_path_refutation.py [--run]", file=sys.stderr)
        return 2
    if argv == ["--run"]:
        run_benches()
    criterion = Path(os.environ.get("CRITERION_DIR", REPO_ROOT / "target" / "criterion"))
    rows = collect(criterion)
    if not rows:
        print(f"no {GROUP} estimates under {criterion}; run with --run", file=sys.stderr)
        return 1
    REGISTRY.write_text(
        splice(REGISTRY.read_text(encoding="utf-8"), render(rows)), encoding="utf-8", newline="\n"
    )
    print(f"recorded {len(rows)} {GROUP} benchmarks in {REGISTRY.relative_to(REPO_ROOT)}")
    print("next: python3 scripts/gate_hot_path_baselines.py --write")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
