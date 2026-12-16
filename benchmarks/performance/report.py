"""Publish one complete performance run, or verify its rendered tables."""

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "latest.json"
WORK = [
    "parquet-read",
    "parquet-answer",
    "resident-answer",
    "parquet-answer-none",
    "resident-answer-none",
    "refresh",
    "artifact-save",
    "artifact-replay",
]
BOUNDARY = ["boundary", "columns", "returns", "heap"]


def require(condition, label):
    if not condition:
        raise ValueError(f"Incomplete or inconsistent measurement {label}")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(root):
    data = root / "data"
    cases = {}
    for path in sorted(data.glob("*.json")):
        case = json.loads(path.read_text())
        case.pop("host", None)
        for obj in (
            case,
            case.get("build", {}),
            case.get("artifact_producer", {}).get("build", {}),
        ):
            obj.pop("package", None)
            obj.pop("native", None)
        cases[path.stem] = case
    probes = {}
    for path in sorted(data.rglob("*")):
        if path.suffix in {".csv", ".txt", ".sha256"}:
            lines = path.read_text().splitlines()
            if path.stem in BOUNDARY:
                require(
                    sha(Path(lines.pop(0))) == cases["capabilities"]["native_sha256"],
                    path,
                )
            probes[str(path.relative_to(data))] = lines
    meta = {
        "date": datetime.now(timezone.utc).astimezone().date().isoformat(),
        "engine": subprocess.check_output(
            [
                "git",
                "rev-parse",
                "--verify",
                os.environ["ENGINE_REVISION"] + "^{commit}",
            ],
            text=True,
        ).strip(),
        "cpu": os.environ["CPU"],
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "facade_sha256": sha(Path(os.environ["FACADE"])),
        "resampling_sha256": sha(root / "resampling1"),
        "laplace_sha256": sha(root / "kernel_workflows.hashes"),
    }
    return {"run": meta, "cases": cases, "probes": probes}


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(str(x).replace("|", r"\|") for x in row) + " |"

    return (
        "\n".join(
            [
                line([h.replace("-", " ") for h in headers.split()]),
                line(["---"] * len(headers.split())),
                *map(line, rows),
            ]
        )
        + "\n"
    )


def elapsed(samples, n, key="elapsed_ns"):
    times = [s[key] / 1e6 for s in samples]
    require(len(times) == n and min(times) > 0, key)
    return [f"{median(times):,.3f}", f"{min(times):,.3f}–{max(times):,.3f}"]


def render(snapshot):
    meta, c, p = snapshot["run"], snapshot["cases"], snapshot["probes"]
    base = c["resident-answer"]
    build = base["build"]
    require(
        c["artifact-replay"]["artifact_producer"]["build"] == build, "replay producer"
    )
    require(build["flavor"] == "development", "build flavor")
    for name in WORK + ["estimates-1", "estimates-30", "capabilities"]:
        require(
            c[name].get("build", c[name])["native_sha256"] == build["native_sha256"],
            name,
        )
    rows = []
    for name in WORK:
        a = c[name]
        samples = a["samples"]
        require(
            a["rows"] == 10000 and all(s["status"] == "completed" for s in samples),
            name,
        )
        rows.append(
            [
                a["case"],
                a["refute"] if "answer" in name else "—",
                *elapsed(samples, 5),
                f"{max(s['peak_rss_bytes'] for s in samples) / 2**20:.1f}",
            ]
        )
    overview = f"""# Antecedent performance

Measured {meta["date"]} on {meta["cpu"]} under {base["platform"]}. The optimized
development build used engine `{meta["engine"][:12]}`, Python {base["python"].split()[0]}
and NumPy {build["numpy"]}. The runner requested one thread per numerical library.
[Run notes](reproduce.md) explain the engine and harness fingerprints.
{"The harness checkout differed from the staged engine revision." if any(c[k]["revision"] != meta["engine"] or c[k]["working_tree_dirty"] for k in WORK) else ""}

## Public workflows

Each row measures one operation on a 10,000-row fixture in five independent workers.
The range spans the fastest and slowest observations. Operation time excludes
worker launch and fixture setup. Peak RSS includes both setup and the operation
and shows the largest process high-water mark across the workers.

{table("Operation Refutation Median-ms Range-ms Peak-MiB", rows)}
## Find a measurement

- [Estimation](measurements.md#estimation) covers first answers and prepared requests across two input widths.
- [Capabilities](measurements.md#capabilities) and [workflow stages](measurements.md#workflow-stages) break down individual operations and their input scales.
- [Tutorials](measurements.md#tutorials) report workflow time, process memory and the stage with the largest traced Python allocation increase.
- [Python overhead](measurements.md#python-overhead) separates preparation, estimation, evidence handling and data conversion.
- [Native kernels](measurements.md#native-kernels) report per-call time and allocation traffic. [Solver and compiler probes](measurements.md#solver-and-compiler-probes) isolate fitting, resampling and compilation.

[Run or verify the suite](reproduce.md) · [Download the latest samples and checks](latest.json)

These measurements describe this run. They are sensitive to build features,
hardware and system load. Timed stages may overlap and should not be added together.
"""
    sections = [
        "# Performance measurements\n\n[Run environment and whole workflows](README.md) · [Samples and checks](latest.json)"
    ]
    for title, keys, label, count in [
        ("Estimation", ["estimates-1", "estimates-30"], "family", 4),
        ("Capabilities", ["capabilities"], "capability", 24),
    ]:
        rows = []
        for k in keys:
            a = c[k]
            require(len(a["cells"]) == count, k)
            for cell in a["cells"]:
                rows.append(
                    [
                        cell[label],
                        *([a["width"]] if label == "family" else []),
                        cell["mode"],
                        *elapsed(cell["samples"], 7),
                    ]
                )
        sections.append(
            "## "
            + title
            + "\n\nSeven timed calls per configuration. "
            + (
                "The 10,000-row inputs include treatment and outcome in the column count. Bootstrap uses 199 replicates and Gaussian Bayes uses 400 draws."
                if label == "family"
                else "Each capability uses its own specification. See the fixture definitions in [the harness](capability_workflows.py)."
            )
        )
        sections.append(
            table(
                ("Family Columns" if label == "family" else "Capability")
                + " Mode Median-ms Range-ms",
                rows,
            )
        )
    sections.append(
        "## Workflow stages\n\nSeven observations per stage. Scale multiplies the route fixture. Each sample records its output check and process RSS. The fixture field in the [snapshot](latest.json) gives the actual dimensions."
    )
    for prefix in ("public-", "route-"):
        cases = [v for k, v in c.items() if k.startswith(prefix)]
        expected = 77 if prefix == "public-" else 99
        require(
            len(cases) == 11 and sum(len(a["stages"]) for a in cases) == expected,
            prefix,
        )
        rows = []
        for a in sorted(cases, key=lambda v: (v["case"], v["scale"])):
            require(a["stages"] and not a["failures"], a["case"])
            for stage in a["stages"]:
                rows.append(
                    [
                        a["case"],
                        a["scale"],
                        stage["stage"],
                        *elapsed(stage["samples"], 7),
                    ]
                )
        sections.append(table("Case Scale Stage Median-ms Range-ms", rows))
    rows = []
    for k, a in c.items():
        if not k.startswith("tutorial-"):
            continue
        name = k.removeprefix("tutorial-")
        time = [s for s in a[name] if s["mode"] == "time"]
        heap = [s for s in a[name] if s["mode"] == "heap"]
        short = name == "beyond_marketing_mix"
        require(
            len(heap) == (1 if short else 3)
            and len({s["source_sha256"] for s in a[name]}) == 1,
            name,
        )
        peak, stage = max(
            (median(s["stages"][key]["traced_peak_increase_bytes"] for s in heap), key)
            for key in heap[0]["stages"]
        )
        rows.append(
            [
                name,
                *elapsed(time, 3 if short else 7, "workflow_ns"),
                f"{max(s['peak_process_rss_bytes'] for s in time) / 2**20:.1f}",
                stage,
                f"{peak / 1024:.1f}",
            ]
        )
    require(len(rows) == 9, "tutorials")
    sections.append(
        "## Tutorials\n\nPeak RSS is the maximum across seven timing runs. The last two columns identify the largest median stage increase in traced Python memory across three separate runs. Native allocations can fall outside the trace. The marketing mix tutorial uses three timing runs and one trace."
    )
    sections.append(
        table("Tutorial Median-ms Range-ms Peak-MiB Stage Traced-KiB", rows)
    )
    sections.append(
        "## Python overhead\n\nMedians in milliseconds from [the stage probe](workflow_hotspots/python_regime_rd.py). Size counts regime periods or input rows. The RD override sets the resampling count. Estimation excludes the Python result wrapper."
    )
    require(len(p["stages.txt"]) == 16, "stages")
    sections.append(
        table(
            "Case Size Override Prepare Estimate Reasoning-slots Other-wrapper",
            [line.split()[:-1] for line in p["stages.txt"]],
        )
    )
    for key, count in zip(BOUNDARY, [13, 20, 24, 24], strict=True):
        require(len(p[key + ".txt"]) == count, key)
    require(
        [r.split()[-1] for r in p["returns.txt"]]
        == [r.split()[-1] for r in p["heap.txt"]],
        "return fingerprints",
    )
    sections.append(
        "The boundary, column and return probes report median microseconds per call. Return tracing runs separately."
    )
    rows = []
    for key in BOUNDARY[:-1]:
        for i, line in enumerate(p[key + ".txt"]):
            name, value, _digest = line.split()
            rows.append(
                [
                    key,
                    name,
                    value,
                    p["heap.txt"][i].split()[1] if key == "returns" else "—",
                ]
            )
    sections.append(table("Probe Operation µs Traced-bytes", rows))
    sections.append(
        "Prepared requests use the same result signature for each invocation. Preparation takes eleven samples. Fresh and retained execution each take 31 samples. All three columns show median microseconds."
    )
    sections.append(
        table(
            "Request Prepare-µs Fresh-µs Retained-µs",
            [
                [name, *times]
                for name, _, *times in (
                    line.split() for line in p["hotspots/prepared_requests.txt"]
                )
            ],
        )
    )
    records = [line.split() for line in p["records.txt"]]
    bridges = [line.split() for line in p["bridge.txt"]]
    stages = [line.split() for line in p["stages.txt"] if line.split()[2] == "None"]
    require(len(records) == len(bridges) == len(stages) == 12, "record counts")
    for record, bridge, stage in zip(records, bridges, stages, strict=True):
        require(
            record[:2] == bridge[:2] == stage[:2]
            and record[4] == bridge[-1] == stage[-1],
            "record fingerprints",
        )
    sections.append(
        "Native record generation uses prepared results. Live records include reasoning slots. Full records include the exported evidence."
    )
    sections.append(table("Case Size Live-ms Full-ms", [r[:4] for r in records]))
    hotspots = [f for f in p if f.startswith("hotspots/")]
    require(
        set(hotspots)
        == {
            "hotspots/" + f.stem.removeprefix("python_") + ".txt"
            for f in (HERE / "workflow_hotspots").glob("python_*.py")
            if f.stem != "python_regime_rd"
        }
        and all(p.values()),
        "focused probes",
    )
    sections.append(
        f"The snapshot also contains {len(hotspots)} focused probes under `probes` → `hotspots/`. Each output uses the labels and units defined in its [Python script](workflow_hotspots/). The records and bridge probes retain their output fingerprints."
    )
    sections.extend(native(p))
    return {
        "README.md": overview,
        "measurements.md": "\n\n".join(s.rstrip() for s in sections) + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    snapshot = (
        collect(args.collect) if args.collect else json.loads(SNAPSHOT.read_text())
    )
    pages = render(snapshot)
    if args.collect:
        pages[SNAPSHOT.name] = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
    for filename, content in pages.items():
        path = HERE / filename
        if args.check:
            require(path.read_text() == content, filename)
        else:
            path.write_text(content)


def native(p):
    sections = [
        "## Native kernels\n\nMedian wall time per call across seven batches. Allocations are measured on one separate instrumented call. Peak extra live bytes measure incremental live allocations within that batch."
    ]
    for key, count in {
        "capability_gap_native.csv": 36,
        "kernel_limits.csv": 20,
        "event_process_probe.csv": 127,
        "declarations.txt": 5,
        "compiler_expression_probe.txt": 3,
        "compiler_route_probe.txt": 12,
        "resampling.csv": 252,
    }.items():
        require(len(p[key]) == count, key)
    for name in ("native_scaling", "capability_gap_native"):
        rows = []
        for r in csv.DictReader(p[name + ".csv"]):
            n = int(r["iterations_per_batch"])
            ns = median(int(r[f"elapsed_ns_{i}"]) for i in range(7)) / n
            rows.append(
                [
                    r["operation"],
                    r.get("configuration", "—"),
                    n,
                    ns,
                    r["allocation_calls"],
                    r["allocated_bytes"],
                    r["peak_extra_live_bytes"],
                ]
            )
        require(rows, name)
        if name == "native_scaling":
            require(len(rows) == 1907, "scaling grid")
            sections.append(
                "The sweep covers 1,907 configurations. For each operation the table shows the configuration with the longest median call in this run. All configurations and batch counts are in `probes` → `native_scaling.csv` in the [snapshot](latest.json)."
            )
            by_operation = {}
            for row in rows:
                by_operation.setdefault(row[0], []).append(row)
            sections.append(
                table(
                    "Operation Cases Configuration ns/call Peak-extra-bytes",
                    [
                        [
                            operation,
                            len(group),
                            slowest[1],
                            f"{slowest[3]:,.1f}",
                            slowest[-1],
                        ]
                        for operation, group in by_operation.items()
                        for slowest in [max(group, key=lambda row: row[3])]
                    ],
                )
            )
        else:
            sections.append(
                "Native capability probes use the inputs exported by the Python workflow fixtures."
            )
            sections.append(
                table(
                    "Operation Calls/batch ns/call Allocations Bytes Peak-extra-bytes",
                    [[op, n, f"{ns:,.1f}", *alloc] for op, _, n, ns, *alloc in rows],
                )
            )
    sections.append(
        "The [kernel limits probe](kernel_limits.rs) uses process CPU time on Darwin. The unit of work depends on the operation."
    )
    sections.append(
        table(
            "Operation Width Units Median-ns Giga-units/s Min-ns Max-ns",
            list(csv.reader(p["kernel_limits.csv"]))[1:],
        )
    )
    sections.append(
        "## Solver and compiler probes\n\nLaplace fits use seven repetitions. Each fit checks the parameter, covariance and draw bits and diagnostics against an untimed fit."
    )
    rows = []
    for line in p["kernel_workflows.txt"]:
        kind, fresh, n, width, raw = line.split(",", 4)
        samples = ast.literal_eval(raw)
        require(len(samples) == 7, kind)
        cpu, wall = zip(*samples, strict=True)
        rows.append([kind, n, width, fresh, median(cpu), median(wall)])
    require(len(rows) == 16, "Laplace")
    sections.append(table("Model Rows Columns Fresh-workspace CPU-µs Wall-µs", rows))
    groups = {}
    for name, us in csv.reader(p["resampling.csv"]):
        groups.setdefault(name, []).append(int(us))
    require(groups and all(len(times) == 7 for times in groups.values()), "resampling")
    sections.append(
        "Resampling uses seven processes with byte-identical result streams."
    )
    sections.append(
        table(
            "Resampling Median-µs",
            [[name, median(times)] for name, times in groups.items()],
        )
    )
    rows = []
    for line in p["compiler_expression_probe.txt"]:
        build, compile = re.findall(r"us (\[.*?\])", line)
        rows.append(
            [line.split()[0], median(json.loads(build)), median(json.loads(compile))]
        )
    sections.append(table("Factors Construction-µs Evaluator-compile-µs", rows))
    rows = []
    for line in p["compiler_route_probe.txt"]:
        if "time_ns=" in line:
            rows.append(
                [
                    line.split(",")[0],
                    *[median(json.loads(a)) for a in re.findall(r"=(\[.*?\])", line)],
                ]
            )
    require(rows, "compiler routes")
    sections.append(
        table("Compiler-route Median-ns Allocations Bytes Peak-extra-bytes", rows)
    )
    sections.append(
        "Native preparation includes retained estimation. First and repeated record creation are timed separately. The probe checks encoded record bytes across twelve measurements and two warmups."
    )
    require(
        len(p["declarations.sha256"]) == 2 * len(p["declarations.txt"]), "declarations"
    )
    sections.append(
        table(
            "Case Prepare-and-estimate-ms First-record-ms Repeated-record-ms",
            [s.split() for s in p["declarations.txt"]],
        )
    )
    events = {}
    for r in csv.DictReader(p["event_process_probe.csv"]):
        if r["pass"] == "timing":
            events.setdefault((r["stage"], r["paths"]), []).append(int(r["elapsed_ns"]))
    require(events, "events")
    sections.append(
        table(
            "Event-stage Paths Median-µs",
            [[*k, median(v) / 1000] for k, v in events.items()],
        )
    )
    return sections


if __name__ == "__main__":
    main()
