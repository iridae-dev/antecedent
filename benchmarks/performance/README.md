# Antecedent performance

Measured 2026-12-16 on Apple M1 Max under macOS-26.5.2-arm64-arm-64bit. The optimized
development build used engine `947f9515c4bf`, Python 3.11.5
and NumPy 2.4.6. The runner requested one thread per numerical library.
[Run notes](reproduce.md) explain the engine and harness fingerprints.
The harness checkout differed from the staged engine revision.

## Public workflows

Each row measures one operation on a 10,000-row fixture in five independent workers.
The range spans the fastest and slowest observations. Operation time excludes
worker launch and fixture setup. Peak RSS includes both setup and the operation
and shows the largest process high-water mark across the workers.

| Operation | Refutation | Median ms | Range ms | Peak MiB |
| --- | --- | --- | --- | --- |
| parquet-read | — | 2.469 | 2.281–2.542 | 92.6 |
| parquet-answer | full | 530.747 | 526.619–630.760 | 151.3 |
| resident-answer | full | 526.025 | 506.067–529.751 | 151.6 |
| parquet-answer | none | 73.835 | 72.727–74.468 | 143.7 |
| resident-answer | none | 70.947 | 70.235–71.447 | 144.4 |
| refresh | — | 11.833 | 11.395–12.225 | 120.1 |
| artifact-save | — | 4.225 | 3.715–4.995 | 148.5 |
| artifact-replay | — | 5.814 | 5.484–6.430 | 109.7 |

## Find a measurement

- [Estimation](measurements.md#estimation) covers first answers and prepared requests across two input widths.
- [Capabilities](measurements.md#capabilities) and [workflow stages](measurements.md#workflow-stages) break down individual operations and their input scales.
- [Tutorials](measurements.md#tutorials) report workflow time, process memory and the stage with the largest traced Python allocation increase.
- [Python overhead](measurements.md#python-overhead) separates preparation, estimation, evidence handling and data conversion.
- [Native kernels](measurements.md#native-kernels) report per-call time and allocation traffic. [Solver and compiler probes](measurements.md#solver-and-compiler-probes) isolate fitting, resampling and compilation.

[Run or verify the suite](reproduce.md) · [Download the latest samples and checks](latest.json)

These measurements describe this run. They are sensitive to build features,
hardware and system load. Timed stages may overlap and should not be added together.

## Build benchmarks

`build_bench.py` measures what a full distribution build costs and what a contributor
waits for after an edit, with the noise of each number known. Workloads and edit
scenarios are declared in `build_scenarios.toml`; `python3 benchmarks/performance/build_bench.py scenarios` lists them.

```bash
# N equivalent runs; one JSON object per run is appended to the results file.
python3 benchmarks/performance/build_bench.py run --workload release-rust \
  --scenario noop --cache cold --repeat 5 --target-dir /tmp/bb-target --out results.jsonl
python3 benchmarks/performance/build_bench.py run --workload engineering-extension \
  --scenario native-binding --cache warm --repeat 5 --target-dir /tmp/bb-target --out results.jsonl
# Lane switching: run the alternate workload untimed before every timed run.
python3 benchmarks/performance/build_bench.py run --workload focused-test \
  --alternate engineering-compile --scenario native-binding --cache warm --repeat 5 \
  --target-dir /tmp/bb-target --out switching.jsonl
python3 benchmarks/performance/build_bench.py summarize results.jsonl --markdown
python3 benchmarks/performance/build_bench.py compare base.jsonl head.jsonl
# Critical paths, largest rebuilds and each edit's cost weighted by how often such edits land.
python3 benchmarks/performance/build_bench.py inventory results.jsonl --since 2026-09-18
```

Each run records wall time, child CPU time, peak RSS, the rebuilt units (every real rustc
compile, logged by `rustc_timing_wrapper.py`, used for all runs including warm-ups), a
critical path through them and the size of the artifact built. Cache states: `cold` deletes
the target dir before each run, `deps-warm` removes only workspace crates' outputs, and
`warm` follows an untimed warm-up with the scenario's edit, a different neutral change each
run. The critical path is a chain of `--extern` dependencies; rustc pipelining makes it an
approximation, and unit durations overlap, so they are never summed. Edit scenarios restore
every file they touched when the driver ends, and refuse to start over uncommitted changes
to those files. `--alternate WORKLOAD` (warm cache only) runs another workload untimed in
the same target dir before the warm-up and before every timed run, so the numbers are what
a contributor pays when switching between lanes; the alternate is recorded in each run and
is part of the group key for `summarize` and `compare`.

`inventory` derives its report from the results and the repository alone: the workspace
members come from `cargo metadata`, and edit frequency from `git log`. A source edit counts
the commits that changed a Rust input (sources, data, build script, manifest) of the member
owning the scenario's file; a generated data file counts the commits that changed that
file.

A difference between a base and a head is meaningful only when both sides have at least
three runs and its relative size exceeds the larger of 3% and both groups' own relative
ranges ((max - min) / median). Anything smaller is reported as within noise. Runs that differ
in commit, toolchain, host, features, profile or jobs are never mixed in one group, and
`compare` refuses groups from different hosts, toolchains or job counts.
Committed results live in [`build/`](build/README.md).
