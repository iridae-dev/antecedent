# Benchmarking and performance

Antecedent measures numerical kernels, study compilation, data movement, and
complete analyses through its public API. We track latency, throughput, memory
and the work completed to produce an answer. The
[performance ADR](../../adr/0011-performance-posture.md) describes the execution
contracts behind these measurements.

| Area | Start with | What it measures |
| --- | --- | --- |
| Kernels and memory access | [Kernel benchmarks and profiling](#kernels-and-profiling) | Gather, reductions, and conditional-independence work. Working-set size, throughput and native profiles help explain changes. |
| Study compiler and execution | [Compiler benchmarks](#study-compilation) | Recipe resolution, study compilation, compiled execution, and allocations in lowering and artifact handling. |
| Data and public workflows | [Workflow benchmarks](#public-workflows) | Projected file reads, time to a complete answer with bootstrap and refutation, updates to retained state, and portable artifact save and replay. |
| Memory and capacity | [Memory measurements](#memory-and-capacity) | Peak process RSS, native allocator activity, retained state, and admission refusals under explicit budgets. |

Choose a workload that answers the performance question. Start with the shared
fixture and vary one dimension where it matters. For example, vary source bytes
for gather, rows for Parquet, or the admission budget for a capacity investigation.
Use [Cargo's target inventory](../../scripts/bench_targets.py) to locate other
Rust benchmarks, and the [hot-path index](../../docs/hot_paths.md) for workspace
reuse and allocation contracts.

## Kernels and profiling

Run the existing Criterion controls with release optimizations:

```sh
cargo bench -p antecedent-kernels --bench gather
cargo bench -p antecedent-kernels --bench reductions
cargo bench -p antecedent-stats --bench ci_framework
```

The opt-in gather sweep keeps stride and layout fixed and samples three source
sizes. The reported throughput is gathered elements per second. Index and output
buffers also contribute to the working set.

```sh
GATHER_WORKING_SETS=1 cargo bench -p antecedent-kernels --bench gather -- gather_working_set
```

For a native stack or hardware-counter profile, build first with line-table
information. Select the executable from Cargo's output and use Criterion's
fixed-duration profiling mode on one cell. This example selects the 64 MiB input.

```sh
CARGO_PROFILE_BENCH_DEBUG=line-tables-only cargo bench -p antecedent-kernels --bench gather --no-run
# Set GATHER_BIN to the executable from the preceding command.
GATHER_WORKING_SETS=1 "$GATHER_BIN" --bench --profile-time 15 'gather_working_set/67108864'
```

On Linux, prefix the executable invocation with
`perf record -g --call-graph dwarf --` for stacks or `perf stat -d --` for
hardware counters, as supported by the host. On macOS, use Instruments Time
Profiler and launch the same command with the environment and arguments above.
Use profile samples to locate cost, and use the unprofiled Criterion run for
latency or throughput comparisons. Record the CPU, selected kernel policy and
toolchain. The [cache and bandwidth investigation](cpu-cache-bandwidth.md) has
examples of interpreting timings alongside memory traffic and exact-output checks.

## Study compilation

`user_path` exposes separate timings for recipe selection, `Study::compile`,
`Study::run` and compiled execution. Filter to the route or stage you are
investigating. The [route baseline](../../benches/baselines/compiled_routes.md)
describes the groups and their inputs.

```sh
cargo bench -p antecedent --features development --bench user_path -- 'route_family/static_adjustment'
cargo build -p antecedent --profile bench --features development --example compiler_route_probe
target/release/examples/compiler_route_probe
```

The structural probe retains every sample of operation time, allocation count,
allocated payload bytes and peak additional live bytes. Fixtures include resident
linear compilation, deferred batch preparation, PAG and graph-posterior lowering,
and portable study save and open. See the [compiler investigation](compiler-efficiency.md)
for workload details. Track Rust build and link time independently of study
compilation when investigating contributor build performance.

## Public workflows

Run [workflows.py](workflows.py) with a matching optimized Python extension.
For build and import instructions see [diagnostic probes](probes.md).
Fixture generation for the file workloads needs PyArrow.

| Case | Timed boundary |
| --- | --- |
| `parquet-answer` | Open a Parquet source, project three analysis columns, and return the public result with 199 bootstrap replicates and full refutation. |
| `resident-answer` | Return the same analysis from an already-owned table. File decode and table ownership happen before timing. |
| `parquet-read` | Open the file and materialize four projected columns, including a nullable numeric column. Check the row and null counts. |
| `refresh` | Append a batch to retained OLS state, then mask one observation and return the recomputed result. Check both against independent full solves. |
| `artifact-save` | Encode a completed portable frequentist study and write its bytes to a temporary file. Report encode and write separately. |
| `artifact-replay` | In a fresh process, read the portable study and verify and re-execute it through `open_study`. Check the reopened estimate against the sealed claim. |

```sh
python benchmarks/performance/workflows.py parquet-answer --output benchmarks/performance/investigations/parquet.json
python benchmarks/performance/workflows.py refresh --rows 512 --repeats 1 --output /tmp/refresh-smoke.json
python benchmarks/performance/workflows.py artifact-replay --output /tmp/replay.json
```

The default fixture has 10,000 rows and each repeat has a fresh interpreter.
The Parquet fixture stays on local disk throughout the run. The operating system
may cache those pages. Artifact writes use the filesystem's normal buffering.
Elapsed time covers the public operations in the table. Launch-to-operation-end
also includes interpreter startup and setup. The full worker round trip includes
checks and shutdown as well. Raw samples retain
scientific checks, build identity and available native stage counters. Development
builds expose `would_refuse` entries for results that a release build would refuse.

For temporal, transport, Bayesian, and cyclic cases, use the existing
[diagnostic probes](probes.md) or the crate-local targets. Those let you select an
individual capability, such as a temporal dose-by-horizon response or a prepared
Gaussian posterior with a fixed draw count.

## Memory and capacity

Workflow samples record process peak RSS immediately before the timed operation
and again while its output is live, before correctness checks. Each figure is
a high-water mark since worker startup, including imports and resident setup.
The engine's native memory accounting and the compiler probe's live allocator
bytes describe different scopes. The refresh probe also reports the bytes the
retained frame asks the admission pool for during spill or reload. Read these
figures alongside RSS. Unsupported RSS
platforms are reported explicitly.

Use one larger Parquet case to see how memory grows with input, or test a fixed
native admission limit. A completed sample reports native memory counters when
available. A native resource refusal or worker failure is retained in the JSON
and gives a nonzero exit. A signal is reported as a signal, since its cause
requires evidence from the host.

```sh
python benchmarks/performance/workflows.py parquet-read --rows 100000 --memory-mib 8 --output /tmp/parquet-capacity.json
```

When comparing runs, retain the command, raw samples, CPU and build settings.
Keep the fixture, thread count, scientific effort and output checks matched.
Report the tested size and budget with capacity results.

## Investigations

See [past investigations and raw evidence](investigations.md) for release and
optimization reports. Store local timing output and profiles under the ignored
`benchmarks/performance/investigations/` directory.
