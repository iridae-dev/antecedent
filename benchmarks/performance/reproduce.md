# Reproduce the performance measurements

The [performance results](README.md) identify the measured workloads, build and host.
Use the commands here to reproduce those measurements or select a specific operation.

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

## Audit-driven capability benchmarks

The [capability results](capability-gap-results.md) use the fixed, checked fixtures from the 3.2.0 audit. Run from the repository root with the release-optimized development extension in the public workflow Python environment. Run each case sequentially. Use `--stage` to select an operation.

```sh
for area in derivatives frontdoor local_ratio synthetic iv longitudinal recovery \
  measurement_error predictive_laws adaptive reliability; do
  python benchmarks/performance/capability_gap_workflows.py "$area" \
    --output "/tmp/antecedent-capability-$area.json"
done
```

Generate the shared native fixtures with the same Python build. Run the native example after the public runs. The native CSV retains seven timing batches and one independent allocation observation per operation.

```sh
python benchmarks/performance/capability_gap_workflows.py \
  --export-inputs /tmp/antecedent-capability-inputs
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo run --release --locked -p antecedent --features development,file-source \
  --example capability_gap_native -- /tmp/antecedent-capability-inputs \
  > /tmp/antecedent-capability-native.csv
```

## Tutorial workflows and native scaling

The [tutorial results](tutorial-results.md) use the example programs at the recorded
3.2.0 tip with their existing assertions and inference settings. Run from the
repository root in the public workflow Python environment. The observational
tutorial uses the built-in synthetic stand-in, so this run needs no data download.
Run timing and heap passes sequentially on an idle host.

```sh
for tutorial in application_component experiment_to_next_study joint_intervention_program \
  observational_study programmable_policies replay_and_current_decisions \
  research_from_day_zero when_assumptions_change; do
  python benchmarks/performance/tutorial_workflows.py "$tutorial" \
    --output "/tmp/antecedent-$tutorial.json"
done
python benchmarks/performance/tutorial_workflows.py beyond_marketing_mix \
  --repeats 3 --heap-repeats 1 --output /tmp/antecedent-marketing-mix.json
```

The [survival results](survival-results.md) share their synthetic input shape and seed
between the public stage runner and native sweep. Run the public stages separately.

```sh
for scale in 1 4 16; do
  python benchmarks/performance/route_stages.py survival --scale "$scale"     --output "/tmp/antecedent-survival-$scale.json"
done
```

The [native sweep](native-scaling-results.md) runs seven calibrated timing batches
and a separate allocator observation per input configuration. Pass a family name
such as `partial_correlation` or `linear_algebra` to select a smaller sweep.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo run --release --locked -p antecedent --features development,file-source \
  --example native_scaling -- all > /tmp/antecedent-native-scaling.csv
```

## Transport, decisions, predictive assessment, and Hawkes

The [stage results](route-stage-results.md) pin the 3.2.0 development build.
Run from the repository root with the same Python environment as the public workflows.
The stage runner isolates each operation in a fresh worker and times seven calls
after a checked warmup. Select a single operation with `--stage`.

```sh
for scale in 1 4; do
  for area in transport decision predictive hawkes; do
    python benchmarks/performance/route_stages.py "$area" --scale "$scale" \
      --output "/tmp/antecedent-$area-$scale.json"
  done
done
```

Generate the event history, world declaration and decision contract from the public fixture, then run the native allocation probe.

```sh
PYTHONPATH="examples/python${PYTHONPATH:+:$PYTHONPATH}" python - <<'PYBENCH'
import json

from event_driven_launch import CUTOFF, contract, synthetic_history, worlds

with open("/tmp/antecedent-hawkes-fixture.json", "w") as out:
    json.dump([synthetic_history(), worlds(CUTOFF), json.dumps(contract()._wire())], out)
PYBENCH

CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo run --release -p antecedent --features development,file-source \
  --example event_process_probe -- /tmp/antecedent-hawkes-fixture.json
```

## Native algorithm and memory reference

The current [native results](native-results.md) were linked against optimized
development libraries built on the recorded 3.2.0 tip, with LTO disabled and
16 release codegen units where package profiles leave that setting unspecified.
Run the individual crate benchmarks at that same revision. The raw sample
record lists each target, exact filter, observed sample count and process RSS.
The separate kernel Criterion run used Cargo's bench profile with ThinLTO.

```sh
export CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo bench --profile release -p antecedent-prob --features development --bench mcmc_stats -- --sample-size 20 --warm-up-time 0.5 --measurement-time 1 --noplot
USER_PATH_N=256 USER_PATH_THREADS=1 cargo bench --profile release -p antecedent --features development --bench user_path -- '^route_family/' --sample-size 20 --warm-up-time 0.5 --measurement-time 1 --noplot
```

Measure allocator traffic in separate runs. The kernel allocation example is
untimed and scopes the counter to one call with prebuilt inputs and output storage.
The measured-pass binaries report their available allocator, execution and
process counters independently of the uninstrumented Criterion timings.
Their records mark unobserved values explicitly. Use matching build settings
when comparing a measured pass to historical results.

```sh
cargo run --release -p antecedent-kernels --features development --example kernel_allocations
export ANTECEDENT_MEASUREMENT_OUT=/tmp/antecedent-memory
cargo bench --profile release -p antecedent-prob --features development --bench laplace_glm_measured
cargo bench --profile release -p antecedent-estimate --features development --bench propensity_bootstrap_measured
cargo bench --profile release -p antecedent --features development --bench transport_measured --bench cohesion_allocations
```

## Kernels and profiling

Run the existing Criterion controls with release optimizations:

```sh
cargo bench -p antecedent-kernels --bench gather
cargo bench -p antecedent-kernels --bench reductions
cargo bench -p antecedent-kernels --bench partial_correlation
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

The capability probes measure prepared and complete public calls, including
Bayesian HMC and Laplace, cross-fitting, cyclic and continuous-time routes, and
artifact replay. Their checks verify scientific outputs and actual work.
The Gaussian fixture adds the wider adjustment design with 400 posterior draws.

```sh
python benchmarks/performance/capability_workflows.py --measure --repeats 7 --output /tmp/capabilities.json
python benchmarks/performance/python_workflows.py --family gaussian_bayes --covariates 1 --output /tmp/gaussian-3-columns.json
python benchmarks/performance/python_workflows.py --family gaussian_bayes --covariates 30 --output /tmp/gaussian-32-columns.json
```

See the [diagnostic probes](probes.md), [sampler report](sampler-compilation.md),
and [MCMC report](mcmc-performance.md) for paired replays and other workloads.

For the recorded kernel run, pass **--sample-size 30 --warm-up-time 1
--measurement-time 2 --noplot** after Cargo's **--** separator. Set
**GATHER_WORKING_SETS=1** for the gather target.

For the matched refutation study, run each of **parquet-answer** and
**resident-answer** with **--rows 10000 --threads 1 --repeats 4**. Use
**--refute full**, **--refute none**, **--refute none**, then **--refute full**
again, and write a separate output per pass. Compare the effect, bootstrap
standard error and completed replicate count. Report native validation and
complete wall time together.

For the whole example results, run each linked script in a fresh interpreter
five times sequentially with the same extension. Measure from process launch
until exit. On macOS **/usr/bin/time -l python examples/python/transport_exact.py**
reports elapsed time and process peak resident size. Run a corresponding
**python -c 'import antecedent'** control with the same wrapper. The reference
records elapsed monotonic time and the worker's Darwin wait4 peak RSS in bytes.
All reported example processes completed successfully.

### Individual refutations

Export the exact public fixture columns in column-major, little-endian float64
form. The smaller inputs take prefixes of that fixture. The opt-in mode of the
refuters target runs seven passes per input, checks every result against the
preset, and emits both per-check and complete-preset times in nanoseconds.
The usual refuters benchmark invocation retains its existing workload.

```sh
python - <<'PYTHON'
import sys
from pathlib import Path

sys.path.insert(0, "benchmarks/performance")
from workflows import orders

data = orders(10000)
for rows in (2500, 5000, 10000):
    columns = (data[key][:rows].astype("<f8").tobytes() for key in ("t", "y", "z"))
    Path(f"/tmp/refuters-{rows}.bin").write_bytes(b"".join(columns))
PYTHON

cargo bench -p antecedent-validate --features development --bench refuters --no-run
# Set REFUTERS_BIN to the executable from the preceding command.
for rows in 2500 5000 10000; do
  ANTECEDENT_REFUTER_FIXTURE="/tmp/refuters-${rows}.bin" "$REFUTERS_BIN"
done
```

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
