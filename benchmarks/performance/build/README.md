# Build benchmark results

Results of `benchmarks/performance/build_bench.py`, measured on one machine under one
toolchain.

- `baseline.jsonl`: one JSON object per run (warm-ups are marked and not counted), with the
  patch applied, commit, host, toolchain, wall, CPU, peak RSS, rebuilt units, critical path
  and artifact sizes. Records after the baseline also carry `unit_seconds`, every rebuilt
  unit's own duration; the baseline keeps the fifteen longest in `top_units`.
- `summary.md`: `build_bench.py summarize baseline.jsonl --markdown`, per workload,
  scenario and cache state: n, median, min, max, spread and median absolute deviation.

Compare later results against `baseline.jsonl` with `build_bench.py compare`; the
threshold rule is in the [performance README](../README.md#build-benchmarks).

- `integrated.jsonl`: the same workloads after the lane recipe, folded test binaries and
  facade-owned surface standing landed; compare it with `baseline.jsonl`.
- `incremental-facade.jsonl`: the focused facade edit with incremental compilation, measured
  before the lanes made it the default for the orchestration crates.
