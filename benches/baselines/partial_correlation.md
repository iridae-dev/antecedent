<!-- generated from benches/baselines/baselines.toml (partial_correlation); do not edit -->
# Partial-correlation batch baseline

Commit: a0512976 (the commit that added this file; the measured commit was not written down)

Workload: `parcorr_batch64_n2k_p8` — 64 partial-correlation queries on
`n=2000` rows with up to 3 conditioning columns drawn from 8 series columns,
via the batch API with reusable [`ParCorrWorkspace`].

Established: 2026-07-21
Machine class: Apple M1 Max (arm64), 64 GB
Path: portable
Criterion sample size: 20

## Accepted measurement

| Metric | Value |
|--------|-------|
| mean wall time | **3.06 ms** |
| CI (lower / upper) | 3.03 ms / 3.12 ms |

## Acceptance

Regressions exceeding **20%** wall-time vs the last accepted Criterion run on
the same machine class require an approved explanation and replacement baseline
. Gate: mean ≤ **3.68 ms** (20% over 3.06 ms).

## How to refresh

```bash
cargo +1.85 bench -p antecedent-kernels --bench partial_correlation
```

For the December 2026 rerun and exact-output comparisons, see the [bit-identical performance comparisons](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/bit-identical-optimizations.md).
