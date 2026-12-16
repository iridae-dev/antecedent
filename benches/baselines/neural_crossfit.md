<!-- generated from benches/baselines/baselines.toml (neural_crossfit); do not edit -->
# Cross-fitted neural workload

Established: 2026-09-24 (the date this file was first committed; the measurement date was not written down)
Machine class: arm64 development host, as the measurement note below states; the chip model was not written down
Commit: 8187f15d (the commit that added this file; the measured commit was not written down)

Run `cargo run --release -q -p antecedent-learn --features ml-neural --example neural_crossfit_benchmark`.
The benchmark fixes 4,000 rows, eight covariates, three folds, and two nuisance
models (binary propensity and continuous outcome), each with 16 hidden units
and 20 epochs. It times fold assignment and each complete fit-and-predict pass,
including the Burn adapter's fold materialization and prediction transfer back
to physical row order. The synthetic design and seed are deterministic.

On the local arm64 host with Rust 1.85.1, one release-mode run measured:

| Stage | Time (ms) |
| --- | ---: |
| Fold assignment | 0.042 |
| Propensity, all folds | 85.163 |
| Outcome, all folds | 65.592 |
| End to end | 150.797 |

End-to-end wall time: **150.797 ms**.

The shipping adapter is Burn `NdArray<f32>` on CPU. There is no GPU provider or
host-to-device transfer in this build, so the benchmark does not establish an
accelerator speedup. A future opt-in backend must beat this full workload,
including fold scheduling and transfer, before its distribution and replay
gates can be considered. This is a timing baseline, not a causal coverage test.

For the December 2026 rerun and exact-output comparisons, see the [bit-identical performance comparisons](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/bit-identical-optimizations.md).
