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
