# Repeated evidence and predictive operations

These are preparation inventory measurements on macOS arm64, CPython 3.11,
using focused optimized native bindings built during the 3.2.0 audit.
Run each linked script with `--baseline` against the earlier binding and
without it against the current binding. Compare the second column of each
common row across builds. Timings are medians in microseconds per Python
operation, with the order rotated and checksums outside the timed interval.
Each preparation binds a fixed declaration. Repeated execution excludes the
cost of preparation. Independent builds and concurrent compilation make
small differences in absolute timings inconclusive.

## Evidence obligations

[The harness](python_evidence_obligations.py) uses 31 samples after four
warmups. Fresh includes the failure contract and inspection. The last four
columns start from an existing contract, which already carries the proof
and its obligations. All three SHA-256 fingerprints of complete serialized
obligation lists matched the earlier binding, including proof steps.

| Failure | Earlier fresh | Fresh | Contract only | Inspect | Prepare | Prepare + run | Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Projected DAG | 160.29 | 145.12 | 94.58 | 46.04 | 17.92 | 138.25 | 119.75 |
| Sensitivity | 116.54 | 114.50 | 83.04 | 28.88 | 18.50 | 129.83 | 113.67 |
| ADMG hedge | 274.50 | 243.00 | 174.33 | 65.96 | 21.29 | 239.50 | 218.50 |

`repair.FailureContract` checks the effect on the observed projection during
construction. If identification succeeds, only an explicit non-robust
sensitivity finding can justify the separate sensitivity route. The contract
owns the checked failure and original graph. `repair.prepare_obligations(contract)`
binds the Rust obligations terminal to that failure. Repeated `run()` calls
derive each route under the execution policy and keep the source proof steps.
`repair.obligations(contract)` reads the existing routes directly and remains
the shorter path for inspection. Preparing and running obligations does not
rerun graph identification. Do not treat this gate as a second independently
executed estimation operation.

## Predictive assessment

[The harness](python_predictive_assessment.py) uses 21 samples after three
warmups. Assessment scores two Gaussian predictors using log score and CRPS
under an IID declaration. Each run produces a new sealed artifact. The
calibration route computes a report without sealing. Its checksum covers
per-case scores and tests separately compare complete reports. The variance
route evaluates the variance of a mean paired score difference. Both of
these routes lack a standalone earlier Python timing. The case benchmark
uses an empirical sample, drift compares two seeded windows and finite truth
uses a Bernoulli Brier score.

The table uses the second of two runs, with the old and new bindings timed
back-to-back. The first baseline overlapped compilation and measured
82.55 ms at 1,000 cases. Its new binding measured 16.91 ms fresh and
4.24 ms retained. Compare within the same binding to isolate preparation.
Both runs matched the earlier artifact bytes, drift statistics and scalar
score bits at every size.

| Operation | Earlier fresh | Fresh | Prepare | Run |
| --- | ---: | ---: | ---: | ---: |
| Assessment, 32 | 1077.92 | 1081.67 | 476.25 | 611.62 |
| Assessment, 1,000 | 16327.54 | 16152.17 | 12236.58 | 4157.42 |
| Calibration, 32 | — | — | 474.58 | 539.75 |
| Calibration, 1,000 | — | — | 12174.12 | 3970.12 |
| Variance, 32 | — | — | 20.71 | 5.83 |
| Variance, 1,000 | — | — | 121.21 | 8.12 |
| Drift, 32 | 24.67 | 24.21 | 19.38 | 22.38 |
| Drift, 1,000 | 225.21 | 251.79 | 244.88 | 69.67 |
| Case CRPS, 32 | 53.21 | 52.58 | 63.62 | 7.42 |
| Case CRPS, 1,000 | 1228.67 | 1197.21 | 1204.71 | 18.96 |
| Exact finite score | 14.38 | 17.54 | 22.25 | 3.62 |

At 1,000 cases repeated sealed assessment was 3.89× faster per run
than a fresh call. Reuse helps empirical CRPS most because it avoids
encoding and reading a long sample for a single score. Small drift windows
save little. The direct case and drift helpers retain their existing kernel
behavior. Prepared programs additionally require the corresponding native
publication route to be supported. Finite expected scores retain the parsed
inputs to the existing kernel. For rolling assessments each execution checks
the current ledger and refuses withdrawn or mismatched evidence.

## Sampled decision diagnostics

[The harness](python_reliability_calculations.py) uses 21 samples after three
warmups. The earlier binding exposes both outputs as fields of a full
decision assessment. Both runs matched the earlier SHA-256 fingerprints of
all estimate and selection bound fields. The table compares the new
standalone calls on the same binding, using the second run. Timing a full
assessment as the baseline for either of its parts would overstate savings.

| Operation | Fresh | Prepare | Run |
| --- | ---: | ---: | ---: |
| Expected utility, 32 draws | 255.29 | 149.71 | 151.29 |
| Expected utility, 1,000 draws | 1403.17 | 1299.33 | 168.71 |
| Selection bound, 2 candidates | 1042.96 | 132.92 | 962.38 |
| Selection bound, 16 candidates | 4732.75 | 315.83 | 4511.83 |

The main improvement is avoiding repeated conversion and admission of a
utility stream. The selection calculation still evaluates the full bound,
so the savings there are modest. Each call retains the declared dependence,
including the distinction between unassessed and independent noise.
