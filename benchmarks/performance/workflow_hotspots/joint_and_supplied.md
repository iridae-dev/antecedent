# Prepared joint laws, diagnostics and supplied calculations

On 3.2.0, use the installed optimized development binding with Python 3.11.
Run from the repository root with the test fixtures available.

```sh
PYTHONPATH=python/tests python benchmarks/performance/workflow_hotspots/python_joint_law.py
PYTHONPATH=python/tests python benchmarks/performance/workflow_hotspots/python_prepared_diagnostics.py
```

Append `--baseline` to benchmark an earlier wheel on the existing one-shot
entries. The development bindings for this comparison were built on macOS
arm64 with the same release dependencies, Rust optimization level 2, thin
LTO on the extension and CPython 3.11.5. Results below are wall-clock
microseconds per Python call. Each value is the median of three process
medians. Prior and current processes alternated. Each process takes seven
samples of seven calls for propagation or three calls for the other paths.
The fixture construction, correctness checks and SHA-256 digests are outside
timing. Other work was running on the host. Treat small differences with caution.

**Prior** uses the earlier optimized binding. **Fresh** uses the current
one-shot call. A dash in Prior marks a new published Python entry, where
Fresh measures preparation immediately followed by execution. **Prepare**
binds a new program. **Run** reuses a single prepared program, computes
a new result and includes Python result construction. The ratio compares
Fresh with Run and excludes the one-time setup cost.

At 10,000 rows, fresh discrepancy fell from 25.67 ms to 1.91 ms.
Repeating a prepared comparison took 0.16 ms. For the same row count
the split took 0.91 ms after preparation versus 2.26 ms fresh. The smaller
gains for large products and posterior intervals reflect the work retained
on each run, including per-draw evaluation and posterior sorting.

## Propagation

All thirteen operations and both larger products compare SHA-256 of the entire
exported claim against the earlier binding, current fresh call and two runs.
The small paired and mixture fixtures use 256 draws. The larger products
use correlated Gaussian columns with a common identity.

| Operation | Prior | Fresh | Prepare | Run | Fresh / Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| aligned_functional | 85.84 | 79.90 | 26.09 | 57.29 | 1.39× |
| spread | 85.04 | 81.98 | 26.25 | 61.78 | 1.33× |
| aligned_linear | 86.69 | 86.79 | 28.02 | 60.16 | 1.44× |
| aligned_linear_spread | 83.60 | 80.48 | 26.48 | 56.99 | 1.41× |
| composed_exceedance | 85.65 | 87.11 | 29.45 | 60.55 | 1.44× |
| linear_moments | 59.55 | 62.69 | 27.66 | 34.30 | 1.83× |
| linear_moments_spread | 59.74 | 59.70 | 27.32 | 34.27 | 1.74× |
| mixture | 55.90 | 58.60 | 23.44 | 37.04 | 1.58× |
| mixture_exceedance | 301.67 | 292.79 | 215.04 | 67.57 | 4.33× |
| dependence_envelope | 162.54 | 165.79 | 62.51 | 104.70 | 1.58× |
| correlation_range | 55.54 | 54.71 | 15.90 | 39.04 | 1.40× |
| transported_spread | 66.77 | 68.24 | 31.08 | 37.36 | 1.83× |
| transported_spread_aligned | 57.71 | 62.98 | 24.38 | 36.74 | 1.71× |
| product-1000 | 170.21 | 174.71 | 47.01 | 121.40 | 1.44× |
| product-10000 | 1176.88 | 1186.32 | 273.92 | 916.74 | 1.29× |

## Diagnostics and discovery

The discrepancy test compares two independent populations with one parent.
The source and target sample size is shown per population. A typed float
already has the required scalar type after NumPy conversion. Other values
follow the original type checks. Rust still checks finiteness, unit separation,
protocol compatibility and the numerical conditions for the two fits.

The seeded split uses 40% of three continuous columns for discovery. The
portable two-regime search has 540 rows, four starts, one thread and seed 22.
The stability table receives 20 successful searches for 22 requested draws,
with two missing outcomes counted as failures. No search runs inside the
frequency call and the resulting table makes no acceptance claim.

| Operation | Prior | Fresh | Prepare | Run | Fresh / Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| discrepancy-1000 | 2881.06 | 486.14 | 338.89 | 157.82 | 3.08× |
| split-1000 | 513.60 | 522.56 | 270.13 | 277.43 | 1.88× |
| discrepancy-10000 | 25666.26 | 1908.15 | 1770.99 | 160.68 | 11.88× |
| split-10000 | 2263.68 | 2257.17 | 1387.04 | 908.63 | 2.48× |
| portable-540 | 2388.46 | 2392.36 | 671.19 | 1635.19 | 1.46× |
| frequencies-20 | — | 149.92 | 81.56 | 59.67 | 2.51× |

## Published distribution readings and randomized quantiles

A paired law with two columns supplies joint moments, aligned moments with
strict exceedance and single-column probability. Loaded moments bind to
the expected semantic identity, with an additional independent digest
check in the retained row. The interval reads an unweighted posterior.
The randomized trial uses a balanced assignment, 41 fixed thresholds
and the median. Each call recomputes both CDF inversions, the densities,
all influence contributions and the 95% normal interval.

| Operation | Prior | Fresh | Prepare | Run | Fresh / Run |
| --- | ---: | ---: | ---: | ---: | ---: |
| moments-1000 | — | 116.67 | 56.51 | 52.10 | 2.24× |
| aligned-1000 | — | 124.54 | 64.93 | 51.81 | 2.40× |
| loaded-1000 | — | 254.14 | 193.78 | 54.61 | 4.65× |
| retained-1000 | — | 279.56 | 203.96 | 54.01 | 5.18× |
| probability-1000 | — | 112.15 | 65.07 | 42.79 | 2.62× |
| interval-1000 | — | 117.10 | 61.75 | 54.50 | 2.15× |
| quantile-1000 | — | 389.79 | 211.44 | 172.33 | 2.26× |
| moments-10000 | — | 176.26 | 61.21 | 105.11 | 1.68× |
| aligned-10000 | — | 201.10 | 59.81 | 117.81 | 1.71× |
| loaded-10000 | — | 509.76 | 388.85 | 109.75 | 4.64× |
| retained-10000 | — | 590.86 | 472.44 | 111.65 | 5.29× |
| probability-10000 | — | 134.96 | 62.71 | 61.04 | 2.21× |
| interval-10000 | — | 278.90 | 64.36 | 197.18 | 1.41× |
| quantile-10000 | — | 3080.81 | 1492.44 | 1565.35 | 1.97× |

The runner compares exported discrepancy and RPCMCI artifacts, split
receipts and outcomes with original row IDs, all stability counts and
marked frequencies, and the binary64 representation of every summary
and quantile field. The independent tests also cover weighted masked splits,
changed execution policies and source mutation, hand-derived influence
values, support masks, alignment, strict thresholds and identity mismatches.
