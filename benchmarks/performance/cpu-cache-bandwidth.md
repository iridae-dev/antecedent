# CPU cache and memory bandwidth

The comparison starts at `1d70898e03b1afe6cf7b3ce4643c9494a271e01c`. Both versions
use the same timed fixtures, Rust toolchain, build profile, features, input data,
seeds, and thread limits. Build the baseline from Git history with the same
fixture, then build the updated revision separately. Time the executables in
alternating order and keep the original measurements.

## Exact-output checks

- `counterfactual_batch` accepts `ANTECEDENT_CF_EXACT_OUTPUT`. It writes metadata
  and every output value as a little-endian `f64::to_bits` word, including NaNs
  from the filtered world. The file covers full retention and outcome-only
  prediction with a mix of observational, filtered value-program, and unfiltered
  value-program worlds. Compare the files with `cmp`.
- `partial_correlation` emits `PARCORR_BITS` for the wide unconditioned case
  and the existing conditioned controls. Compare all these lines.
- `laplace_glm` emits `LAPLACE_BITS` for posterior schema, coefficient mode,
  covariance, every retained draw, and the published diagnostics. All three
  weighted logit cases matched (SHA-256
  `ed2eabad7d62d1913898e6a3c1dcd5fd77604f9fac6fd0e90197bef2c124429c`).

The two counterfactual outputs matched byte for byte across 96,000,186 bytes
(SHA-256 `955bb939bcf0e1b263b43ee90d7476dd8255a17df355e19fda3eac0e640bdf7e`).
The CI output matched for all five recorded cases (SHA-256
`079e95b5c695d38eb514417ef9e1b0bdf93c3ba81b6d3cc979f8ce78857aa7b5`).

## Recorded comparisons

Darwin arm64, rustc 1.97.1, Cargo benchmark profile with `development`
enabled. Runs alternated baseline 1, updated 1, updated 2, baseline 2.
Other builds were active on the host. The values in brackets are the
Criterion lower estimate, point estimate, and upper estimate for each run.

| Case | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| --- | ---: | ---: | ---: | ---: |
| Counterfactual, full retention, 2 worlds × 1M units (ms) | [8.7107, 8.7410, 8.7716] | [5.7374, 5.9947, 6.5774] | [8.8127, 8.8445, 8.8927] | [5.7471, 5.7593, 5.7724] |
| Unconditioned partial correlation, 127 rows × 256 columns, 16 queries (µs) | [43.809, 43.877, 43.952] | [8.9762, 8.9915, 9.0078] | [43.395, 43.463, 43.546] | [9.1093, 9.6333, 10.290] |
| Laplace weighted logit fit, 20,003 rows, 8 columns (ms) | [15.302, 15.970, 16.888] | [13.629, 13.861, 14.117] | [15.226, 15.632, 16.073] | [13.500, 13.963, 14.829] |
| Laplace weighted logit fit, 20,003 rows, 32 columns (ms) | [80.802, 81.395, 82.096] | [69.998, 71.098, 72.569] | [78.288, 82.693, 90.891] | [73.704, 75.093, 76.579] |
| Laplace weighted logit fit, 20,003 rows, 64 columns (ms) | [249.12, 252.48, 256.28] | [202.49, 204.80, 208.37] | [240.25, 240.85, 241.46] | [210.19, 225.58, 252.54] |

The counterfactual and Laplace runs use 15 samples. The CI runs use 30.
All use a 0.6-second warm-up and a 2-second measurement target. The CI result here
covers deferring the batch cache allocation. Reuse across PCMCI batches
requires a separate workflow comparison.

## Posterior g-computation

The nonlinear evaluator benchmark emits every contrast draw as `GCOMP_BITS`.
All 384 logit contrast draws matched (SHA-256 of the three output lines
`2afd83e7455be2630ba38ea838fd5518f16a7afb5659c0bc6aa3dc1cc90d28ed`).
Both builds used 32 design columns and 128 draws. The table shows Criterion
point estimates from the same ABBA protocol and 15 samples per run.

| Rows | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| ---: | ---: | ---: | ---: | ---: |
| 400 | 726.17 µs | 723.23 µs | 735.93 µs | 759.00 µs |
| 20,003 | 35.563 ms | 34.478 ms | 37.418 ms | 38.487 ms |
| 100,003 | 205.21 ms | 193.11 ms | 199.39 ms | 190.78 ms |

The largest design improved in both initial runs. The smaller designs had mixed timings.

After removing the single-draw implementation, the serial loop and parallel
scheduler both use the same tiled kernel. The rebuilt evaluator reproduced all
384 contrasts bit for bit and passed the Gaussian and small serial fixtures.
The follow-up alternated the historical and final executables using the same
Criterion settings. Absolute timings shifted with host load.

| Rows | Baseline 1 | Final 1 | Baseline 2 | Final 2 |
| ---: | ---: | ---: | ---: | ---: |
| 400 | 1.258 ms | 1.058 ms | 1.324 ms | 1.032 ms |
| 20,003 | 58.409 ms | 51.561 ms | 65.053 ms | 60.422 ms |
| 100,003 | 329.46 ms | 269.95 ms | 375.61 ms | 314.71 ms |

## Nullable-table preparation

Run the ignored `cache_bandwidth_wide_nullable_table` test from
`direct_arrow_workloads` with `--ignored --nocapture`. The table has
200,003 rows and 32 nullable float columns. Compare the `DATA_BITS` lines
before comparing wall time. The complete-case mask is hashed in row order
and matched in all four runs (SHA-256 of its output line
`4ef62f40e6ffdd35bfa27f8c226bd806e4406e66236933fa26ffff92407bf0ad`).

| Operation | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| --- | ---: | ---: | ---: | ---: |
| Complete-case mask, median of 15 calls | 5.691 ms | 0.061 ms | 5.559 ms | 0.064 ms |
| IPC materialization, median of 7 calls | 162.342 ms | 140.016 ms | 140.984 ms | 139.563 ms |
| IPC materialization, peak allocation | 124,559,221 B | 124,559,477 B | 124,559,221 B | 124,559,477 B |

All seven materializations matched on full content identity, interior row-range
identity, and the admitted resident-byte count (SHA-256 of the seven output
lines `088e35909e5f2057cec646101d8141c86c873257ba652eb44ce9835e488b366c`).
The IPC fixture timed file materialization independently of complete-case
selection. Timing variability makes the wall-clock effect of eliminating the
sealing copy inconclusive on this fixture. The measured allocation peak was
effectively flat and reflects concurrent builder and decoding allocations.
The updated implementation also passed all ten regular `direct_arrow_workloads` tests.

A temporary release-mode probe isolated sealing an exactly sized 4,000,003-value
builder. Every value matched bit for bit. Sealing took a median of **0.775 ms**
when copying into a shared slice and **0.812 µs** when retaining the existing
allocation, across eight calls per route. The production implementation retains
exactly sized allocations and compacts builders with spare capacity at the
resident-storage boundary. The temporary dual-route probe was removed after
measurement.

## PAG m-separation

The five `PAG_BITS` records match, including witnesses, conditioning sets and
indeterminate answers (SHA-256
`e060fc3e63ffdd9de65f0bddec5ac37e92534fb613ab08a227b038d35d3db2a2`).
All 11 PAG m-separation unit tests passed, including exhaustive small-graph
comparisons and cache invalidation after graph edits.

| Case | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| --- | ---: | ---: | ---: | ---: |
| Sparse 100-node PAG | 4.737 µs | 1.685 µs | 4.864 µs | 1.678 µs |
| Stress 60-node PAG | 2.925 µs | 1.211 µs | 2.942 µs | 1.212 µs |
| Circle diamond fallback | 908.74 ns | 613.59 ns | 972.63 ns | 606.99 ns |
| Directed lattice and path enumeration | 2.258 ms | 2.235 ms | 2.249 ms | 2.260 ms |

## PCMCI cross-batch reuse

The distributed CI batches borrow one immutable lagged frame. The serial and
four-worker benchmarks produced the same retained-link statistics, p-values,
separating sets, and CI counts across builds as encoded in `PCMCI_BITS`
(SHA-256 `1acad6a80cef9257f541087ba317267b0562a0b203e854e2d9285919a130eb0d`).
The updated implementation passed all 18 partial-correlation kernel tests and 58 PCMCI
family tests. Finite admission limits select the ordinary route.

The fixture uses 10,003 rows, 16 variables, and two lags. The table shows
Criterion point estimates from 15 samples per run.

| Workers | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 502.90 ms | 252.49 ms | 485.75 ms | 260.67 ms |
| 4 | 156.99 ms | 68.98 ms | 135.47 ms | 69.32 ms |

The 3.2.0 paired run against `7c70d4c0be` expands the serial fixture to 24 variables. It also measures 20-test partial-correlation batches within one already-populated frame. The experimental frame shares each column's mean and centered sum of squares. Each unconditioned pair still reduces its own centered cross-product in the original order. The CPU clock measures the thread running the serial search. Allocation measurements use separate passes.

| Complete native PCMCI search | Baseline CPU ms (min–max) | Experiment CPU ms (min–max) | Allocations | Requested kB | Peak live kB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 500 rows, 4 variables, 2 lags | 2.032 (1.883–2.116) | 1.917 (1.846–2.258) | 551 → 551 | 295.73 → 295.89 | 191.54 → 191.70 |
| 2,000 rows, 24 variables, 3 lags | 761.116 (736.774–799.428) | 758.090 (737.946–795.242) | 10,551 → 10,551 | 10,378.41 → 10,379.76 | 4,263.16 → 4,264.50 |

| Partial-correlation batch, 2,000 rows | Baseline CPU µs (min–max) | Experiment CPU µs (min–max) | Allocations | Requested kB | Peak live kB |
| --- | ---: | ---: | ---: | ---: | ---: |
| No conditioning columns | 200.297 (188.137–252.243) | 54.919 (54.875–54.935) | 0 → 0 | 0.00 → 0.00 | 0.00 → 0.00 |
| One conditioning column | 221.679 (220.973–224.765) | 273.410 (261.663–480.810) | 7 → 7 | 32.16 → 32.16 | 32.16 → 32.16 |
| Two conditioning columns | 243.297 (233.541–256.378) | 305.726 (274.555–330.526) | 7 → 7 | 32.16 → 32.16 | 32.16 → 32.16 |

The 500-row and 2,000-row Rust fixtures execute 96 and 6,624 tests and retain 0 and 144 links respectively. The wider public Python search uses an independently generated series with 6,633 tests and 145 links. Concurrent compilation widened the observed public wall times.

| Public 2,000 × 24 series | Baseline wall ms (min–max) | Experiment wall ms (min–max) | Peak traced Python heap KiB |
| --- | ---: | ---: | ---: |
| Python input through native graph construction | 1,239.088 (795.793–1,956.739) | 990.379 (798.180–1,593.936) | 5.52 → 4.58 |

The first experiment cut the unconditioned-batch CPU time and increased both conditioned-batch times. The wider native search recorded nearly the same CPU time.

In the isolation run, extracting only the final correlation normalization increased the CPU time of one residual Pearson reduction over 2,000 rows from **14.13 µs** to **17.03 µs**. Disassembly shows the ARM64 compiler replacing the original two-lane compensated variance reduction with scalar arithmetic. Zipping the input slices restored a vectorized loop and recorded **14.19 µs** against **14.20 µs** in the second isolation run. The helper-only variant retains identical cache code and output fingerprints.

| Complete serial search after restoring vectorization | Original CPU ms (min–max) | Revised CPU ms (min–max) |
| --- | ---: | ---: |
| 500 rows, 4 variables, 2 lags | 2.619 (2.505–3.000) | 2.524 (2.416–2.700) |
| 2,000 rows, 24 variables, 3 lags | 862.459 (824.619–891.389) | 807.762 (791.542–858.082) |

The revised code at `aa467f79b8` was about 6% faster on the wider native search by the median. Both conditioned-batch medians in that paired probe were still about 5–6% higher, with overlapping ranges. The wider search retained 10,551 native allocations and requested 1,344 additional bytes. The review branch retains the existing correlation implementation and adds the wider Criterion fixture.

The native search fingerprint covers separating sets, retained links and exact statistics and p-values, adjusted values where requested, and CI tests per iteration and in total. The public fingerprint covers reported links, graph edges, and CI count. The paired run also checks missing rows, FDR adjustment, and one- and four-worker results. Timing samples and additional allocation windows are in the [raw records](pcmci-retained-samples-7e253eb7c4.json).

## HMC posterior publication

Run the ignored `cache_bandwidth_hmc_publication` unit benchmark with
`--ignored --nocapture`. The two four-chain fixtures use 128 coefficients.
They cover contiguous even chains, odd chains, and diagnostics of the
unconstrained residual variance. Each checks both published results and a
constant-chain refusal. Draws, means, schema, diagnostics, and refusal records
matched across builds (`HMC_PACK_BITS` SHA-256
`a5fcb330ee9d712dcee22dab9f8303854f685812404ed8ca8ba167d8bc675fd0`).
Ten diagnostics tests and 38 HMC-family tests also passed.

| Draws per chain | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 39.958 ms | 39.463 ms | 40.790 ms | 40.109 ms |
| 1,025, plus residual variance | 38.538 ms | 36.929 ms | 38.385 ms | 37.777 ms |

Each point is the median of seven complete packing and publication-gate calls.
It excludes leapfrog sampling.

## Counterfactual parent columns

Full retention and outcome-only results, including the filtered world, again
matched byte for byte across 96,000,186 bytes (same SHA-256 as the original
counterfactual record). The 42 counterfactual unit tests passed.

| Case | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| --- | ---: | ---: | ---: | ---: |
| Full retention, 2 worlds × 1M units | 6.212 ms | 6.857 ms | 5.943 ms | 5.744 ms |

The full-retention baseline for this comparison already writes directly into
the retained output buffers. Its chain has one parent per non-root node and
the before-and-after intervals overlap across runs. A temporary paired probe
isolated a 24-parent linear node over 100,003 units. The median fell from
1.812 ms to 1.402 ms across 16 calls per route and every output bit matched.
The temporary comparison code was removed after measurement.

## Compact identification districts

The 128-node sparse ADMG and the hedge control matched on status, derivation,
hedge, work counters, and the rendered estimand. The two `ID_BITS` records have
SHA-256 `005afec761d531208942810f7bd6a575cf74c1cac7c1441768bb22349cd5b944`.

| Case | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 |
| --- | ---: | ---: | ---: | ---: |
| Sparse ADMG, identified functional | 2.709 ms | 1.526 ms | 2.632 ms | 1.414 ms |
| Hedge control | 4.004 µs | 3.309 µs | 3.226 µs | 3.404 µs |

The table shows Criterion point estimates from 15 samples per run.

## Native nuisance-forest partitioning

The ignored `cache_bandwidth_native_forest` benchmark fits four seeded trees
on 8,003 rows and 32 predictors, with missing predictor values. The exported
portable models and all predictions matched, for both native random forest
and the extra-trees control (`FOREST_BITS` SHA-256
`614cfb2284538deb84cc38cf47a515b90aa5ec308ff5c6e255f6aa09e5afb304`).
All ten forest tests passed, including presorted split and cross-fit
equivalence.

| Fit | Baseline 1 | Updated 1 | Baseline 2 | Updated 2 | Baseline 3 | Updated 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Presorted random forest | 156.999 ms | 145.629 ms | 155.783 ms | 144.286 ms | 156.679 ms | 146.212 ms |
| Extra trees control | 10.587 ms | 10.684 ms | 10.532 ms | 10.645 ms | 10.514 ms | 11.590 ms |

Each point is the median of seven fits. Run order was baseline 1, updated 1,
updated 2, baseline 2, baseline 3, updated 3. These repeats followed an
initial run with compiler contention, where fit timing ranges overlapped.
Membership recording is compiled out for extra trees because they have no
presorted feature lists.


## Final benchmark audit

The retained fixtures time the production entry points for counterfactual
prediction, partial correlation, Laplace fitting, posterior evaluation,
nullable-table preparation, PAG separation, PCMCI, HMC publication,
identification, and native forest fitting. Baseline runs came from Git
revisions built separately. The source tree contains the replacement kernels
and the fixtures that call them. Temporary sealing and counterfactual probes
and the old single-draw posterior timing harness were removed. The unit tests
retain independent arithmetic checks.

All ten workload records matched their baseline output bytes or fingerprints.
The full graph suite passed 209 tests and the identification suite passed 612.
The final nullable IPC materialization matched its baseline identity, held
bytes, and complete-case mask.
