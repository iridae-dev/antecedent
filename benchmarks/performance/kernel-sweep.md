# Ordered kernel sweep

## Combined results for complete fits

All 16 measured configurations used less median process CPU time.
Weighted logit fits were 2.14–4.97× faster and weighted Gaussian fits
were 2.74–4.37× faster on this metric. The largest absolute saving was
210 ms per reused 20,003 × 64 logit fit. These comparisons include all
solver iterations and 64 draws. The surrounding Python and analysis
compiler routes are outside the timed interval.

The [paired measurements](kernel-final-samples.csv) compare the
original `d3e5a66c28` with `5e60bed777` using the [full Bayesian fit
procedure](#complete-bayesian-fits). Each figure is the median of eight
calls. The CPU and wall columns are separate medians in milliseconds.
The speedup column uses process CPU time. Concurrent work caused large
swings in elapsed time, so wall ratios should not be extrapolated to a
dedicated machine.

| Fit | Rows × columns | Workspace | CPU before → after | Speedup | Wall before → after |
| --- | --- | --- | ---: | ---: | ---: |
| Logit | 20,003 × 8 | Fresh | 18.58 → 6.96 | 2.67× | 23.77 → 6.96 |
| Logit | 20,003 × 8 | Reused | 17.45 → 8.15 | 2.14× | 18.11 → 9.50 |
| Logit | 20,003 × 32 | Fresh | 93.73 → 27.46 | 3.41× | 104.84 → 28.65 |
| Logit | 20,003 × 32 | Reused | 95.06 → 29.93 | 3.18× | 108.10 → 34.16 |
| Logit | 20,003 × 64 | Fresh | 272.94 → 63.59 | 4.29× | 311.64 → 69.30 |
| Logit | 20,003 × 64 | Reused | 273.45 → 63.51 | 4.31× | 309.60 → 69.60 |
| Logit | 1,025 × 97 | Fresh | 68.82 → 13.84 | 4.97× | 80.78 → 15.99 |
| Logit | 1,025 × 97 | Reused | 71.96 → 14.57 | 4.94× | 79.59 → 16.42 |
| Gaussian | 20,003 × 8 | Fresh | 5.66 → 2.06 | 2.74× | 5.74 → 2.13 |
| Gaussian | 20,003 × 8 | Reused | 4.69 → 1.69 | 2.78× | 4.69 → 1.79 |
| Gaussian | 20,003 × 32 | Fresh | 30.04 → 8.33 | 3.61× | 35.02 → 9.26 |
| Gaussian | 20,003 × 32 | Reused | 17.73 → 5.77 | 3.07× | 19.39 → 6.31 |
| Gaussian | 20,003 × 64 | Fresh | 84.80 → 19.39 | 4.37× | 95.56 → 21.58 |
| Gaussian | 20,003 × 64 | Reused | 34.31 → 11.31 | 3.03× | 37.25 → 14.89 |
| Gaussian | 1,025 × 97 | Fresh | 9.91 → 2.67 | 3.72× | 10.02 → 2.98 |
| Gaussian | 1,025 × 97 | Reused | 4.39 → 1.61 | 2.74× | 4.41 → 2.01 |

The [earlier paired run](kernel-combined-samples.csv) at `a9cdbebd8a`
precedes the tie-aware rank and aligned framing changes.
The baseline and final binaries agreed on all 16 fit records. Each
executable also compared every timed fit with its own warm-up. The
[separate kernel comparison](#differential-check) covers outputs and
refusals outside these fits. The [throughput controls](#throughput-controls-and-inverse-updates)
give local references for memory stores and arithmetic. They cannot
establish a universal speed limit for the engine.

### Verification scope

The four affected crates passed 2,036 tests with 41 ignored in the final
run. The design measurement test had retained an obsolete copy count
from before `4a367baf28`. It now checks the actual single copies of
treatment, covariates and outcome, plus a separate case for a supplied
row selection. No production counters were changed. The commands below
exercise the native libraries, integration tests and documentation tests.

```sh
cargo test -j 4 -p antecedent-core -p antecedent-kernels -p antecedent-stats -p antecedent-prob --no-fail-fast
cargo clippy -j 4 -p antecedent-core -p antecedent-kernels -p antecedent-stats -p antecedent-prob --lib --tests
```

## Individual kernel measurements

Starting point `d3e5a66c28`, Apple arm64, rustc 1.97.1. Unless labeled otherwise, each row compares
the starting executable with the build at that change. Times are median
nanoseconds per call across seven batches of at least 15 ms, baseline first.
These are warm single-process kernel measurements, not application speedups
or evidence that hardware limits have been reached. Every row passed
`cmp` on the entire first output buffer, including signed zeros.

Build in each checkout with the same [driver](kernel_sweep.rs).

```sh
cargo build --release -p antecedent-kernels
rustc --edition 2024 -O -C lto=thin benchmarks/performance/kernel_sweep.rs \
  --extern antecedent_kernels=target/release/libantecedent_kernels.rlib \
  -L dependency=target/release/deps -o /tmp/sweep
/tmp/sweep inv 129 /tmp/output.bits
```

N is matrix width, design width for gram (4096 observations), or side
length of a flattened N² rank sample. Factors use the lower triangle
of a diagonally dominant fixture. Scratch is reused where the API allows.

| Operation | N | Before ns | After ns |
| --- | ---: | ---: | ---: |
| inv | 8 | 1857 | 387 |
| inv | 32 | 49342 | 10314 |
| inv | 129 | 7968729 | 604471 |
| inv | 256 | 58378125 | 14458375 |
| gram | 2 | 26170 | 26092 |
| gram | 8 | 269069 | 176116 |
| gram | 33 | 4256656 | 1997244 |
| gram | 64 | 11678020 | 7799417 |
| gram (four dots) | 8 | 250329 | 128938 |
| gram (four dots) | 33 | 3318341 | 1050677 |
| gram (four dots) | 64 | 12376708 | 3402158 |
| gram (vs e692522960) | 8 | 163247 | 125244 |
| gram (vs e692522960) | 33 | 1978796 | 1382316 |
| gram (vs e692522960) | 64 | 6721583 | 3610158 |
| spd | 32 | 5958 | 6591 |
| spd | 64 | 41611 | 64022 |
| spd (repeat) | 64 | 44029 | 31169 |
| spd (repeat) | 64 | 42420 | 30676 |
| spd (repeat) | 64 | 42726 | 33142 |
| spd | 129 | 625830 | 179662 |
| spd | 256 | 10682354 | 2819442 |
| psd | 32 | 6558 | 7409 |
| psd | 64 | 43820 | 39181 |
| psd | 129 | 442435 | 179975 |
| psd | 256 | 5690430 | 3519854 |
| fwd | 32 | 472 | 298 |
| fwd | 64 | 2012 | 875 |
| fwd | 129 | 9502 | 3201 |
| fwd | 256 | 36642 | 11486 |
| fwd | 511 | 403833 | 158435 |
| solve | 8 | 2716 | 2092 |
| solve | 32 | 56573 | 36632 |
| solve | 99 | 1486166 | 872335 |
| square | 8 | 2644 | 2463 |
| square | 32 | 130602 | 127283 |
| square | 99 | 2962951 | 2410898 |
| square (row RHS) | 32 | 144967 | 117052 |
| square (row RHS) | 99 | 3968864 | 2877244 |
| square (row RHS) | 192 | 79509792 | 40384417 |
| square (vs a3de2a4431) | 32 | 99869 | 83861 |
| square (vs a3de2a4431) | 99 | 2525812 | 2431059 |
| square (vs a3de2a4431) | 192 | 18480458 | 15907166 |

## Process CPU time

Concurrent load caused substantial variation in wall time. The following
comparisons use the same release settings with the driver's optional
`cpu` argument after the output path on macOS. Each batch uses at least
15 ms of process CPU time, sampled every four calls. The reference library
was built from the starting kernel sources with rustc -O, one codegen
unit, embedded bitcode and the same release antecedent-core dependency.
Use the final driver in both builds. CPU time still includes cache contention
and frequency changes. Ratios near one are inconclusive.

Scatter updates reuse the matrix and reset the mean before each update.
The first call's matrix is compared in full. At 193 and 257 dimensions
the tiled prototype was 8% slower. The shipped path keeps simple loops
except for widths of at least 256 with a whole KiB row stride.
Counts uses N² observations and 16 levels per axis. Scalar pairs fills N²
distances. The input setup and output file writes are outside timing.

| Operation | N | Before CPU ns | After CPU ns |
| --- | ---: | ---: | ---: |
| scatter | 256 | 54778 | 37445 |
| scatter | 384 | 113683 | 91284 |
| scatter | 511 | 141222 | 139574 |
| scatter | 512 | 634583 | 172920 |
| scatter | 768 | 508343 | 348795 |
| scalar-pairs | 32 | 533 | 261 |
| scalar-pairs | 129 | 7429 | 2896 |
| scalar-pairs | 256 | 58777 | 9194 |
| scalar-pairs | 511 | 130655 | 43477 |
| scalar-pairs | 512 | 558678 | 41725 |
| counts | 32 | 3509 | 3176 |
| counts | 128 | 52381 | 46881 |
| counts | 256 | 217375 | 188625 |
| counts | 512 | 812150 | 784300 |
| counts | 1024 | 3486125 | 2980250 |
| diffuse | 32 | 1482 | 1024 |
| diffuse | 128 | 22024 | 14803 |
| diffuse | 256 | 88831 | 58773 |
| diffuse | 512 | 369840 | 231808 |
| rank | 96 | 276625 | 184357 |
| rank | 128 | 543781 | 334187 |
| rank | 256 | 2568750 | 1438750 |
| rank | 384 | 6440250 | 3470500 |
| rank | 512 | 12280250 | 7260500 |
| weights | 4 | 208 | 209 |
| weights | 16 | 2060 | 1526 |
| weights | 64 | 33039 | 23010 |
| weights | 129 | 136375 | 91536 |
| weights | 256 | 514656 | 331708 |
| weights | 512 | 2035250 | 1425333 |

## Earlier changes rechecked with process CPU time

The following rows compare the original sources with the combined changes.
The final three weight rows and two Gram rows include a follow-up check
after simplifying the invalid-weight predicate and restoring constant-time
return for zero-column designs. The latter matters when the row count is
large and the design buffer is empty.

| Operation | N | Before CPU ns | After CPU ns |
| --- | ---: | ---: | ---: |
| inv | 32 | 49361 | 11280 |
| inv | 129 | 2918125 | 568785 |
| fwd | 32 | 607 | 422 |
| fwd | 129 | 9412 | 3676 |
| spd | 32 | 6678 | 6714 |
| spd | 129 | 406675 | 208276 |
| psd | 32 | 6968 | 6873 |
| psd | 129 | 401075 | 206631 |
| solve | 32 | 63066 | 35189 |
| solve | 129 | 3923000 | 1785750 |
| square | 32 | 123088 | 90815 |
| square | 129 | 7424750 | 5265250 |
| gram | 8 | 263166 | 134312 |
| gram | 64 | 13567250 | 3943750 |
| weights | 16 | 2199 | 1522 |
| weights | 129 | 132327 | 91920 |
| weights | 512 | 2200250 | 1467416 |
| gram | 8 | 288769 | 154210 |
| gram | 64 | 14131250 | 4155750 |

The 129-wide Cholesky inverse took 5.1× less CPU time, forward substitution
2.6× less, and the two factor variants about 1.9× less. At width 32 the
factorizations stayed on the scalar path. The 64-column design factor took
about 3.4× less CPU time. The panel adds at most 256 doubles per column.
Large unsorted ranks use one scratch index per sample and eight 256-bin
histograms. The timing sample for rank uses mostly distinct values.
Low-cardinality data may favor comparison sorting. Weights uses N² logits.
Counts puts all observations on the diagonal, while diffuse uses different
bits for the two codes. The scalar distance measurement applies only to
callers selecting that implementation.

## Differential check

Build [kernel_parity.rs](kernel_parity.rs) in place of kernel_sweep.rs
with the same rustc command above against each library. Run each executable
without arguments, redirect stdout to separate files, then use
`cmp before.bin after.bin` and `shasum -a 256 before.bin after.bin`.
On this host the 40,341,020 bytes matched with SHA-256
`efe393001f111381e4fc2f27bf611e0a5d386279e2fa8ce62195535e6e8d41bc`.

The records include ordered solve scratch, inverse entries, pivot ratios,
partial factors on refusal, pivoting and singular cases, repeated scatter
updates with nonzero initial means, nonfinite distance inputs, normalized
designs at scales 1, 1e-200 and 1e200 across panel boundaries, log-weight
errors, and rank permutations and tie visits including NaNs and signed zeros.
This is a fixed-fixture comparison on one architecture. It does not certify
other toolchains, establish an application speedup or measure peak bandwidth.

## Complete Bayesian fits

The [workflow driver](kernel_workflows.rs) follows the seeded weighted
Laplace logit benchmark and adds a Gaussian response with the same design
and a short, wide case. Each call fits a model and generates 64 draws.
Fresh cases replace the workspace on every call, including disposal of
the previous buffers. Reuse cases warm it once. Each timed result is
checked against its warm-up after timing. The [comparison script](compare_kernel_workflows.py)
alternates executable order over four rounds with two timed calls per
configuration per process. The raw samples retain wall and CPU microseconds.
Use separate target directories for revisions. In each checkout build the
same driver against that library, choosing a distinct executable path.

```sh
cargo build --release -p antecedent-prob
rustc --edition 2024 -O -C lto=thin benchmarks/performance/kernel_workflows.rs \
  --extern antecedent_prob=target/release/libantecedent_prob.rlib \
  -L dependency=target/release/deps -o /tmp/after
python3 benchmarks/performance/compare_kernel_workflows.py /tmp/before /tmp/after
```

All 16 reference records together occupy 1,800,228 bytes with SHA-256
`6baa70f27c8bf8c76652b56ee9dfe2aaf844bc1d350ece05ffa4e04a55728ef1`.
The original isolated build at `d3e5a66c28` produced the same bytes. This
covers the draw schema and count, diagnostics including gradient and
condition bits, coefficient estimates, optional covariance and every draw.

### Weighted logit Hessians

The [paired samples](kernel-logit-samples.csv) isolate the change after
`b598495c70` using the previous kernel library and identical probability
sources for the control. Eight independent Hessian entries share each
weighted predictor, with 4 KiB of stack scratch. Each entry still visits
observations in order. The short design spends much of its time in panels
too small for this path. Gaussian fits serve as unchanged controls.

| Rows × columns | Fresh CPU ms before → after | Reused CPU ms before → after |
| --- | ---: | ---: |
| 20,003 × 8 | 18.30 → 13.77 | 17.81 → 14.38 |
| 20,003 × 32 | 91.77 → 40.41 | 90.94 → 45.36 |
| 20,003 × 64 | 258.53 → 113.97 | 265.69 → 111.40 |
| 1,025 × 97 | 63.53 → 60.59 | 63.32 → 59.75 |

### Weighted Gaussian fits with uncached designs

The [comparison with 485f7e61d8](kernel-gaussian-samples.csv) uses the
same ordered eight-column update for the conjugate model on a Gram cache
miss. All rows participate, including zero weights, matching the original
multiply order. No new cache or key is introduced. Median CPU times fell
on all four fresh designs. Reused fits bypass this work and measured
2–10% slower in this run. The raw samples include those controls.

| Rows × columns | Fresh CPU ms before → after | Reused CPU ms before → after |
| --- | ---: | ---: |
| 20,003 × 8 | 6.13 → 5.34 | 4.65 → 4.78 |
| 20,003 × 32 | 29.49 → 20.47 | 17.00 → 18.54 |
| 20,003 × 64 | 83.59 → 43.71 | 33.41 → 33.97 |
| 1,025 × 97 | 8.59 → 4.23 | 3.13 → 3.44 |

### Full-height logit panels

The [comparison with 47233ab2da](kernel-direct-samples.csv) isolates using
the original design for wide logit curvature. Previously the 1,025 × 97
case started with room for just ten observations in the unused part of
the workspace. Reading contiguous columns directly allows 256 observations
per panel. Probit and Poisson keep the original staging on fallible terms
so their partial work on an invalid observation stays unchanged.

| Rows × columns | Fresh CPU ms before → after | Reused CPU ms before → after |
| --- | ---: | ---: |
| 20,003 × 8 | 15.26 → 13.43 | 14.44 → 13.04 |
| 20,003 × 32 | 41.30 → 34.79 | 43.98 → 35.17 |
| 20,003 × 64 | 113.73 → 96.95 | 112.87 → 94.16 |
| 1,025 × 97 | 61.26 → 16.90 | 65.98 → 15.68 |

### Gaussian design fingerprints

The [comparison with 83f495ff35](kernel-framing-samples.csv) retains the
content key on every borrowed design. Instead of one hash update per
double, the canonical framing kernel now writes up to 1,024 words to an
8 KiB local buffer for one update. Short fields keep the previous path.
The framing test compares both digests across buffer boundaries including
a suffix, signed zeros, infinities and noncanonical NaN payloads.
No inference or cache eligibility rule changed.

| Rows × columns | Fresh CPU ms before → after | Reused CPU ms before → after |
| --- | ---: | ---: |
| 20,003 × 8 | 5.03 → 2.88 | 5.08 → 2.45 |
| 20,003 × 32 | 20.14 → 11.48 | 18.39 → 9.07 |
| 20,003 × 64 | 48.60 → 29.35 | 35.84 → 18.52 |
| 1,025 × 97 | 4.97 → 3.25 | 3.46 → 2.19 |

### Wide weighted products

The [comparison with 4760276609](kernel-wide64-samples.csv) tests sixteen independent
entries per update at widths of 64 or more. At width 64 median logit CPU
time fell from 96.44 to 88.35 ms fresh and 95.02 to 86.40 ms reused.
At width 97 it fell from 15.09 to 14.12 ms and 15.04 to 13.96 ms.
Gaussian results were mixed. Widths below 64 retain eight entries because
the earlier width-32 trial did not consistently improve the fit.
The wider path uses 8 KiB of stack scratch. Inspection of the arm64
release loop showed eight paired double multiplies and eight paired
adds per active update, without contracting them into fused operations.

### Contiguous linear predictors

The [comparison with 7577991b86](kernel-linear-samples.csv) shares an ordered predictor
across the logit objective, derivative panels and Gaussian residual sum of
squares. The predictor starts with each row's offset. The logit objective
visits observations in the original order. At 20,003 × 64 median logit
CPU time fell from 90.97 to 73.87 ms fresh and 89.87 to 72.01 ms reused.
The corresponding Gaussian fits moved from 25.87 to 25.00 ms and 19.21 to
17.67 ms. The 1,025 × 97 Gaussian fits measured 5–9% slower.

### Logit probabilities and objective

The [comparison with 3e4bfa9ec5](kernel-terms-samples.csv) reuses the fitted probability
already computed from the stable sigmoid tail for separation checks.
Derivative sweeps skip log-density work. The line search uses the tested
single-softplus expression for validated binary responses and retains
the general expression for nonfinite predictors. Fresh 20,003-row fits
at widths 8, 32 and 64 went from 12.12, 34.65 and 73.65 ms CPU to
7.06, 27.93 and 66.13 ms. Reused fits went from 11.71, 33.84 and
70.99 ms to 7.02, 28.24 and 67.13 ms.

### Design validation

The [comparison with e43ca31ba9](kernel-scan-samples.csv) keeps cancellation checks
at the original 4,096-element boundaries. A finite-value reduction within
each chunk preserves the error for any invalid entry. The 20,003 × 64
Gaussian fit fell from 27.22 to 24.91 ms CPU fresh and from 18.52 to
16.30 ms reused. Other shapes and logit controls moved in both directions.
For example the reused 20,003 × 64 logit fit rose from 64.95 to 67.06 ms.
The boundary test covers both sides of each chunk boundary and invalid
padding outside the design.

## Throughput controls and inverse updates

Build and run [kernel_limits.rs](kernel_limits.rs) on macOS.

```sh
cargo build --release -p antecedent-core -p antecedent-kernels
rustc --edition 2024 -O -C lto=thin benchmarks/performance/kernel_limits.rs \
  --extern antecedent_kernels=target/release/libantecedent_kernels.rlib \
  --extern antecedent_core=target/release/libantecedent_core.rlib \
  -L dependency=target/release/deps -o /tmp/limits
/tmp/limits
```

The [control samples](kernel-limits.csv) are median, minimum and maximum
batch times for nine batches of at least 20 ms process CPU. These are
empirical single-thread references. Neither is a theoretical peak.

* The scalar pairwise distance writes 47.1–56.4 GB/s of output at widths
  256–2,048. Filling the same reused buffers with a constant writes
  49.5–55.0 GB/s. The ranges overlap and the width-1,024 distance run
  exceeded the fill rate. These are cache-warm output bytes per second,
  distinct from measured DRAM traffic.
* A loop on sixteen independent register accumulators sustained 8.12
  billion multiply/subtract updates per second. The width-128 inverse
  achieved 7.06 billion including allocation, divisions and triangular
  dependencies. The release build keeps each destination in a register
  through four consecutive source rows at widths of at least 32. The
  table compares it with db28313f61 using the CPU driver. Widths 8 and
  16 are controls using single rows. Every compared buffer matched.

| Operation | N | Before CPU ns | After CPU ns |
| --- | ---: | ---: | ---: |
| inv | 8 | 478 | 492 |
| inv | 16 | 1885 | 1943 |
| inv | 32 | 10229 | 5758 |
| inv | 64 | 50388 | 39148 |
| inv | 97 | 208986 | 139018 |
| inv | 128 | 409700 | 319145 |
| inv | 256 | 3816750 | 3239750 |
| inv | 512 | 30319500 | 25925250 |

### Structural zeros in the forward solve

Compared with 66803ff36c, the forward solve now skips the part of a
four-row update that is known to be positive zero for a finite factor
with positive pivots. A sign-sensitive identity-column test covers the
negative-pivot fallback and subnormal values. The control file above
measured the previous dense update. Running the control on this change
reports *dense-equivalent* throughput because some operations no longer
execute. The 32-wide control remained on the full update and ran slower
in this pair. The complete 40,341,020-byte parity record still matched.

| Operation | N | Before CPU ns | After CPU ns |
| --- | ---: | ---: | ---: |
| inv | 32 | 5566 | 6170 |
| inv | 64 | 40367 | 31322 |
| inv | 97 | 132008 | 105888 |
| inv | 128 | 274821 | 221382 |
| inv | 256 | 2885375 | 2264250 |
| inv | 512 | 26147250 | 17609000 |

## Tie-heavy ranks

The [rank stress test](kernel-rank-samples.csv) uses the CPU driver
with `rank-K` for K available levels, or `rank` for the continuous design.
For each width N it compares N² output words from the original build,
the unconditional large-input radix path at a9cdbebd8a and the adaptive
path. All 15 three-way comparisons matched. A stable comparison sort
handles low-cardinality keys well. Four or more repeated bit patterns
among 256 regularly spaced probes now select that sort. The threshold
is a dispatch heuristic and cannot change the permutation.

At 262,144 values the binary case took 1.28 ms originally, 6.98 ms
with unconditional radix passes and 1.18 ms after dispatch. The
continuous case took 9.48, 6.06 and 6.53 ms respectively. The 2,048-level
case at 65,536 values took 1.42, 1.71 and 1.77 ms. The heuristic addresses
the severe binary regression but does not guarantee a win at every
cardinality. This follow-up only changes rank sorting. The complete fit
benchmarks above do not call it.

Repeating the 2,048-level case at width 256 in alternating executable
order gave original batch medians of 1.717, 1.703, 1.800, 1.559 and
1.568 ms. Adaptive times were 1.628, 1.718, 1.724, 1.549 and 1.666 ms.
All five pairs matched byte for byte. The earlier slowdown did not
reproduce consistently.

## Fingerprint throughput control

The [before](kernel-framing-before.csv) and [after](kernel-framing-after.csv)
runs compare hashing 20,003 rows of canonical reals with one BLAKE3 call
on independently assembled bytes. Both include hex conversion. Only the
streaming path pays the framing cost inside timing. The driver asserts
digest equality before timing each shape. The first update now finishes
the partial 8 KiB subtree. Each subsequent full update starts at a subtree
boundary. A split word carries at most seven bytes into the next buffer.
The update buffer reserves 8 KiB plus one word.

| Columns | Streaming before CPU ms | Streaming after CPU ms | Preframed after CPU ms | Streaming share of preframed throughput |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.69 | 1.12 | 0.94 | 84% |
| 32 | 6.93 | 4.28 | 3.84 | 90% |
| 64 | 13.71 | 8.69 | 7.63 | 88% |

The framing test checks 25 prefix lengths at 12 sequence lengths against
individual word writes. A separate oracle checks independent wire bytes
at every sequence length from zero through 2,049.
