# Ordered numerical reductions

Baseline bd86ef7ae0. The [native scaling sweep](native-scaling-results.md) and [PCMCI results](README.md) motivate the [partial correlation probe](partial_queries.rs). Repeat follows the native sweep design at 4,096 rows and 64 queries. Distinct uses 96 unique pairs at 2,000 rows, frame reuses an immutable session for the same queries, and single uses one 4,096-row query. Odd tests remainder lanes. Extreme includes constants, offsets and very small and large inputs. Z denotes conditioning width. Times cover two warm batches (32 calls for single and retained) in portable mode. Both native and portable outputs are compared before and after timing, including undefined results.

The original Pearson implementation overflowed its stack on small nonconstant inputs around 1e-200. Squared deviations vanished and repeated translation by zero made no progress. Commit 65bca14152 sends that case through existing rescaling and tests against a perfectly correlated series. The crashing case has no baseline result. The paired extreme fixture uses 1e-150 for that column. The fix is separate from the performance count.

Retained uses the same single query on a warm frame. Construction cost is excluded. Repeated queries can use exact ordered matches within a batch. For 96 distinct pairs with three conditioning variables, the final comparison was 4.93 to 3.37 ms, versus 5.89 to 1.36 ms for the repeated workload.

The [monitoring probe](monitoring.rs) follows the three-look adaptive monitoring benchmark with alpha 0.025. Three and two denote one-sided and symmetric two-sided tests at the same three looks. Close uses fractions 0.4, 0.401, 0.402, 0.9 and 1. Many uses ten equally spaced looks. Cross covers four drifts. Inference uses the last of three looks, statistic 2.1 and 95% confidence. We compare every boundary, spend, crossing probability and inference field. After stage 9 the three-look two-sided boundary cases ran about 28% slower than baseline. Stage 13 recovers that loss, using the large-probability side of the split erfc formula only when the rounded arguments are exact opposites. The small tail always comes from the direct CDF.

The [smoothing probe](smoothing.rs) targets the exact leave-one-out kernel behind the [628.1 ms sensitivity check at 10,000 rows](README.md). It times both predictions together at 2,003 rows on one worker. Levels has 31 distinct values. Tiny uses bandwidth 1e-8 instead of 0.3. Two, three, four and wide have 2, 3, 4 and 11 coordinates respectively. The comparison includes every bit of both output vectors. Stage 11 uses at most 32 levels and a minimum of 128 rows. Ordered sums still omit self, even at tiny bandwidths.

## Incremental measurements

Wall microseconds, median over seven alternating pairs on this Mac unless noted. Selected paths only. Each change compares all cases in its probe against baseline output bytes. Stage ratios overlap.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. interleave compensated Pearson moments with overflow replay** | | | |
| frame-z0 | 3139 | 2307 | 1.36× |
| frame-z1 | 3430 | 2515 | 1.36× |
| frame-z3 | 3994 | 2804 | 1.42× |
| frame-z6 | 4767 | 3573 | 1.33× |
| frame-z12 | 6677 | 6589 | 1.01× |
| **2. compute paired Pearson means in one ordered scan** | | | |
| frame-z0 | 2080 | 1875 | 1.11× |
| frame-z1 | 2428 | 2003 | 1.21× |
| frame-z3 | 2809 | 2405 | 1.17× |
| frame-z6 | 3533 | 3157 | 1.12× |
| frame-z12 | 5233 | 5083 | 1.03× |
| **3. scale adjacent conditioning columns in paired reductions** | | | |
| single-z1 | 1847 | 1706 | 1.08× |
| single-z3 | 3457 | 2835 | 1.22× |
| single-z6 | 5984 | 4551 | 1.31× |
| single-z12 | 12549 | 9542 | 1.32× |
| **4. reuse identical ordered partial queries within a bounded batch window** | | | |
| repeat-z0 | 1945 | 122 | 15.94× |
| repeat-z1 | 2950 | 966 | 3.05× |
| repeat-z3 | 3516 | 1188 | 2.96× |
| repeat-z6 | 4358 | 1449 | 3.01× |
| repeat-z12 | 6059 | 1789 | 3.39× |
| **5. form both residuals from paired conditioning slices** | | | |
| frame-z3 | 2054 | 1925 | 1.07× |
| frame-z6 | 2703 | 2225 | 1.21× |
| frame-z12 | 4234 | 3271 | 1.29× |
| **6. use retained frame products for single conditioned queries** | | | |
| retained-z1 | 1924 | 695 | 2.77× |
| retained-z3 | 3366 | 779 | 4.32× |
| retained-z6 | 5256 | 995 | 5.28× |
| retained-z12 | 11596 | 1539 | 7.53× |
| **7. prepare fixed Gaussian transitions for each monitoring look** | | | |
| three-obrien_fleming_type-boundary | 1117 | 965 | 1.16× |
| three-obrien_fleming_type-cross | 2608 | 2219 | 1.18× |
| three-obrien_fleming_type-inference | 117147 | 101719 | 1.15× |
| three-pocock_type-boundary | 989 | 936 | 1.06× |
| three-pocock_type-cross | 2415 | 2014 | 1.20× |
| three-pocock_type-inference | 103685 | 94804 | 1.09× |
| **8. bound narrow transition scans at guaranteed binary64 underflow** | | | |
| close-obrien_fleming_type-boundary | 31714 | 13838 | 2.29× |
| close-obrien_fleming_type-cross | 164270 | 52091 | 3.15× |
| close-pocock_type-boundary | 27533 | 12909 | 2.13× |
| close-pocock_type-cross | 142992 | 48098 | 2.97× |
| **9. skip upper CDF evaluations that round to one in boundary searches** | | | |
| three-obrien_fleming_type-boundary | 935 | 614 | 1.52× |
| three-pocock_type-boundary | 914 | 539 | 1.70× |
| **10. reuse ordered prefixes for constant-covariate kernel predictions** | | | |
| constant | 14624 | 1920 | 7.62× |
| **11. reuse Gaussian weights across repeated covariate levels** | | | |
| binary | 16655 | 4562 | 3.65× |
| levels | 20679 | 4563 | 4.53× |
| **12. split continuous kernel scans around the omitted observation** | | | |
| continuous | 18643 | 15821 | 1.18× |
| tiny | 15870 | 8264 | 1.92× |
| two | 26999 | 22963 | 1.18× |
| three | 28568 | 24335 | 1.17× |
| four | 30241 | 25955 | 1.17× |
| wide | 36160 | 31888 | 1.13× |
| **13. reuse exactly mirrored tails for symmetric monitoring boundaries** | | | |
| two-obrien_fleming_type-boundary | 897 | 590 | 1.52× |
| two-pocock_type-boundary | 723 | 418 | 1.73× |


## Baseline to df49e741e4

On arm64 macOS with rustc 1.97.1, all 64 cases matched the baseline on every run. The focused suites passed 47 kernel, 14 monitoring and 2 smoothing tests. These are isolated release measurements under shared machine load. Small differences can be noise. The measurements do not establish end-to-end gains or a hardware limit.

Run from the repository root with compatible release rlibs for antecedent_core, antecedent_kernels and antecedent_stats already in target/release.

```sh
python3 benchmarks/performance/compare_ordered_reductions.py bd86ef7ae0 df49e741e4
```

The [driver](compare_ordered_reductions.py) compiles the changed modules from both revisions with rustc -O and thin LTO against the same dependencies. It extracts the panel helpers and smoother directly from their source files. The smoothing harness substitutes the stats error type for cancellation and map errors. Successful predictions use the production kernel. The [pair runner](pair_resampling.py) alternates order over seven pairs and rejects empty or unequal output. These checks cover the fixtures on this machine. No full workspace build was required.

### Partial correlation

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| repeat-z0 | 4002 | 139 | 28.79× |
| repeat-z1 | 5304 | 1091 | 4.86× |
| repeat-z3 | 5889 | 1360 | 4.33× |
| repeat-z6 | 6885 | 1575 | 4.37× |
| repeat-z12 | 8932 | 1935 | 4.62× |
| distinct-z0 | 2954 | 1646 | 1.79× |
| distinct-z1 | 4119 | 2857 | 1.44× |
| distinct-z3 | 4927 | 3367 | 1.46× |
| distinct-z6 | 5681 | 3981 | 1.43× |
| distinct-z12 | 7908 | 5488 | 1.44× |
| frame-z0 | 2957 | 1628 | 1.82× |
| frame-z1 | 3461 | 2002 | 1.73× |
| frame-z3 | 3997 | 2159 | 1.85× |
| frame-z6 | 4572 | 2518 | 1.82× |
| frame-z12 | 6668 | 3664 | 1.82× |
| single-z0 | 1021 | 556 | 1.84× |
| single-z1 | 2892 | 1926 | 1.50× |
| single-z3 | 4580 | 3036 | 1.51× |
| single-z6 | 7609 | 5027 | 1.51× |
| single-z12 | 15460 | 10983 | 1.41× |
| retained-z0 | 1004 | 556 | 1.81× |
| retained-z1 | 2652 | 688 | 3.85× |
| retained-z3 | 4332 | 776 | 5.58× |
| retained-z6 | 7816 | 943 | 8.29× |
| retained-z12 | 15535 | 1355 | 11.46× |
| odd-z0 | 180 | 99 | 1.82× |
| odd-z1 | 387 | 284 | 1.36× |
| odd-z3 | 468 | 355 | 1.32× |
| odd-z6 | 575 | 457 | 1.26× |
| odd-z12 | 886 | 748 | 1.18× |
| extreme-z0 | 157 | 105 | 1.50× |
| extreme-z1 | 353 | 290 | 1.22× |
| extreme-z3 | 356 | 285 | 1.25× |
| extreme-z6 | 159 | 141 | 1.13× |
| extreme-z12 | 88 | 70 | 1.26× |

### Sequential monitoring

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| three-obrien_fleming_type-boundary | 1159 | 660 | 1.76× |
| three-obrien_fleming_type-cross | 2795 | 1885 | 1.48× |
| three-obrien_fleming_type-inference | 118740 | 81353 | 1.46× |
| three-pocock_type-boundary | 968 | 584 | 1.66× |
| three-pocock_type-cross | 2416 | 1651 | 1.46× |
| three-pocock_type-inference | 105226 | 73027 | 1.44× |
| two-obrien_fleming_type-boundary | 697 | 579 | 1.20× |
| two-obrien_fleming_type-cross | 578 | 420 | 1.38× |
| two-obrien_fleming_type-inference | 22501 | 15795 | 1.42× |
| two-pocock_type-boundary | 570 | 450 | 1.27× |
| two-pocock_type-cross | 396 | 293 | 1.35× |
| two-pocock_type-inference | 15477 | 11187 | 1.38× |
| close-obrien_fleming_type-boundary | 36996 | 12420 | 2.98× |
| close-obrien_fleming_type-cross | 188918 | 52790 | 3.58× |
| close-pocock_type-boundary | 30916 | 11210 | 2.76× |
| close-pocock_type-cross | 165209 | 48701 | 3.39× |
| many-obrien_fleming_type-boundary | 4504 | 3336 | 1.35× |
| many-obrien_fleming_type-cross | 5905 | 4140 | 1.43× |
| many-pocock_type-boundary | 3318 | 2145 | 1.55× |
| many-pocock_type-cross | 3566 | 2493 | 1.43× |

### Sensitivity smoothing

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| constant | 16319 | 2181 | 7.48× |
| binary | 15993 | 4542 | 3.52× |
| levels | 20153 | 4579 | 4.40× |
| continuous | 19507 | 15865 | 1.23× |
| tiny | 16678 | 8644 | 1.93× |
| two | 27564 | 23559 | 1.17× |
| three | 29239 | 25242 | 1.16× |
| four | 31023 | 26357 | 1.18× |
| wide | 36302 | 31823 | 1.14× |
