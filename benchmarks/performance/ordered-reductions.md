# Ordered numerical reductions

Baseline bd86ef7ae0. The [native scaling sweep](native-scaling-results.md) and [PCMCI results](README.md) motivate the [partial correlation probe](partial_queries.rs). Repeat follows the native sweep design at 4,096 rows and 64 queries. Distinct uses 96 unique pairs at 2,000 rows, frame reuses an immutable session for the same queries, and single uses one 4,096-row query. Odd tests remainder lanes. Extreme includes constants, offsets and very small and large inputs. Z denotes conditioning width. Times cover two warm batches (32 calls for single) in portable mode. Both native and portable outputs are compared before and after timing, including undefined results.

The original Pearson implementation overflowed its stack on small nonconstant inputs around 1e-200. Squared deviations vanished and repeated translation by zero made no progress. Commit 65bca14152 sends that case through existing rescaling and tests against a perfectly correlated series. The crashing case has no baseline result. The paired extreme fixture uses 1e-150 for that column. The fix is separate from the performance count.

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
