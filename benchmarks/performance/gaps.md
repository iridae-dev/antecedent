# Focused measurements beyond the reference suites

Baseline 54636c66f3. Wall microseconds on arm64 macOS. Each change compares seven alternating pairs with the previous implementation. Overlapping speedups do not multiply. Each candidate also runs against the original output. See the [driver](gaps/compare.py) for the exact source sections and dependencies.

## Combined comparison

All 30 timed cases and 49,152 extra path classifications matched the original outputs across seven alternating pairs from 54636c66f3 to c57826883f. The largest gains remove repeated searches or copies. At horizon 1,024, 32 validations fell from 16.47 ms to 0.22 ms. Unchanged world replay varied in both directions under shared machine load. The validation ratio applies only to fit checks.

Filtered transport and small preference solves were roughly flat. The tied anomaly case varied from 1.17× incrementally to 0.82× below. A separate 31-pair repeat measured 4,100 to 3,828 µs (1.07×) on tied data, 2.46× on continuous data and 6.37× on odd lengths. Treat the tied result as inconclusive. These measurements do not establish hardware saturation.

| Workload | Original µs | Final µs | Ratio |
| --- | ---: | ---: | ---: |
| reference-continuous | 6294 | 2349 | 2.68× |
| reference-odd | 6617 | 1061 | 6.24× |
| reference-bulk | 3927 | 4818 | 0.82× |
| reference-tiny | 2466 | 2110 | 1.17× |
| wide-through | 271 | 26 | 10.42× |
| wide-required | 4105 | 82 | 50.06× |
| deep-through | 314 | 24 | 13.08× |
| deep-required | 1992 | 109 | 18.28× |
| small-through | 293 | 76 | 3.86× |
| small-required | 2452 | 209 | 11.73× |
| preference-bounds-12 | 413 | 424 | 0.97× |
| preference-bounds-36 | 2428 | 2469 | 0.98× |
| preference-bounds-64 | 16719 | 14231 | 1.17× |
| preference-bounds-96 | 66108 | 44434 | 1.49× |
| preference-bounds-128 | 331747 | 183084 | 1.81× |
| regime-2 | 2924 | 1117 | 2.62× |
| regime-64 | 9785 | 4354 | 2.25× |
| regime-257 | 9488 | 4370 | 2.17× |
| bartlett-short | 2516 | 1360 | 1.85× |
| bartlett-long | 4429 | 1723 | 2.57× |
| bartlett-wide | 17417 | 4438 | 3.92× |
| transport-one | 2018 | 1970 | 1.02× |
| transport-two | 1274 | 1271 | 1.00× |
| transport-moved | 14140 | 534 | 26.48× |
| world-validation-8 | 1670 | 661 | 2.53× |
| world-replay-8 | 743 | 776 | 0.96× |
| world-validation-128 | 942 | 42 | 22.43× |
| world-replay-128 | 1514 | 1097 | 1.38× |
| world-validation-1024 | 16465 | 223 | 73.83× |
| world-replay-1024 | 1050 | 1071 | 0.98× |

## Reproduction and scope

Run from the repository root with compatible release artifacts for core, graph, kernels and thiserror in target/release and its deps directory. Use a single matching artifact set because Rust crate identities must agree. Append one or more probe names to restrict the run.

```sh
python3 benchmarks/performance/gaps/compare.py 54636c66f3 c57826883f
```

The driver extracts the changed Rust functions from both Git revisions, compiles with rustc 1.97.1 and -O (thin LTO for probes using external crates), and links both sides to the same local dependencies. Standalone probes supply minimal surrounding types, including transport distribution storage and error adapters. Comparisons cover returned values and selected error messages. Integration, error metadata, allocation counts and full application latency are outside this run.

Each row times a batch. Ratios divide the two median elapsed times. The [pair runner](pair_resampling.py) checks every process's complete output byte for byte against the first baseline before reporting results. Floating-point comparisons use raw bits or Rust’s round-trippable debug representation for finite fields, including signed zero. No tolerance is used. Invalid inputs exercise error paths without comparing NaN payloads.

- [Anomaly](gaps/anomaly.rs) fits four references of 65,536 values (65,535 for odd) or 5,000 of length 17. Bulk has 75% zeros. Checks include scores, fallback scales, tiny deviations and signed zeros.
- [Paths](gaps/paths.rs) classifies first hops with six mediators on wide (384 nodes, 80 branches), deep (512, 8) and small (16, 4) graphs, three calls each or 128 for small. Outside timing, 1,024 ordered five-node DAGs × 16 subsets × three questions check ordered selections, complements, counts and recanting witnesses.
- [Worlds](gaps/worlds.rs) validates reversed mechanism lists 32 times (4,096 at horizon 8). Unchanged replay is a control with 131,072 total periods per row. Checks include mechanism order, terminal values and malformed fits.
- [Temporal](gaps/temporal.rs) measures Bartlett effective rows at series length and block size (301, 9), (8,192, 128) and (16,385, 257), with 1,024, four and four evaluations. Additional checks vary block size through length plus one on short series with a large offset.
- [Preferences](gaps/preferences.rs) solves lower and upper bounds on three normalized weights with 48–512 inequalities. It checks full optimal solutions and separate QR coefficients. This measures the shared LP solver used for preference bounds.
- [Transport](gaps/transport.rs) conditions a four-axis law with 65,536 atoms four times per process. Each selector runs separately. Moved means Rule 2 leaves no conditions to filter. Checks cover atom order, probabilities, reordered axes, zero mass and absent levels.
- [Regimes](gaps/regimes.rs) evaluates eight longitudinal g-formula summaries per row for 65,536 × 2, 8,192 × 64 and 2,048 × 257 subject-period panels. Failure cases combine overflow, invalid scores and probability violations to check error precedence.

## Incremental measurements

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. select anomaly medians in place and preserve sorted fallback sums** | | | |
| reference-continuous | 5660 | 3195 | 1.77× |
| reference-odd | 6301 | 1071 | 5.88× |
| reference-bulk | 5176 | 4412 | 1.17× |
| reference-tiny | 1919 | 1452 | 1.32× |
| **2. compute blocked path ancestry with graph overlays** | | | |
| wide-through | 274 | 83 | 3.30× |
| wide-required | 4131 | 3095 | 1.33× |
| deep-through | 316 | 75 | 4.21× |
| deep-required | 1997 | 621 | 3.22× |
| small-through | 311 | 111 | 2.80× |
| small-required | 2535 | 1150 | 2.20× |
| **3. share required-chain reachability across treatment children** | | | |
| wide-through | 84 | 83 | 1.01× |
| wide-required | 3205 | 79 | 40.57× |
| deep-through | 74 | 74 | 1.00× |
| deep-required | 621 | 109 | 5.70× |
| small-through | 112 | 122 | 0.92× |
| small-required | 1182 | 207 | 5.71× |
| **4. classify mediated paths with a single reverse traversal** | | | |
| wide-through | 84 | 26 | 3.23× |
| wide-required | 79 | 81 | 0.98× |
| deep-through | 75 | 24 | 3.12× |
| deep-required | 108 | 111 | 0.97× |
| small-through | 111 | 74 | 1.50× |
| small-required | 200 | 205 | 0.98× |
| **5. index temporal mechanisms once before ordered validation** | | | |
| world-validation-8 | 1837 | 1787 | 1.03× |
| world-replay-8 | 922 | 757 | 1.22× |
| world-validation-128 | 410 | 242 | 1.69× |
| world-replay-128 | 1185 | 1305 | 0.91× |
| world-validation-1024 | 18639 | 1360 | 13.71× |
| world-replay-1024 | 1066 | 1261 | 0.85× |
| **6. check temporal parent uniqueness with reusable generation tags** | | | |
| world-validation-8 | 1615 | 647 | 2.50× |
| world-replay-8 | 741 | 762 | 0.97× |
| world-validation-128 | 157 | 35 | 4.49× |
| world-replay-128 | 1019 | 1018 | 1.00× |
| world-validation-1024 | 1678 | 638 | 2.63× |
| world-replay-1024 | 1093 | 1757 | 0.62× |
| **7. interleave four ordered Bartlett autocovariances for temporal inference** | | | |
| bartlett-short | 2501 | 1353 | 1.85× |
| bartlett-long | 4169 | 1227 | 3.40× |
| bartlett-wide | 17280 | 4338 | 3.98× |
| **8. interleave long Householder projections in preference bound verification** | | | |
| preference-bounds-12 | 410 | 454 | 0.90× |
| preference-bounds-36 | 2290 | 2294 | 1.00× |
| preference-bounds-64 | 12709 | 11860 | 1.07× |
| preference-bounds-96 | 48384 | 37568 | 1.29× |
| preference-bounds-128 | 158106 | 104658 | 1.51× |
| **9. reuse exact transport atoms when rule two moves every condition** | | | |
| transport-one | 1924 | 1820 | 1.06× |
| transport-two | 1166 | 1245 | 0.94× |
| transport-moved | 13951 | 525 | 26.57× |
| **10. stream longitudinal g-formula checks with ordered error replay** | | | |
| regime-2 | 2078 | 1050 | 1.98× |
| regime-64 | 8324 | 4295 | 1.94× |
| regime-257 | 8366 | 4229 | 1.98× |
