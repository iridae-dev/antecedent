# Bounded measurements guided by historical assurance costs

The December 7 checkpoints at 22af0b19d8 and 4a93516793 contained 266 completed task timings. The largest were temporal ADMG counterfactual inference (11,649.7 s), DAG change attribution bootstrap (7,046.5 and 6,114.3 s) and temporal DAG anomaly attribution (4,997.1 s). Those times guide selection only. The following measurements isolate repeated operations on current source, starting at 006c874d4c, without running calibration tests.

## Results against the starting revision

All 144 timed cases matched the starting output across seven alternating pairs. A further 108 model boundary cases matched bit for bit. The final source spans twenty performance commits and two corrections through 007f53facd. The focused expression test binary passed 114 tests. The model crate was type-checked with matching local dependency metadata. No full workspace build or assurance run was needed.

Single-row topological replay ran 6.86–8.11× faster. Weighted design assembly ran 1.77–2.39× faster, while complete unpenalized bootstrap refits stayed near baseline (0.99–1.09×). Complete ridge refits improved 1.11–1.15×. The repeated factor timings below are the most useful comparison for discrete queries.

### Longer checks of variable timings

The seven-pair run included slower joint lookups and one slower cached marginal. A separate 31-pair run per selector (`factor-` and `joint-`) showed 1.58–2.80× for complete factor calls and 1.07–1.20× for direct joint lookup. Both sets of results are retained. The control measurements and short batches should be interpreted cautiously.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| factor-uncached-prior-16 | 6852 | 2450 | 2.80× |
| factor-cached-prior-16 | 4441 | 2718 | 1.63× |
| factor-uncached-conditional-16 | 10688 | 5482 | 1.95× |
| factor-cached-conditional-16 | 6414 | 3741 | 1.71× |
| factor-uncached-prior-64 | 5555 | 2147 | 2.59× |
| factor-cached-prior-64 | 4014 | 2546 | 1.58× |
| factor-uncached-conditional-64 | 8916 | 5494 | 1.62× |
| factor-cached-conditional-64 | 6113 | 3742 | 1.63× |
| factor-uncached-prior-65536 | 6268 | 2266 | 2.77× |
| factor-cached-prior-65536 | 4045 | 2549 | 1.59× |
| factor-uncached-conditional-65536 | 10805 | 5716 | 1.89× |
| factor-cached-conditional-65536 | 6124 | 3740 | 1.64× |
| joint-16 | 979 | 913 | 1.07× |
| joint-64 | 1210 | 1022 | 1.18× |
| joint-65536 | 1393 | 1163 | 1.20× |

## Scope and reproduction

These probes use the operations behind repeated finite-law evaluation, ancestor-noise coalition replay and Gaussian mechanism refitting. They isolate particular costs. There is no estimate here for the duration of a complete study, bootstrap, posterior run or calibration grid. Replicate counts, random draws, estimator definitions and numerical tolerances were unchanged.

Run from the repository root with compatible core, kernels, stats and rustc-hash release libraries in target/release and its deps directory. Use the same libraries for both revisions. The [builder](assurance_cost/build.py) compiles with rustc 1.97.1, optimization and thin LTO. It reads the changed modules from Git and uses the checkout for unchanged scaffolding. Measurements use the final fixture definitions on both sides. A process emits all checked output to stdout and times to stderr. The [paired runner](pair_resampling.py) refuses any byte difference before reporting times. Scores, coefficients, residuals, positions, probabilities and output columns are compared using raw bits, integers or round-trippable finite representations. Checks also cover missing assignments, contradictory constraints and cache hits.

```sh
set -e
out=$(mktemp -d)
for case in exact model refit; do
    python3 benchmarks/performance/assurance_cost/build.py "$case" 006c874d4c "$out/before"
    python3 benchmarks/performance/assurance_cost/build.py "$case" 007f53facd "$out/after"
    python3 benchmarks/performance/pair_resampling.py "$out/before" "$out/after" '' 7
    if [ "$case" = model ]; then
        ASSURANCE_BOUNDARIES=1 python3 benchmarks/performance/pair_resampling.py "$out/before" "$out/after" '' 1
    fi
done
```

- [Exact factors](assurance_cost/exact.rs) use the expression crate with empirical laws of 16, 64 and 65,536 cells. The first two use binary axes. The last uses eight four-level axes. Each factor row runs 15,000 checked provider calls with one output, either unconditional or with two conditions. Lookup measures binding alone. Separate rows cover construction, count reconciliation, coordinate resolution, direct joint access, marginal construction and repeated accesses. All subsets are checked outside timing. Dense fixtures often find a positive count immediately. The fastest support rows take only a few microseconds per batch, so their ratios depend strongly on timer resolution and support density.
- [Model replay](assurance_cost/model.rs) uses a 12-node Gaussian graph with up to 1, 4 or 9 parents and 1, 17, 256 or 4,097 rows. Batches run 4,096, 2,048, 256 or 16 replays respectively. Isolated noisy prediction, mean and inversion batches run twelve times as many calls. The probe compiles the production batch module, gather plan, topological loop and linear arms with minimal enum and ID definitions. It does not exercise custom dynamic mechanisms. Additional checks at 2–5, 7–9, 15 and 16 rows cover the scalar transition.
- [Gaussian refits](assurance_cost/refit.rs) use the production weighted fit, design assembly and data-only RSS with the release Faer backend and lightweight frame and result types. Sizes are 128 × 1, 1,024 × 4 and 4,097 × 8 rows by parents. Each size uses count weights including zeros, ridge with the same weights, and an unweighted fit. Design and RSS rows time separate components. The unpenalized bootstrap uses backend RSS, so the data-only RSS speedup applies to ridge fits.

## Corrections after the combined run

The first comparison showed a one-row regression in standalone prediction and mean kernels. Restoring scalar evaluation below four rows recovered it. A 31-pair check of complete joint access also reproduced a slowdown (0.87–0.89×). After the direct stride correction the same check gave 1.07–1.20×. The incremental table retains both corrective steps after the twenty optimizations. Timings came from a shared machine and small differences can reflect scheduling noise.

## Combined seven-pair results

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| construct-16 | 3032 | 3039 | 1.00× |
| counts-16 | 728 | 746 | 0.98× |
| positions-16 | 5152 | 2229 | 2.31× |
| lookup-prior-16 | 2496 | 940 | 2.66× |
| factor-uncached-prior-16 | 5873 | 2007 | 2.93× |
| factor-cached-prior-16 | 4210 | 2358 | 1.79× |
| lookup-conditional-16 | 2519 | 1222 | 2.06× |
| factor-uncached-conditional-16 | 9906 | 5360 | 1.85× |
| factor-cached-conditional-16 | 6316 | 3447 | 1.83× |
| joint-16 | 918 | 841 | 1.09× |
| observed-full-16 | 4936 | 175 | 28.21× |
| cold-prefix-16 | 594 | 202 | 2.94× |
| support-prefix-16 | 295 | 139 | 2.12× |
| hot-prefix-16 | 2626 | 1908 | 1.38× |
| observed-prefix-16 | 2552 | 847 | 3.01× |
| cold-suffix-16 | 344 | 322 | 1.07× |
| support-suffix-16 | 320 | 171 | 1.87× |
| hot-suffix-16 | 2540 | 1977 | 1.28× |
| observed-suffix-16 | 2676 | 849 | 3.15× |
| cold-skip-16 | 482 | 329 | 1.47× |
| support-skip-16 | 282 | 275 | 1.03× |
| hot-skip-16 | 2587 | 1970 | 1.31× |
| observed-skip-16 | 2552 | 856 | 2.98× |
| construct-64 | 6847 | 4937 | 1.39× |
| counts-64 | 1077 | 1124 | 0.96× |
| positions-64 | 9731 | 5119 | 1.90× |
| lookup-prior-64 | 2284 | 1004 | 2.27× |
| factor-uncached-prior-64 | 10289 | 2157 | 4.77× |
| factor-cached-prior-64 | 4385 | 4742 | 0.92× |
| lookup-conditional-64 | 4196 | 1299 | 3.23× |
| factor-uncached-conditional-64 | 10352 | 7610 | 1.36× |
| factor-cached-conditional-64 | 6777 | 4428 | 1.53× |
| joint-64 | 1143 | 1642 | 0.70× |
| observed-full-64 | 5232 | 269 | 19.45× |
| cold-prefix-64 | 1499 | 430 | 3.49× |
| support-prefix-64 | 823 | 152 | 5.41× |
| hot-prefix-64 | 2553 | 1979 | 1.29× |
| observed-prefix-64 | 2646 | 851 | 3.11× |
| cold-suffix-64 | 830 | 755 | 1.10× |
| support-suffix-64 | 681 | 234 | 2.91× |
| hot-suffix-64 | 2473 | 1819 | 1.36× |
| observed-suffix-64 | 2651 | 852 | 3.11× |
| cold-skip-64 | 1091 | 542 | 2.01× |
| support-skip-64 | 739 | 273 | 2.71× |
| hot-skip-64 | 3187 | 1980 | 1.61× |
| observed-skip-64 | 2629 | 868 | 3.03× |
| construct-65536 | 27314 | 14496 | 1.88× |
| counts-65536 | 1916 | 1765 | 1.09× |
| positions-65536 | 21351 | 7349 | 2.91× |
| lookup-prior-65536 | 4978 | 1005 | 4.95× |
| factor-uncached-prior-65536 | 7502 | 2456 | 3.05× |
| factor-cached-prior-65536 | 6881 | 3664 | 1.88× |
| lookup-conditional-65536 | 2697 | 1746 | 1.54× |
| factor-uncached-conditional-65536 | 21640 | 7445 | 2.91× |
| factor-cached-conditional-65536 | 12698 | 4174 | 3.04× |
| joint-65536 | 1695 | 2258 | 0.75× |
| observed-full-65536 | 7321 | 524 | 13.97× |
| cold-prefix-65536 | 23301 | 2817 | 8.27× |
| support-prefix-65536 | 6591 | 3 | 2197.00× |
| hot-prefix-65536 | 3840 | 2269 | 1.69× |
| observed-prefix-65536 | 2634 | 844 | 3.12× |
| cold-suffix-65536 | 11337 | 2182 | 5.20× |
| support-suffix-65536 | 5341 | 499 | 10.70× |
| hot-suffix-65536 | 2933 | 2117 | 1.39× |
| observed-suffix-65536 | 3355 | 888 | 3.78× |
| cold-skip-65536 | 15780 | 1835 | 8.60× |
| support-skip-65536 | 7310 | 9 | 812.22× |
| hot-skip-65536 | 4365 | 1968 | 2.22× |
| observed-skip-65536 | 5211 | 817 | 6.38× |
| topo-1x1 | 5619 | 693 | 8.11× |
| noise-1x1 | 184 | 127 | 1.45× |
| mean-1x1 | 157 | 94 | 1.67× |
| invert-1x1 | 4049 | 2157 | 1.88× |
| topo-1x4 | 7103 | 1036 | 6.86× |
| noise-1x4 | 314 | 202 | 1.55× |
| mean-1x4 | 304 | 177 | 1.72× |
| invert-1x4 | 3977 | 2593 | 1.53× |
| topo-1x9 | 10395 | 1403 | 7.41× |
| noise-1x9 | 497 | 335 | 1.48× |
| mean-1x9 | 509 | 297 | 1.71× |
| invert-1x9 | 11499 | 8724 | 1.32× |
| topo-17x1 | 3358 | 1358 | 2.47× |
| noise-17x1 | 706 | 218 | 3.24× |
| mean-17x1 | 641 | 205 | 3.13× |
| invert-17x1 | 2380 | 1311 | 1.82× |
| topo-17x4 | 5468 | 2267 | 2.41× |
| noise-17x4 | 2366 | 603 | 3.92× |
| mean-17x4 | 1682 | 622 | 2.70× |
| invert-17x4 | 3301 | 1872 | 1.76× |
| topo-17x9 | 8184 | 4103 | 1.99× |
| noise-17x9 | 3840 | 1296 | 2.96× |
| mean-17x9 | 15747 | 1249 | 12.61× |
| invert-17x9 | 15841 | 5503 | 2.88× |
| topo-256x1 | 4524 | 460 | 9.83× |
| noise-256x1 | 1186 | 333 | 3.56× |
| mean-256x1 | 950 | 215 | 4.42× |
| invert-256x1 | 1436 | 453 | 3.17× |
| topo-256x4 | 3651 | 1077 | 3.39× |
| noise-256x4 | 2903 | 824 | 3.52× |
| mean-256x4 | 2890 | 603 | 4.79× |
| invert-256x4 | 2838 | 1022 | 2.78× |
| topo-256x9 | 15529 | 2130 | 7.29× |
| noise-256x9 | 8159 | 1645 | 4.96× |
| mean-256x9 | 13128 | 1526 | 8.60× |
| invert-256x9 | 8608 | 2062 | 4.17× |
| topo-4097x1 | 1783 | 517 | 3.45× |
| noise-4097x1 | 1475 | 250 | 5.90× |
| mean-4097x1 | 1022 | 210 | 4.87× |
| invert-4097x1 | 1364 | 469 | 2.91× |
| topo-4097x4 | 3624 | 1632 | 2.22× |
| noise-4097x4 | 3225 | 792 | 4.07× |
| mean-4097x4 | 3413 | 922 | 3.70× |
| invert-4097x4 | 4674 | 1117 | 4.18× |
| topo-4097x9 | 7361 | 2339 | 3.15× |
| noise-4097x9 | 6622 | 1755 | 3.77× |
| mean-4097x9 | 6235 | 1836 | 3.40× |
| invert-4097x9 | 6702 | 2192 | 3.06× |
| bootstrap-128 | 1034 | 1024 | 1.01× |
| design-bootstrap-128 | 1382 | 780 | 1.77× |
| rss-bootstrap-128 | 831 | 591 | 1.41× |
| ridge-128 | 1244 | 1109 | 1.12× |
| design-ridge-128 | 1430 | 817 | 1.75× |
| rss-ridge-128 | 835 | 599 | 1.39× |
| plain-128 | 946 | 869 | 1.09× |
| design-plain-128 | 929 | 660 | 1.41× |
| rss-plain-128 | 723 | 414 | 1.75× |
| bootstrap-1024 | 1555 | 1421 | 1.09× |
| design-bootstrap-1024 | 2832 | 1309 | 2.16× |
| rss-bootstrap-1024 | 2315 | 1320 | 1.75× |
| ridge-1024 | 1635 | 1475 | 1.11× |
| design-ridge-1024 | 2831 | 2306 | 1.23× |
| rss-ridge-1024 | 1937 | 763 | 2.54× |
| plain-1024 | 1492 | 1362 | 1.10× |
| design-plain-1024 | 2151 | 1155 | 1.86× |
| rss-plain-1024 | 1842 | 635 | 2.90× |
| bootstrap-4097 | 2394 | 2417 | 0.99× |
| design-bootstrap-4097 | 4495 | 1880 | 2.39× |
| rss-bootstrap-4097 | 6102 | 1042 | 5.86× |
| ridge-4097 | 2668 | 2310 | 1.15× |
| design-ridge-4097 | 4456 | 1890 | 2.36× |
| rss-ridge-4097 | 3879 | 2070 | 1.87× |
| plain-4097 | 2319 | 2226 | 1.04× |
| design-plain-4097 | 3352 | 1591 | 2.11× |
| rss-plain-4097 | 4414 | 1320 | 3.34× |

## Incremental measurements

Each row reports median batch wall microseconds from seven alternating pairs on arm64 macOS. Each step compares the immediately preceding implementation of that probe with the candidate. A separate complete output comparison checks the candidate against the initial implementation. Ratios overlap and do not multiply.

| Batch | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. read complete empirical support assignments directly** | | | |
| observed-full-16 | 5091 | 197 | 25.84× |
| observed-full-64 | 7004 | 234 | 29.93× |
| observed-full-65536 | 9564 | 294 | 32.53× |
| **2. resolve short discrete domains without hashing normalized values** | | | |
| positions-16 | 5266 | 2515 | 2.09× |
| positions-64 | 9034 | 5915 | 1.53× |
| positions-65536 | 11244 | 6108 | 1.84× |
| **3. skip redundant LRU updates on repeated factor lookups** | | | |
| hot-prefix-16 | 2294 | 1801 | 1.27× |
| hot-suffix-16 | 2308 | 1811 | 1.27× |
| hot-skip-16 | 2262 | 1865 | 1.21× |
| hot-prefix-64 | 3790 | 1804 | 2.10× |
| hot-suffix-64 | 2341 | 1803 | 1.30× |
| hot-skip-64 | 4268 | 1795 | 2.38× |
| hot-prefix-65536 | 3062 | 2484 | 1.23× |
| hot-suffix-65536 | 2644 | 3639 | 0.73× |
| hot-skip-65536 | 2941 | 2440 | 1.21× |
| **4. avoid sorting and allocating ordered support constraints** | | | |
| observed-prefix-16 | 2308 | 747 | 3.09× |
| observed-prefix-64 | 2229 | 786 | 2.84× |
| observed-prefix-65536 | 2931 | 990 | 2.96× |
| **5. sum contiguous marginal runs in original compensated order** | | | |
| cold-prefix-16 | 492 | 202 | 2.44× |
| cold-prefix-64 | 1364 | 366 | 3.73× |
| cold-prefix-65536 | 11874 | 1707 | 6.96× |
| **6. stop at the first positive count per contiguous support run** | | | |
| support-prefix-16 | 310 | 162 | 1.91× |
| support-prefix-64 | 754 | 158 | 4.77× |
| support-prefix-65536 | 3990 | 4 | 997.50× |
| **7. advance strided marginal cursors once per trailing run** | | | |
| cold-skip-16 | 491 | 340 | 1.44× |
| cold-skip-64 | 1030 | 495 | 2.08× |
| cold-skip-65536 | 10215 | 1699 | 6.01× |
| **8. short circuit observed support across trailing dimensions** | | | |
| support-skip-16 | 351 | 300 | 1.17× |
| support-skip-64 | 776 | 279 | 2.78× |
| support-skip-65536 | 4043 | 10 | 404.30× |
| **9. borrow noise columns across topological mechanism evaluations** | | | |
| topo-1x1 | 6669 | 3920 | 1.70× |
| topo-1x4 | 6731 | 4896 | 1.37× |
| topo-1x9 | 11839 | 8229 | 1.44× |
| **10. borrow gathered parents for built-in topological evaluation** | | | |
| topo-1x1 | 4196 | 2558 | 1.64× |
| topo-1x4 | 4928 | 3484 | 1.41× |
| topo-1x9 | 9217 | 8704 | 1.06× |
| **11. evaluate single-row linear coalitions without building column vectors** | | | |
| topo-1x1 | 2786 | 793 | 3.51× |
| topo-1x4 | 3236 | 1205 | 2.69× |
| topo-1x9 | 6981 | 1622 | 4.30× |
| **12. stream noisy linear replay across rows in parent order** | | | |
| noise-256x1 | 1124 | 232 | 4.84× |
| noise-256x4 | 2687 | 623 | 4.31× |
| noise-256x9 | 6794 | 2109 | 3.22× |
| **13. stream linear means for abduction and likelihood calculations** | | | |
| mean-256x1 | 973 | 238 | 4.09× |
| mean-256x4 | 2638 | 655 | 4.03× |
| mean-256x9 | 4572 | 1399 | 3.27× |
| **14. reuse the noise destination for linear abduction means** | | | |
| invert-1x1 | 3570 | 2120 | 1.68× |
| invert-1x4 | 3986 | 2700 | 1.48× |
| invert-1x9 | 11954 | 10208 | 1.17× |
| **15. reuse the weighted intercept when assembling bootstrap refits** | | | |
| bootstrap-128 | 1035 | 880 | 1.18× |
| design-bootstrap-128 | 1329 | 754 | 1.76× |
| rss-bootstrap-128 | 831 | 882 | 0.94× |
| bootstrap-1024 | 1522 | 1540 | 0.99× |
| design-bootstrap-1024 | 2883 | 1350 | 2.14× |
| rss-bootstrap-1024 | 4352 | 3967 | 1.10× |
| bootstrap-4097 | 3763 | 3682 | 1.02× |
| design-bootstrap-4097 | 4990 | 2300 | 2.17× |
| rss-bootstrap-4097 | 4305 | 5294 | 0.81× |
| **16. batch ridge predictions before the ordered weighted residual sum** | | | |
| rss-ridge-128 | 886 | 588 | 1.51× |
| rss-ridge-1024 | 1984 | 652 | 3.04× |
| rss-ridge-4097 | 5766 | 1073 | 5.37× |
| **17. match single-law factor bindings without hashing the world** | | | |
| lookup-prior-16 | 2458 | 936 | 2.63× |
| lookup-conditional-16 | 2395 | 1219 | 1.96× |
| lookup-prior-64 | 2228 | 959 | 2.32× |
| lookup-conditional-64 | 2577 | 1221 | 2.11× |
| lookup-prior-65536 | 2224 | 1000 | 2.22× |
| lookup-conditional-65536 | 2425 | 1286 | 1.89× |
| **18. skip redundant support and conditioning work for marginal factors** | | | |
| factor-uncached-prior-16 | 4386 | 2505 | 1.75× |
| factor-uncached-prior-64 | 3941 | 2301 | 1.71× |
| factor-uncached-prior-65536 | 3512 | 2565 | 1.37× |
| **19. probe the shared factor cache before cloning query vectors** | | | |
| factor-cached-conditional-16 | 5106 | 4281 | 1.19× |
| factor-cached-conditional-64 | 4351 | 4234 | 1.03× |
| factor-cached-conditional-65536 | 5948 | 3983 | 1.49× |
| **20. resolve small uncached factors into one stack assignment** | | | |
| factor-uncached-conditional-16 | 7645 | 6141 | 1.24× |
| factor-uncached-conditional-64 | 7339 | 5455 | 1.35× |
| factor-uncached-conditional-65536 | 6457 | 6082 | 1.06× |
| **21. retain scalar linear evaluation for fewer than four rows** | | | |
| topo-1x1 | 684 | 694 | 0.99× |
| noise-1x1 | 214 | 126 | 1.70× |
| mean-1x1 | 423 | 103 | 4.11× |
| invert-1x1 | 2171 | 2368 | 0.92× |
| topo-1x4 | 1048 | 1063 | 0.99× |
| noise-1x4 | 886 | 202 | 4.39× |
| mean-1x4 | 889 | 179 | 4.97× |
| invert-1x4 | 2787 | 2580 | 1.08× |
| topo-1x9 | 1377 | 1403 | 0.98× |
| noise-1x9 | 1828 | 338 | 5.41× |
| mean-1x9 | 1998 | 305 | 6.55× |
| invert-1x9 | 9439 | 8774 | 1.08× |
| **22. restore ordered joint lookup throughput with direct stride indexing** | | | |
| joint-16 | 1213 | 916 | 1.32× |
| joint-64 | 1369 | 1092 | 1.25× |
| joint-65536 | 1567 | 1125 | 1.39× |
