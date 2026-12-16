# Bounded measurements guided by historical assurance costs

The December 7 checkpoints at 22af0b19d8 and 4a93516793 contained 266 completed task timings. The largest were temporal ADMG counterfactual inference (11,649.7 s), DAG change attribution bootstrap (7,046.5 and 6,114.3 s) and temporal DAG anomaly attribution (4,997.1 s). Those times guide selection only. The following measurements isolate repeated operations on current source, starting at 006c874d4c, without running calibration tests.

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
