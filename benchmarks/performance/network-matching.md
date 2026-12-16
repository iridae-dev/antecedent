# Network, matching and response kernel measurements

Baseline 8e551259a1. The [native measurements](native-results.md) put the 10,000-unit cluster interference route at 18.87 ms and the eight-query nearest-neighbor test at 8.20 ms. These probes isolate their numerical work. Timings are local wall-clock medians in microseconds, alternating old and new binaries for seven pairs unless noted. Concurrent builds introduce variability. Ratios in the incremental section compare adjacent versions and should not be multiplied.

[Network probe](network_law.rs) uses the cluster fixture’s four ring offsets and 1,000 clusters. It also checks complete randomization with 12 neighbors, heterogeneous Bernoulli assignment with 24 or variable degree, and two weighted designs. The 2,000-draw budget admits exact computation in all six. Quote measures planning alone. Rows 0 and 1 measure separate complete probability calls including validation and planning. Each revision must reproduce all six work quotes, exact method selection and every unit probability bit for both levels.

[Neighbor probe](neighbor_search.rs) uses the 120-row, three-column CI fixture from the existing suite, with 200 sequential Y shuffles per order. This measures the distance kernel with rebuilding, excluding significance calculation. Line, plane and space have 4,096 donors. Wide has 1,536 eight-dimensional donors. Ties uses 1,024 three-dimensional lattice donors. Tiny and huge use 256 donors scaled by 1e-200 and 1e200. The probe compares all self-distances for k = 1, 3, 5 and 17, matched counts, donor indices and distances at a 0.15 caliper, and ordered top-five pairs for Euclidean searches. Build timings include index construction only. Index behavior is verified through the queries.

[Response probe](response_grid.rs) uses the five grid points and generated treatment and outcome from the [4,000-row route](../../crates/antecedent-estimate/benches/response_interference.rs). It isolates local fitting at bandwidth 0.15. Offset multiplies treatment units and bandwidth by 1,000 and adds 1e12 to the response. Large uses 40,000 rows. Bias rows use unweighted (false) and weighted (true) derivative fits. Adjusted rows include the variance degrees of freedom. Comparisons cover every coordinate, diagnostic, standard error, covariance entry and influence row. Response measurements use 21 pairs.

## Final comparison

The final sources through e6766beefc reproduce the output bytes of the baseline. A fresh replay from Git verified all three output streams across the same 85 timed rows (21 network, 55 neighbor and 9 response). Network timings include a seventh fixture with variable degree, within-cluster neighbors and varying weights. Its near-neutral result shows why the 50× improvement for repeated weighted patterns should not be extrapolated to arbitrary graphs. The cache keeps one result per probability call. It compares grouped contribution bits and multiplicities, own-block contribution and the applicable denominator. Bernoulli laws do not use that cache.

These are isolated kernel timings under concurrent local builds. Some short timings moved in both directions. Repeating the irregular network and short response cases separately for 41 pairs gave the additional results below. The incremental response rows include the noisy original observations. Rechecks of the two short weighted bias cases at stage 11 gave 1.43× and 1.47×, and at stage 12 gave 1.35× and 1.11×. The more stable 40,000-row bias results improved at each stage. The last stage reduces stored influence coordinates per row from nine to three while preserving all coefficients needed by each residual.

| Workload | Original µs | Final µs | Ratio |
| --- | ---: | ---: | ---: |
| cluster-quote | 2977 | 644 | 4.62× |
| cluster-0 | 12075 | 1969 | 6.13× |
| cluster-1 | 12396 | 2054 | 6.04× |
| count-quote | 6674 | 582 | 11.47× |
| count-0 | 23220 | 2570 | 9.04× |
| count-1 | 25259 | 2597 | 9.73× |
| independent-quote | 4954 | 531 | 9.33× |
| independent-0 | 50618 | 4683 | 10.81× |
| independent-1 | 57632 | 3720 | 15.49× |
| weighted-quote | 383 | 399 | 0.96× |
| weighted-0 | 44363 | 887 | 50.01× |
| weighted-1 | 48620 | 966 | 50.33× |
| mixed-quote | 1299 | 1303 | 1.00× |
| mixed-0 | 26697 | 2586 | 10.32× |
| mixed-1 | 20855 | 2610 | 7.99× |
| irregular-quote | 359 | 374 | 0.96× |
| irregular-0 | 1697 | 1870 | 0.91× |
| irregular-1 | 1723 | 1686 | 1.02× |
| unequal-quote | 1433 | 129 | 11.11× |
| unequal-0 | 9301 | 1108 | 8.39× |
| unequal-1 | 8526 | 1087 | 7.84× |
| ci-self1 | 7888 | 8237 | 0.96× |
| ci-self3 | 13094 | 9137 | 1.43× |
| ci-self5 | 16106 | 13160 | 1.22× |
| ci-self17 | 36663 | 32766 | 1.12× |
| ci-build | 7 | 11 | 0.64× |
| ci-match | 35 | 25 | 1.40× |
| ci-top5 | 100 | 92 | 1.09× |
| line-self1 | 1876 | 123 | 15.25× |
| line-self3 | 1471 | 123 | 11.96× |
| line-self5 | 1861 | 131 | 14.21× |
| line-self17 | 2466 | 152 | 16.22× |
| line-build | 442 | 395 | 1.12× |
| line-match | 245 | 226 | 1.08× |
| plane-self1 | 2210 | 2158 | 1.02× |
| plane-self3 | 2864 | 2421 | 1.18× |
| plane-self5 | 3855 | 2165 | 1.78× |
| plane-self17 | 5380 | 4453 | 1.21× |
| plane-build | 383 | 319 | 1.20× |
| plane-match | 1729 | 1263 | 1.37× |
| plane-top5 | 3993 | 3323 | 1.20× |
| space-self1 | 3200 | 1897 | 1.69× |
| space-self3 | 3313 | 2620 | 1.26× |
| space-self5 | 4148 | 2700 | 1.54× |
| space-self17 | 7402 | 7313 | 1.01× |
| space-build | 358 | 342 | 1.05× |
| space-match | 1470 | 1181 | 1.24× |
| space-top5 | 7130 | 5253 | 1.36× |
| wide-self1 | 8091 | 4439 | 1.82× |
| wide-self3 | 10321 | 6374 | 1.62× |
| wide-self5 | 12103 | 8558 | 1.41× |
| wide-self17 | 16876 | 13622 | 1.24× |
| wide-build | 224 | 306 | 0.73× |
| wide-match | 535 | 478 | 1.12× |
| wide-top5 | 16212 | 13631 | 1.19× |
| ties-self1 | 1061 | 738 | 1.44× |
| ties-self3 | 1411 | 1184 | 1.19× |
| ties-self5 | 1638 | 1573 | 1.04× |
| ties-self17 | 4143 | 4291 | 0.97× |
| ties-build | 62 | 62 | 1.00× |
| ties-match | 697 | 529 | 1.32× |
| ties-top5 | 1523 | 1020 | 1.49× |
| tiny-self1 | 214 | 155 | 1.38× |
| tiny-self3 | 284 | 208 | 1.37× |
| tiny-self5 | 366 | 257 | 1.42× |
| tiny-self17 | 768 | 682 | 1.13× |
| tiny-build | 10 | 12 | 0.83× |
| tiny-match | 101 | 92 | 1.10× |
| tiny-top5 | 353 | 317 | 1.11× |
| huge-self1 | 186 | 151 | 1.23× |
| huge-self3 | 284 | 216 | 1.31× |
| huge-self5 | 352 | 268 | 1.31× |
| huge-self17 | 798 | 705 | 1.13× |
| huge-build | 15 | 12 | 1.25× |
| huge-match | 106 | 93 | 1.14× |
| huge-top5 | 343 | 325 | 1.06× |
| curve-bias-false | 1294 | 835 | 1.55× |
| curve-bias-true | 2692 | 936 | 2.88× |
| curve-adjusted | 2158 | 2256 | 0.96× |
| offset-bias-false | 1406 | 1113 | 1.26× |
| offset-bias-true | 1544 | 1578 | 0.98× |
| offset-adjusted | 2067 | 2032 | 1.02× |
| large-bias-false | 14948 | 9778 | 1.53× |
| large-bias-true | 14865 | 9198 | 1.62× |
| large-adjusted | 20662 | 15484 | 1.33× |

### Separate 41-pair rechecks

| Workload | Original µs | Final µs | Ratio |
| --- | ---: | ---: | ---: |
| irregular-quote | 380 | 387 | 0.98× |
| irregular-0 | 1785 | 1738 | 1.03× |
| irregular-1 | 1719 | 1669 | 1.03× |
| curve-bias-false | 1286 | 817 | 1.57× |
| curve-bias-true | 2385 | 1898 | 1.26× |
| curve-adjusted | 2609 | 2051 | 1.27× |
| offset-bias-false | 1287 | 814 | 1.58× |
| offset-bias-true | 1932 | 1302 | 1.48× |
| offset-adjusted | 2552 | 2241 | 1.14× |

## Verification and reproduction

The focused Rust harnesses ran 14 interference tests, 22 matching tests and 24 response and weight-validation tests. All passed. These include exhaustive assignment and distance references, cancellation and memory limits, extreme gaps, response offsets, unit changes and dense quadratic trace checks. The interference test harness used existing debug dependencies with core test support to exercise cancellation. The other test harnesses used release dependencies. There was no full workspace build.

Run from the root with compatible release rlibs for antecedent-core, antecedent-kernels and antecedent-stats already in target/release. The script copies the selected modules from Git to temporary directories, uses the same probe and dependencies on each side and compares binary stdout on every call. It exits on any mismatch. An optional trailing probe name selects one workload family.

```sh
python3 benchmarks/performance/compare_network_matching.py 8e551259a1 e6766beefc
```

## Incremental measurements

Selected affected paths. The space-match comparison in stage 8 used 11 pairs.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. skip singleton conditional splits in exchangeable exposure laws** | | | |
| cluster-quote | 2766 | 2805 | 0.99× |
| cluster-0 | 12993 | 7827 | 1.66× |
| cluster-1 | 10103 | 8416 | 1.20× |
| **2. reuse the treated count law across equal neighborhood sizes** | | | |
| count-0 | 16023 | 13922 | 1.15× |
| count-1 | 19082 | 13690 | 1.39× |
| **3. group distinct unweighted neighbor blocks without ordered maps** | | | |
| cluster-quote | 2490 | 1337 | 1.86× |
| cluster-0 | 4983 | 2451 | 2.03× |
| cluster-1 | 4995 | 2523 | 1.98× |
| **4. convolve Bernoulli neighbor counts in place** | | | |
| independent-0 | 44805 | 4994 | 8.97× |
| independent-1 | 43557 | 5472 | 7.96× |
| **5. quote small distinct neighbor laws without allocation** | | | |
| count-quote | 1946 | 590 | 3.30× |
| count-0 | 4552 | 2731 | 1.67× |
| count-1 | 4602 | 2811 | 1.64× |
| **6. reuse exact exchangeable laws for identical weighted neighborhoods** | | | |
| weighted-0 | 50623 | 958 | 52.84× |
| weighted-1 | 46739 | 899 | 51.99× |
| **7. track small self-distance orders without heap updates** | | | |
| ci-self1 | 10706 | 7734 | 1.38× |
| ci-self3 | 13877 | 10094 | 1.37× |
| ci-self5 | 18161 | 10915 | 1.66× |
| **8. retain a single nearest donor on the stack** | | | |
| plane-match | 2684 | 1370 | 1.96× |
| space-match | 2603 | 1538 | 1.69× |
| **9. sweep sorted absolute self-distances with a moving window** | | | |
| line-self1 | 827 | 127 | 6.51× |
| line-self3 | 1277 | 121 | 10.55× |
| line-self5 | 1357 | 126 | 10.77× |
| line-self17 | 1954 | 139 | 14.06× |
| **10. stream adjusted response variance traces through fixed Gram buffers** | | | |
| curve-adjusted | 1519 | 1271 | 1.20× |
| offset-adjusted | 1500 | 1229 | 1.22× |
| large-adjusted | 17594 | 12264 | 1.43× |
| **11. share weighted moments between cubic and quartic response fits** | | | |
| curve-bias-false | 1246 | 901 | 1.38× |
| curve-bias-true | 1489 | 2209 | 0.67× |
| offset-bias-false | 1998 | 1604 | 1.25× |
| offset-bias-true | 1675 | 2051 | 0.82× |
| large-bias-false | 14407 | 10719 | 1.34× |
| large-bias-true | 15155 | 10282 | 1.47× |
| **12. store only reported bias correction influences** | | | |
| curve-bias-false | 909 | 840 | 1.08× |
| curve-bias-true | 999 | 1300 | 0.77× |
| offset-bias-false | 884 | 1405 | 0.63× |
| offset-bias-true | 1164 | 799 | 1.46× |
| large-bias-false | 10284 | 8518 | 1.21× |
| large-bias-true | 10614 | 8779 | 1.21× |
