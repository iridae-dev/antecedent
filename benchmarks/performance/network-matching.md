# Network and matching kernel measurements

Baseline 8e551259a1. The [native measurements](native-results.md) put the 10,000-unit cluster interference route at 18.87 ms and the eight-query nearest-neighbor test at 8.20 ms. These probes isolate their numerical work. Timings are local wall-clock medians in microseconds, alternating old and new binaries for seven pairs unless noted. Concurrent builds introduce variability. Ratios compare adjacent versions, and should not be multiplied.

[Network probe](network_law.rs) uses the cluster fixture’s four ring offsets and 1,000 clusters. It also checks complete randomization with 12 neighbors, heterogeneous Bernoulli assignment with 24 or variable degree, and two weighted designs. The 2,000-draw budget admits exact computation in all six. Quote measures planning alone. Rows 0 and 1 measure separate complete probability calls including validation and planning. Each revision must reproduce all six work quotes, exact method selection and every unit probability bit for both levels.

## Incremental measurements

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
