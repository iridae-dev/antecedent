# Focused measurements beyond the reference suites

Baseline 54636c66f3. Wall microseconds on arm64 macOS. Each change compares seven alternating pairs with the previous implementation. Overlapping speedups do not multiply. Each candidate also runs against the original output. See the [driver](gaps/compare.py) for the exact source sections and dependencies.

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
