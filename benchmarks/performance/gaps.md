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
