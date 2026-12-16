# Supplied calculations and live session inputs

## Rust posterior means

The ignored posterior_reuse test in prepared_supplied_calculations.rs compares
the published normal mean with a retained calculation. It measures the original
call, binding including a copy of the input, and execution under the same test
context. The rows contain the median of three process medians, in µs. Each
process rotates the order across nine groups of 100 calls. These are local
macOS arm64 measurements using a focused optimized facade with cached release
dependencies. Test tooling used thin LTO. No workspace build was required.

| Observations | Published | Bind | Run | Published / run |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 6.272 | 4.811 | 1.546 | 4.06× |
| 10,000 | 216.728 | 196.004 | 26.030 | 8.33× |

Binding hashes the complete declaration once. Each run enters publication,
performs the same mean and residual reductions, and checks the result.
An initial 10,000-row sample during native linking measured 753.017 µs
published, 595.291 µs bind and 25.863 µs run. The table uses the three
repeats after linking to avoid reporting the larger ratio under load.

The four ordinary tests compare all 15 point estimators against their
published Rust counterparts, including every coefficient bit and signed
zero. They also check invalid input, changed question identity, MSM grid
and coordinate results, Monte Carlo error and selection-aware diagnostics.
The timing fixture covers only the normal mean.

## Python

Run [python_retained_calculations.py](python_retained_calculations.py) with
python/tests on PYTHONPATH. Same optimized facade, Python 3.11. Each cell is
the median of three process medians in µs. Within a process the order rotates
over nine groups of 20 calls. Python result conversion is included. The last
column measures the existing direct API where available. Fresh measures
binding and immediately calling run on the new handle.

| Input | Bind | Fresh | Run | Existing direct |
| --- | ---: | ---: | ---: | ---: |
| Normal mean, 100 | 14.82 | 58.09 | 43.87 | — |
| Normal mean, 10,000 | 238.35 | 324.26 | 75.76 | — |
| Sensitivity coordinate | 63.31 | 112.70 | 43.93 | — |
| Sensitivity grid, 3 points | 64.88 | 146.58 | 73.93 | 96.30 |
| Sensitivity grid, 101 points | 65.80 | 341.46 | 252.29 | 280.99 |
| Conditional ranking | 14.97 | 3471.98 | 3453.47 | 3488.11 |

The sensitivity grid includes a tipping calculation. Fresh setup costs more
than the direct route. Reusing the policy alone barely affects conditional
ranking, which must read the live sources and seal the ranking every time.
The timed ranking makes no provider calls. The tests also update the winning
action and compare exported artifacts with the direct route.

On a cached panel, the regular and diagnostics-enabled entries took 129.10
and 126.97 µs respectively (three calls per group). This is a parity check.
Both reused the original fit. No NUTS retry was attempted in the cached
calls, so the benchmark cannot quantify collecting telemetry during a retry.
