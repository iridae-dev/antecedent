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
