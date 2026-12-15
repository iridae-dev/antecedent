# Linux amd64 numerical sanitizer review (checkpoint)

The emulated Linux run used development features at source commit
`48d0032687c00fb799beee9df5e031d6d62b3b75`. The [review queue](warning-groups.tsv) records
958 distinct warning groups, including
885 new symbolized groups still awaiting independent confirmation.
86 of the pending groups have priority 1 or 2 and point inside an
inventoried binary64 expression. The [confirmed findings](../../FINDINGS.md)
carry the separate fix queue.

## Run scope and controls

- Rust 1.97.1 and LLVM/Clang 22.1.8 on emulated Linux amd64. Reports were
  symbolized with matching `llvm-symbolizer`. The cancellation control
  returned binary64 `0` with binary128 shadow `1` and named the
  `cancellation` source frame.
- The 23 library test binaries compiled on the serial continuation after
  the first concurrent build exhausted Docker memory. The recorded engineering
  workload listed 4,295 enabled and 18
  ignored tests. Results were 4,277 passed,
  1 failed, 16 timed out,
  and 1 without a primary outcome. The development engineering run passed 553 named facade tests that previously refused in the release-flavored run.
- Docker was stopped during the statistics library at the user's request.
  Its last progress record showed 412 passes and two timeouts. The run ended
  before publishing that library's final warning and coverage report.
  The checkpoint includes the seven completed engineering libraries and
  the standalone workload. These compiled libraries are outside the checkpoint:
  `antecedent_attribution`, `antecedent_contract`, `antecedent_counterfactual`,
  `antecedent_design`, `antecedent_discovery`, `antecedent_estimate`, `antecedent_expr`,
  `antecedent_graph`, `antecedent_identify`, `antecedent_kernels`, `antecedent_learn`,
  `antecedent_learn_burn`, `antecedent_model`, `antecedent_prob`, `antecedent_state`,
  `antecedent_stats`.
- An intentional oversized allocation in
  `antecedent_io_core::capacity_account::weighted_gaussian_capacity::tests::errors_keep_their_source`
  aborted in the NSan allocator. The test passed when replayed with
  `allocator_may_return_null=1`. That replay reached no additional numeric
  sites and is reported separately from the workload totals.
- The 64 independent standalone checks returned
  34 passes and
  30 failures. Their outcomes matched the
  portable run. All 22 sampled faer
  boundary residual checks passed.

## CUSUM and Student-t

CUSUM returned `0` for the exact shifted-series result `0.75`. The shifted
integer sweep disagreed with 293 of 320 exact values. Its unshifted counterpart
passed. The two failing CUSUM checks emitted 14,392 NSan diagnostics.

At one degree of freedom and `t = 1e163`, the Student-t survival function
returned `0` for the representable Cauchy tail
`3.1830988618379072e-164`. That check emitted one NSan warning. The ordinary
Cauchy formula and endpoint checks passed.

## Coverage gaps

The automatic source inventory contains 65,241 sites.
Passing standalone checks or observed engineering test paths reached
8,092 (12.4%). The remaining
57,149 sites have no recorded execution in that union.
Execution reach describes tests and inputs that ran. A numerical correctness
claim also needs an independent expected value in the relevant input regime.

| Library | Sites | Engineering reached | Passing standalone reached | Either reached | Unreached |
| --- | --- | --- | --- | --- | --- |
| `_native` | 4,361 | 43 | 0 | 43 | 4,318 |
| `antecedent` | 8,683 | 36 | 0 | 36 | 8,647 |
| `antecedent_attribution` | 466 | 0 | 0 | 0 | 466 |
| `antecedent_contract` | 826 | 243 | 0 | 243 | 583 |
| `antecedent_core` | 594 | 425 | 0 | 425 | 169 |
| `antecedent_counterfactual` | 193 | 64 | 0 | 64 | 129 |
| `antecedent_data` | 126 | 25 | 0 | 25 | 101 |
| `antecedent_design` | 4,109 | 6 | 0 | 6 | 4,103 |
| `antecedent_discovery` | 1,137 | 27 | 0 | 27 | 1,110 |
| `antecedent_estimate` | 18,673 | 342 | 0 | 342 | 18,331 |
| `antecedent_expr` | 139 | 85 | 0 | 85 | 54 |
| `antecedent_identify` | 306 | 6 | 0 | 6 | 300 |
| `antecedent_io` | 1,248 | 0 | 0 | 0 | 1,248 |
| `antecedent_io_core` | 2,445 | 959 | 0 | 959 | 1,486 |
| `antecedent_kernels` | 956 | 538 | 152 | 581 | 375 |
| `antecedent_learn` | 684 | 130 | 0 | 130 | 554 |
| `antecedent_learn_burn` | 102 | 0 | 0 | 0 | 102 |
| `antecedent_model` | 4,038 | 96 | 0 | 96 | 3,942 |
| `antecedent_prob` | 1,832 | 214 | 41 | 255 | 1,577 |
| `antecedent_state` | 845 | 160 | 0 | 160 | 685 |
| `antecedent_stats` | 9,918 | 1,850 | 448 | 1,959 | 7,959 |
| `antecedent_validate` | 3,560 | 2,650 | 0 | 2,650 | 910 |

- The [test gaps](test-gaps.tsv) list ignored tests, failures, and named
  execution gaps. Optional configurations listed below and integration or
  assurance workflows are outside the workload. The engineering coverage collector recorded profile issues for `antecedent`, `antecedent_data`, `antecedent_io`. Those crate profiles may be incomplete.
- The engineering instrumentation reported 0
  module errors, 0 rejected definitions,
  and 725 definitions
  without detectable shadow operations. The standalone build reported
  0,
  0, and
  261, respectively.
  The standalone report also logged 2,551
  observed comparison gaps and 3,870
  candidate routine and input-regime gaps.
- The runtime reported the unit cancellation control. Its default absolute
  threshold missed a representable `2^-154` cancellation, which was detected
  with a threshold exponent of 200. A `2^-1054` subnormal cancellation
  remained unreported across the tested thresholds.
- faer internals and external dependency internals remain outside shadow
  propagation. The independent boundary checks constrain their sampled
  inputs and outputs.

| Workload | Package | Inactive features |
| --- | --- | --- |
| standalone | `antecedent-model` | `gaussian-process`, `ml-forest`, `ml-full`, `ml-gbdt` |
| units | `antecedent` | `calibration-internal`, `evidence-trace`, `fuzzing`, `measurement-internal`, `ml-full`, `ml-neural-wgpu` |
| units | `antecedent-core` | `test-support` |
| units | `antecedent-estimate` | `calibration-internal`, `measurement-internal`, `ml-full` |
| units | `antecedent-identify` | `test-util` |
| units | `antecedent-io` | `calibration-internal`, `measurement-internal`, `test-util` |
| units | `antecedent-io-core` | `test-util` |
| units | `antecedent-learn` | `calibration-internal`, `measurement-internal`, `ml-full`, `ml-neural-wgpu` |
| units | `antecedent-learn-burn` | `accelerate`, `wgpu` |
| units | `antecedent-model` | `gaussian-process`, `ml-full` |
| units | `antecedent-py` | `accelerator-wgpu` |
| units | `antecedent-validate` | `calibration-internal`, `measurement-internal` |

## Reviewing a warning

NSan carries a binary128 shadow alongside the instrumented binary64
operations. The ordinary program still branches on binary64. For example,
`(2^53 + 1) - 2^53` returns `0` in binary64 because the addition rounds away
`1`. Its binary128 shadow retains the `1`, which the cancellation control
reports at the return-value check. The shadow has finite precision and follows
the executed path. Independent exact arithmetic, a closed form, or a numerical
invariant is what establishes a wrong output.

Each row records a warning kind, its source location or symbol, and a
representative test when attribution is available. Replay commands target
that test when known. Source lines refer to the
recorded commit above. The occurrence count is the number of repeated
reports in the group. One group can correspond to several output failures,
a defect already in the fix queue, expected rounding, or a gap in shadow
propagation. Confirm a defect against an independent value or an invariant of
the result before adding it to the fix queue. Record the disposition with the
group ID and the reproducer. For the next review, start with pending
priority 1 and 2 groups that have a direct inventory match. Assign disjoint
source files together so related warnings can share a review. Reproduce
against the source revision above and check any confirmed case against the
current branch to account for fixes that have since landed.

| Disposition at collection | Groups |
| --- | --- |
| Boundary review | 3 |
| Confirmed control threshold | 1 |
| Existing confirmed item | 3 |
| Likely shadow value tracking across gather | 1 |
| Likely shadow value tracking across permutation | 3 |
| New confirmed item | 1 |
| Passing numerical guard | 1 |
| Passing overflow-recovery regression | 2 |
| Passing sign-change guard | 1 |
| Pending | 885 |
| Previously observed warning | 49 |
| Source location unavailable | 6 |
| Threshold review | 1 |
| Warning in reference fixture | 1 |

The on-demand runner can regenerate the source inventory with
`--features development --inventory-only --json`. Pass
`--shadow-unit-tests --shadow-clang /usr/lib/llvm-22/bin/clang --json` for the
engineering run, or omit `--shadow-unit-tests` for independent standalone
checks. See the [tool README](../../README.md) for the LLVM toolchain and
replay details.
