# Performance inside Antecedent’s tutorials

**3.2.0 tip · December 14, 2026 · Apple M1 Max.** 9 tutorial programs supply **105 workflow and operation cells**, **679 latency observations**, and **287 tracked-heap observations**. The examples, inputs, and assertions are those shipped with the source revision. [Raw tutorial samples](tutorial-samples-ddc24cabb2.json) · [Reproduce](reproduce.md#tutorial-workflows-and-native-scaling) · [Native scaling results](native-scaling-results.md)

| Tutorial | Whole workflow | Peak process RSS MiB | Largest named stage |
| --- | ---: | ---: | --- |
| [Use an analysis inside an application](#application-component) | 101.472 ms | 164.1 | Execute and read claim, **55.409 ms** |
| [Beyond the marketing mix](#beyond-marketing-mix) | 110.91 s | 942.2 | Fit joint panel posterior, **99.41 s** |
| [From a new experiment to the next study](#experiment-to-next-study) | 150.315 ms | 143.2 | Check against independent quadrature, **66.461 ms** |
| [Compare a coordinated intervention program](#joint-interventions) | 83.480 ms | 124.8 | Fit the joint point and 100 sampling draws, **9.203 ms** |
| [Estimate an effect from observational data](#observational-study) | 2.17 s | 196.0 | Estimate after imputing, **1.61 s** |
| [Write and replay causal policies](#programmable-policies) | 62.533 ms | 121.2 | Generate 512 training rows and fit the causal model, **13.251 ms** |
| [Replay and current decisions](#replay-and-current-decisions) | 27.277 ms | 126.4 | Fit and link mixed evidence, **11.602 ms** |
| [From day zero to publication](#research-from-day-zero) | 183.695 ms | 171.0 | Estimate pilot, **53.730 ms** |
| [When the causal assumptions stop holding](#when-assumptions-change) | 482.288 ms | 179.2 | Estimate January, **79.129 ms** |

The complete workflow counts the tutorial’s scientific checks, construction of result views, and tutorial-specific imports. Each repetition is a fresh process with Antecedent and NumPy imported before timing. Console output is suppressed, while code used to format it still runs. Operation rows time named top-level statements or explicit blocks inside the same execution. They omit intervening work, so their medians need not sum to the workflow median.

Eight tutorials use seven timing processes and three independent heap-tracing processes. The longer marketing tutorial uses three timing processes and one heap-tracing process. Each timing table gives the median and minimum–maximum. Process RSS includes the interpreter, imports, and native allocations and is drawn from untraced timing workers. The per-operation heap column reports the highest traced Python allocator memory above live bytes at entry. It includes allocations visible to Python’s tracer and omits untracked native heap. For allocation calls, cumulative bytes, and incremental heap peaks in native code, see the [native sweeps](native-scaling-results.md).

<a id="application-component"></a>

## Use an analysis inside an application

The application fixture uses 160 resident rows. It includes a typed refusal and a deliberately changed effect. Replay checks the claim using the retained identity. [Tutorial](../../docs/tutorials/application-component.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 101.472 (98.953–117.136) | 3,517.9 |
| Build request and input | 13.048 (12.318–13.729) | 925.2 |
| Compile study | 7.463 (6.961–8.514) | 343.8 |
| Inspect prepared plan | 2.946 (2.795–5.553) | 115.5 |
| Execute and read claim | 55.409 (53.219–60.270) | 1,668.1 |
| Apply host policy | 0.002 (0.001–0.002) | 0.1 |
| Compile the unidentified request | 1.486 (1.450–1.954) | 32.8 |
| Read typed refusal | 0.361 (0.349–0.629) | 123.8 |
| Rebind changed data | 0.631 (0.564–2.627) | 6.5 |
| Execute branch | 3.045 (2.941–3.885) | 172.4 |
| Export result | 1.134 (1.117–1.633) | 20.3 |
| Verify artifact as consumer | 2.099 (1.946–2.310) | 132.8 |

Executing and reading the first claim takes **55.409 ms** inside the tutorial, including host conversion and any first-use Python work. The native result records a median **0.152 ms**.

<a id="beyond-marketing-mix"></a>

## Beyond the marketing mix

The paired native fit uses the tutorial’s four groups with 72 observed periods per group, three channels and one interaction. It measures the exact marginal likelihood, its score, and the complete native posterior fit on source `662e8c865c` and `aaf80f699c`. The fit requests four chains, 1,000 warmup iterations and 1,500 retained draws per chain under the same convergence gates. The public native fit starts from the declared groups and fit options. The likelihood and score start from resident compiled feature programs at the same initial coordinates.

Both builds use release-optimized Rust 1.97.1 development libraries with LTO disabled. They run on one execution thread. Each kernel has eight timing batches and eight separate allocation observations per build. The full fit has two timings and two allocation observations per build. The point fit, all 6,000 posterior slots, and diagnostics have matching scientific fingerprints.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Allocation calls, before → updated | Cumulative allocated bytes, before → updated | Peak additional live bytes, before → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marginal likelihood | 0.013 (0.012–0.015) | 0.012 (0.011–0.012) | 15 → 11 | 2,719 → 895 | 2,711 → 887 |
| Marginal likelihood score | 0.077 (0.076–0.089) | 0.046 (0.045–0.058) | 902 → 22 | 37,727 → 4,367 | 4,783 → 4,207 |
| Complete native Bayesian panel fit | 10,909.861 (10,726.915–11,092.806) | 7,206.455 (7,156.859–7,256.050) | 122,568,159 → 20,578,355 | 5,115,804,137 → 1,152,762,932 | 4,130,297 → 4,130,297 |

[Paired measurement samples and scientific fingerprints](panel-preparation-samples-aaf80f699c.json)

#### Original tutorial program at `ddc24cabb2`

Four geographical groups with 72 observed periods and a 24-period forecast horizon go through four chains with 8,000 warmup and 12,000 requested draws per chain, three spending programs, a geographic experiment, a decision, EVSI, and historical replay. The retargets keep one recorded fit. These are the tutorial’s original inference settings. [Tutorial](../../docs/tutorials/beyond-marketing-mix.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 110,910.171 (109,666.399–176,414.955) | 295,131.7 |
| Simulate market panel | 1.123 (1.121–3.941) | 63.7 |
| Prepare joint panel | 1.777 (1.740–3.108) | 46.1 |
| Fit joint panel posterior | 99,411.508 (98,359.159–165,310.469) | 1.6 |
| Materialize fitted report | 765.028 (654.582–808.570) | 148,675.5 |
| Retarget and rank three programs on the retained fit | 954.425 (854.938–1,054.520) | 26.7 |
| Condition on the geographic experiment | 43.320 (37.954–97.779) | 1,990.2 |
| Materialize updated report | 13.310 (12.403–17.192) | 2,619.5 |
| Evaluate updated decision | 39.159 (35.971–44.311) | 12.9 |
| Rank next studies | 209.866 (196.461–274.573) | 4.3 |
| Export fitted artifact | 460.752 (459.805–475.140) | 24,779.9 |
| Export updated artifact | 396.665 (389.145–406.695) | 9,339.2 |
| Verify current artifact | 1,034.425 (1,031.133–1,180.339) | 0.6 |
| Replay historical fit | 1,630.412 (1,611.492–1,754.927) | 148,665.4 |

The original posterior fit takes **99.41 s**. Retargeting and ranking three programs takes **954.425 ms** with the retained fit. The report and artifact cells show the cost of making this large law available to another consumer.

<a id="experiment-to-next-study"></a>

## From a new experiment to the next study

The 512-draw retained law moves from a contrast near 0.961 to 1.166 after the new experiment. The decision switches from below break-even to act, and the cheaper follow-up ranks first. The tutorial independently recomputes the expected value of sample information by quadrature. [Tutorial](../../docs/tutorials/experiment-to-next-study.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 150.315 (148.492–154.815) | 3,032.9 |
| Prepare randomized arms | 0.577 (0.564–0.593) | 4.7 |
| Estimate retained response | 0.292 (0.221–0.369) | 1.6 |
| Materialize retained report | 25.194 (24.540–30.526) | 167.2 |
| Declare bridge and evidence | 0.403 (0.387–0.436) | 27.6 |
| Condition on new experiment | 0.643 (0.615–0.681) | 34.5 |
| Materialize updated report | 0.263 (0.232–0.297) | 34.4 |
| Evaluate updated decision | 0.552 (0.508–0.611) | 14.1 |
| Rank next studies | 1.266 (1.144–1.312) | 5.5 |
| Check against independent quadrature | 66.461 (65.334–67.011) | 17.0 |

The independent quadrature check takes **66.461 ms** in the reference tutorial run. The public next-study call takes **1.266 ms** after the retained law and updated decision are available.

The paired 3.2.0 experiment at `7e253eb7c4` measures the same randomized 32-cluster design with 512 retained draws. The native report serializes the fitted law directly to JSON. Native rows below use the Rust allocator. The separate public rows use Python's traced heap.

| Native operation | Baseline CPU ms (min–max) | Updated CPU ms (min–max) | Allocations | Requested kB | Peak live kB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Construct and encode report, 512 draws | 0.366 (0.335–0.461) | 0.270 (0.245–0.322) | 4,219 → 2,607 | 582.12 → 414.56 | 281.61 → 225.41 |
| Encode retained artifact, 512 draws | 0.063 (0.060–0.066) | 0.067 (0.061–0.074) | 23 → 23 | 33.66 → 33.66 | 17.28 → 17.28 |
| Verify and replay, 512 draws | 0.156 (0.143–0.159) | 0.159 (0.147–0.254) | 1,425 → 1,425 | 97.84 → 97.84 | 62.43 → 62.43 |
| Construct and encode report, 8,192 draws | 1.303 (1.251–1.627) | 0.889 (0.836–1.088) | 11,902 → 2,610 | 2,236.90 → 1,332.07 | 1,429.12 → 638.47 |
| Encode retained artifact, 8,192 draws | 0.782 (0.722–1.024) | 0.810 (0.707–1.105) | 27 → 27 | 525.18 → 525.18 | 263.04 → 263.04 |
| Verify and replay, 8,192 draws | 1.830 (1.646–2.032) | 1.823 (1.691–2.072) | 16,789 → 16,789 | 1,203.76 → 1,203.76 | 922.59 → 922.59 |

| Public operation | Baseline ms (min–max) | Updated ms (min–max) | Peak traced Python heap KiB |
| --- | ---: | ---: | ---: |
| First report after fitting in a fresh interpreter | 34.712 (32.038–48.063) | 35.112 (28.833–41.636) | 167.04 → 167.04 |
| Warm report, including Python JSON decoding | 2.292 (1.907–3.781) | 1.533 (1.276–1.936) | 175.41 → 175.41 |
| Decode JSON in Python | 0.373 (0.345–1.419) | 0.395 (0.374–0.723) | 134.74 → 134.74 |
| Export retained artifact | 1.906 (1.167–3.779) | 1.157 (1.112–1.764) | 154.98 → 154.98 |
| Verify and replay the artifact | 0.728 (0.584–0.991) | 0.825 (0.280–2.435) | 2.23 → 2.23 |
| Complete in-process experiment and next-study workflow | 122.281 (114.655–257.105) | 95.545 (86.948–114.635) | 257.69 → 257.69 |

The first report records 0.609 → 0.632 ms of thread CPU and 2,004 → 1,978 minor page faults per process at the median. The warm public report records 0.792 → 0.580 ms of thread CPU. The complete workflow records 99.53 → 96.82 ms of thread CPU and includes the independent quadrature check. Concurrent compilation widened the observed wall times. The decoded report, exact artifact bytes, verified replay, and scientific workflow fingerprint agree across builds. Nested keys in the private JSON string follow the serializer's declaration order after the change. [Paired fixture details and samples](pcmci-retained-samples-7e253eb7c4.json)

<a id="joint-interventions"></a>

## Compare a coordinated intervention program

Both checked-in CSVs have 104 rows. One fit supplies 100 completed shared sampling draws. The whole-program randomized assignment identifies the requested target. The weekly assignment checks explicitly withhold it. [Tutorial](../../docs/tutorials/joint-interventions.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 83.480 (68.223–250.817) | 2,508.7 |
| Read the checked-in panel CSV | 0.268 (0.251–0.304) | 94.8 |
| Prepare joint program | 8.626 (2.219–21.703) | 52.8 |
| Fit the joint point and 100 sampling draws | 9.203 (7.119–21.200) | 2.8 |
| Materialize fitted report | 5.341 (2.882–22.290) | 304.4 |
| Read shared draw contrast | 1.290 (1.248–6.550) | 7.4 |
| Check weekly assignment | 2.917 (2.652–10.036) | 99.0 |
| Read the whole-program assignment CSV | 0.410 (0.371–0.726) | 94.9 |
| Check whole program assignment | 3.054 (1.476–6.577) | 44.3 |
| Export fitted artifact | 5.853 (3.076–10.797) | 68.9 |
| Verify historical replay | 6.622 (4.735–29.052) | 299.6 |

Preparation takes **8.626 ms**, and the single fit with sampling draws takes **9.203 ms**. Historical replay takes **6.622 ms** on the **61,920-byte** artifact.

<a id="observational-study"></a>

## Estimate an effect from observational data

The synthetic tutorial stand-in uses 1,629 rows. The declared complete-case policy retains 1,566. The example verifies that the 99% interval contains its planted effect. The imputation, regression, weighting and AIPW calls make scientifically distinct estimates. [Tutorial](../../docs/tutorials/observational-study.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 2,171.798 (2,119.680–2,793.331) | 5,207.4 |
| Choose input and generate fixture | 13.570 (12.588–15.785) | 902.8 |
| Encode covariates | 0.034 (0.032–0.035) | 156.7 |
| Prepare complete case study | 10.949 (10.170–11.284) | 362.1 |
| Weighted ATE with 200 requested bootstrap replicates | 124.011 (120.988–150.758) | 1,718.5 |
| Estimate among treated | 76.468 (69.834–106.803) | 253.4 |
| Estimate with AIPW | 309.927 (299.863–415.078) | 334.0 |
| Estimate regression | 19.172 (18.462–35.090) | 273.8 |
| Estimate after imputing | 1,613.212 (1,554.220–2,052.155) | 259.6 |
| Read E-value | 0.856 (0.766–3.102) | 9.5 |

The alternate imputation route takes **1.61 s** in this example. The weighted complete-case estimate takes **124.011 ms**, and its E-value takes **0.856 ms**. Comparisons among the estimation rows also change the scientific procedure.

<a id="programmable-policies"></a>

## Write and replay causal policies

The model is fitted on 512 observations. Four policy worlds replay the same 24 stores for 12 weeks, with independent recurrence checks and a seeded-forecast identity check. The prepared policy keeps one compilation across two model bindings. [Tutorial](../../docs/tutorials/programmable-policies.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 62.533 (61.418–63.904) | 5,665.4 |
| Generate 512 training rows and fit the causal model | 13.251 (12.727–14.337) | 925.8 |
| Sample static assigned policy | 0.650 (0.569–0.755) | 1.3 |
| Inspect policy support | 0.083 (0.069–0.096) | 2.2 |
| Run four paired counterfactuals and compare to the oracle | 11.802 (11.116–12.187) | 61.5 |
| Forecast adaptive trajectory | 0.884 (0.735–1.013) | 13.9 |
| Forecast same seed | 0.750 (0.626–1.037) | 14.0 |
| Encode program | 0.141 (0.111–0.174) | 4.1 |
| Verify program | 0.465 (0.450–0.544) | 41.4 |
| Counterfactual with replayed program | 1.576 (1.373–1.645) | 26.0 |
| Compile reusable policy | 0.050 (0.044–0.060) | 2.0 |
| Refit and rebind policy | 0.793 (0.748–0.864) | 34.6 |
| Batch callback and roundtrip | 5.220 (4.910–5.474) | 160.5 |

The first prepared forecast takes **0.884 ms**, and encoding the **1,128-byte** policy takes **0.141 ms**. The four-world counterfactual loop includes the Python oracle. Its budget therefore includes correctness checks as well as policy execution.

<a id="replay-and-current-decisions"></a>

## Replay and current decisions

The initial decision links one cluster trial with two temporal routes. Changing utility records zero upstream fits, assessments and remappings. The historical claim remains reproducible after source withdrawal, and the current claim loses authority. [Tutorial](../../docs/tutorials/replay-and-current-decisions.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 27.277 (27.046–28.746) | 759.6 |
| Fit and link mixed evidence | 11.602 (11.266–11.955) | 4.2 |
| Utility only reuse | 1.089 (1.032–1.171) | 1.7 |
| Export decision | 0.035 (0.033–0.052) | 3.6 |
| Load historical decision | 0.408 (0.360–0.442) | 5.1 |
| Recompute historical decision | 0.182 (0.164–0.247) | 0.9 |
| Withdraw cluster and verify standing | 1.159 (1.123–1.315) | 13.8 |

The initial mixed-evidence fit and link takes **11.602 ms**. The utility-only revision takes **1.089 ms**, while recomputing the historical decision takes **0.182 ms**.

<a id="research-from-day-zero"></a>

## From day zero to publication

The example plans a 128-participant pilot, ranks follow-up designs, executes a 128-participant factorial follow-up, audits claims, and verifies the citations carried in the saved results. [Tutorial](../../docs/tutorials/research-from-day-zero.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 183.695 (130.114–240.583) | 4,357.0 |
| Plan study | 37.940 (28.676–67.882) | 23.6 |
| Generate pilot | 13.723 (12.893–21.200) | 928.3 |
| Estimate pilot | 53.730 (40.333–87.690) | 1,988.4 |
| Estimate time cost | 7.967 (4.447–15.311) | 194.5 |
| Estimate correct advice effect | 4.804 (4.234–8.125) | 188.6 |
| Identify followups | 5.244 (2.864–8.156) | 53.3 |
| Rank followup studies | 5.195 (2.470–5.571) | 55.5 |
| Generate factorial followup | 0.285 (0.241–0.528) | 53.8 |
| Estimate factorial followup | 7.498 (5.903–10.900) | 203.9 |
| Audit claims | 0.173 (0.162–0.193) | 10.8 |
| Collect bibliography | 0.317 (0.296–0.433) | 50.1 |
| Export pilot | 1.851 (1.655–6.316) | 19.7 |
| Replay pilot | 3.259 (2.787–10.321) | 189.5 |
| Export factorial followup | 3.226 (1.612–3.420) | 20.2 |

Planning the pilot takes **37.940 ms** and estimating it takes **53.730 ms**. The follow-up ranking and artifact replay have their own rows, alongside the full research path.

<a id="when-assumptions-change"></a>

## When the causal assumptions stop holding

Two 4,000-row snapshots move the estimated effect from −0.791 to −0.364. The public staleness check recommends reidentification. The bootstrap stages each run 200 PC replicates. The evidence repair plan selects an engagement experiment. [Tutorial](../../docs/tutorials/when-assumptions-change.md)

| Operation in the tutorial | Median ms (min–max) | Additional traced heap KiB |
| --- | ---: | ---: |
| Complete workflow | 482.288 (354.491–690.465) | 4,657.2 |
| Learn January graph | 6.160 (5.517–10.446) | 6.9 |
| Review pending edge | 0.089 (0.041–0.137) | 2.1 |
| Prepare January | 11.450 (8.479–14.841) | 330.1 |
| Estimate January | 79.129 (56.677–117.188) | 1,649.7 |
| Rebind and estimate April | 8.875 (5.377–10.162) | 185.5 |
| Check April for staleness | 27.794 (24.254–132.619) | 77.3 |
| Falsify graph on April | 13.825 (8.832–17.696) | 24.2 |
| Bootstrap January graph | 51.835 (45.766–58.568) | 2.8 |
| Bootstrap April graph | 56.409 (48.902–70.371) | 2.8 |
| Run FCI on both snapshots | 7.883 (5.314–10.746) | 3.5 |
| Compare structural readings | 47.683 (27.306–97.025) | 353.5 |
| Build evidence repair plan | 20.913 (15.033–25.504) | 326.9 |

The April staleness check takes **27.794 ms**. Bootstrap graph stability takes **51.835 ms** and **56.409 ms** on the two snapshots.

## Where the tutorial coverage stops

The nine workflows cover observation and missing data, graph review and repair, programmable policies, paired interventions, Bayesian panel fitting and updates, design ranking, research audit, and retained decisions. The benchmark section also has separate native and public stages for [Transport, Decisions, Predictive Assessment, and Hawkes](route-stage-results.md). In this pass, email-frequency trade-offs, overlap refusal, feedback-system contrasts, synthetic-human evidence, and external learner tutorials have no equivalent stage-by-stage report. The native sweep explores input scaling with dedicated fixtures. Its timings cannot be substituted for an operation inside a tutorial.
