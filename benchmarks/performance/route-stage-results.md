# Performance of Transport, Decisions, Predictive Assessment, and Hawkes

**3.2.0 tip · December 14, 2026 · Apple M1 Max.** This run measures 60 public stage and size cells with known or checked results. [Raw Python samples](route-stage-samples-ddc24cabb2.json) · [Run the benchmarks](reproduce.md#transport-decisions-predictive-assessment-and-hawkes) · [Full performance results](README.md)

| Where time goes | What the run measured |
| --- | --- |
| [Transport](#transport) | **2.960 ms** for a two-source exact result. Preparation took **1.568 ms**, and verified replay took **3.100 ms**. |
| [Decisions](#decisions) | **0.411 ms** to evaluate eight actions on 512 paired draws. The separate two-dose study took **1.953 ms** from resident input to decision. |
| [Predictive assessment](#predictive-assessment) | **0.016 ms** for one Gaussian CRPS call and **14.417 ms** for 1,024 held-out cases with two predictors, two scores and diagnostics. |
| [Hawkes](#hawkes-event-processes) | The complete native history-to-decision route takes **2.67 ms** at 256 paths and **10.46 ms** at 1,024 paths. |

Each Python latency cell on the original reference build reports the median and minimum–maximum of seven calls after a checked warmup. Imports, fixture construction, and verification after the call are outside timing. Each stage and size has its own process. The transport fixture uses the public entry point’s default thread policy. The other fixtures request one thread. Peak worker RSS is a high-water mark that includes Python, imports, setup, warmup, and all calls. The native allocation tables record operation-level heap traffic. The exact build, all timings, fixture sizes, artifact identities, and recorded checks are in the raw samples. An em dash marks a fixed-size operation shown once. The raw samples retain both passes for those operations.

## Transport

The exact composition uses two experimental sources and four supplied binary laws to transport a two-point response. Every result and verified replay checks the hand-computed curve **[0.26, 0.74]**. The empirical fixture has one source experiment and one treatment world. With 100 or 400 rows, the verified mean is **0.8**. An interval is available with 40 bootstrap replicates.

| Operation | Exact or 100 rows ms (range) | 400 rows ms (range) | Peak worker MiB, small / large |
| --- | ---: | ---: | ---: |
| Prepare the two-source exact response | 1.568 (1.495–2.174) | — | 111.5 / — |
| Execute the prepared exact response | 1.826 (1.563–2.458) | — | 110.0 / — |
| Complete exact response from resident laws | 2.960 (2.598–3.553) | — | 114.1 / — |
| Encode the exact result | 1.728 (1.705–1.945) | — | 110.3 / — |
| Verify and replay the exact result | 3.100 (2.776–4.357) | — | 116.6 / — |
| Prepare empirical transport (point) | 0.898 (0.865–1.033) | 0.939 (0.826–1.040) | 112.9 / 113.8 |
| Execute prepared empirical point | 0.468 (0.372–0.519) | 0.542 (0.327–1.128) | 114.8 / 115.1 |
| Execute prepared empirical interval (40 bootstraps) | 0.809 (0.742–1.013) | 1.644 (1.515–2.773) | 111.8 / 114.1 |
| Complete empirical point | 1.295 (1.193–1.474) | 10.515 (5.448–15.505) | 109.3 / 117.0 |
| Complete empirical interval (40 bootstraps) | 1.721 (1.644–2.001) | 6.928 (4.952–9.202) | 110.7 / 117.1 |

The exact route takes **2.960 ms** from resident source laws. Verifying and replaying its **70,420-byte** result takes **3.100 ms**. On the 100-row empirical fixture, prepared point execution takes **0.468 ms**, prepared interval execution takes **0.809 ms**, and the complete interval call takes **1.721 ms**.

The native timings isolate classical identification at **17.06 and 34.07 µs** on three and six nodes, catalog search at **20.87 and 46.34 µs** across one and four regimes, and exact evaluation at **40.35 and 201.39 µs** on different 8-cell and 64-cell fixtures. The native statistical evaluator takes **9.79 µs** without bootstrap and **277.59 µs** for 19 replicates. The separate native transport allocation probe records **17,557 allocations**, **2,273,001 allocated bytes**, and **54,873 peak additional live bytes**. [Native timings and allocator measurements](native-results.md#algorithm-and-scientific-unit-timings)

## Decisions

The supplied-law fixture binds eight actions on 512 or 2,048 paired draws, with known draw-wise dominance. Expected utility, threshold probability and the 10th percentile all choose **deploy**. The compiled fixture prepares a two-dose Gaussian study with 240 or 960 rows and requests 64 conjugate posterior draws. The compiled contract reads means and chooses **high**, with the expected utility gap within 0.1 points of the planted 1.5.

| Operation | 512 draws ms (range) | 2,048 draws ms (range) | Peak worker MiB, small / large |
| --- | ---: | ---: | ---: |
| Bind and validate paired draws | 0.127 (0.095–0.207) | 0.135 (0.132–0.170) | 137.4 / 142.6 |
| Evaluate expected utility | 0.411 (0.402–0.462) | 1.127 (1.071–2.062) | 137.7 / 141.7 |
| Evaluate threshold probability | 0.418 (0.411–0.525) | 1.068 (1.053–1.173) | 135.8 / 145.1 |
| Evaluate the 10th percentile | 0.450 (0.429–0.511) | 1.084 (1.058–1.225) | 137.4 / 144.4 |
| Encode expected-utility result | 0.454 (0.427–0.630) | 1.191 (1.059–1.347) | 139.3 / 144.4 |
| Verify and replay expected-utility result | 0.637 (0.540–0.695) | 1.445 (1.408–1.625) | 142.4 / 143.1 |

| Operation | 240 rows ms (range) | 960 rows ms (range) | Peak worker MiB, small / large |
| --- | ---: | ---: | ---: |
| Compile two-dose decision from a prepared study | 0.465 (0.394–0.712) | 0.933 (0.613–1.053) | 117.5 / 122.0 |
| Execute compiled two-dose decision | 0.479 (0.444–0.727) | 3.215 (1.502–8.612) | 147.3 / 151.4 |
| Prepare, compile, estimate and decide on two doses | 1.953 (1.744–2.422) | 6.621 (5.053–51.092) | 149.5 / 152.7 |

The supplied-draw criteria have similar costs at both sizes. For work on the two-dose route, compare the compile and execute rows with the complete preparation-to-decision row on that fixture. The native design probes additionally cover a 48-action inverse decision at **12.755 ms**, and 8-candidate EVSI at **169.74 µs** for the exact Normal evaluator and **854.27 µs** for 2,000 Monte Carlo draws. [Native inverse and EVSI timings](native-results.md#algorithm-and-scientific-unit-timings)

## Predictive assessment

The held-out fixture evaluates two Gaussian predictors using CRPS and log score, verifies training/assessment disjointness, and returns diagnostics and uncertainty under IID dependence. The score for the primary predictor is lower than for the shifted predictor. The one-case CRPS checks the closed form **0.233694977…**. The verified-consumption row checks retained identity and reads the resulting assessment.

| Operation | 256 cases ms (range) | 1,024 cases ms (range) | Peak worker MiB, small / large |
| --- | ---: | ---: | ---: |
| Gaussian CRPS at one observation | 0.016 (0.013–0.025) | — | 98.8 / — |
| Complete held-out assessment | 4.231 (4.179–4.876) | 14.417 (14.136–15.139) | 137.1 / 144.8 |
| Encode assessment | 0.652 (0.626–0.990) | 1.085 (0.867–1.125) | 137.2 / 142.0 |
| Verify and consume assessment | 1.686 (1.563–2.039) | 4.502 (4.320–4.787) | 138.2 / 142.1 |

The full assessment grows from **4.231 ms** to **14.417 ms** across these case counts. The one-case public call has a different boundary from the vectorized scoring inside assessment, so multiplying it by the number of cases would misstate the score contribution. The verified-consumption operation for the larger result takes **4.502 ms** and reads a **44,923-byte** artifact.

## Hawkes event processes

The history has **405 events** from a one-type synthetic process observed over 600 hours. The likelihood checks against an independently evaluated exponential intensity and compensator. The fit converges in **40 projected-gradient iterations**, and its fixed-decay fit-plus-one-path cell uses one forecast path. The other forecast cells use declared parameters. In the complete route, the four-hour forecast feeds two paired worlds on a 16-step integration grid. The decision checks the selected action and the number of paired draws.

The isolated SDE kernel uses a fixed input schedule and records both the coarse path and its coupled half-step path. The prepared route starts from the retained forecast and compiled world program. The complete route includes forecast preparation and simulation from the event history, world preparation, and decision evaluation. It uses declared Hawkes parameters. The paired Rust measurements compare `662e8c865c` with `e117f8c971` on one execution thread. Both builds use Rust 1.97.1, release optimization, development features, and LTO disabled. Each row has eight timing observations and eight independent allocation observations per build.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Allocation calls, before → updated | Cumulative allocated bytes, before → updated | Peak additional live bytes, before → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| SDE path, Euler–Maruyama, free state | 0.013 (0.013–0.013) | 0.004 (0.004–0.004) | 309 → 27 | 10,071 → 1,047 | 894 → 894 |
| SDE path, Milstein, free state | 0.013 (0.013–0.013) | 0.004 (0.004–0.004) | 309 → 27 | 10,071 → 1,047 | 894 → 894 |
| SDE path, Euler–Maruyama, held state | 0.002 (0.002–0.002) | 0.002 (0.001–0.002) | 32 → 32 | 1,355 → 1,355 | 1,066 → 1,066 |
| SDE path, Milstein, held state | 0.002 (0.002–0.002) | 0.002 (0.002–0.002) | 32 → 32 | 1,355 → 1,355 | 1,066 → 1,066 |
| Prepared paired worlds, 256 paths | 4.272 (4.235–4.350) | 2.147 (2.143–2.164) | 97,365 → 25,173 | 4,428,027 → 2,117,883 | 19,349 → 19,349 |
| Complete history to decision, 256 paths | 4.805 (4.762–4.927) | 2.671 (2.659–2.699) | 98,479 → 26,287 | 4,553,448 → 2,243,304 | 75,346 → 75,346 |
| Prepared paired worlds, 1,024 paths | 17.226 (17.053–17.326) | 8.557 (8.537–8.630) | 389,205 → 100,437 | 17,684,475 → 8,443,899 | 47,960 → 47,960 |
| Complete history to decision, 1,024 paths | 19.046 (18.893–19.471) | 10.456 (10.421–10.526) | 392,708 → 103,940 | 17,964,776 → 8,724,200 | 204,818 → 204,818 |

The path trajectories, distribution artifact bytes, grid differences, Monte Carlo standard errors and decision outputs matched across builds. The separate comparison with state-dependent diffusion also reproduced the Euler–Maruyama and Milstein trajectories and the cancellation outcome. [Paired timing and allocation samples and scientific fingerprints](recovery-hawkes-samples-e117f8c971.json)

#### Public stages on the earlier reference build

The `ddc24cabb2` Python timings below include worker RSS.

| Operation | 256 paths ms (range) | 1,024 paths ms (range) | Peak worker MiB, small / large |
| --- | ---: | ---: | ---: |
| Evaluate prepared fixed-parameter likelihood | 0.068 (0.065–0.081) | — | 106.5 / — |
| Prepare declared-parameter forecast | 0.407 (0.401–0.453) | 0.461 (0.432–0.572) | 105.8 / 112.2 |
| Fit fixed-decay Hawkes and simulate one path | 0.424 (0.417–0.483) | — | 106.2 / — |
| Simulate paths at declared parameters | 0.539 (0.490–0.575) | 1.999 (1.937–2.081) | 100.2 / 109.0 |
| Execute paired worlds from retained forecast | 5.538 (5.247–5.785) | 21.818 (21.504–22.140) | 113.0 / 112.2 |
| Execute paired worlds and evaluate the contract | 5.544 (5.337–5.819) | 21.563 (21.428–22.110) | 111.8 / 112.6 |
| Complete route from event history to decision | 6.995 (6.822–7.121) | 24.809 (24.405–26.104) | 113.4 / 117.2 |

Prepared paired-world execution takes **5.538 ms** at 256 paths and **21.818 ms** at 1,024. Direct simulation takes **0.539 ms** and **1.999 ms** at those sizes. Paired-world execution with and without contract evaluation is measured in independent workers, with overlapping ranges at both path counts.

### Native timing and allocation

The `ddc24cabb2` native probe uses the same 405 timestamps, four-hour horizon, and parameters. The paired-world cells use the same event, world, and decision declarations. Its prepared calls begin with native objects in memory. The preparation cell includes the clone needed to give the compiler ownership of the request. Seven timed calls run with allocation counters paused. Seven separate calls record Rust allocation traffic and peak additional live bytes. The latter is an estimate from the counting allocator. These windows omit Python and any allocations outside the Rust allocator. [Native raw samples](hawkes-native-samples-ddc24cabb2.csv)

| Native stage | Median µs (range) | Allocation calls | Allocated bytes | Peak additional live bytes |
| --- | ---: | ---: | ---: | ---: |
| Execute prepared likelihood | 19.67 (19.04–21.17) | 425 | 16,806 | 16,280 |
| Clone request and prepare forecast, 256 paths | 40.33 (38.62–43.38) | 49 | 43,671 | 22,963 |
| Fit and simulate one path | 330.12 (328.62–334.08) | 1,100 | 40,045 | 22,912 |
| Simulate 256 declared-parameter paths | 447.83 (440.54–451.79) | 826 | 52,225 | 37,859 |
| Simulate 1,024 declared-parameter paths | 1783.04 (1777.96–1807.00) | 3,215 | 170,241 | 112,035 |
| Execute paired worlds, 256 paths | 4306.54 (4249.17–4484.92) | 97,365 | 4,428,027 | 19,349 |
| Execute paired worlds and decide, 256 paths | 4358.67 (4295.12–4480.33) | 97,427 | 4,443,314 | 27,368 |
| Execute paired worlds, 1,024 paths | 17507.75 (17213.50–17850.50) | 389,205 | 17,684,475 | 47,960 |
| Execute paired worlds and decide, 1,024 paths | 17610.33 (17448.71–17799.88) | 389,267 | 17,736,626 | 82,664 |

At 1,024 paths, the native paired-world call reports **389,205 allocations** and **17.68 MB of cumulative heap traffic**, with **46.8 KiB** of additional live heap at its peak. The comparable forecast simulation uses **166.3 KiB of cumulative heap traffic**.

## Coverage boundaries

| Area | Coverage boundary |
| --- | --- |
| Transport | Native provider-specific hotspots and scaling across heterogeneous sources. |
| Decisions | Allocations for contract evaluation, replay, and study-to-decision, plus larger trade-off and multi-study compositions. |
| Predictive assessment | This suite covers Gaussian forecasts. The [predictive-law results](capability-gap-results.md#predictive-laws) separately record batched Brier and ensemble CRPS scoring, Bartlett variance and native allocations. |
| Event processes | Marked and multitype Hawkes, recursive refits, and separate integrator and grid-refinement timings within paired-world execution. |
| Host coverage | These measurements describe one CPU and OS. The full report links to specialist historical GPU evidence with its own build and workload. |
