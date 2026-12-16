# Focused workload coverage

Starting revision 9228addf62. Coverage gaps motivated the fixtures. Measurements are wall microseconds on arm64 macOS, rustc 1.97.1, optimized with thin LTO. Each row gives medians of seven alternating pairs against the immediately preceding implementation. Timings overlap and should not be multiplied. Every stage also compares the whole probe output against its initial reference. No full workspace build.

## Multitype event processes

The [native Hawkes measurements](route-stage-results.md#hawkes-event-processes) motivated the [event probe](frontier_events.rs). It uses 2,048 irregular arrivals, one left-history event and 2, 8 or 17 types. Common rates are 1.2, mixed rates vary by directed edge. Timers cover four likelihood or offspring calls, 32 observed-information checks, 80 gradients or two complete fits. Both fit fixtures converge. Output includes likelihood and gradient bits, fit and offspring records in round-trip Rust debug format, identification flags and remaining work. The harness extracts the production numerical methods and provides minimal history and error containers, an uncancelled context and a large work counter. These timings exclude validation of the input history, dispatch and serialization.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **1. share exponential factors across identical Hawkes rates** | | | |
| likelihood-common-2 | 456 | 350 | 1.30× |
| likelihood-common-8 | 3364 | 615 | 5.47× |
| likelihood-common-17 | 14232 | 1404 | 10.14× |
| **2. store Hawkes likelihood rows in one contiguous buffer** | | | |
| likelihood-common-2 | 354 | 177 | 2.00× |
| likelihood-mixed-2 | 452 | 287 | 1.57× |
| likelihood-common-8 | 621 | 437 | 1.42× |
| likelihood-mixed-8 | 3403 | 3243 | 1.05× |
| likelihood-common-17 | 1402 | 1185 | 1.18× |
| likelihood-mixed-17 | 14263 | 14011 | 1.02× |
| **3. accumulate observed information into contiguous Hawkes Gram rows** | | | |
| information-mixed-2 | 2564 | 710 | 3.61× |
| information-mixed-8 | 6943 | 1608 | 4.32× |
| information-mixed-17 | 22169 | 5435 | 4.08× |
| **4. reuse Runge–Kutta stage buffers across offspring integration steps** | | | |
| offspring-mixed-2 | 1108 | 214 | 5.18× |
| offspring-mixed-8 | 2707 | 1357 | 1.99× |
| offspring-mixed-17 | 8588 | 5474 | 1.57× |

## Graph orientation and equivalence classes

The [graph probe](frontier_graph.rs) measures individual Meek rule passes and complete DAG to CPDAG construction. Band, sparse and clique have 160, 800 and 64 vertices with forward neighborhoods of 18, 3 and 63 respectively. Sink connects 64 sources to all 196 sinks. Directed uses 150 vertices with width 20 and mixed uses 90 with width 9. Individual passes start undirected except for sink and directed (all directed) and mixed (every third endpoint sum directed). Conversion starts from the original DAG in each case. Outputs include ordered marked edges and rule deltas with premises. A rule with no applicable premises can still perform costly searches. Large ratios for those scans do not describe the whole conversion. Selective-work counters are stubbed outside the engine.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **5. reject impossible Meek R4 paths before expanding children** | | | |
| mixed-meek.r4 | 861 | 568 | 1.52× |
| band-meek.r4 | 5049 | 153 | 33.00× |
| sparse-meek.r4 | 616 | 91 | 6.77× |
| clique-meek.r4 | 9648 | 150 | 64.32× |
| **6. intersect parent sets with eligible Meek R3 mediators** | | | |
| mixed-meek.r3 | 123 | 82 | 1.50× |
| band-meek.r3 | 1485 | 154 | 9.64× |
| sparse-meek.r3 | 149 | 90 | 1.66× |
| clique-meek.r3 | 2372 | 150 | 15.81× |
| **7. skip Meek R2 chains without an undirected target** | | | |
| mixed-meek.r2 | 280 | 294 | 0.95× |
| directed-meek.r2 | 1062 | 30 | 35.40× |
| band-meek.r2 | 4 | 4 | 1.00× |
| sparse-meek.r2 | 6 | 7 | 0.86× |
| sink-meek.r2 | 475 | 48 | 9.90× |
| clique-meek.r2 | 2 | 2 | 1.00× |
| **8. stop Meek R1 scans once a node has no undirected neighbors** | | | |
| mixed-meek.r1 | 672 | 667 | 1.01× |
| directed-meek.r1 | 87 | 29 | 3.00× |
| sink-meek.r1 | 549 | 64 | 8.58× |
| **9. stop collider searches after every incident parent has a witness** | | | |
| mixed-essential | 220 | 218 | 1.01× |
| directed-essential | 863 | 894 | 0.97× |
| band-essential | 800 | 842 | 0.95× |
| sparse-essential | 551 | 549 | 1.00× |
| sink-essential | 151381 | 5053 | 29.96× |
| clique-essential | 1027 | 1035 | 0.99× |

## Predictive assessment

The [scoring probe](frontier_predict.rs) uses 8,192 draws with ties, in a modular permutation or sorted order. Timers include 64 finite-law or empirical CRPS evaluations, 256 fair sorted scores, or eight multivariate energy scores with 512 points. The probe compares binary64 bits including out-of-support observations and extreme coordinate scales. The empirical branch includes cloning and sorting. Standalone sorted calls exclude input preparation.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **10. merge sorted finite-law CRPS breakpoints without copying** | | | |
| random-atoms | 8842 | 8692 | 1.02× |
| ordered-atoms | 2573 | 1024 | 2.51× |
| **11. stream equal-weight empirical CRPS directly from sorted draws** | | | |
| random-empirical | 7176 | 6285 | 1.14× |
| ordered-empirical | 1671 | 1115 | 1.50× |
| **12. interleave centered pair and absolute deviations for ensemble scores** | | | |
| fair | 4048 | 2030 | 1.99× |

## Latent measurement models

The [repeated-coding probe](frontier_latent.rs) runs two starts per fit with seed 1 and at most 120 iterations. Binary has 4,096 units and five codings. Ordinal uses 2,048 units, three classes and 12 codings. Shared uses 4,096 units, three classes and 20 exchangeable codings. Pinned uses two binary codings for 4,096 units with a declared lowest-level law. All four fits converged with standard errors. Each timer covers one fit, four standard-error evaluations or 20 starts or EM substeps. Comparisons include full posterior vectors, response probabilities, likelihood, convergence, identification and uncertainty.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **13. accumulate latent response histograms in one pass over codings** | | | |
| binary-maximize | 3348 | 1238 | 2.70× |
| ordinal-maximize | 9045 | 1523 | 5.94× |
| shared-maximize | 17562 | 7392 | 2.38× |
| pinned-maximize | 1021 | 1016 | 1.00× |
| **14. normalize latent responsibilities with the saved shifted exponentials** | | | |
| binary-expect | 2779 | 2077 | 1.34× |
| ordinal-expect | 2673 | 2444 | 1.09× |
| shared-expect | 7063 | 6625 | 1.07× |
| pinned-expect | 2707 | 2270 | 1.19× |
| **15. accumulate one triangle of latent score information** | | | |
| binary-errors | 1847 | 931 | 1.98× |
| ordinal-errors | 35425 | 7968 | 4.45× |
| shared-errors | 3452 | 2987 | 1.16× |
| pinned-errors | 244 | 248 | 0.98× |
| **16. cache latent starting probabilities by exact coding totals** | | | |
| binary-start | 1191 | 505 | 2.36× |
| ordinal-start | 947 | 370 | 2.56× |
| shared-start | 2367 | 582 | 4.07× |
| pinned-start | 1052 | 408 | 2.58× |

## Continuous dynamics

The [ODE probe](frontier_ode.rs) times four complete adaptive integrations including retention with a cheap cyclic drift. It uses 8, 128 and 512 variables and 2,049, 513 and 129 requested times respectively. Clamps include a signed zero, a mid-step action and replacement at an exact observation boundary. Reject uses rapid decay to exercise step rejection. The probe compares all times and states as binary64 bytes, derivative call counts and accepted and rejected steps. These cases measure the solver rather than the cost of a dense mechanism.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **17. visit only active sustained clamps during ODE evaluations** | | | |
| free-8 | 4941 | 4819 | 1.03× |
| clamped-8 | 5174 | 5022 | 1.03× |
| reject-8 | 5097 | 4935 | 1.03× |
| free-128 | 12126 | 11549 | 1.05× |
| clamped-128 | 12857 | 11509 | 1.12× |
| reject-128 | 13726 | 12906 | 1.06× |
| free-512 | 11332 | 10698 | 1.06× |
| clamped-512 | 11999 | 10860 | 1.10× |
| reject-512 | 16974 | 16050 | 1.06× |
| **18. stream Dormand–Prince stage coefficients across coordinates** | | | |
| free-8 | 4751 | 4311 | 1.10× |
| clamped-8 | 4986 | 4646 | 1.07× |
| reject-8 | 4982 | 4397 | 1.13× |
| free-128 | 11404 | 6773 | 1.68× |
| clamped-128 | 11648 | 6909 | 1.69× |
| reject-128 | 12856 | 7549 | 1.70× |
| free-512 | 10562 | 6065 | 1.74× |
| clamped-512 | 10986 | 6262 | 1.75× |
| reject-512 | 15925 | 9044 | 1.76× |

## History matching

The [history probe](frontier_history.rs) uses 32,768 treated and 32,768 control rows after history-mean scoring. Scores occupy two, 33 or up to 32,771 levels. Sparse uses large identifiers near usize::MAX. Each timer covers four nearest-control passes or eight conditional standard errors. Checks include all matched identifiers, weights, differences, collapsed counts and standard error bits. This is separate from constructing histories and serial interval estimation.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **19. aggregate compact history donor shares in ascending index order** | | | |
| binary-error | 981 | 944 | 1.04× |
| ties-error | 1546 | 509 | 3.04× |
| distinct-error | 14854 | 1108 | 13.41× |
| sparse-error | 8008 | 8000 | 1.00× |
| **20. build the history index with a stable score-only sort** | | | |
| binary-match | 3611 | 1225 | 2.95× |
| ties-match | 4411 | 2636 | 1.67× |
| distinct-match | 7559 | 6872 | 1.10× |
| sparse-match | 7542 | 6807 | 1.11× |

## General MCMC

The [sampling probe](frontier_sampler.rs) runs complete gradient HMC, multinomial NUTS and three-rung tempered NUTS for a 32-coordinate standard Gaussian and independent eight-coordinate Poisson and logistic targets with Gaussian priors. Two chains use seed 31, one worker, 160 warmup and 256 retained draws each, depth seven or twelve fixed leapfrog steps. The comparison includes every coordinate bit and chain acceptance count. Fixed HMC is an unchanged control. These measurements assess sampler overhead on cheap targets and do not certify mixing. The focused sampler suite passed 16 tests with two manual timing harnesses ignored.

| Workload | Before µs | After µs | Ratio |
| --- | ---: | ---: | ---: |
| **21. defer NUTS proposal copies until a selected endpoint must survive** | | | |
| gaussian-hmc | 2079 | 2093 | 0.99× |
| gaussian-nuts | 5476 | 4940 | 1.11× |
| gaussian-tempered | 14566 | 13276 | 1.10× |
| poisson-hmc | 1034 | 1016 | 1.02× |
| poisson-nuts | 3280 | 2893 | 1.13× |
| poisson-tempered | 8287 | 7442 | 1.11× |
| logistic-hmc | 2373 | 2373 | 1.00× |
| logistic-nuts | 4399 | 4062 | 1.08× |
| logistic-tempered | 13086 | 12137 | 1.08× |
