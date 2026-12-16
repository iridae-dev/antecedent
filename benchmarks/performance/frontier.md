# Focused workload coverage

Starting revision 9228addf62. Coverage gaps motivated the fixtures. Measurements are wall microseconds on arm64 macOS, rustc 1.97.1, optimized with thin LTO. Each row gives medians of seven alternating pairs against the immediately preceding implementation. Timings overlap and should not be multiplied. Every stage also compares the whole probe output against its initial reference. No full workspace build.

Twenty-one optimization commits cover seven areas. All 104 paired workloads matched their baseline outputs across seven alternating pairs. Seven further areas have [reference measurements](#reference-measurements-in-seven-other-areas) from cached libraries. The [full comparison](#full-paired-measurements) includes unchanged controls and regressions.

| Workload | Baseline | Optimized | Ratio |
| --- | ---: | ---: | ---: |
| Two-layer DAG to essential graph | 147.79 ms | 4.96 ms | 29.78× |
| Ordinal latent-class fit | 13.50 ms | 3.54 ms | 3.81× |
| Four clamped 512-variable trajectories | 11.99 ms | 6.35 ms | 1.89× |
| Poisson NUTS | 3.20 ms | 2.82 ms | 1.13× |
| Two eight-type Hawkes fits | 181.92 ms | 177.23 ms | 1.03× |

Large improvements depend on workload shape. The 17-type common-rate likelihood improved 11.86× while the same size with mixed rates was essentially unchanged. The two-type standalone gradient took 1,269 µs versus 1,192 µs. Mixed R2 took 281 µs versus 255 µs even though conversion improved on every DAG fixture. Fixed HMC and multivariate energy scores were close to flat. A combined ODE proposal and error update slowed larger trajectories and was discarded.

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

## Reference measurements in seven other areas

These [reference workloads](frontier_references.py) time complete groups of existing test functions, including fixture construction, oracle calculations, assertions and any logging. Each result is the median of three batches divided by repetitions. Compilation and process startup are excluded. Compare only like-for-like suites. For example, the path-specific sweep enumerates small DAGs while conditional transport also enumerates SCM truth. Neither time estimates the latency of a single query.

| Reference suite | Checks | Repetitions per batch | µs per suite |
| --- | ---: | ---: | ---: |
| path_specific_enumeration | 3 | 1 | 1915144.92 |
| admg_conditional_transport_scm | 9 | 1 | 3775157.54 |
| temporal_conditional_effect_reference | 4 | 100 | 978.17 |
| longitudinal_regime_reference | 1 | 50 | 236.47 |
| temporal_fixed_population_reference | 9 | 10 | 1417.73 |
| preference_set_learning | 3 | 1 | 2876.67 |
| anomaly_arrow_reference | 5 | 20 | 249.49 |

All 34 reference checks passed. They cover path-specific identification, conditional transport, temporal conditional effects, longitudinal regime values, temporal counterfactuals, preference learning and anomaly attribution. These runs linked existing release libraries from the local cache. They establish coverage only. They are excluded from the optimization count and the before/after bit comparisons. Library suffixes for the measured routes were identify 45a886127804c93b, estimate 51a62fec81fa3f27, stats 968eb06a1e5a62bc, counterfactual 17208731df6c4bb1, design 4ca1f24424638f28 and attribution 5072697a1e3bc5c1.

### Scope still open

These fixtures sample each area. They leave gaps such as LPCMCI and multi-context searches, evidence repair, large PAG and transport catalogs, learned provider adaptation, temporal graph uncertainty, long dynamic-policy TMLE, nested counterfactuals, SDE paths, marked Hawkes updates, nowcasting, multi-study trade-offs, larger mechanism fits and specialized IV. No timing here establishes a hardware ceiling or an unmeasured user workflow speedup.

## Reproduction and verification

Run from the repository root with compatible release rlibs for core, kernels and stats in target/release and compiled graph and thiserror dependencies in target/release/deps. The reference suites also need the corresponding workspace release dependencies. The [builder](frontier.py) reads numerical code directly from each revision, using the same probe and dependencies on both sides. It extracts individual functions where the containing module otherwise requires a workspace build. The graph probe uses the compiled graph library and the source orientation rules. The sampling probe uses the source sampler and admission logic. The model probe retains work and memory admission with stand-in error types. The success-path measurements do not check every admission, cancellation or error route.

```sh
python3 benchmarks/performance/compare_frontier.py 9228addf62 1847c9eef6
python3 benchmarks/performance/frontier_references.py
work=$(mktemp -d)
for family in events graph predict latent ode history sampler
do
    python3 benchmarks/performance/frontier.py "$family" 1847c9eef6 "$work/check" --test && "$work/check" --test-threads=1
done
```

The [comparison driver](compare_frontier.py) accepts optional family names after the revisions. The [pair runner](pair_resampling.py) rejects empty or unequal output on every repetition. Probes compare binary64 bits directly or use round-trip representations of finite floats including signed zeros. They also compare discrete outcomes such as acceptance counts and graph edge marks. Timed loops emit their final result. The focused suites passed 43 tests, including the small-graph enumeration, sampler diagnostics, a tiny compensator increment, a periodic fit that must hit the iteration limit, stable score ties, maximum coding total, clamp replacement and donor-order checks. Two optional sampler timing tests were ignored.

## Full paired measurements

These tables compare the starting revision with 1847c9eef6 across all seven families. The stage tables above isolate each change. Timings reflect this computer under shared load. Gains near one and differences of a few microseconds are particularly sensitive to noise.

### Event processes

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| likelihood-common-2 | 459 | 179 | 2.56× |
| likelihood-mixed-2 | 438 | 287 | 1.53× |
| offspring-mixed-2 | 1111 | 214 | 5.19× |
| information-mixed-2 | 2415 | 712 | 3.39× |
| gradient-mixed-2 | 1192 | 1269 | 0.94× |
| fit-mixed-2 | 403 | 216 | 1.87× |
| likelihood-common-8 | 3383 | 440 | 7.69× |
| likelihood-mixed-8 | 3369 | 3203 | 1.05× |
| offspring-mixed-8 | 2693 | 1362 | 1.98× |
| information-mixed-8 | 6909 | 1624 | 4.25× |
| gradient-mixed-8 | 2408 | 2067 | 1.16× |
| fit-mixed-8 | 181924 | 177230 | 1.03× |
| likelihood-common-17 | 14036 | 1183 | 11.86× |
| likelihood-mixed-17 | 13980 | 13911 | 1.00× |
| offspring-mixed-17 | 8403 | 5492 | 1.53× |
| information-mixed-17 | 21903 | 5400 | 4.06× |
| gradient-mixed-17 | 2817 | 2648 | 1.06× |

### Orientation and conversion

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| mixed-meek.r1 | 638 | 646 | 0.99× |
| mixed-meek.r2 | 255 | 281 | 0.91× |
| mixed-meek.r3 | 118 | 84 | 1.40× |
| mixed-meek.r4 | 812 | 534 | 1.52× |
| mixed-essential | 1635 | 222 | 7.36× |
| directed-meek.r1 | 83 | 29 | 2.86× |
| directed-meek.r2 | 1023 | 32 | 31.97× |
| directed-meek.r3 | 4 | 4 | 1.00× |
| directed-meek.r4 | 4 | 4 | 1.00× |
| directed-essential | 15080 | 861 | 17.51× |
| band-meek.r1 | 4 | 4 | 1.00× |
| band-meek.r2 | 4 | 4 | 1.00× |
| band-meek.r3 | 1395 | 149 | 9.36× |
| band-meek.r4 | 4987 | 146 | 34.16× |
| band-essential | 13021 | 797 | 16.34× |
| sparse-meek.r1 | 7 | 6 | 1.17× |
| sparse-meek.r2 | 6 | 7 | 0.86× |
| sparse-meek.r3 | 142 | 88 | 1.61× |
| sparse-meek.r4 | 593 | 89 | 6.66× |
| sparse-essential | 1641 | 533 | 3.08× |
| sink-meek.r1 | 466 | 62 | 7.52× |
| sink-meek.r2 | 466 | 50 | 9.32× |
| sink-meek.r3 | 16 | 16 | 1.00× |
| sink-meek.r4 | 17 | 16 | 1.06× |
| sink-essential | 147791 | 4963 | 29.78× |
| clique-meek.r1 | 2 | 2 | 1.00× |
| clique-meek.r2 | 3 | 2 | 1.50× |
| clique-meek.r3 | 2265 | 147 | 15.41× |
| clique-meek.r4 | 9063 | 147 | 61.65× |
| clique-essential | 23075 | 1009 | 22.87× |

### Predictive scores

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| random-atoms | 8797 | 8905 | 0.99× |
| random-empirical | 8491 | 6014 | 1.41× |
| ordered-atoms | 2571 | 994 | 2.59× |
| ordered-empirical | 3165 | 1048 | 3.02× |
| fair | 4058 | 2036 | 1.99× |
| energy-1 | 1822 | 1830 | 1.00× |
| energy-2 | 2075 | 2061 | 1.01× |
| energy-3 | 2388 | 2399 | 1.00× |
| energy-4 | 2748 | 2766 | 0.99× |
| energy-8 | 2703 | 2723 | 0.99× |
| energy-16 | 5047 | 5034 | 1.00× |

### Latent-class models

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| binary-start | 1167 | 490 | 2.38× |
| binary-maximize | 3513 | 1166 | 3.01× |
| binary-expect | 2706 | 2015 | 1.34× |
| binary-errors | 1763 | 905 | 1.95× |
| binary-fit | 4523 | 2363 | 1.91× |
| ordinal-start | 921 | 357 | 2.58× |
| ordinal-maximize | 9251 | 1481 | 6.25× |
| ordinal-expect | 2638 | 2428 | 1.09× |
| ordinal-errors | 34647 | 7622 | 4.55× |
| ordinal-fit | 13495 | 3539 | 3.81× |
| shared-start | 2275 | 559 | 4.07× |
| shared-maximize | 17144 | 7416 | 2.31× |
| shared-expect | 6909 | 6447 | 1.07× |
| shared-errors | 3333 | 2903 | 1.15× |
| shared-fit | 9521 | 5717 | 1.67× |
| pinned-start | 1032 | 396 | 2.61× |
| pinned-maximize | 985 | 987 | 1.00× |
| pinned-expect | 2659 | 2221 | 1.20× |
| pinned-errors | 236 | 238 | 0.99× |
| pinned-fit | 6434 | 5570 | 1.16× |

### ODE trajectories

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| free-8 | 5019 | 4295 | 1.17× |
| clamped-8 | 5377 | 4595 | 1.17× |
| reject-8 | 5130 | 4373 | 1.17× |
| free-128 | 12110 | 6821 | 1.78× |
| clamped-128 | 12799 | 6949 | 1.84× |
| reject-128 | 13567 | 7509 | 1.81× |
| free-512 | 11400 | 6096 | 1.87× |
| clamped-512 | 11991 | 6345 | 1.89× |
| reject-512 | 16927 | 9055 | 1.87× |

### Matched histories

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| binary-match | 3564 | 1193 | 2.99× |
| binary-error | 982 | 928 | 1.06× |
| ties-match | 4299 | 2449 | 1.76× |
| ties-error | 1542 | 513 | 3.01× |
| distinct-match | 7394 | 6818 | 1.08× |
| distinct-error | 14739 | 1025 | 14.38× |
| sparse-match | 7402 | 6698 | 1.11× |
| sparse-error | 7932 | 7841 | 1.01× |

### Sampling

| Workload | Baseline µs | Optimized µs | Ratio |
| --- | ---: | ---: | ---: |
| gaussian-hmc | 2048 | 2051 | 1.00× |
| gaussian-nuts | 5353 | 4845 | 1.10× |
| gaussian-tempered | 14217 | 12806 | 1.11× |
| poisson-hmc | 1035 | 1002 | 1.03× |
| poisson-nuts | 3202 | 2824 | 1.13× |
| poisson-tempered | 8097 | 7260 | 1.12× |
| logistic-hmc | 2356 | 2328 | 1.01× |
| logistic-nuts | 4309 | 3933 | 1.10× |
| logistic-tempered | 12862 | 11697 | 1.10× |
