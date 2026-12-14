# Antecedent performance results

The December 14, 2026 reference run covers [kernels](#kernels), [the compiler](#compiler-and-plan-handling), [public workflows and memory](#public-workflows-and-memory), [scientific units and refuters](#scientific-units), [Bayesian inference](#bayesian-inference), and [capability compositions](#capability-compositions). Earlier measurements extend coverage to samplers, discovery, temporal and panel models, neural learners, transport, and other routes. [Raw reference samples](reference-run-2026-12-14.json) · [Reproduce the measurements](reproduce.md) · [Detailed investigations](investigations.md)

| Measurement level | What is timed | Representative evidence |
| --- | --- | --- |
| Workflow or route | A complete public call or program, with preparation, estimation, output and any downstream steps declared by the fixture | Parquet to validated answer, transport, composition bundle, sequential Bayes, and artifact replay |
| Scientific unit | An identified or declared scientific operation with a specific inference and validation contract | ATE cells, posterior contrasts, dose grids, and individual refuters with work and output checks |
| Algorithm implementation | A particular evaluator, estimator, sampler, or numerical strategy on fixed inputs | Native and portable conditional correlation, posterior evaluators, NUTS variants, and exact versus reweighted prior sensitivity |
| Kernel | One bounded computation with fixture setup outside timing | Gather across working sets, weighted reduction, covariance, standardization, pairwise L1, and contingency accumulation |

## What moves end-to-end performance

| Composition | Measured cost | Optimization implication |
| --- | --- | --- |
| Complete Parquet-to-ATE analysis, 10,000 rows | **792.6 ms** with full refutation, **78.6 ms** with refutation disabled. The native validation timer records **711.5 ms** in the full run. | Start with nonparametric sensitivity. It takes about **596 ms** in the [per-refuter benchmark](#individual-refutations), roughly **85%** of the native preset total on the same input. The public point estimate takes about **0.44 ms**. |
| Prepared Gaussian ATE, 10,000 rows and 400 draws | With 3 columns, the native call takes **0.17 ms** of **3.70 ms** end to end. At 32 columns it takes **7.98 ms** of **13.67 ms**. | Investigate preparation and result construction for narrow calls, and native estimation on wider designs. The native timer puts a ceiling on savings from faster numerical kernels in the narrow fixture. |
| Gaussian HMC ATE, 1,024 rows | The complete cold call takes **46.1 ms** and the native call takes about **31 ms**, publishing **12,000 draws**. | Compare actual draws and diagnostics on every rerun. The 400-draw request would substantially understate this workload's effort. |
| PCMCI discovery | Partial correlation appeared in **98%** of sampled stacks on the 500-row discovery profile. | Shared CI products and reusable standardized columns can affect the complete discovery call. [PCMCI profile](3.2.0-follow-up.md#discovery-response-curves-and-other-public-routes) |
| Panel projection and full public panel fit | The separate unbalanced Sun–Abraham projection-through-Gram fixture fell from **131.692 to 100.290 ms**. The smaller public Sun–Abraham workload moved from **11.530 to 11.434 ms**. | Keep the small public fit and larger projection fixture as independent controls. Profile a whole fit at the larger scale to establish the impact of its faster Gram stage. [Panel evidence](3.2.0-review.md#fixed-effects-and-sensitivity-probes) |
| Graph posterior sampling and diagnostic memory | The wide suite went from **1,154 to 82.8 MiB** peak RSS. Structure MCMC took **11.44 s** on both builds. | Keep a memory baseline even where elapsed time is flat. [Paired sampler results](mcmc-performance.md) |
| Cyclic artifact consumption | The in-process load and recompute takes **1.00 ms**. The same small scenario including a new Python process takes **836 ms**. | Worker startup dominates one-artifact-per-process latency in this fixture. |

The reference host was an Apple M1 Max with 64 GiB RAM on macOS 26.5.2 arm64. The native source was **d40c7fed7df**, built with Rust 1.97.1. Python used CPython 3.12.0 and an optimized development extension. Development runs may carry refusal annotations where the release build requires current assurance evidence. The raw report retains those records. Historical runs specify their own revisions and build settings. Read ranges and stage boundaries before comparing across suites.

## Kernels

Each cell has 30 Criterion samples, a one-second warmup, and a two-second target measurement window. The interval is Criterion's 95% confidence interval for the median. Gather sizes describe the source buffer. Index and output storage add to the footprint. Covariance uses the mask-aware implementation with a fully valid input.

| Workload | Median | 95% interval |
| --- | ---: | ---: |
| Stride-10 gather, 100,000 source values | 8.49 µs | 8.47 µs–8.51 µs |
| Stride-10 gather, 32 KiB source | 167.4 ns | 166.8 ns–168.1 ns |
| Stride-10 gather, 1 MiB source | 11.06 µs | 11.04 µs–11.09 µs |
| Stride-10 gather, 64 MiB source | 1.418 ms | 1.377 ms–1.467 ms |
| Weighted sum, 10,000 values | 9.60 µs | 9.59 µs–9.64 µs |
| Covariance, 10,000 pairs, full validity | 28.83 µs | 28.79 µs–28.94 µs |
| Standardize 10,000 values, including buffer reset | 27.67 µs | 27.63 µs–27.71 µs |
| Pairwise L1, 256 × 256 output | 8.43 µs | 8.36 µs–8.50 µs |
| Contingency reduction, 10,000 rows, 8 × 5 cells | 9.13 µs | 9.12 µs–9.15 µs |
| Partial correlation, 2,000 × 8, 64 queries | 521.83 µs | 520.43 µs–523.82 µs |
| Partial correlation, 10,003 rows, 1 query × 1 conditioner | 146.74 µs | 146.23 µs–147.38 µs |
| Partial correlation, 10,003 rows, 1 query × 3 conditioners | 253.13 µs | 250.09 µs–257.53 µs |
| Partial correlation, 10,003 rows, 64 queries × 3 conditioners | 4.130 ms | 4.122 ms–4.460 ms |
| Partial correlation, 10,003 rows, 64 queries × 6 conditioners | 5.031 ms | 4.955 ms–7.944 ms |
| Shared predictors, 4,000 × 14, 132 queries, native mode | 3.370 ms | 3.365 ms–3.394 ms |
| Shared predictors, 4,000 × 14, 132 queries, portable mode | 3.374 ms | 3.357 ms–3.390 ms |
| Unconditioned correlation, 127 × 256, 16 queries | 14.04 µs | 11.72 µs–16.55 µs |

The 32 KiB and 64 MiB gather cells sustained roughly **2.45 billion** and **591 million** gathered elements per second. The 132-query partial-correlation batch returned similar timing in native and portable modes on this host. The 64-query, six-conditioner cell had a wide interval, so use a longer rerun before judging small changes there.

## Compiler and plan handling

Medians and ranges below are from nine runs per workload. Allocation counts and requested payload bytes describe cumulative traffic. The peak columns track incremental live bytes. Fixtures and verification are outside the timed interval. The allocator probe itself adds accounting work.

| Workload | Median (min–max), ms | Allocation calls | Allocated MiB | Peak live increase MiB |
| --- | ---: | ---: | ---: | ---: |
| Compile a resident linear study, 100,000 × 32 | 4.619 (4.114–5.841) | 528 | 26.89 | 26.81 |
| Prepare 16 deferred AIPW queries | 10.562 (5.468–12.748) | 57,211 | 6.76 | 0.87 |
| Compile CPDAG posterior, 1 draw of one structure | 0.032 (0.030–0.103) | 422 | 0.05 | 0.02 |
| Compile CPDAG posterior, 64 draws of one structure | 0.040 (0.040–0.042) | 422 | 0.05 | 0.02 |
| Compile a static PAG, 256 nodes | 194.616 (143.777–233.762) | 251,718 | 54.55 | 0.10 |
| Decode DAG wire, 4,096 nodes | 0.502 (0.468–15.525) | 8,262 | 1.07 | 0.75 |
| Digest longitudinal history, 20,000 × 8 | 7.449 (7.385–7.601) | 2 | 0.01 | 0.01 |
| Encode compiled study, 512 × 8 | 1.440 (1.408–1.631) | 4,999 | 1.75 | 0.36 |
| Open and replay compiled study, 512 × 8 | 1.283 (1.155–1.525) | 4,562 | 1.87 | 0.32 |
| Compile mixed-graph response, 128 nodes | 0.070 (0.068–0.095) | 1,011 | 0.12 | 0.05 |

The static PAG case takes substantially more time than the resident linear compile, while its transient live peak is smaller. Its allocation count and cumulative bytes show churn that peak alone would miss. The compile-only route study covers static adjustment, temporal, mediation, attribution, graph posterior, graphless and construction. Its recorded candidate estimates span **7.88–44.27 µs** on smaller fixtures with an already-built study. [Compiled-route evidence and expression lowering](compiler-efficiency.md)

## Public workflows and memory

The 10,000-row cases use seven fresh worker processes and one execution thread. Timed operations exclude worker startup and fixture setup. Peak RSS includes both. Artifact save measures encoding and buffered writing. Replay reads the file, checks identity, and executes the sealed program again. Both paths verified the same **179,198-byte** study and claim.

| Workload | Median (min–max), ms | Median peak RSS MiB |
| --- | ---: | ---: |
| Read four projected columns, including nulls | 5.171 (2.563–7.642) | 103.94 |
| Parquet to answer, 199 bootstrap replicates + full refutation | 779.738 (776.778–812.173) | 155.14 |
| Resident table to answer, same inferential work | 775.054 (771.062–778.587) | 154.86 |
| Append 1,000 observations, then mask one row | 11.287 (11.030–12.562) | 123.39 |
| Encode and write a compiled study | 6.088 (5.821–6.458) | 153.95 |
| Read, verify and replay the compiled study | 7.701 (7.508–8.114) | 116.72 |
| Read 100,000 rows with an 8 MiB admission budget | 12.783 (12.409–13.197) | 104.59 |

At 100,000 rows, a **1 MiB** engine budget refused the projected read in one attempt. The engine quoted **7,339,680 bytes** for materialization at 8,192 rows per chunk. An **8 MiB** budget completed all seven attempts. The budget governs native admission. RSS captures the whole worker. The retained refresh reports **720,262 bytes** for spill/reload admission of its frame. Its append and correction are timed separately in the raw samples.

### What changes when validation is included

Same fixture bytes, estimator, seed, thread budget, and **199 completed bootstrap replicates**. Each input path ran four passes in full / none / none / full order with four fresh workers per pass. The point estimate (**2.00121879**) and bootstrap standard error (**0.00916678**) agreed in every run. Full validation performed **14 refutations**. Each stage column is the median of that stage's samples.

| Input | Refutation | Complete call, median (min–max), ms | Native estimate, ms | Native uncertainty, ms | Native validation, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Parquet | full | 792.607 (783.652–795.568) | 0.439 | 14.251 | 711.455 |
| Parquet | none | 78.639 (77.143–80.582) | 0.418 | 14.033 | 0.007 |
| Owned table | full | 795.008 (781.404–1,605.939) | 0.439 | 14.177 | 718.320 |
| Owned table | none | 119.424 (89.220–218.318) | 0.500 | 16.090 | 0.007 |

The owned-table pass had substantial wall-clock drift, including two full calls above 1.4 seconds. The Parquet comparison reproduced the order-of-magnitude difference across both passes. Use the separately timed projected read to study data decode. Differences between complete Parquet and resident calls cannot be attributed entirely to decoding.

## Scientific units

The [registered matrix recipes](../../assurance/support/generated/matrix_recipes.toml) key a scientific unit by query, graph class, structure source, inference and validation. A unit can admit several algorithms. For example, ridge DML and OLS share a frequentist ATE unit with validation disabled. Logit Laplace and Gaussian HMC share a Bayesian unit. The dataset, dimensions, chosen estimator or backend, and actual work make those benchmark rows distinct. The unit IDs below were read from the executed results on the reference build.

| Measured fixture | Scientific unit ID | Algorithm and effort | Native route median |
| --- | --- | --- | ---: |
| Linear ATE with full refutation | matrix:AverageEffect/Dag/explicit/Frequentist/full | OLS, 199 bootstrap replicates, 14 refutations | 726.813 ms |
| Linear ATE with refutation off | matrix:AverageEffect/Dag/explicit/Frequentist/none | Same OLS fit and 199 replicates | 14.527 ms |
| Gaussian posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | Native Gaussian g-computation, 400 draws | 0.172 ms prepared (3 columns), 7.981 ms (32 columns) |
| Logit posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | Laplace, 400 draws | 4.453 ms prepared |
| Gaussian HMC posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | HMC, 12,000 published draws | 30.085 ms prepared |
| Cross-fit ATE | matrix:AverageEffect/Dag/explicit/Frequentist/none | Ridge DML, four folds | 0.295 ms prepared |

### Individual refutations

The native benchmark runs each of the 14 built-in full-suite validators on the same binary-treatment OLS input as the Parquet-to-ATE fixture. It reuses estimator and propensity workspaces in preset order and checks every report against the complete preset, including exact bits of the refuted estimate and statistic. The OLS fit and its 199-replicate bootstrap happen before timing. The 2,500- and 5,000-row inputs are prefixes of the 10,000-row input. Each cell has seven samples. The preset total is independently timed, alternating its order relative to the per-validator pass.

| Report | Replicates recorded at 10,000 rows | Median at 2,500, ms | Median at 5,000, ms | Median (min–max) at 10,000, ms |
| --- | ---: | ---: | ---: | ---: |
| Full preset, timed separately | 14 checks | 62.237 | 202.012 | 698.588 (697.942–701.724) |
| sensitivity.nonparametric | 7 | 36.932 | 151.342 | 595.656 (595.048–596.564) |
| bootstrap.ci_coverage | 200 | 8.647 | 17.504 | 35.448 (35.104–36.274) |
| random.common_cause | 20 | 3.592 | 7.311 | 15.104 (14.947–15.328) |
| data.subset | 20 | 3.114 | 6.165 | 12.496 (12.419–12.680) |
| dummy.outcome | 20 | 2.932 | 6.056 | 12.460 (12.352–12.652) |
| unobserved.common_cause | 20 | 2.600 | 5.372 | 10.528 (10.414–10.629) |
| placebo.treatment | 20 | 2.386 | 4.712 | 9.426 (9.385–9.484) |
| overlap.rule | 0 | 0.373 | 0.770 | 1.629 (1.615–1.641) |
| sensitivity.riesz | 8 | 0.381 | 0.753 | 1.525 (1.506–1.543) |
| overlap.assessment | 1 | 0.334 | 0.676 | 1.377 (1.355–1.383) |
| adjustment.drop_covariate | 1 | 0.259 | 0.528 | 1.068 (1.045–1.114) |
| sensitivity.linear | 7 | 0.268 | 0.535 | 1.062 (1.054–1.074) |
| sensitivity.partial_linear | 7 | 0.239 | 0.474 | 0.942 (0.935–0.983) |
| sensitivity.evalue | 0 | 0.064 | 0.120 | 0.249 (0.234–0.255) |

The exact nonparametric leave-one-out smoother is the main cost for this full suite. At 10,000 rows it takes **595.7 ms** of a separately measured **698.6 ms** native preset. Its time nearly quadruples at each doubling from 2,500 to 10,000 rows, while the bootstrap check roughly doubles. That makes the exact smoother the first place to profile or improve for this suite. The bootstrap check is a distant second at **35.4 ms**. E-value, linear and partial-linear sensitivity, and overlap checks together offer far less leverage on this complete ATE fixture. These measurements isolate the built-in checks after fitting; the public analysis additionally pays for data handling, uncertainty and result publication. [Smoother and exact-versus-neighborhood implementation](../../crates/antecedent-validate/src/sensitivity.rs)

## Bayesian inference

The current public runs record completed draws and effect uncertainty alongside elapsed time. First-answer calls include public preparation. Prepared calls reuse an existing handle and still execute inference. Native wall time covers the timed native route. Public wall time also includes work outside that timer, such as data binding, interface work and result construction.

| Fit | Rows × columns | Completed draws | First answer median (range), ms | Prepared median (range), ms | Prepared native median, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 10,000 × 3 | 400 | 19.646 (6.585–30.136) | 3.704 (3.006–7.495) | 0.172 |
| Gaussian | 10,000 × 32 | 400 | 25.207 (24.319–25.961) | 13.674 (13.511–14.693) | 7.981 |
| Logit Laplace | 1,024 × 3 | 400 | 8.749 (8.497–8.993) | 7.260 (6.876–7.349) | 4.453 |
| Gaussian HMC | 1,024 × 3 | 12,000 | 46.110 (45.100–48.547) | 59.763 (44.204–83.318) | 30.085 |

The Gaussian export fingerprint agreed between first and prepared answers at each width. For the HMC fixture the estimated effect was **1.99952** and the reported 95% interval was **[1.96086, 2.03812]**. Its prepared wall-time range is wide. The logit effect was **0.28906** against fixture truth **0.28297**. Both public calls report **78,840 bytes** of native execution-memory accounting. Worker peak RSS and retained sampler state have different measurement scopes.

### Samplers, diagnostics, publication and posterior evaluation

These paired historical measurements use their own fixtures and builds.

| Workload | Paired result | Scientific or resource check |
| --- | --- | --- |
| Logistic HMC, terminal likelihood over 3,000 rows | 125.89 → 55.08 µs | Same ordered likelihood bits in all 12 pairs |
| Logistic HMC, complete 16,000-draw fit | 19.79 → 18.26 s | Matched draws, MAP and diagnostics. Complete-fit ranges overlap |
| Continuous diagnostics, 4 chains × 256 draws × 2 parameters | 0.914 → 0.474 ms | Continuous and binary diagnostic records matched |
| Binary edge diagnostics, 4 chains × 4,096 draws × 32 variables | 115.322 → 53.151 ms | Same diagnostics bit for bit |
| Plain / tempered NUTS, 8 coefficients | 695.5 → 645.5 ms / 523.6 → 522.0 ms | Same draws and acceptances. Plain sampler reproduced pathological divergences and alerts. Pass medians overlap |
| Graph Structure MCMC, sum of 3 fits | 11.44 → 11.44 s | Same graph fingerprints and convergence checks |
| Graph Order MCMC, sum of 3 fits | 38.36 → 34.29 s | Complete fit and diagnostic time, same graph fingerprints |
| Wide graph suite, 3 concurrent fixtures | 1,154 → 82.8 MiB peak process RSS | Structure and Order samplers |
| Exact order counting, 40 cache misses | 2.088 → 0.0252 ms | Same 24 digests, including empty and connected graphs |
| Observed-data Gibbs, right censoring, 9 / 256 rows | 39.49 → 32.58 ms / 260.86 → 263.73 ms | Full responses and posteriors matched |
| PAG MCMC, 5 variables | 390.01 → 294.95 ms | All posterior fingerprints matched |
| Interventional MCMC, 4,096 draws, binary / continuous pilot | 129.52 → 39.79 ms / 122.34 → 114.14 ms | Same draws, acceptance, bandwidth and next RNG value |
| Posterior packing and publication, 4 × 1,024 draws × 128 coefficients | 39.96–40.79 → 39.46–40.11 ms | Publication check timed separately from leapfrog. Same draws, schema, diagnostics and refusal |
| Nonlinear posterior g-computation, 100,003 rows × 32 columns × 128 draws | 329.46–375.61 → 269.95–314.71 ms | Same 384 contrast draws across fixtures. Range spans the two final paired point estimates |
| Conjugate prior sensitivity, 21 grid points, 20,000 rows, 200 draws | 17.013 ms for exact refits. 0.838 ms for explicitly requested draw reweighting | All 20 perturbations reused draws in the approximate route. The exact refutation route retains refits |

[Sampler comparisons, raw timings and fingerprints](mcmc-performance.md) · [Binary trace diagnostics and prior sensitivity](3.2.0-review.md) · [Publication and posterior evaluator](cpu-cache-bandwidth.md)

The prepared cyclic and panel suite retained these sampler diagnostics and complete replay identities. The panel experiment used deliberately loose diagnostic thresholds for its small timing fixtures. The 96-row cyclic runs missed the production R-hat cutoff.

| Prepared fit | Reference → candidate median, ms | R-hat | Bulk ESS | Tail ESS | Fixture gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Cyclic legacy likelihood, 96 rows | 152.37 → 140.59 | 1.0382 | 145.8 | 224.4 | Failed |
| Cyclic expression likelihood, 96 rows | 416.21 → 335.28 | 1.0135 | 235.1 | 191.6 | Failed |
| Cyclic expression likelihood, 600 rows | 2,596.38 → 2,066.54 | 1.0030 | 290.4 | 226.3 | Passed |
| Independent panel | 60.08 → 55.55 | 1.0891 | 89.8 | 49.1 | Passed |
| Spatial panel | 306.17 → 304.33 | 1.0864 | 26.4 | 20.4 | Passed |

All corresponding serialized posteriors matched. The paired sampler profile identifies sparse LU as a major cost on cyclic likelihoods, and repeated power and response computations on these small panels. The spatial marginal appeared in just **1%** of sampled stacks on the six-group fixture. A later suite found effectively flat whole-fit times while binary diagnostic kernels improved substantially. In these cases panel mechanism work and actual posterior draws provide more leverage than the diagnostic microbenchmark. [Prepared sampler results and draw fingerprints](sampler-compilation.md) · [Bayesian and panel profiles](3.2.0-follow-up.md#bayesian-computation-and-diagnostics) · [Later replay](3.2.0-review.md#prepared-bayesian-sampling)

## Capability compositions

The capability probes include 24 measured cells across 13 cases. Wall times are medians of seven samples after a warmup. Cold cells include preparation, prepared cells start with the declared or fitted object, and the cyclic refresh fits again. Bayesian cells are included in [Bayesian inference](#bayesian-inference).

| Public workload | Fixture | Cold or complete, ms | Prepared or other stage, ms |
| --- | --- | ---: | --- |
| Four-fold ridge DML | 1,024 × 3 | 4.448 | 2.940 prepared |
| Nonlinear dose response | 1,024 rows × 33 dose points | 1.472 | — |
| Joint intervention and shared-world counterfactual | 6 variables × 16 units × 3 worlds | 1.168 | 0.897 prepared |
| Nonlinear cyclic fit and query | 16 training observations, 2 variables | 1.740 | 0.103 prepared, 1.554 refresh |
| Cyclic identification | 3-variable graph | 0.222 | 0.109 prepared |
| Cyclic oracle discovery | 3-variable graph, sigma oracle | 0.299 | 0.171 prepared |
| ODE trajectory | 2 variables × 33 times | 0.286 | 0.136 prepared |
| OU stationary law | 6 variables, 36 covariance entries | 0.271 | 0.119 prepared |
| Polynomial constraint solve | Cubic, 3 resolved roots | 0.216 | 0.106 prepared |
| Cyclic artifact consumption | 5,477 bytes, 3 worlds | 0.999 | — |
| Fresh-process cyclic artifact consumption | Same artifact and worlds | 836.186 | — |

A prepared cyclic query takes about **0.10 ms** on the tiny fit fixture. Refreshing its observations and fitting again takes **1.55 ms**. The 96- and 600-row posterior sampler cases above cover more substantial solver work. The native DML prepared timer records roughly **0.30 ms** of the **2.94 ms** public median, so optimizing that native portion alone has limited leverage on the small fixture.

### Complete public examples

These are whole Python processes running the named example and its checks, including imports and fixture generation. The import-only control gives the startup scale. Each row has five successful repetitions. Example fixtures vary considerably in size and scientific work.

| Example | Whole-process median (min–max), ms | Median peak RSS MiB |
| --- | ---: | ---: |
| Import Antecedent | 815.190 (795.091–836.024) | 93.48 |
| [discover then estimate](../../examples/python/discover_then_estimate.py) | 911.393 (875.861–1,383.475) | 152.75 |
| [transport exact](../../examples/python/transport_exact.py) | 1,249.555 (1,224.547–1,328.291) | 113.02 |
| [transport statistical](../../examples/python/transport_statistical.py) | 1,519.624 (880.522–1,623.778) | 112.39 |
| [shared exogenous counterfactual](../../examples/python/shared_exogenous_counterfactual.py) | 828.043 (821.342–839.488) | 103.52 |
| [root cause attribution](../../examples/python/root_cause_attribution.py) | 1,333.568 (1,294.714–1,473.342) | 162.92 |
| [experiment designs](../../examples/python/experiment_designs.py) | 1,013.231 (1,007.796–1,031.847) | 157.91 |
| [rank designs evsi](../../examples/python/rank_designs_evsi.py) | 823.621 (815.420–837.531) | 136.00 |
| [decide under uncertainty](../../examples/python/decide_under_uncertainty.py) | 926.605 (908.955–955.196) | 160.56 |
| [network interference](../../examples/python/network_interference.py) | 919.846 (905.297–983.172) | 149.31 |
| [regime value](../../examples/python/regime_value.py) | 875.990 (854.102–940.196) | 142.88 |
| [survival rmst](../../examples/python/survival_rmst.py) | 875.141 (848.624–930.076) | 118.83 |
| [missing outcome sensitivity](../../examples/python/missing_outcome_sensitivity.py) | 1,185.909 (966.665–1,518.642) | 102.05 |
| [quasi difference in differences](../../examples/python/quasi_difference_in_differences.py) | 1,172.277 (1,042.942–1,398.268) | 144.58 |
| [temporal response curve](../../examples/python/temporal_response_curve.py) | 1,565.346 (1,163.152–1,670.656) | 157.73 |
| [policy value evaluation](../../examples/python/policy_value_evaluation.py) | 848.849 (837.879–852.359) | 143.31 |
| [provider transport](../../examples/python/provider_transport.py) | 835.238 (820.674–840.802) | 98.64 |
| [composition bundle](../../examples/python/composition_bundle.py) | 820.510 (815.030–835.506) | 136.94 |
| [recalc cell resume](../../examples/python/recalc_cell_resume.py) | 789.835 (776.143–816.554) | 108.78 |
| [composed uncertainty](../../examples/python/composed_uncertainty.py) | 780.670 (771.315–792.409) | 99.69 |
| [notebook to system](../../examples/python/notebook_to_system.py) | 1,678.558 (1,662.516–1,864.461) | 161.73 |
| [sequential bayes](../../examples/python/sequential_bayes.py) | 829.242 (827.727–923.192) | 152.02 |

### Results by capability family

These records extend the single-host reference. Experimental accuracy and support checks retain the qualifications in their own reports. Targets that list only a smoke or regression budget have no published timing baseline.

| Family | Additional measured evidence and scope |
| --- | --- |
| Graph operations, identification and structure discovery | Sparse 128-node ADMG identification **2.63–2.71 → 1.41–1.53 ms** across two paired estimates. PCMCI, NOTEARS, graph-posterior and CI workloads include effort and scientific fingerprints. [Identification and PCMCI](cpu-cache-bandwidth.md) · [Discovery comparisons](3.2.0-review.md#discovery-and-diagnostics) · [Tiered NOTEARS profile](3.2.0-follow-up.md#notears-with-an-acyclic-edge-mask) |
| Static estimation, learners and matching | Grouped forest, 20,000 rows and eight adjustment columns, **678.66 → 629.20 ms**, with exact paired results and separate bias/coverage evidence. CPU neural cross-fit **137.4 → 136.7 ms** on 4,000 rows despite larger host prediction gains. [Forest evidence](grouped-causal-forest.md) · [Neural, fixed effects and public fits](3.2.0-review.md) · [Matching correctness and reuse coverage](../../benches/baselines/matching.md) |
| Temporal, mediation, panel and quasi-experimental | Sustained Bayesian window, 800 rows and 512 draws, **187.6 µs historical mean**. Bayesian mediation, 800 rows and 512 draws, **178.4 µs historical mean**. Public staggered imputation and Sun–Abraham cases include measured full fits and payload replay. [Temporal baseline](../../benches/baselines/temporal_response.md) · [Mediation baseline](../../benches/baselines/regime_mediation.md) · [Panel results](3.2.0-review.md#public-python-workflows) |
| Dose response, interference and randomized designs | Historical 4,000-row five-point Kennedy curve **210 ms mean**, **216 ms** with a simultaneous band. Cluster interference with 10,000 rows and 2,000 draws **167 ms mean**. [Response and interference baselines](../../benches/baselines/response_interference.md) |
| Interventions, counterfactuals, policies, and propagation | Full retention for two worlds × 1 million units **5.74–6.86 ms** across updated passes, with 96 MB of compared output. Terminal rollout at 32 states × 256 transitions **33.17 → 5.93 ms**, avoiding **4,342,272 bytes** of intermediate moments. [Counterfactual memory](cpu-cache-bandwidth.md#counterfactual-parent-columns) · [Rollout and Gaussian mechanism results](3.2.0-review.md#other-exact-performance-probes) · [Policy sampling contract](../../benches/baselines/policy_sampling.md) |
| Transport, provider composition and reuse | Six-node, 64-cell exact evaluation **158 µs historical mean**, empirical plug-in with 19 bootstrap replicates **157 µs historical mean**. Current examples cover statistical and exact transport and provider handoff. [Transport workload and scope](../../benches/baselines/transport.md) |
| Model validation, sensitivity and missing outcomes | Full Bayesian refutation **5.693 ms** on the historical specialist public fit. The wide OVB fit, 20,000 rows and 32 adjustments, **724.12 → 491.16 ms** with exact outputs. Current complete refutation and missing-outcome runs cover different validation workloads. [Sensitivity and public refutation](3.2.0-review.md#fixed-effects-and-sensitivity-probes) |
| Attribution, design, decision and incremental state | Current public example coverage includes root-cause attribution, EVSI ranking, decisions under uncertainty, and retained refresh. The crate-local Shapley and design-state controls also record latency budgets for their distinct operations. [Shapley controls](../../benches/baselines/shapley.md) · [Design and state controls](../../benches/baselines/design_state.md) |
| Data handling, interchange and memory | Historical 200,003 × 32 nullable IPC materialization **139.56–140.02 ms** on the updated build, with **124,559,477 bytes** peak tracked allocation. Current Parquet projection, capacity and compiled-study replay above record worker RSS and different input/output boundaries. [Nullable-table and IPC investigation](cpu-cache-bandwidth.md#nullable-table-preparation) |

The [benchmark target inventory](../../scripts/bench_targets.py), [hot-path registry](../../benches/baselines/baselines.toml), and [capability records](../../assurance/support/capability_records.toml) describe different scopes. This report covers representative workload families. Capacity and regression thresholds require workload- and hardware-specific baselines. The current reference run is CPU arm64. See the [historical neural results](3.2.0-review.md#other-exact-performance-probes) for the separate Metal/WGPU fixtures.
