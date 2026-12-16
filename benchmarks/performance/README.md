# Antecedent performance results

The Antecedent 3.2.0 benchmark reference records latency, process memory, and allocation activity for complete workflows, scientific procedures, compiler stages, algorithms, and kernels. The reports give input sizes, measured stages, timings and ranges, and scientific output checks. The [coverage audit](coverage.md) records which parts of each capability have published measurements.

The [comparative benchmarks](../comparative/report.md) compare fresh and prepared Python and Rust execution with external libraries across 14 workloads. The [methodology](../comparative/README.md) explains the timing boundaries and how to reproduce the run.

The [workflow benchmarks](workflow_hotspots.md) cover temporal mediation kernel bias, forecast draws and reconciliation, and linear adjustment diagnostics. They separate study preparation, retained estimates and estimates on another table.

The [conformal prediction benchmark](conformal.md) measured warm fixed Gaussian split calls at 65.89× faster for 1,000 rows and 103.57× for 10,000 rows. First calls at each size improved 9.95× and 12.39×. General artifact-producing calibration improved 8.22× for repeated laws and 4.09× for varied means under one declaration. The focused Rust probe excludes dispatch and publication.

The [pivoted QR benchmark](qr_factor.md) separates matrix preparation, pivoting and complete solves. At 128 rows, one- and two-column pivot batches improved 1.24× and 1.14×. The 1,024 × 2 row-scaled solve improved 1.57×. Bootstrap refits with preweighted inputs were roughly flat.

The [bootstrap solver benchmark](bootstrap_solver.md) isolates the weighted QR solve and checks its effect on Gaussian refits. Across 31 alternating pairs, complete solves ran 1.09–1.26× faster and unpenalized refits ran 1.09–1.21× faster. All 1,721 solver outputs and refusals matched the baseline.

The [assurance workload benchmarks](assurance_cost.md) use historical calibration costs to prioritize bounded probes. All 144 timed cases matched bit for bit. Single-row topological replay ran 6.86–8.11× faster and exact factor calls ran 1.58–2.80× faster in the longer repeat. Complete unpenalized bootstrap refits stayed close to baseline.

The [follow-up benchmarks](gaps.md) measure ten optimizations across the seven earlier reference suites. All 30 paired cases matched bit for bit. First-hop classification ran 3.86–50.06× faster and longitudinal g-formula summaries ran 2.17–2.62× faster.

The [focused workload campaign](frontier.md) covers 21 optimizations with 104 bit-identical paired cases and seven additional reference suites. Complete DAG-to-CPDAG conversions ran 3.08–29.78× faster, latent-class fits 1.16–3.81× faster and full NUTS and tempered chains 1.10–1.13× faster.

The [ordered reductions benchmark](ordered-reductions.md) measures 13 optimizations across partial correlation, sequential monitoring and sensitivity smoothing. All 64 paired cases matched bit for bit. Three-look stagewise inference fell from 118.7 to 81.4 ms with one-sided O’Brien–Fleming spending.

The [ordered kernel sweep](kernel-sweep.md) covers 24 optimization commits, 16 full Bayesian fit configurations, hardware throughput controls and reproducible bitwise parity checks.

The [non-Bayesian kernel sweep](resampling.md) covers 12 optimization commits and 36 paired release cases. At 1,024 subjects, delayed-entry survival bands ran in about 4 ms and conditional bands with refitted censoring on the longer grid ran in about 7.5 ms. The report includes full-output bit comparisons and a separate permutation probe.

The [network, matching and response sweep](network-matching.md) covers 12 further optimizations with paired module probes. Cluster exposure probabilities took about 2 ms per level on the 10,000-unit fixture. One-dimensional self-distance searches took 0.12–0.15 ms for 4,096 rows. The report separates repeated neighborhood patterns from irregular networks and checks complete numerical outputs.

| Reference suite | Published cells | Measurement scope |
| --- | ---: | --- |
| [Capability benchmarks](capability-gap-results.md) | 112 | Eleven audited capability families with public route stages, native operation timings, and allocation measurements |
| [Native scaling sweeps](native-scaling-results.md) | 1,907 | Thirteen operations across input sizes, shapes, sparsity, layout, and workspace policy, with timings and native allocator counts |
| [Route-stage results](route-stage-results.md) | 69 | Transport, decisions, predictive assessment, and Hawkes, including dedicated native Hawkes allocation runs |
| [Survival and competing risks](survival-results.md) | 39 | Native risk sets and resampling linked to prepared, full-call and artifact timings on matched inputs |
| [Workflow examples](tutorial-results.md) | 105 | 9 example programs and their observed operations, with process RSS and traced Python-visible heap |
| [Native routes and algorithms](native-results.md) | 85 | Compile, execute, and estimate across capabilities on checked fixtures |
| [Criterion kernel reference](#kernels) | 17 | Stable kernel controls and confidence intervals |
| [Public capability cells](#capability-compositions) | 24 | Estimation, discovery, causal models, and artifacts |
| [Complete example processes](#complete-public-examples) | 21 | Startup-inclusive application latency and peak RSS |

[Raw tip reference samples](reference-run-ddc24cabb2.json) · [Reproduce the measurements](reproduce.md) · [Detailed investigations](investigations.md)

| Measurement level | What is timed | Representative evidence |
| --- | --- | --- |
| Workflow or route | A complete public call or program, with preparation, estimation, output and any downstream steps declared by the fixture | Parquet to validated answer, transport, composition bundle, sequential Bayes, and artifact replay |
| Scientific unit | An identified or declared scientific operation with a specific inference and validation contract | ATE cells, posterior contrasts, dose grids, and individual refuters with work and output checks |
| Algorithm implementation | A particular evaluator, estimator, sampler, or numerical strategy on fixed inputs | Native and portable conditional correlation, posterior evaluators, NUTS variants, and exact versus reweighted prior sensitivity |
| Kernel | One bounded computation with fixture setup outside timing | Gather across working sets, weighted reduction, covariance, standardization, pairwise L1, and contingency accumulation |

## Results by capability

| Capability | Measurements |
| --- | --- |
| Bayesian inference and posterior operations | [Compile, fit, sample, diagnose, and evaluate](#bayesian-inference) |
| Validation and sensitivity | [Complete estimates and individual refuters](#individual-refutations) |
| Transport | [Identify, prepare, evaluate, bootstrap, encode, and replay](route-stage-results.md#transport) |
| Decisions and design | [Experimental update and study ranking](tutorial-results.md#experiment-to-next-study) · [Bind, evaluate, compile, execute, and replay a decision](route-stage-results.md#decisions) · [Native EVSI and inverse decisions](native-results.md#algorithm-and-scientific-unit-timings) · [Reliability](capability-gap-results.md#decision-reliability) · [Adaptive monitoring](capability-gap-results.md#adaptive-monitoring) |
| Predictive assessment | [Gaussian forecasts and replay](route-stage-results.md#predictive-assessment) · [Rolling binary forecasts, ensemble scores and dependence](capability-gap-results.md#predictive-laws) |
| Event processes | [Hawkes likelihood, fit, simulation, and a decision across paired worlds](route-stage-results.md#hawkes-event-processes) |
| Discovery, identification, and causal estimators | [Graph staleness and repair](tutorial-results.md#when-assumptions-change) · [Native algorithm and scientific-unit results](native-results.md#algorithm-and-scientific-unit-timings) · [Additional capability results](#results-by-capability-family) |
| Response derivatives | [Slope, curvature, conditional effects, Jacobians, directional derivatives and elasticities](capability-gap-results.md#response-derivatives) |
| Quasi-experimental and longitudinal estimators | [Fuzzy RD, regression kink, synthetic control and binary IV](capability-gap-results.md#quasi-experimental-methods) · [IPW, g-formula, sequential DR and refitting](capability-gap-results.md#longitudinal-regimes) |
| Recoverability and measurement error | [Front-door ID](capability-gap-results.md#front-door-identification) · [Exact and sampled recovery](capability-gap-results.md#observation-recovery) · [Exposure and detection correction](capability-gap-results.md#measurement-error) |
| Data, artifacts, and retained state | [Parquet, resident inputs, state updates, artifact I/O, and memory](#public-workflows-and-memory) |
| Survival and competing risks | [Risk sets, confidence intervals, simultaneous bands and artifact handling](survival-results.md) |
| Policy and intervention programs | [Programmable policies](tutorial-results.md#programmable-policies) · [Joint program fit and replay](tutorial-results.md#joint-interventions) · [Bayesian panel to new experiment](tutorial-results.md#beyond-marketing-mix) |
| Compiler and kernels | [Native scaling sweeps](native-scaling-results.md) · [Lowering and plan handling](#compiler-and-plan-handling) · [Kernel timings](#kernels) · [Allocator counts](native-results.md#allocation-measurements) |

## Measured latency and memory across workloads

| Workload | Observed measurements | Detailed results |
| --- | --- | --- |
| Randomized survival, 512 subjects per arm | The complete RMST point route takes **2.23 ms**. Prepared estimation with a 399-draw simultaneous band takes **16.04 ms**. The isolated native band requests **19.87 MB** cumulatively. | [Survival stages and allocations](survival-results.md) |
| Binary IV bounds, 20,000 rows | The full Rust route takes **1.33 ms** for point bounds, **58.0 ms** with 200 row-bootstrap replicates, and **143.5 ms** with 400 Bayesian endpoint draws. | [IV results](capability-gap-results.md#binary-instrumental-variable-bounds) |
| Two-period longitudinal IPW, 800 subjects | The full route takes **12.17 ms**. Separate preparation takes **7.36 ms** on the updated 3.2.0 build. | [Longitudinal results](capability-gap-results.md#longitudinal-regimes) |
| Bayesian joint panel, four groups × 72 observed periods | The complete native fit takes **7.21 s** with 1,000 warmup iterations and 1,500 requested draws per chain across four chains. | [Panel fit, likelihood and score](tutorial-results.md#beyond-marketing-mix) |
| Rank the next study after an experiment | Public ranking takes **1.27 ms**. A warm retained report takes **0.580 ms** of thread CPU. The first report in a fresh interpreter after fitting takes **35.11 ms**. | [Retained experiment workflow](tutorial-results.md#experiment-to-next-study) |
| Reassess a causal graph after assumptions change | The April staleness check takes **27.79 ms**. Graph stability takes **56.41 ms** for the 200 April replicates. | [Graph-repair workflow](tutorial-results.md#when-assumptions-change) |
| Observational analysis with missing outcomes | The imputed alternative takes **1.61 s**, while the weighted complete-case estimate takes **124.01 ms**. | [Observational workflow](tutorial-results.md#observational-study) |
| Complete Parquet-to-ATE analysis, 10,000 rows | The full Rust route with 199 bootstrap replicates and 14 refutations takes **564.8 ms** and requests **291.1 MB** cumulatively. On the preceding build it took **749.8 ms** and requested **1,090.9 MB**. Peak additional live heap is **2.85 MB** in both runs. | [Full routes and smoother kernels](#individual-refutations) |
| Prepared Gaussian ATE, 10,000 rows and 400 draws | With 3 columns, the native timer records **0.15 ms** and the complete prepared call takes **2.85 ms**. With 32 columns, the corresponding medians are **8.15 ms** and **14.34 ms**. | [Bayesian inference](#bayesian-inference) |
| Gaussian HMC ATE, 1,024 rows | The complete cold call takes **49.3 ms**. The prepared native timer records **32.85 ms**. The draw floor raises the request from 400 to 3,000 draws per chain, and the fit publishes **12,000 draws**. | [Bayesian inference](#bayesian-inference) |
| PCMCI discovery | The 2,000-row, 24-variable native search runs **6,624 CI tests** and retains **144 links** in **761.1 ms** of thread CPU. The same series shape is measured through the public Python route. | [PCMCI timings and allocations](cpu-cache-bandwidth.md#pcmci-cross-batch-reuse) |
| Panel projection and full public panel fit | The unbalanced Sun–Abraham projection-through-Gram fixture fell from **131.692 to 100.290 ms**. On a separate, smaller fixture, public fit time fell from **11.530 to 11.434 ms**. | [Panel evidence](3.2.0-review.md#fixed-effects-and-sensitivity-probes) |
| Compilation in two 256-row routes | Static adjustment takes **43 µs** to compile and **222 µs** for a study run. Mechanism-refit attribution takes **16 µs** to compile and **2.21 ms** for a study run. Each entry point is timed independently. | [Same-fixture route timing](native-results.md#compiler-and-execution-on-identical-route-fixtures) |
| Partial-correlation workspace, 64 queries × 3 conditioners | A warm workspace cuts requested bytes from **722,920 to 562,600** and allocation calls from **15 to 8**. The pre-sized gather and weighted-sum controls each allocate **zero bytes**. | [Kernel allocation results](native-results.md#allocation-measurements) |
| Native propensity bootstrap, 800 rows | The 51-fit call makes **3,386 allocations** and requests **4.21 MB** cumulatively, with **118 KB** peak additional live heap. | [Allocation and work counters](native-results.md#allocation-measurements) |
| Graph posterior sampling and diagnostic memory | The wide suite went from **1,154 to 82.8 MiB** peak RSS. Structure MCMC took **11.44 s** on both builds. | [Paired sampler results](mcmc-performance.md) |
| Cyclic artifact consumption | The in-process load and recompute takes **1.18 ms**. The same small scenario including a new Python process takes **877 ms**. | [Artifact reuse](#capability-compositions) · [Complete process measurements](#complete-public-examples) |
| Sampled observation recovery, 2,000 rows | The complete native route takes **218.0 ms** with 2,000 whole-row BCa replicates. | [Recovery timings and allocations](capability-gap-results.md#observation-recovery) |
| Hawkes paired worlds, 1,024 paths | The complete native route from event history to decision takes **10.46 ms** with declared Hawkes parameters and paired coarse and refined SDE grids. | [Hawkes timings and allocations](route-stage-results.md#hawkes-event-processes) |

The reference host was an Apple M1 Max with 64 GiB RAM on macOS 26.5.2 arm64. The original reference used source **ddc24cabb2** and Rust 1.97.1. The updated refutation and binary IV measurements use **a14483ea52**. Each paired comparison identifies its baseline. Python used CPython 3.12.0 and a release-optimized development extension with LTO disabled. The kernel Criterion suite uses the Cargo bench profile with ThinLTO. Development runs may carry refusal annotations where the release build requires current assurance evidence. The raw report retains those records. Historical runs specify their own revisions and build settings. Each suite reports its timing boundaries and observed ranges.

The combined 3.2.0 build at `7c70d4c0be` reproduced the scientific fingerprints of all 30 refutation, binary IV, panel, longitudinal, recovery and Hawkes fixtures. The additional checks reproduced 283 binary IV laws, four panel likelihood and score families, and the Hawkes state-dependent derivative and cancellation cases. The rerun records elapsed time and allocator or Python heap windows. Concurrent release compilation affected its wall times. [Combined build samples](combined-3.2.0-samples-7c70d4c0be.json)

## Kernels

Each cell has 30 Criterion samples, a one-second warmup, and a two-second target measurement window. The interval is Criterion's 95% confidence interval for the median. Gather sizes describe the source buffer. Index and output storage add to the footprint. Covariance uses the mask-aware implementation with a fully valid input.

| Workload | Median | 95% interval |
| --- | ---: | ---: |
| Stride-10 gather, 100,000 source values | 8.77 µs | 8.76 µs–8.81 µs |
| Stride-10 gather, 32 KiB source | 167.5 ns | 166.9 ns–167.9 ns |
| Stride-10 gather, 1 MiB source | 11.38 µs | 11.36 µs–11.41 µs |
| Stride-10 gather, 64 MiB source | 1.391 ms | 1.378 ms–1.403 ms |
| Weighted sum, 10,000 values | 9.68 µs | 9.67 µs–9.71 µs |
| Covariance, 10,000 pairs, full validity | 29.07 µs | 29.03 µs–29.14 µs |
| Standardize 10,000 values, including buffer reset | 31.28 µs | 31.20 µs–31.37 µs |
| Pairwise L1, 256 × 256 output | 8.53 µs | 8.50 µs–8.57 µs |
| Contingency reduction, 10,000 rows, 8 × 5 cells | 9.24 µs | 9.22 µs–9.26 µs |
| Partial correlation, 2,000 × 8, 64 queries | 539.33 µs | 537.99 µs–540.66 µs |
| Partial correlation, 10,003 rows, 1 query × 1 conditioner | 146.51 µs | 146.19 µs–147.10 µs |
| Partial correlation, 10,003 rows, 1 query × 3 conditioners | 249.56 µs | 249.14 µs–250.16 µs |
| Partial correlation, 10,003 rows, 64 queries × 3 conditioners | 4.053 ms | 4.051 ms–4.058 ms |
| Partial correlation, 10,003 rows, 64 queries × 6 conditioners | 4.887 ms | 4.882 ms–4.896 ms |
| Shared predictors, 4,000 × 14, 132 queries, native mode | 3.406 ms | 3.400 ms–3.411 ms |
| Shared predictors, 4,000 × 14, 132 queries, portable mode | 3.420 ms | 3.415 ms–3.430 ms |
| Unconditioned correlation, 127 × 256, 16 queries | 9.10 µs | 9.10 µs–9.13 µs |

The 32 KiB and 64 MiB gather cells sustained roughly **2.45 billion** and **603 million** gathered elements per second. The 132-query partial-correlation batch returned similar timing in native and portable modes on this host. The 64-query, six-conditioner cell had a wide interval.

## Compiler and plan handling

Medians and ranges below are from nine runs per workload. Allocation counts and requested payload bytes describe cumulative traffic. The peak columns track incremental live bytes. Fixtures and verification are outside the timed interval. The allocator probe itself adds accounting work.

| Workload | Median (min–max), ms | Allocation calls | Allocated MiB | Peak live increase MiB |
| --- | ---: | ---: | ---: | ---: |
| Compile a resident linear study, 100,000 × 32 | 4.244 (3.854–4.675) | 528 | 26.89 | 26.81 |
| Prepare 16 deferred AIPW queries | 5.448 (5.157–5.898) | 57,211 | 6.76 | 0.87 |
| Compile CPDAG posterior, 1 draw of one structure | 0.029 (0.029–0.037) | 422 | 0.05 | 0.02 |
| Compile CPDAG posterior, 64 draws of one structure | 0.039 (0.039–0.042) | 422 | 0.05 | 0.02 |
| Compile a static PAG, 256 nodes | 91.966 (91.083–92.901) | 251,718 | 54.55 | 0.10 |
| Decode DAG wire, 4,096 nodes | 0.441 (0.437–0.552) | 8,262 | 1.07 | 0.75 |
| Digest longitudinal history, 20,000 × 8 | 7.276 (7.144–7.567) | 2 | 0.01 | 0.01 |
| Encode compiled study, 512 × 8 | 1.548 (1.392–1.826) | 4,999 | 1.75 | 0.36 |
| Open and replay compiled study, 512 × 8 | 1.308 (1.148–1.702) | 4,562 | 1.87 | 0.32 |
| Compile mixed-graph response, 128 nodes | 0.070 (0.069–0.079) | 1,011 | 0.12 | 0.05 |

Static PAG compilation records **54.55 MiB** of cumulative allocation and **0.10 MiB** of additional live memory at peak. Resident linear compilation records **26.89 MiB** and **26.81 MiB** on those two measures. The compile-only route study covers static adjustment, temporal, mediation, attribution, graph posterior, graphless and construction. Its recorded candidate estimates span **7.88–44.27 µs** on smaller fixtures with an already-built study. [Compiled-route evidence and expression lowering](compiler-efficiency.md)

## Public workflows and memory

The original public-workflow reference at `ddc24cabb2` uses seven fresh worker processes and one execution thread for the 10,000-row cases. Timed operations exclude worker startup and fixture setup. Peak RSS includes both. Artifact save measures encoding and buffered writing. Replay reads the file, checks identity, and executes the sealed program again. Both paths verified the same **179,198-byte** study and claim.

| Workload | Median (min–max), ms | Median peak RSS MiB |
| --- | ---: | ---: |
| Read four projected columns, including nulls | 2.388 (2.251–5.073) | 102.28 |
| Parquet to answer, 199 bootstrap replicates + full refutation | 811.445 (809.494–1,613.456) | 160.80 |
| Resident table to answer, same inferential work | 818.961 (809.359–1,630.083) | 159.02 |
| Append 1,000 observations, then mask one row | 11.364 (11.236–11.945) | 126.95 |
| Encode and write a compiled study | 6.334 (5.971–7.597) | 157.67 |
| Read, verify and replay the compiled study | 7.864 (7.738–8.246) | 118.33 |
| Read 100,000 rows with an 8 MiB admission budget | 12.688 (12.228–13.705) | 107.34 |

At 100,000 rows, a **1 MiB** engine budget refused the projected read in one attempt. The engine quoted **7,339,680 bytes** for materialization at 8,192 rows per chunk. An **8 MiB** budget completed all seven attempts. The budget governs native admission. RSS captures the whole worker. The retained refresh reports **720,262 bytes** for spill/reload admission of its frame. Its append and correction are timed separately in the raw samples.

### What changes when validation is included

This Python comparison uses source `ddc24cabb2`. Both validation settings use the same fixture bytes, estimator, seed, thread budget, and **199 completed bootstrap replicates**. The updated 3.2.0 Rust route timings are in [Individual refutations](#individual-refutations). Each input path ran four passes in full / none / none / full order with four fresh workers per pass. The point estimate (**2.00121879**) and bootstrap standard error (**0.00916678**) agreed in every run. Full validation performed **14 refutations**. Each stage column is the median of that stage's samples.

| Input | Refutation | Complete call, median (min–max), ms | Native estimate, ms | Native uncertainty, ms | Native validation, ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Parquet | full | 1,220.730 (811.226–1,642.162) | 0.446 | 14.307 | 1,141.864 |
| Parquet | none | 78.890 (77.386–79.970) | 0.450 | 14.401 | 0.008 |
| Owned table | full | 812.736 (806.754–1,620.676) | 0.437 | 14.363 | 735.658 |
| Owned table | none | 75.792 (74.968–77.247) | 0.449 | 14.343 | 0.006 |

An additional full-suite check alternated Parquet / owned table / owned table / Parquet, two fresh workers per pass. The median complete calls took **1,218.7 ms** and **1,624.0 ms**, with **1,139.8 ms** and **1,548.0 ms** in native validation. The effect, bootstrap standard error and refutation count agreed in all eight runs. The faster input reversed between the two experiments, and most of the gap in each was in validation. The projected read measures decoding separately. Both complete-call measurements include validation and inference.

## Scientific units

The [registered matrix recipes](../../assurance/support/generated/matrix_recipes.toml) key a scientific unit by query, graph class, structure source, inference and validation. A unit can admit several algorithms. For example, ridge DML and OLS share a frequentist ATE unit with validation disabled. Logit Laplace and Gaussian HMC share a Bayesian unit. The dataset, dimensions, chosen estimator or backend, and actual work make those benchmark rows distinct. The unit IDs and timings below were read from the executed results on `ddc24cabb2`.

| Measured fixture | Scientific unit ID | Algorithm and effort | Native route median |
| --- | --- | --- | ---: |
| Linear ATE with full refutation | matrix:AverageEffect/Dag/explicit/Frequentist/full | OLS, 199 bootstrap replicates, 14 refutations | 1,156.742 ms |
| Linear ATE with refutation off | matrix:AverageEffect/Dag/explicit/Frequentist/none | Same OLS fit and 199 replicates | 14.914 ms |
| Gaussian posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | Native Gaussian g-computation, 400 draws | 0.149 ms prepared (3 columns), 8.154 ms prepared (32 columns) |
| Logit posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | Laplace, 400 draws | 4.918 ms prepared |
| Gaussian HMC posterior ATE | matrix:AverageEffect/Dag/explicit/Bayesian/none | HMC, 12,000 published draws | 32.850 ms prepared |
| Cross-fit ATE | matrix:AverageEffect/Dag/explicit/Frequentist/none | Ridge DML, four folds | 0.322 ms prepared |

### Individual refutations

The paired 10,000-row measurements cover the exact leave-one-out smoother and the full public Rust ATE routes with 199 bootstrap replicates and all 14 refutations. The Parquet route includes opening the file and materializing the three projected columns. The kernel measures predictions for both targets at bandwidth 0.3.

The paired runs compare `662e8c865c` with `a14483ea52` on an Apple M1 Max using release-optimized Rust 1.97.1 development libraries with LTO disabled. Each operation has eight timings and eight separate allocator observations per build. Measurements ran on one execution thread in before / updated / updated / before order.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Allocation calls, before → updated | Cumulative allocated bytes, before → updated | Peak additional live bytes, before → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact smoother, one covariate | 573.007 (570.638–584.476) | 439.493 (434.737–441.746) | 10,004 → 6 | 800,320,048 → 480,048 | 320,000 → 320,048 |
| Exact smoother, three covariates | 636.209 (632.256–646.782) | 611.851 (610.556–613.565) | 10,004 → 5 | 800,320,048 → 400,048 | 320,000 → 320,000 |
| Full ATE and refutation, resident table | 749.740 (746.975–758.700) | 565.951 (562.473–580.194) | 29,940 → 19,942 | 1,088,481,381 → 288,641,381 | 2,603,055 → 2,603,055 |
| Full ATE and refutation, Parquet | 749.756 (746.359–754.045) | 564.798 (561.136–575.505) | 30,949 → 20,951 | 1,090,896,346 → 291,056,346 | 2,852,247 → 2,852,247 |

Prediction bits matched in 216 differential configurations. The paired full routes produced matching point estimates, intervals, and all 14 refutation reports. [Raw paired timings, allocation observations, and scientific fingerprints](refuter-iv-samples-a14483ea52.json)

#### Per-validator breakdown on the earlier reference build

The `ddc24cabb2` native benchmark runs each of the 14 built-in full-suite validators on the same binary-treatment OLS input as the Parquet-to-ATE fixture. It reuses estimator and propensity workspaces in preset order and checks every report against the complete preset, including exact bits of the refuted estimate and statistic. The OLS fit and its 199-replicate bootstrap happen before timing. The 2,500- and 5,000-row inputs are prefixes of the 10,000-row input. Each cell has seven samples. The preset total is independently timed, alternating its order relative to the per-validator pass.

| Report | Replicates recorded at 10,000 rows | Median at 2,500, ms | Median at 5,000, ms | Median (min–max) at 10,000, ms |
| --- | ---: | ---: | ---: | ---: |
| Full preset, timed separately | 14 checks | 65.803 | 213.803 | 736.362 (734.384–737.941) |
| sensitivity.nonparametric | 7 | 39.112 | 159.816 | 628.083 (625.848–629.296) |
| bootstrap.ci_coverage | 200 | 9.230 | 18.643 | 38.254 (37.998–38.562) |
| random.common_cause | 20 | 3.768 | 7.626 | 15.379 (15.154–15.940) |
| dummy.outcome | 20 | 2.784 | 6.093 | 12.854 (12.279–13.233) |
| data.subset | 20 | 3.242 | 6.515 | 12.726 (12.505–13.068) |
| unobserved.common_cause | 20 | 2.655 | 5.521 | 10.811 (10.688–11.070) |
| placebo.treatment | 20 | 2.502 | 4.824 | 9.797 (9.573–10.145) |
| overlap.rule | 0 | 0.444 | 0.959 | 1.860 (1.847–1.951) |
| sensitivity.riesz | 8 | 0.406 | 0.810 | 1.608 (1.604–1.637) |
| overlap.assessment | 1 | 0.397 | 0.754 | 1.484 (1.446–1.539) |
| sensitivity.linear | 7 | 0.292 | 0.571 | 1.132 (1.038–1.203) |
| adjustment.drop_covariate | 1 | 0.256 | 0.569 | 1.094 (1.028–1.161) |
| sensitivity.partial_linear | 7 | 0.240 | 0.494 | 0.989 (0.953–1.164) |
| sensitivity.evalue | 0 | 0.066 | 0.134 | 0.254 (0.244–0.326) |

The exact nonparametric leave-one-out smoother has the highest median of the 14 checks. At 10,000 rows its median is **628.1 ms**, and the separately measured native preset has a median of **736.4 ms**. Its time nearly quadruples at each doubling from 2,500 to 10,000 rows, while the bootstrap check roughly doubles. The bootstrap check is the next longest at **38.3 ms**. Each E-value, linear sensitivity, partial-linear sensitivity, and overlap check takes less than **2 ms**. These measurements cover the built-in checks after fitting. The public analysis also includes data handling, uncertainty and result publication. [Smoother and exact-versus-neighborhood implementation](../../crates/antecedent-validate/src/sensitivity.rs)

## Bayesian inference

The current public runs record completed draws and effect uncertainty alongside elapsed time. First-answer calls include public preparation. Prepared calls reuse an existing handle and still execute inference. Native wall time covers the timed native route. Public wall time also includes work outside that timer, such as data binding, interface work and result construction.

| Fit | Rows × columns | Completed draws | First answer median (range), ms | Prepared median (range), ms | Prepared native median, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 10,000 × 3 | 400 | 6.588 (5.960–7.168) | 2.847 (2.465–4.224) | 0.149 |
| Gaussian | 10,000 × 32 | 400 | 25.858 (25.069–26.409) | 14.344 (13.701–15.336) | 8.154 |
| Logit Laplace | 1,024 × 3 | 400 | 9.965 (9.312–10.800) | 7.648 (7.568–8.019) | 4.918 |
| Gaussian HMC | 1,024 × 3 | 12,000 | 49.279 (48.222–49.900) | 47.613 (47.087–63.998) | 32.850 |

The Gaussian export fingerprint agreed between first and prepared answers at each width. For the HMC fixture the estimated effect was **1.99952** and the reported 95% interval was **[1.96086, 2.03812]**. Its prepared wall-time range is wide. The logit effect was **0.28906** against fixture truth **0.28297**. Reported native memory is **78,840 bytes** for HMC and **78,840 bytes** for Laplace. Worker peak RSS and retained sampler state have different measurement scopes.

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

All corresponding serialized posteriors matched. The paired sampler profile identifies sparse LU as a major cost on cyclic likelihoods, and repeated power and response computations on these small panels. The spatial marginal appeared in just **1%** of sampled stacks on the six-group fixture. A later suite found effectively flat whole-fit times while binary diagnostic kernels improved substantially. [Prepared sampler results and draw fingerprints](sampler-compilation.md) · [Bayesian and panel profiles](3.2.0-follow-up.md#bayesian-computation-and-diagnostics) · [Later replay](3.2.0-review.md#prepared-bayesian-sampling)

## Capability compositions

The capability probes include 24 measured cells across 13 cases. Wall times are medians of seven samples after a warmup. Cold cells include preparation, prepared cells start with the declared or fitted object, and the cyclic refresh fits again. Bayesian cells are included in [Bayesian inference](#bayesian-inference).

| Public workload | Fixture | Cold or complete, ms | Prepared or other stage, ms |
| --- | --- | ---: | --- |
| Four-fold ridge DML | 1,024 × 3 | 4.903 | 3.097 prepared |
| Nonlinear dose response | 1,024 rows × 33 dose points | 1.532 | — |
| Joint intervention and shared-world counterfactual | 6 variables × 16 units × 3 worlds | 1.280 | 0.956 prepared |
| Nonlinear cyclic fit and query | 16 training observations, 2 variables | 1.661 | 0.105 prepared, 1.659 refresh |
| Cyclic identification | 3-variable graph | 0.234 | 0.120 prepared |
| Cyclic oracle discovery | 3-variable graph, sigma oracle | 0.277 | 0.147 prepared |
| ODE trajectory | 2 variables × 33 times | 0.330 | 0.196 prepared |
| OU stationary law | 6 variables, 36 covariance entries | 0.291 | 0.148 prepared |
| Polynomial constraint solve | Cubic, 3 resolved roots | 0.373 | 0.105 prepared |
| Cyclic artifact consumption | 5,477 bytes, 3 worlds | 1.183 | — |
| Fresh-process cyclic artifact consumption | Same artifact and worlds | 877.128 | — |

A prepared cyclic query takes about **0.10 ms** on the tiny fit fixture. Refreshing its observations and fitting again takes **1.66 ms**. The posterior sampler cases above use 96 and 600 rows. Prepared DML has a native median of roughly **0.32 ms** and a public median of **3.10 ms** on the measured fixture.

### Complete public examples

These are whole Python processes running the named example and its checks, including imports and fixture generation. The import-only control gives the startup scale. Each row has five successful repetitions. Example fixtures vary considerably in size and scientific work.

| Example | Whole-process median (min–max), ms | Median peak RSS MiB |
| --- | ---: | ---: |
| Import Antecedent | 802.221 (799.497–808.120) | 95.72 |
| [composed uncertainty](../../examples/python/composed_uncertainty.py) | 813.879 (805.325–835.035) | 100.77 |
| [composition bundle](../../examples/python/composition_bundle.py) | 884.841 (878.858–908.530) | 141.86 |
| [decide under uncertainty](../../examples/python/decide_under_uncertainty.py) | 929.049 (917.141–951.217) | 164.42 |
| [discover then estimate](../../examples/python/discover_then_estimate.py) | 882.511 (871.451–1,035.310) | 154.58 |
| [experiment designs](../../examples/python/experiment_designs.py) | 1,010.016 (1,008.171–1,022.602) | 158.48 |
| [missing outcome sensitivity](../../examples/python/missing_outcome_sensitivity.py) | 846.830 (842.229–1,063.830) | 100.75 |
| [network interference](../../examples/python/network_interference.py) | 920.828 (908.642–932.729) | 150.77 |
| [notebook to system](../../examples/python/notebook_to_system.py) | 1,794.506 (1,778.584–1,798.849) | 169.47 |
| [policy value evaluation](../../examples/python/policy_value_evaluation.py) | 860.046 (854.696–870.782) | 144.92 |
| [provider transport](../../examples/python/provider_transport.py) | 843.171 (838.757–853.154) | 102.47 |
| [quasi difference in differences](../../examples/python/quasi_difference_in_differences.py) | 861.274 (854.815–868.063) | 144.34 |
| [rank designs evsi](../../examples/python/rank_designs_evsi.py) | 819.894 (817.416–825.820) | 135.67 |
| [recalc cell resume](../../examples/python/recalc_cell_resume.py) | 837.090 (834.292–845.909) | 110.89 |
| [regime value](../../examples/python/regime_value.py) | 869.534 (850.426–882.292) | 143.03 |
| [root cause attribution](../../examples/python/root_cause_attribution.py) | 1,313.652 (1,305.784–1,335.882) | 167.06 |
| [sequential bayes](../../examples/python/sequential_bayes.py) | 885.731 (879.099–887.966) | 155.53 |
| [shared exogenous counterfactual](../../examples/python/shared_exogenous_counterfactual.py) | 804.102 (795.608–823.108) | 100.42 |
| [survival rmst](../../examples/python/survival_rmst.py) | 834.354 (829.234–836.716) | 119.56 |
| [temporal response curve](../../examples/python/temporal_response_curve.py) | 878.752 (874.423–888.201) | 154.25 |
| [transport exact](../../examples/python/transport_exact.py) | 839.460 (837.070–843.016) | 114.20 |
| [transport statistical](../../examples/python/transport_statistical.py) | 836.284 (830.114–843.927) | 110.39 |

### Results by capability family

These records extend the single-host reference. Experimental accuracy and support checks retain the qualifications in their own reports. Targets that list only a smoke or regression budget have no published timing baseline.

| Family | Additional measured evidence and scope |
| --- | --- |
| Graph operations, identification and structure discovery | Sparse 128-node ADMG identification **2.63–2.71 → 1.41–1.53 ms** across two paired estimates. PCMCI, NOTEARS, graph-posterior and CI workloads include effort and scientific fingerprints. [Identification and PCMCI](cpu-cache-bandwidth.md) · [Discovery comparisons](3.2.0-review.md#discovery-and-diagnostics) · [Tiered NOTEARS profile](3.2.0-follow-up.md#notears-with-an-acyclic-edge-mask) |
| Static estimation, learners and matching | Grouped forest, 20,000 rows and eight adjustment columns, **678.66 → 629.20 ms**, with exact paired results and separate bias/coverage evidence. CPU neural cross-fit **137.4 → 136.7 ms** on 4,000 rows despite larger host prediction gains. [Forest evidence](grouped-causal-forest.md) · [Neural, fixed effects and public fits](3.2.0-review.md) · [Matching correctness and reuse coverage](../../benches/baselines/matching.md) |
| Temporal, mediation, panel and quasi-experimental | Sustained Bayesian window, 800 rows and 512 draws, **187.6 µs historical mean**. Bayesian mediation, 800 rows and 512 draws, **178.4 µs historical mean**. Public staggered imputation and Sun–Abraham cases include measured full fits and payload replay. [Temporal baseline](../../benches/baselines/temporal_response.md) · [Mediation baseline](../../benches/baselines/regime_mediation.md) · [Panel results](3.2.0-review.md#public-python-workflows) |
| Dose response, interference and randomized designs | Historical 4,000-row five-point Kennedy curve **210 ms mean**, **216 ms** with a simultaneous band. Cluster interference with 10,000 rows and 2,000 draws **167 ms mean**. [Response and interference baselines](../../benches/baselines/response_interference.md) |
| Interventions, counterfactuals, policies, and propagation | Full retention for two worlds × 1 million units **5.74–6.86 ms** across updated passes, with 96 MB of compared output. Terminal rollout at 32 states × 256 transitions **33.17 → 5.93 ms**, avoiding **4,342,272 bytes** of intermediate moments. [Counterfactual memory](cpu-cache-bandwidth.md#counterfactual-parent-columns) · [Rollout and Gaussian mechanism results](3.2.0-review.md#other-exact-performance-probes) · [Policy sampling contract](../../benches/baselines/policy_sampling.md) |
| Transport, provider composition and reuse | Current two-source exact transport and typed empirical transport have preparation, execution, uncertainty and artifact measurements. Provider handoff has a complete example and native allocation measurements. [Transport stages](route-stage-results.md#transport) · [Provider composition allocations](native-results.md#allocations-across-preparation-estimation-interoperability-and-replay) |
| Model validation, sensitivity and missing outcomes | Full Bayesian refutation **5.693 ms** on the historical specialist public fit. The wide OVB fit, 20,000 rows and 32 adjustments, **724.12 → 491.16 ms** with exact outputs. Current complete refutation and missing-outcome runs cover different validation workloads. [Sensitivity and public refutation](3.2.0-review.md#fixed-effects-and-sensitivity-probes) |
| Attribution and incremental state | The native results cover Shapley and incremental append, snapshot, and portability. The complete examples include root-cause attribution and retained refresh. [Native algorithms](native-results.md#algorithm-and-scientific-unit-timings) · [Workflow memory](#public-workflows-and-memory) |
| Decisions and experimental design | Read paired-draw criteria, compile a two-dose decision, and measure replay. Native baselines cover exact and simulation-based EVSI and a 48-action inverse decision. [Decision stages](route-stage-results.md#decisions) |
| Predictive assessment | Held-out Gaussian evaluation reports scoring, uncertainty and diagnostics together. It has separate standalone CRPS, artifact encoding, and verification cells. [Predictive assessment stages](route-stage-results.md#predictive-assessment) |
| Hawkes and event-driven decisions | Native and public stage results cover likelihood, forecast preparation, fitting and simulation. The complete route includes forecasts, two paired worlds and a decision contract. [Hawkes stages](route-stage-results.md#hawkes-event-processes) |
| Data handling, interchange and memory | Historical 200,003 × 32 nullable IPC materialization **139.56–140.02 ms** on the updated build, with **124,559,477 bytes** peak tracked allocation. Current Parquet projection, capacity and compiled-study replay above record worker RSS and different input/output boundaries. [Nullable-table and IPC investigation](cpu-cache-bandwidth.md#nullable-table-preparation) |

The [benchmark target inventory](../../scripts/bench_targets.py), [hot-path registry](../../benches/baselines/baselines.toml), and [capability records](../../assurance/support/capability_records.toml) describe different scopes. This report covers representative workload families. Capacity and regression thresholds require workload- and hardware-specific baselines. The current reference run is CPU arm64. See the [historical neural results](3.2.0-review.md#other-exact-performance-probes) for the separate Metal/WGPU fixtures.
