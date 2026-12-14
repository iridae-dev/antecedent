# Capability benchmarks on Antecedent 3.2.0

This report records **77 public stages and 35 native operations** across 11 capability families. The measurements cover complete workflows, scientific procedures, and individual algorithms and kernels on checked fixtures.

[Public raw samples and result checks](capability-gap-samples-ddc24cabb2.json) · [Native raw timing and allocation samples](capability-gap-native-ddc24cabb2.csv) · [Coverage audit](coverage.md) · [Reproduce these workloads](reproduce.md#audit-driven-capability-benchmarks)

## Selected workflow and native measurements

| Workload | Observed measurements |
| --- | --- |
| Binary IV bounds | The full Rust route takes **1.33 ms** for point bounds, **58.0 ms** with 200 row-bootstrap replicates, and **143.5 ms** with 400 Bayesian endpoint draws. The warm sharp-bound solve takes **0.148 ms**. |
| Longitudinal IPW | The full two-period route takes **12.17 ms**. The separate preparation call takes **7.36 ms**. The earlier isolated cumulative-weight kernel takes **7.78 µs**. |
| Fuzzy discontinuity | The checked full route takes **4.11 ms** and the robust-bias-corrected native fit takes **24.8 µs**. |
| Observation recovery | The complete native sampled BCa route takes **218.0 ms** for 2,000 rows and 2,000 whole-row replicates. The paired results include separate timings for exact factor evaluation and for BCa on a verified derivation. |
| Adaptive monitoring | The complete three-look route takes **1.76 ms**, boundary integration takes **1.02 ms**, and exporting the monitored result takes **5.71 ms**. |
| Decision reliability | Complete ranking with reliability takes **10.5 ms**. Native ranking takes **34.5 µs** and reliability assessment takes **926 µs**. |

## Measurement method

The original reference source is `ddc24cabb2d8545c3b8f313bdb0db2292bc41cb5`. The updated binary IV comparison states its revisions and measurement method below. The host was an Apple M1 Max with 64 GiB RAM running macOS 26.5.2 arm64. Public calls used CPython 3.12.0 and the release-optimized development extension. Native probes linked the release-optimized Rust 1.97.1 development libraries with LTO disabled. Development mode permits timing fixtures that depend on the development admission path.

Public timing reports the median and minimum–maximum of seven checked calls after one checked warmup in a separate worker per stage. RSS is that worker’s lifetime high-water mark, including setup and warmup. It describes the process footprint. Artifact sizes and scientific units are in the raw checks where the product exposes them.

Native timing reports median and minimum–maximum per operation across seven calibrated batches, including destruction of the output. The allocator observes one additional operation through result construction. Allocated bytes are cumulative Rust allocator requests and peak extra live bytes are measured above the live baseline. Persistent workspace, prepared inputs, and allocations outside the Rust allocator can be absent from these figures. Three calibration calls follow the checked warmup. Public calls and isolated native operations are timed independently.

## Response derivatives

A quadratic response on 800 rows for slope, curvature, average derivative, elasticity and both semi-elasticity scales. A 441-row two-dose lattice for the Jacobian and directional derivative, and 400 rows for conditional effects. The isolated local fits use the raw polynomial outcome at bandwidth 0.18. The native GAM control uses the same lattice with fixed eight-basis, zero-penalty splines.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `point_slope:prepare` | 1.42 ms (1.24 ms–1.57 ms) | 149.0 MiB |
| `point_slope:prepared` | 2.75 ms (2.34 ms–5.99 ms) | 152.2 MiB |
| `point_slope:complete` | 4.16 ms (3.45 ms–5.64 ms) | 150.5 MiB |
| `point_curvature:complete` | 3.9 ms (3.48 ms–5.11 ms) | 148.4 MiB |
| `average:complete` | 3.5 ms (2.92 ms–4.87 ms) | 150.2 MiB |
| `elasticity:complete` | 3.9 ms (3.71 ms–4.71 ms) | 153.7 MiB |
| `semi_log_outcome:complete` | 4.33 ms (3.17 ms–6.04 ms) | 150.4 MiB |
| `semi_log_treatment:complete` | 6.43 ms (5.96 ms–7.89 ms) | 151.8 MiB |
| `jacobian:prepared` | 9.9 ms (5.5 ms–17.2 ms) | 151.5 MiB |
| `jacobian:complete` | 12.6 ms (8.28 ms–18.6 ms) | 151.4 MiB |
| `directional:complete` | 6.25 ms (5.3 ms–8.82 ms) | 155.1 MiB |
| `conditional:complete` | 6.1 ms (4.38 ms–8.9 ms) | 154.2 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `derivative_local_quadratic_influence` | 17.2 µs (17.2 µs–17.3 µs) | 3 | 44,800 | 44,800 |
| `derivative_bias_corrected_influence` | 39.2 µs (39.1 µs–39.2 µs) | 5 | 160,000 | 102,400 |
| `jacobian_gam_fit_fixed_penalty` | 75.4 µs (75.3 µs–78.3 µs) | 59 | 152,330 | 85,690 |
| `jacobian_gam_gradient_at_coordinate` | 55.6 ns (55.5 ns–56 ns) | 0 | 0 | 0 |
| `jacobian_gam_derivative_basis` | 122 ns (92.8 ns–122 ns) | 2 | 128 | 128 |

## Front-door identification

A finite 4,096-row treatment–mediator–outcome fixture with latent treatment–outcome confounding. The identification calls ask for the average treatment effect. The prepared and complete execution calls check the binary outcome distribution under treatment.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `identify` | 561 µs (494 µs–652 µs) | 105.8 MiB |
| `prepare` | 2.26 ms (2.12 ms–4.84 ms) | 150.3 MiB |
| `prepared` | 2.46 ms (1.96 ms–2.8 ms) | 150.7 MiB |
| `complete` | 5.2 ms (4.31 ms–6.02 ms) | 150.1 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `frontdoor_admg_general_id` | 19.7 µs (19.2 µs–22.8 µs) | 389 | 24,124 | 15,140 |

## Quasi-experimental methods

### Fuzzy discontinuity and kink

632 observations for each local-polynomial design with robust bias correction. The discontinuity and kink have separate known local effects. Export and consumption use the discontinuity artifact.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `rd:prepare` | 1.4 ms (1.24 ms–2.27 ms) | 148.7 MiB |
| `rd:prepared` | 2.32 ms (2.09 ms–3.24 ms) | 148.8 MiB |
| `rd:complete` | 4.11 ms (3.12 ms–7.27 ms) | 149.1 MiB |
| `rd:export` | 731 µs (615 µs–1 ms) | 152.8 MiB |
| `rd:consume` | 1.26 ms (1.14 ms–1.42 ms) | 150.4 MiB |
| `kink:prepared` | 2.27 ms (2 ms–5.33 ms) | 144.8 MiB |
| `kink:complete` | 3.1 ms (2.49 ms–4.79 ms) | 143.8 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fuzzy_rd_local_polynomial_rbc` | 24.8 µs (24.8 µs–26.1 µs) | 49 | 131,744 | 44,384 |
| `regression_kink_local_polynomial_rbc` | 37.7 µs (37.5 µs–39.4 µs) | 75 | 263,984 | 48,776 |

### Synthetic control

Three donors in each small panel. The simplex and exhaustive unit-randomization panel has 24 rows. The ridge-augmentation panel has 16 rows. The checks cover panel effects and the assignment-based inference result.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `simplex:prepare` | 1.22 ms (909 µs–1.26 ms) | 148.9 MiB |
| `simplex:prepared` | 1.78 ms (1.57 ms–2.02 ms) | 144.7 MiB |
| `simplex:complete` | 2.52 ms (2.25 ms–3.71 ms) | 151.2 MiB |
| `augmented:prepared` | 1.82 ms (1.53 ms–2.13 ms) | 148.8 MiB |
| `augmented:complete` | 3.41 ms (2.41 ms–3.66 ms) | 147.6 MiB |
| `randomization:prepared` | 1.8 ms (1.49 ms–2.08 ms) | 146.3 MiB |
| `randomization:complete` | 3.1 ms (2.95 ms–3.64 ms) | 147.4 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `synthetic_simplex_with_placebos` | 23.4 µs (23.4 µs–24.9 µs) | 273 | 7,107 | 1,920 |
| `synthetic_exact_randomization` | 42.3 µs (42.2 µs–62.4 µs) | 477 | 13,701 | 1,955 |
| `synthetic_ridge_augmentation` | 7.85 µs (5.21 µs–9.53 µs) | 87 | 4,859 | 2,139 |

### Binary instrumental-variable bounds

A 20,000-row reconstruction of the checked-in Balke–Pearl table. The point interval is [−0.1946, 0.0054]. The sampling routes use 200 row-bootstrap replicates and 400 Bayesian endpoint draws. The full Rust calls build, prepare, and execute a study from the resident table. The first solve is measured once per fresh process and excludes fixture assembly.

The paired runs compare `662e8c865c` with `a14483ea52` on an Apple M1 Max using release-optimized Rust 1.97.1 development libraries with LTO disabled. Each operation has eight timings and eight separate allocator observations per build. Measurements ran on one execution thread in before / updated / updated / before order.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Allocation calls, before → updated | Cumulative allocated bytes, before → updated | Peak additional live bytes, before → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sharp bounds from eight cells, first solve | 2.164 (2.143–2.252) | 2.298 (2.250–2.404) | 0 → 12 | 0 → 734,440 | 0 → 286,720 |
| Sharp bounds from eight cells, warm | 2.194 (2.141–2.273) | 0.148 (0.147–0.149) | 0 → 0 | 0 → 0 | 0 → 0 |
| Full point-bounds route | 3.447 (3.304–3.563) | 1.326 (1.277–1.447) | 4,884 → 4,884 | 2,184,441 → 2,184,441 | 518,633 → 518,633 |
| Full route with 200 row-bootstrap replicates | 473.713 (472.538–476.029) | 58.016 (57.449–60.920) | 5,317 → 5,317 | 34,373,828 → 34,373,828 | 726,730 → 726,730 |
| Full route with 400 Bayesian endpoint draws | 1,092.958 (1,092.179–1,106.204) | 143.472 (141.427–145.452) | 5,283 → 5,283 | 66,390,120 → 66,390,120 | 565,253 → 565,253 |

The first updated solve retains **161,280 bytes** for its elimination plan. The native solver returned identical endpoints or refusal outcomes across 283 differential laws. The full routes produced matching typed bounds, intervals, and posterior summaries. [Raw paired timings, allocation observations, and scientific fingerprints](refuter-iv-samples-a14483ea52.json)

#### Python stages and native controls on the earlier reference build

These cells are from `ddc24cabb2`. They record Python worker RSS, artifact handling, and native stages including column extraction and aggregation.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `point:prepare` | 3.43 ms (3.35 ms–3.52 ms) | 120.2 MiB |
| `point:prepared` | 5.17 ms (4.96 ms–5.74 ms) | 118.2 MiB |
| `point:complete` | 8.65 ms (8.29 ms–9 ms) | 119.4 MiB |
| `bootstrap:prepared` | 555 ms (551 ms–559 ms) | 119.2 MiB |
| `bootstrap:complete` | 559 ms (556 ms–576 ms) | 121.1 MiB |
| `bayesian:prepared` | 1 s (995 ms–1.02 s) | 144.4 MiB |
| `bayesian:complete` | 1.01 s (1.01 s–1.02 s) | 148.9 MiB |
| `point:export` | 3.12 ms (2.78 ms–3.84 ms) | 118.4 MiB |
| `point:consume` | 8.06 ms (7.71 ms–8.81 ms) | 120.3 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `iv_response_type_bounds` | 2.3 ms (2.21 ms–4.3 ms) | 0 | 0 | 0 |
| `iv_read_binary_columns` | 377 µs (376 µs–429 µs) | 67 | 1,081,158 | 480,448 |
| `iv_aggregate_and_solve` | 2.31 ms (2.26 ms–2.42 ms) | 0 | 0 | 0 |
| `iv_sample_bootstrap_200` | 494 ms (491 ms–500 ms) | 427 | 32,189,072 | 328,000 |
| `iv_bayesian_endpoints_400` | 1.01 s (1 s–1.02 s) | 438 | 64,048,656 | 166,400 |

## Longitudinal regimes

800 two-period subject histories. The four routes use IPW, supplied-Q g-formula, sequential doubly robust scoring, and fitted-Q g-formula with 199 whole-subject bootstrap refits. The native controls separate the score and interval kernels from the fitted-Q estimator with refitting. The fitted-Q artifact is measured beside the route that produced it.

The paired preparation measurements use source `662e8c865c` and `aaf80f699c` with the same CPython 3.12.0 native extension. The isolated operations act on a tuple of treatment and prediction histories. The public calls start from a resident table and constructed query. Each cell has eight timings and eight separate Python heap traces. The peak measures additional live bytes seen by Python’s tracer during the operation. Result summaries and scientific unit identities matched across the public runs.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Peak additional traced Python bytes, before → updated |
| --- | ---: | ---: | ---: |
| Retain the history declarations | 2.905 (2.759–16.781) | 0.648 (0.637–0.759) | 155,336 → 676 |
| Replay the history declarations | 2.513 (2.378–2.543) | 0.691 (0.673–0.768) | 155,336 → 676 |
| Freeze the history declarations | 1.165 (1.111–1.174) | 0.825 (0.807–0.891) | 155,272 → 676 |
| Prepare IPW | 29.071 (27.808–35.360) | 7.361 (6.812–8.400) | 1,470,637 → 99,502 |
| Complete IPW | 37.594 (36.700–44.388) | 12.174 (11.676–12.703) | 1,811,542 → 562,742 |
| Complete sequential doubly robust scoring | 56.299 (53.476–59.473) | 16.596 (15.808–17.333) | 2,537,046 → 750,116 |
| Complete fitted-Q g-formula with 199 subject refits | 39.854 (37.830–41.437) | 13.605 (13.161–15.175) | 1,809,932 → 567,112 |

[Paired measurement samples and scientific fingerprints](panel-preparation-samples-aaf80f699c.json)

#### Public stages and native estimator kernels on the earlier reference build

The following `ddc24cabb2` cells record worker RSS, verified artifact handling and the isolated estimator kernels.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `ipw:prepare` | 28.9 ms (28 ms–46.7 ms) | 153.6 MiB |
| `ipw:prepared` | 9.49 ms (8.85 ms–30.1 ms) | 149.7 MiB |
| `ipw:complete` | 39 ms (36.8 ms–58.7 ms) | 154.1 MiB |
| `g_formula:prepared` | 10 ms (9.54 ms–10.7 ms) | 151.4 MiB |
| `g_formula:complete` | 44.7 ms (44.3 ms–48.6 ms) | 154.5 MiB |
| `sequential_dr:prepared` | 11.6 ms (11.1 ms–12.1 ms) | 154.2 MiB |
| `sequential_dr:complete` | 54.2 ms (53.6 ms–65.4 ms) | 159.9 MiB |
| `fitted_g_formula:prepared` | 10.1 ms (9.29 ms–36.5 ms) | 122.7 MiB |
| `fitted_g_formula:complete` | 39.1 ms (38 ms–56.8 ms) | 121.9 MiB |
| `fitted_g_formula:export` | 3.53 ms (3.4 ms–3.76 ms) | 125.2 MiB |
| `fitted_g_formula:consume` | 7.9 ms (7.49 ms–8.36 ms) | 125.0 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `regime_ipw_cumulative_weights` | 7.78 µs (7.78 µs–8.76 µs) | 8 | 10,464 | 8,448 |
| `regime_g_formula_fixed_q_value` | 3.12 µs (3.04 µs–3.36 µs) | 0 | 0 | 0 |
| `regime_sequential_dr_backward_score` | 7.71 µs (7.32 µs–9.98 µs) | 1 | 6,400 | 6,400 |
| `regime_crossfit_cells_and_refit_bootstrap_199` | 953 µs (949 µs–983 µs) | 21 | 24,776 | 16,328 |
| `regime_fixed_q_subject_score_interval` | 834 ns (782 ns–1.43 µs) | 0 | 0 | 0 |

## Observation recovery

A binary treatment/covariate/outcome factorization with separate observation indicators. The exact route identifies and evaluates supported recovery, returns a witness on a self-censoring graph, and verifies a retained artifact. A separate 2,000-row observation-pattern table checks the recovered effect against direct empirical probabilities and publishes a 2,000-replicate whole-row BCa result.

The native BCa kernel starts from verified derivation and resident rows. The complete route includes compiling that study and executing it. The paired Rust measurements compare `662e8c865c` with `e117f8c971` on one execution thread. Both builds use Rust 1.97.1, release optimization, development features, and LTO disabled. Each row has eight timing observations and eight independent allocation observations per build.

| Operation | Before, ms (min–max) | Updated, ms (min–max) | Allocation calls, before → updated | Cumulative allocated bytes, before → updated | Peak additional live bytes, before → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact recovery of the observed law | 0.035 (0.035–0.036) | 0.035 (0.025–0.049) | 216 → 193 | 20,574 → 17,225 | 5,745 → 5,812 |
| Whole-row BCa kernel, 2,000 replicates | 263.713 (262.320–266.739) | 217.641 (215.982–221.358) | 1,631,348 → 1,473,913 | 150,988,384 → 132,841,581 | 568,064 → 569,252 |
| Complete sampled recovery, 2,000 replicates | 263.185 (261.377–266.997) | 217.973 (215.356–221.849) | 1,631,439 → 1,474,001 | 151,029,708 → 132,882,726 | 608,456 → 609,644 |

The paired runs produced matching recovered probabilities, effect, covariance, diagnostic values, standard errors and BCa receipts. Receipt replay reproduced the original result, and a zero complete-case cell produced the same refusal on both builds. [Paired timing and allocation samples and scientific fingerprints](recovery-hawkes-samples-e117f8c971.json)

#### Public stages and native controls on the earlier reference build

The `ddc24cabb2` reference includes public stage timings, worker RSS, and verified artifact replay.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `identify` | 263 µs (196 µs–391 µs) | 103.5 MiB |
| `self_censoring_witness` | 112 µs (88 µs–222 µs) | 101.5 MiB |
| `prepare` | 512 µs (409 µs–1.51 ms) | 102.6 MiB |
| `evaluate` | 284 µs (224 µs–414 µs) | 105.5 MiB |
| `complete` | 718 µs (611 µs–887 µs) | 104.1 MiB |
| `encode` | 114 µs (95.2 µs–131 µs) | 108.5 MiB |
| `verified_replay` | 894 µs (712 µs–1.09 ms) | 107.4 MiB |
| `sampled_bca` | 668 ms (659 ms–686 ms) | 151.7 MiB |
| `sampled_complete` | 671 ms (658 ms–677 ms) | 149.0 MiB |
| `sampled_replay` | 335 ms (333 ms–349 ms) | 178.7 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `observation_recovery_exact_factor_evaluation` | 36.1 µs (34.8 µs–36.7 µs) | 216 | 20,574 | 5,745 |
| `observation_recovery_two_recovered_effects` | 52.9 µs (52.6 µs–55.1 µs) | 534 | 45,378 | 14,159 |
| `observation_recovery_whole_row_bca_2000` | 286 ms (278 ms–289 ms) | 1,631,348 | 150,988,384 | 568,064 |

## Measurement error

Binary exposure misclassification uses known accuracy rates and the same 2,000 observations declared as counts or rows. Continuous detection uses 1,000 observations with either an interpolated assay curve or a partially declared monotone curve with a bounds result.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `correct_from_counts` | 56.4 µs (45.6 µs–80.8 µs) | 101.5 MiB |
| `correct_from_rows` | 358 µs (338 µs–524 µs) | 100.4 MiB |
| `detection_point` | 331 µs (322 µs–366 µs) | 100.9 MiB |
| `detection_bounds` | 331 µs (293 µs–427 µs) | 103.2 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `measurement_exposure_delta_correction` | 26.1 ns (26.1 ns–26.5 ns) | 0 | 0 | 0 |
| `measurement_detection_interpolated_correction` | 3.93 µs (3.9 µs–4.92 µs) | 1 | 8,000 | 8,000 |
| `measurement_detection_monotone_envelope` | 7.88 µs (7.7 µs–11.3 µs) | 2 | 16,000 | 16,000 |

## Predictive laws

Two predictors over 256 cases. The rolling binary route checks the Brier score and serial Bartlett uncertainty. The held-out empirical ensemble uses CRPS with separately timed scoring on sorted ensemble values. The public ensemble artifact is encoded and independently verified.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `rolling_binary:complete` | 5.11 ms (4.61 ms–9.67 ms) | 133.4 MiB |
| `ensemble:complete` | 5.42 ms (4.94 ms–6.08 ms) | 133.3 MiB |
| `ensemble:export` | 569 µs (524 µs–1.19 ms) | 139.5 MiB |
| `ensemble:replay` | 1.48 ms (1.29 ms–1.99 ms) | 139.2 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `predictive_binary_brier_score_pair_batch` | 91.6 ns (90.7 ns–94.9 ns) | 1 | 2,048 | 2,048 |
| `predictive_serial_bartlett_variance` | 964 ns (962 ns–1.05 µs) | 2 | 4,096 | 4,096 |
| `predictive_empirical_crps_sorted_batch` | 1.46 µs (1.3 µs–2.39 µs) | 0 | 0 | 0 |

## Adaptive monitoring

One-sided group-sequential monitoring with 120 participants and three scheduled looks at 40, 80 and 120. Stages cover design preparation, complete monitoring, final analysis, export and verified replay. The native integration probe uses the same schedule. The crossing probe uses three separately declared test statistics against the compiled boundaries.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `prepare` | 385 µs (359 µs–485 µs) | 99.5 MiB |
| `complete` | 1.76 ms (1.62 ms–2.21 ms) | 101.4 MiB |
| `analyse_final` | 1.17 ms (1.16 ms–1.39 ms) | 102.0 MiB |
| `export_result` | 5.71 ms (5.45 ms–5.98 ms) | 106.9 MiB |
| `verified_replay` | 2.83 ms (2.65 ms–2.86 ms) | 105.7 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `adaptive_group_sequential_boundary_integration` | 1.02 ms (1.01 ms–3.21 ms) | 11 | 14,664 | 14,664 |
| `adaptive_monitoring_boundary_crossing` | 3.25 ns (3.21 ns–3.28 ns) | 0 | 0 | 0 |

## Decision reliability

Three candidates evaluated under 512 enumerated paired utility draws. Checks cover the preferred candidate, marginal and selection-corrected intervals, and replay with the retained reliability artifact. Native probes isolate ranking, reliability assessment, and interval derivation.

| Public stage | Latency (min–max) | Peak worker RSS, median |
| --- | ---: | ---: |
| `complete` | 10.5 ms (9.79 ms–16 ms) | 107.8 MiB |
| `assess` | 5.52 ms (5.4 ms–5.85 ms) | 104.6 MiB |
| `derive_from_report` | 3.5 ms (3.34 ms–3.83 ms) | 103.2 MiB |
| `verified_replay` | 3.75 ms (3.5 ms–4.72 ms) | 104.9 MiB |

| Native operation | Latency (min–max) | Allocation calls | Allocated bytes | Peak extra live bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| `decision_reliability_paired_draw_ranking` | 34.5 µs (34.5 µs–34.6 µs) | 60 | 42,034 | 21,130 |
| `decision_reliability_assess` | 926 µs (922 µs–972 µs) | 114 | 109,971 | 22,329 |
| `decision_reliability_derive_intervals` | 960 µs (958 µs–1.01 ms) | 169 | 193,584 | 22,329 |
