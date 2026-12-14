# Native algorithms on the 3.2.0 tip

[Performance results](README.md) · [Raw tip samples](reference-run-ddc24cabb2.json) · [Run setup and commands](reproduce.md)

These cases were built from **ddc24cabb2** plus the benchmark harness, with Rust 1.97.1 and the optimized development libraries. The targeted native algorithm binaries used release optimization, LTO disabled, 20 Criterion samples, a 0.5-second warmup, and a one-second target window. A benchmark may extend the window or override sample count. The raw record retains actual iteration counts and intervals. Peak RSS is for each benchmark process across the selected cases and initialization, so it is reported once per executable.

## Compiler and execution on identical route fixtures

The three operations below use the same prebuilt 256-row study input within each family and one execution thread. The mechanism-refit construction fixture requests eight bootstrap replicates. Study run follows the public route. The compiled-execution entry point includes its own compilation as needed. These elapsed times are independent measurements and should not be subtracted as if they were nested timers.

| Route family | Compile | Study run | Compiled-execution entry |
| --- | ---: | ---: | ---: |
| static adjustment | 43.00 µs | 221.79 µs | 213.87 µs |
| temporal | 27.10 µs | 160.56 µs | 156.66 µs |
| mediation | 30.69 µs | 190.93 µs | 188.30 µs |
| gcm attribution | 15.19 µs | 419.44 µs | 412.62 µs |
| graph posterior | 26.20 µs | 194.56 µs | 193.79 µs |
| graphless | 6.70 µs | 148.06 µs | 149.90 µs |
| construction | 15.52 µs | 2.210 ms | 2.250 ms |

## Algorithm and scientific-unit timings

| Native suite | Case | Median | 95% interval |
| --- | --- | ---: | ---: |
| [Graph separation](../../crates/antecedent-graph/benches/mseparation.rs) | msep_admg_sparse_200 | 1.80 µs | 1.79 µs–1.80 µs |
| [Graph separation](../../crates/antecedent-graph/benches/mseparation.rs) | msep_pag_sparse_100 | 1.71 µs | 1.70 µs–1.71 µs |
| [Graph separation](../../crates/antecedent-graph/benches/mseparation.rs) | msep_pag_class_fallback_circle_diamond | 623.2 ns | 621.6 ns–625.4 ns |
| [Graph traversal](../../crates/antecedent-graph/benches/traversal.rs) | dag_reach_chain_5k | 25.37 µs | 25.30 µs–25.53 µs |
| [Graph traversal](../../crates/antecedent-graph/benches/traversal.rs) | dag_directed_paths_chain_200 | 5.88 µs | 5.85 µs–5.91 µs |
| [Identification](../../crates/antecedent-identify/benches/adjustment.rs) | backdoor_minimal_n8_cov | 5.90 µs | 5.88 µs–5.95 µs |
| [Identification](../../crates/antecedent-identify/benches/adjustment.rs) | id_recursion_chain_12 | 66.39 µs | 66.15 µs–66.59 µs |
| [Identification](../../crates/antecedent-identify/benches/adjustment.rs) | id_sparse_districts/identified | 1.346 ms | 1.337 ms–1.350 ms |
| [Identification](../../crates/antecedent-identify/benches/adjustment.rs) | id_sparse_districts/hedge | 3.21 µs | 3.19 µs–3.22 µs |
| [PCMCI discovery](../../crates/antecedent-discovery/benches/pcmci.rs) | pcmci_n500_p4_lag2 | 1.790 ms | 1.775 ms–1.808 ms |
| [PCMCI discovery](../../crates/antecedent-discovery/benches/pcmci.rs) | pcmci_target_parallel/threads_4 | 4.138 ms | 4.121 ms–4.149 ms |
| [Linear algebra](../../crates/antecedent-stats/benches/linalg.rs) | gram_xtx_n400_p12 | 11.18 µs | 11.13 µs–11.21 µs |
| [Linear algebra](../../crates/antecedent-stats/benches/linalg.rs) | pivoted_qr_n400_p12 | 42.75 µs | 42.48 µs–42.79 µs |
| [Linear algebra](../../crates/antecedent-stats/benches/linalg.rs) | unpivoted_qr_n400_p12 | 210.61 µs | 207.47 µs–214.30 µs |
| [Linear algebra](../../crates/antecedent-stats/benches/linalg.rs) | svd_n400_p12 | 534.58 µs | 531.28 µs–543.40 µs |
| [Linear algebra](../../crates/antecedent-stats/benches/linalg.rs) | sandwich_hc1_n400_p12 | 259.29 µs | 258.23 µs–260.24 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_parcorr/z0_full | 4.07 µs | 4.06 µs–4.09 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_parcorr/z0_missing20 | 3.67 µs | 3.66 µs–3.68 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_parcorr/z1_full | 8.13 µs | 8.10 µs–8.16 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_parcorr/z2_full | 10.17 µs | 10.11 µs–10.25 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_parcorr/z4_full | 12.25 µs | 12.18 µs–12.44 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_robust/z1_full | 70.47 µs | 70.14 µs–70.56 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_gsquared/z0_full | 15.64 µs | 15.52 µs–15.72 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | ci_batch_gsquared/z1_full | 19.86 µs | 19.79 µs–20.05 µs |
| [Conditional-independence tests](../../crates/antecedent-stats/benches/ci_framework.rs) | knn_dependence_reuse_batch8 | 8.195 ms | 8.168 ms–8.235 ms |
| [Matching](../../crates/antecedent-stats/benches/matching.rs) | matching_exact_n500_d4 | 93.08 µs | 92.64 µs–93.33 µs |
| [Laplace fitting](../../crates/antecedent-prob/benches/laplace_glm.rs) | laplace_gaussian_n500_p3 | 51.25 µs | 51.00 µs–51.46 µs |
| [Laplace fitting](../../crates/antecedent-prob/benches/laplace_glm.rs) | laplace_logit/n20003_p8 | 13.391 ms | 13.347 ms–13.506 ms |
| [Laplace fitting](../../crates/antecedent-prob/benches/laplace_glm.rs) | laplace_logit/n20003_p32 | 68.726 ms | 68.430 ms–69.146 ms |
| [Laplace fitting](../../crates/antecedent-prob/benches/laplace_glm.rs) | laplace_logit/n20003_p64 | 196.397 ms | 195.924 ms–196.963 ms |
| [MCMC diagnostics](../../crates/antecedent-prob/benches/mcmc_stats.rs) | mcmc_summary_c4_n256_p2 | 131.33 µs | 130.38 µs–131.79 µs |
| [MCMC diagnostics](../../crates/antecedent-prob/benches/mcmc_stats.rs) | mcmc_binary_edges/c4_n512_p16 | 1.939 ms | 1.932 ms–1.943 ms |
| [MCMC diagnostics](../../crates/antecedent-prob/benches/mcmc_stats.rs) | mcmc_binary_edges/c4_n4096_p32 | 52.938 ms | 52.807 ms–53.160 ms |
| [Posterior functional evaluation](../../crates/antecedent-estimate/benches/posterior_functional.rs) | posterior_gcomp_eval_n400_d512 | 126.4 ns | 121.8 ns–132.3 ns |
| [Posterior functional evaluation](../../crates/antecedent-estimate/benches/posterior_functional.rs) | posterior_gcomp_nonlinear/n400_p32_d128 | 853.39 µs | 851.44 µs–858.11 µs |
| [Temporal response](../../crates/antecedent-estimate/benches/temporal_response.rs) | sustained_window_n800_draws512 | 8.932 ms | 8.897 ms–8.973 ms |
| [Temporal response](../../crates/antecedent-estimate/benches/temporal_response.rs) | bayesian_temporal_response_n800_draws512_grid4 | 2.323 ms | 2.315 ms–2.333 ms |
| [Temporal response](../../crates/antecedent-estimate/benches/temporal_response.rs) | temporal_response_multi_horizon_n800 | 67.07 µs | 66.93 µs–67.53 µs |
| [Temporal mediation](../../crates/antecedent-estimate/benches/temporal_mediation.rs) | bayesian_mediation_n800_draws512 | 37.835 ms | 37.746 ms–37.949 ms |
| [Temporal mediation](../../crates/antecedent-estimate/benches/temporal_mediation.rs) | mediation_sparse_200 | 14.40 µs | 14.33 µs–14.43 µs |
| [Response estimation and interference](../../crates/antecedent-estimate/benches/response_interference.rs) | kennedy_curve_n4k_grid5 | 9.164 ms | 9.099 ms–9.190 ms |
| [Response estimation and interference](../../crates/antecedent-estimate/benches/response_interference.rs) | kennedy_curve_n4k_grid5_simultaneous | 11.346 ms | 11.307 ms–11.362 ms |
| [Response estimation and interference](../../crates/antecedent-estimate/benches/response_interference.rs) | interference_cluster_n10k_2kdraws | 18.867 ms | 18.774 ms–18.932 ms |
| [Propensity bootstrap](../../crates/antecedent-estimate/benches/propensity_bootstrap.rs) | propensity_weighting_ipw_bootstrap50_n800 | 5.839 ms | 5.820 ms–5.876 ms |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | identify_classical_3node | 17.06 µs | 16.97 µs–17.13 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | identify_classical_6node_districts | 34.07 µs | 33.92 µs–34.18 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | catalog_search_1_regime | 20.87 µs | 20.82 µs–20.94 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | catalog_search_4_regimes | 46.34 µs | 46.14 µs–46.63 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | evaluate_exact_3node_8cell | 40.35 µs | 40.00 µs–40.45 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | evaluate_exact_6node_64cell | 201.39 µs | 200.22 µs–201.73 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | statistical_plugin_bootstrap_0 | 9.79 µs | 9.76 µs–9.86 µs |
| [Identification and transport evaluation](../../crates/antecedent/benches/transport.rs) | statistical_plugin_bootstrap_19 | 277.59 µs | 276.56 µs–278.08 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/static_adjustment/compile | 43.00 µs | 42.75 µs–43.44 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/static_adjustment/study_run | 221.79 µs | 220.23 µs–223.01 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/static_adjustment/compiled_execution | 213.87 µs | 212.79 µs–218.93 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/temporal/compile | 27.10 µs | 26.79 µs–27.21 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/temporal/study_run | 160.56 µs | 158.36 µs–161.39 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/temporal/compiled_execution | 156.66 µs | 154.83 µs–158.11 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/mediation/compile | 30.69 µs | 30.53 µs–30.80 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/mediation/study_run | 190.93 µs | 189.93 µs–192.46 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/mediation/compiled_execution | 188.30 µs | 187.19 µs–190.12 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/gcm_attribution/compile | 15.19 µs | 15.13 µs–15.25 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/gcm_attribution/study_run | 419.44 µs | 416.73 µs–421.77 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/gcm_attribution/compiled_execution | 412.62 µs | 409.48 µs–418.41 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graph_posterior/compile | 26.20 µs | 26.06 µs–26.35 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graph_posterior/study_run | 194.56 µs | 192.59 µs–196.17 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graph_posterior/compiled_execution | 193.79 µs | 192.10 µs–194.90 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graphless/compile | 6.70 µs | 6.67 µs–6.72 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graphless/study_run | 148.06 µs | 147.23 µs–148.94 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/graphless/compiled_execution | 149.90 µs | 148.46 µs–151.44 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/construction/compile | 15.52 µs | 15.46 µs–15.69 µs |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/construction/study_run | 2.210 ms | 2.196 ms–2.221 ms |
| [Compile and execute route families](../../crates/antecedent/benches/user_path.rs) | route_family/construction/compiled_execution | 2.250 ms | 2.230 ms–2.330 ms |
| [Counterfactual prediction](../../crates/antecedent-counterfactual/benches/counterfactual_batch.rs) | counterfactual_predict_n100 | 918.0 ns | 916.9 ns–922.3 ns |
| [Counterfactual prediction](../../crates/antecedent-counterfactual/benches/counterfactual_batch.rs) | counterfactual_predict_n100_unit_rows | 1.03 µs | 1.03 µs–1.04 µs |
| [Counterfactual prediction](../../crates/antecedent-counterfactual/benches/counterfactual_batch.rs) | counterfactual_full_two_worlds_n1000000 | 5.929 ms | 5.917 ms–5.949 ms |
| [Intervention program execution](../../crates/antecedent-model/benches/policy_sampling.rs) | policy_sampling/sample_plain_n1000000 | 64.924 ms | 64.733 ms–65.030 ms |
| [Intervention program execution](../../crates/antecedent-model/benches/policy_sampling.rs) | policy_sampling/sample_price_floor_program_n1000000 | 65.573 ms | 65.285 ms–66.081 ms |
| [Shapley attribution](../../crates/antecedent-attribution/benches/shapley.rs) | shapley_mc_8p_200_cached | 48.69 µs | 48.30 µs–49.10 µs |
| [Shapley attribution](../../crates/antecedent-attribution/benches/shapley.rs) | shapley_mc_8p_200_uncached | 49.95 µs | 49.63 µs–50.14 µs |
| [Shapley attribution](../../crates/antecedent-attribution/benches/shapley.rs) | shapley_exact_10p_cached | 69.13 µs | 68.52 µs–69.84 µs |
| [Inverse decisions and EVSI](../../crates/antecedent-design/benches/inverse_evsi.rs) | inverse_query_48_actions_3_constraints_4_members | 12.755 ms | 12.703 ms–12.881 ms |
| [Inverse decisions and EVSI](../../crates/antecedent-design/benches/inverse_evsi.rs) | evsi_8_candidates_exact_normal | 169.74 µs | 164.17 µs–172.19 µs |
| [Inverse decisions and EVSI](../../crates/antecedent-design/benches/inverse_evsi.rs) | evsi_8_candidates_mc_2000_draws | 854.27 µs | 836.77 µs–873.59 µs |
| [Incremental state](../../crates/antecedent-state/benches/state_append.rs) | state_append_invalidate_ols | 59.37 µs | 59.16 µs–59.59 µs |

### Whole suite memory

Process RSS here is the high-water mark over an executable's fixture setup, warmed workspaces, samples, checks, and Criterion. Total CPU time includes the harness. Use the allocation table below for memory attributed to a particular operation.

| Executable | Measured cells | Peak RSS MiB | User CPU s | System CPU s |
| --- | ---: | ---: | ---: | ---: |
| Graph separation | 3 | 12.97 | 5.62 | 0.05 |
| Graph traversal | 2 | 13.86 | 3.68 | 0.03 |
| Identification | 4 | 18.28 | 7.13 | 0.07 |
| PCMCI discovery | 2 | 22.78 | 10.71 | 0.50 |
| Linear algebra | 5 | 21.64 | 10.96 | 12.21 |
| Conditional-independence tests | 9 | 13.72 | 15.98 | 0.14 |
| Matching | 1 | 9.28 | 1.82 | 0.02 |
| Laplace fitting | 4 | 28.39 | 11.07 | 0.10 |
| MCMC diagnostics | 3 | 15.39 | 5.79 | 0.06 |
| Posterior functional evaluation | 2 | 70.31 | 3.84 | 0.04 |
| Temporal response | 3 | 37.55 | 6.39 | 0.06 |
| Temporal mediation | 2 | 17.39 | 4.11 | 0.04 |
| Response estimation and interference | 3 | 23.06 | 6.20 | 0.08 |
| Propensity bootstrap | 1 | 14.92 | 2.18 | 0.02 |
| Identification and transport evaluation | 8 | 23.70 | 13.60 | 0.12 |
| Compile and execute route families | 21 | 50.28 | 37.22 | 0.38 |
| Counterfactual prediction | 3 | 178.02 | 5.82 | 0.07 |
| Intervention program execution | 2 | 112.97 | 5.56 | 0.19 |
| Shapley attribution | 3 | 17.70 | 5.33 | 0.04 |
| Inverse decisions and EVSI | 3 | 21.50 | 13.25 | 5.61 |
| Incremental state | 1 | 9.70 | 1.52 | 0.02 |

## Allocation measurements

The kernel probe uses the Rust system allocator counters only in its own executable. It runs seven allocation windows with inputs and output buffers already owned. Retained bytes describe additional live allocator capacity at the end of the window.

| Kernel and workspace state | Allocation calls | Bytes handed out | Peak additional live bytes | Additional retained bytes |
| --- | ---: | ---: | ---: | ---: |
| gather 1mib | 0 | 0 | 0 | 0 |
| weighted sum n10k | 0 | 0 | 0 | 0 |
| parcorr q64 z3 empty workspace | 15 | 722,920 | 482,848 | 160,320 |
| parcorr q64 z3 reused workspace | 8 | 562,600 | 322,528 | 0 |

The native resource probes below observe whole algorithm calls in separate passes. Allocated bytes are cumulative allocator traffic and peak live bytes are incremental in each measurement window. Peak RSS includes the process and setup. The execution observer reports copy, borrow, source-pass, fit, retained-output and spill counters when their boundary is observed. An unobserved field stays marked as such in the raw record.

| Native workload | Allocations | Allocated bytes | Peak live increase bytes | Peak RSS MiB | Observed work |
| --- | ---: | ---: | ---: | ---: | --- |
| laplace glm | 282 | 20,258 | 17,264 | 1.89 | 1 fit |
| transport | 17,557 | 2,273,001 | 54,873 | 9.55 | Unobserved |
| propensity bootstrap | 3,386 | 4,209,581 | 118,201 | 7.00 | 51 fits |

### Allocations across preparation, estimation, interoperability and replay

The composition resource probe runs each timed operation 25 times with Rust allocator accounting installed. Its allocation columns describe an additional repeat after the timed loops. They cover successful Rust system allocations and exclude memory that bypasses the Rust allocator. The fixture runs 600-row learning, a two-point transport grid, and nine joint bootstrap refits on the trial fixture.

| Operation | Median timed call, ms | Allocation calls | Allocated bytes | Peak live increase bytes |
| --- | ---: | ---: | ---: | ---: |
| grid cold preparation | 0.020 | 315 | 21,326 | 14,992 |
| grid export | 0.090 | 294 | 98,850 | 43,196 |
| grid reasoning | 0.000 | 9 | 1,184 | 1,072 |
| grid repeated evaluation | 0.088 | 578 | 49,266 | 16,728 |
| grid verified load | 0.271 | 1,970 | 204,011 | 62,347 |
| loaded numerical model prediction | 0.002 | 5 | 14,516 | 14,400 |
| ml cold nuisance fit | 0.498 | 875 | 887,258 | 135,124 |
| ml cold preparation | 0.017 | 53 | 78,245 | 43,948 |
| ml reused nuisance fit | 0.297 | 268 | 265,738 | 77,771 |
| trial joint bootstrap 9 | 0.907 | 5,339 | 1,577,029 | 36,979 |
