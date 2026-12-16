# Performance measurements

[Run environment and whole workflows](README.md) · [Samples and checks](latest.json)

## Estimation

Seven timed calls per configuration. The 10,000-row inputs include treatment and outcome in the column count. Bootstrap uses 199 replicates and Gaussian Bayes uses 400 draws.

| Family | Columns | Mode | Median ms | Range ms |
| --- | --- | --- | --- | --- |
| bootstrap | 3 | first_answer | 18.732 | 18.210–19.092 |
| bootstrap | 3 | prepared_estimate | 17.129 | 16.455–18.936 |
| gaussian_bayes | 3 | first_answer | 3.735 | 3.613–4.441 |
| gaussian_bayes | 3 | prepared_estimate | 2.049 | 1.934–3.220 |
| bootstrap | 32 | first_answer | 160.995 | 158.893–162.900 |
| bootstrap | 32 | prepared_estimate | 155.551 | 154.617–171.467 |
| gaussian_bayes | 32 | first_answer | 14.639 | 13.334–32.625 |
| gaussian_bayes | 32 | prepared_estimate | 8.347 | 7.400–9.097 |

## Capabilities

Seven timed calls per configuration. Each capability uses its own specification. See the fixture definitions in [the harness](capability_workflows.py).

| Capability | Mode | Median ms | Range ms |
| --- | --- | --- | --- |
| logit_laplace | cold | 7.491 | 7.217–8.188 |
| logit_laplace | prepared | 6.375 | 6.055–7.554 |
| gaussian_hmc | cold | 44.757 | 44.057–46.644 |
| gaussian_hmc | prepared | 43.870 | 42.755–44.438 |
| crossfit_dml | cold | 3.974 | 3.638–5.411 |
| crossfit_dml | prepared | 2.600 | 2.371–2.900 |
| dose_grid | cold | 1.520 | 1.481–1.645 |
| cyclic_worlds | cold | 1.291 | 1.007–1.507 |
| cyclic_worlds | prepared | 0.879 | 0.855–0.966 |
| cyclic_fit | cold_fit_and_query | 1.603 | 1.559–1.936 |
| cyclic_fit | prepared_query | 0.096 | 0.092–0.115 |
| cyclic_fit | refresh_fit_and_query | 1.482 | 1.424–1.745 |
| cyclic_identify | cold | 0.208 | 0.199–0.229 |
| cyclic_identify | prepared | 0.101 | 0.099–0.107 |
| cyclic_discover | cold | 0.252 | 0.247–0.269 |
| cyclic_discover | prepared | 0.136 | 0.131–0.146 |
| ode | cold | 0.267 | 0.266–0.280 |
| ode | prepared | 0.116 | 0.114–0.125 |
| ou | cold | 0.291 | 0.286–0.635 |
| ou | prepared | 0.130 | 0.125–0.150 |
| constraints | cold | 0.240 | 0.226–0.329 |
| constraints | prepared | 0.094 | 0.090–0.101 |
| artifact_replay | load_and_recompute | 1.007 | 0.876–1.290 |
| artifact_fresh_process | startup_load_and_recompute | 639.038 | 631.647–651.309 |

## Workflow stages

Seven observations per stage. Scale multiplies the route fixture. Each sample records its output check and process RSS. The fixture field in the [snapshot](latest.json) gives the actual dimensions.

| Case | Scale | Stage | Median ms | Range ms |
| --- | --- | --- | --- | --- |
| adaptive | 1 | prepare | 0.336 | 0.332–0.372 |
| adaptive | 1 | complete | 1.142 | 1.008–1.303 |
| adaptive | 1 | analyse_final | 0.753 | 0.740–0.768 |
| adaptive | 1 | export_result | 3.600 | 3.328–3.809 |
| adaptive | 1 | verified_replay | 1.944 | 1.704–2.200 |
| derivatives | 1 | point_slope:prepare | 0.907 | 0.825–1.308 |
| derivatives | 1 | point_slope:prepared | 1.824 | 1.726–2.769 |
| derivatives | 1 | point_slope:complete | 3.126 | 2.837–4.097 |
| derivatives | 1 | point_curvature:complete | 2.859 | 2.779–3.412 |
| derivatives | 1 | average:complete | 2.615 | 2.304–3.769 |
| derivatives | 1 | elasticity:complete | 2.743 | 2.308–3.538 |
| derivatives | 1 | semi_log_outcome:complete | 2.729 | 2.436–3.095 |
| derivatives | 1 | semi_log_treatment:complete | 2.729 | 2.525–3.499 |
| derivatives | 1 | jacobian:prepared | 1.793 | 1.483–2.240 |
| derivatives | 1 | jacobian:complete | 2.789 | 2.343–3.190 |
| derivatives | 1 | directional:complete | 2.666 | 2.419–3.303 |
| derivatives | 1 | conditional:complete | 2.321 | 1.998–3.035 |
| frontdoor | 1 | identify | 0.462 | 0.443–0.483 |
| frontdoor | 1 | prepare | 1.648 | 1.481–1.866 |
| frontdoor | 1 | prepared | 1.746 | 1.358–2.113 |
| frontdoor | 1 | complete | 3.737 | 3.415–7.267 |
| iv | 1 | point:prepare | 3.195 | 3.088–3.371 |
| iv | 1 | point:prepared | 1.673 | 1.553–1.826 |
| iv | 1 | point:complete | 4.928 | 4.575–5.234 |
| iv | 1 | bootstrap:prepared | 60.097 | 59.595–61.713 |
| iv | 1 | bootstrap:complete | 65.195 | 63.771–65.684 |
| iv | 1 | bayesian:prepared | 147.543 | 145.623–186.318 |
| iv | 1 | bayesian:complete | 150.615 | 149.075–153.708 |
| iv | 1 | point:export | 0.633 | 0.578–0.662 |
| iv | 1 | point:consume | 1.444 | 1.288–1.858 |
| local_ratio | 1 | rd:prepare | 0.714 | 0.599–0.868 |
| local_ratio | 1 | rd:prepared | 1.632 | 1.268–3.314 |
| local_ratio | 1 | rd:complete | 2.205 | 1.990–2.848 |
| local_ratio | 1 | rd:export | 0.484 | 0.472–0.564 |
| local_ratio | 1 | rd:consume | 1.090 | 1.048–1.389 |
| local_ratio | 1 | kink:prepared | 1.358 | 1.146–1.910 |
| local_ratio | 1 | kink:complete | 2.104 | 1.636–2.610 |
| longitudinal | 1 | ipw:prepare | 1.541 | 1.515–4.369 |
| longitudinal | 1 | ipw:prepared | 1.988 | 1.843–2.472 |
| longitudinal | 1 | ipw:complete | 3.982 | 3.422–5.286 |
| longitudinal | 1 | g_formula:prepared | 2.001 | 1.798–2.622 |
| longitudinal | 1 | g_formula:complete | 3.668 | 3.291–4.636 |
| longitudinal | 1 | sequential_dr:prepared | 2.380 | 2.105–3.466 |
| longitudinal | 1 | sequential_dr:complete | 4.174 | 3.864–4.959 |
| longitudinal | 1 | fitted_g_formula:prepared | 2.710 | 2.619–3.315 |
| longitudinal | 1 | fitted_g_formula:complete | 4.305 | 4.025–5.880 |
| longitudinal | 1 | fitted_g_formula:export | 2.193 | 2.185–2.343 |
| longitudinal | 1 | fitted_g_formula:consume | 5.560 | 5.159–5.931 |
| measurement_error | 1 | correct_from_counts | 0.054 | 0.042–0.067 |
| measurement_error | 1 | correct_from_rows | 0.397 | 0.373–0.487 |
| measurement_error | 1 | detection_point | 0.355 | 0.316–0.400 |
| measurement_error | 1 | detection_bounds | 0.273 | 0.263–0.291 |
| predictive_laws | 1 | rolling_binary:complete | 4.607 | 4.415–5.946 |
| predictive_laws | 1 | ensemble:complete | 5.650 | 5.348–6.067 |
| predictive_laws | 1 | ensemble:export | 0.401 | 0.397–0.428 |
| predictive_laws | 1 | ensemble:replay | 1.103 | 1.045–1.561 |
| recovery | 1 | identify | 0.233 | 0.208–0.288 |
| recovery | 1 | self_censoring_witness | 0.172 | 0.119–0.289 |
| recovery | 1 | prepare | 0.349 | 0.326–0.445 |
| recovery | 1 | evaluate | 0.239 | 0.200–0.327 |
| recovery | 1 | complete | 0.645 | 0.540–0.714 |
| recovery | 1 | encode | 0.092 | 0.089–0.109 |
| recovery | 1 | verified_replay | 0.735 | 0.682–0.861 |
| recovery | 1 | sampled_bca | 464.649 | 457.144–467.178 |
| recovery | 1 | sampled_complete | 461.300 | 452.152–463.764 |
| recovery | 1 | sampled_replay | 231.711 | 230.036–284.400 |
| reliability | 1 | complete | 6.148 | 5.671–6.466 |
| reliability | 1 | assess | 3.518 | 3.253–3.685 |
| reliability | 1 | derive_from_report | 1.283 | 1.220–1.421 |
| reliability | 1 | verified_replay | 2.512 | 2.362–2.553 |
| synthetic | 1 | simplex:prepare | 0.704 | 0.656–0.890 |
| synthetic | 1 | simplex:prepared | 1.027 | 0.809–1.502 |
| synthetic | 1 | simplex:complete | 2.015 | 1.777–2.832 |
| synthetic | 1 | augmented:prepared | 1.258 | 1.185–2.188 |
| synthetic | 1 | augmented:complete | 1.982 | 1.755–2.570 |
| synthetic | 1 | randomization:prepared | 1.473 | 1.311–1.972 |
| synthetic | 1 | randomization:complete | 2.042 | 1.861–2.569 |

| Case | Scale | Stage | Median ms | Range ms |
| --- | --- | --- | --- | --- |
| decision | 1 | draw_binding | 0.140 | 0.137–0.157 |
| decision | 1 | expected_utility | 0.338 | 0.316–0.503 |
| decision | 1 | threshold | 0.370 | 0.341–0.455 |
| decision | 1 | contract_compile | 0.328 | 0.266–0.476 |
| decision | 1 | compiled_execute | 0.652 | 0.621–0.953 |
| decision | 1 | study_to_decision | 1.692 | 1.590–2.306 |
| decision | 1 | quantile | 0.358 | 0.338–0.461 |
| decision | 1 | export | 0.329 | 0.319–0.371 |
| decision | 1 | verified_replay | 0.413 | 0.402–0.620 |
| decision | 4 | draw_binding | 0.153 | 0.147–0.196 |
| decision | 4 | expected_utility | 0.631 | 0.577–0.898 |
| decision | 4 | threshold | 0.640 | 0.581–0.873 |
| decision | 4 | contract_compile | 0.341 | 0.293–0.467 |
| decision | 4 | compiled_execute | 0.833 | 0.741–1.019 |
| decision | 4 | study_to_decision | 2.238 | 1.911–2.533 |
| decision | 4 | quantile | 0.674 | 0.615–0.789 |
| decision | 4 | export | 0.624 | 0.585–0.913 |
| decision | 4 | verified_replay | 0.767 | 0.735–0.879 |
| hawkes | 1 | likelihood | 0.072 | 0.058–0.104 |
| hawkes | 1 | forecast_prepare | 0.456 | 0.436–0.608 |
| hawkes | 1 | fit_one_path | 0.433 | 0.409–0.467 |
| hawkes | 1 | declared_paths | 0.552 | 0.519–0.566 |
| hawkes | 1 | paired_worlds | 2.705 | 2.636–2.990 |
| hawkes | 1 | paired_worlds_and_decision | 2.943 | 2.835–3.354 |
| hawkes | 1 | history_to_decision | 4.194 | 4.028–4.314 |
| hawkes | 4 | likelihood | 0.085 | 0.068–0.109 |
| hawkes | 4 | forecast_prepare | 0.460 | 0.422–0.508 |
| hawkes | 4 | fit_one_path | 0.431 | 0.409–0.452 |
| hawkes | 4 | declared_paths | 1.974 | 1.887–2.004 |
| hawkes | 4 | paired_worlds | 10.605 | 10.454–12.474 |
| hawkes | 4 | paired_worlds_and_decision | 10.963 | 10.322–11.193 |
| hawkes | 4 | history_to_decision | 13.449 | 13.112–14.092 |
| predictive | 1 | gaussian_score | 0.018 | 0.015–0.027 |
| predictive | 1 | held_out | 4.583 | 4.335–23.372 |
| predictive | 1 | export | 0.592 | 0.419–4.106 |
| predictive | 1 | verified_replay | 1.364 | 1.299–1.750 |
| predictive | 4 | gaussian_score | 0.018 | 0.015–0.057 |
| predictive | 4 | held_out | 15.850 | 14.863–29.170 |
| predictive | 4 | export | 0.542 | 0.511–0.738 |
| predictive | 4 | verified_replay | 3.476 | 3.263–4.353 |
| survival | 1 | rmst_prepare | 0.693 | 0.558–0.815 |
| survival | 1 | rmst_point | 1.035 | 0.809–1.280 |
| survival | 1 | rmst_complete | 1.788 | 1.529–2.467 |
| survival | 1 | rmst_entry | 1.146 | 1.085–1.337 |
| survival | 1 | rmst_ipcw | 1.366 | 1.107–1.817 |
| survival | 1 | rmst_interval | 1.657 | 1.498–1.788 |
| survival | 1 | rmst_band | 2.650 | 2.468–3.073 |
| survival | 1 | rmst_export | 0.384 | 0.358–0.478 |
| survival | 1 | rmst_consume | 1.163 | 0.852–1.301 |
| survival | 1 | incidence_point | 1.023 | 0.876–1.518 |
| survival | 1 | incidence_entry | 1.074 | 0.865–1.097 |
| survival | 1 | incidence_ipcw | 1.363 | 1.149–1.688 |
| survival | 1 | incidence_band | 2.855 | 2.721–3.069 |
| survival | 4 | rmst_prepare | 0.911 | 0.771–0.939 |
| survival | 4 | rmst_point | 1.167 | 1.040–1.608 |
| survival | 4 | rmst_complete | 1.975 | 1.695–2.647 |
| survival | 4 | rmst_entry | 1.111 | 0.985–1.371 |
| survival | 4 | rmst_ipcw | 1.199 | 1.024–1.502 |
| survival | 4 | rmst_interval | 3.270 | 3.163–3.453 |
| survival | 4 | rmst_band | 7.113 | 6.885–7.648 |
| survival | 4 | rmst_export | 0.449 | 0.362–0.587 |
| survival | 4 | rmst_consume | 0.859 | 0.834–0.928 |
| survival | 4 | incidence_point | 1.223 | 1.081–1.654 |
| survival | 4 | incidence_entry | 1.073 | 0.967–1.345 |
| survival | 4 | incidence_ipcw | 1.250 | 1.065–1.535 |
| survival | 4 | incidence_band | 7.000 | 6.943–7.940 |
| survival | 16 | rmst_prepare | 1.343 | 1.225–1.420 |
| survival | 16 | rmst_point | 1.137 | 1.033–1.244 |
| survival | 16 | rmst_complete | 2.406 | 2.158–3.428 |
| survival | 16 | rmst_entry | 1.096 | 0.962–1.270 |
| survival | 16 | rmst_ipcw | 1.112 | 0.985–1.433 |
| survival | 16 | rmst_interval | 9.713 | 9.527–9.939 |
| survival | 16 | rmst_band | 24.299 | 23.903–24.633 |
| survival | 16 | rmst_export | 0.407 | 0.360–0.520 |
| survival | 16 | rmst_consume | 1.101 | 0.894–1.216 |
| survival | 16 | incidence_point | 1.133 | 0.987–1.268 |
| survival | 16 | incidence_entry | 1.134 | 1.107–1.274 |
| survival | 16 | incidence_ipcw | 1.147 | 1.071–1.434 |
| survival | 16 | incidence_band | 23.857 | 23.220–24.080 |
| transport | 1 | exact_prepare | 0.908 | 0.808–1.022 |
| transport | 1 | exact_prepared_execute | 1.377 | 1.226–1.821 |
| transport | 1 | exact_complete | 2.102 | 1.958–2.968 |
| transport | 1 | exact_export | 1.821 | 1.763–2.077 |
| transport | 1 | exact_verified_replay | 2.788 | 2.617–3.716 |
| transport | 1 | empirical_prepare | 0.520 | 0.495–0.836 |
| transport | 1 | empirical_point_prepared | 0.312 | 0.292–0.350 |
| transport | 1 | empirical_bootstrap_prepared | 0.826 | 0.755–0.844 |
| transport | 1 | empirical_point | 0.871 | 0.825–1.228 |
| transport | 1 | empirical_bootstrap | 1.176 | 1.150–1.593 |
| transport | 4 | exact_prepare | 1.095 | 0.901–1.169 |
| transport | 4 | exact_prepared_execute | 1.456 | 1.173–1.740 |
| transport | 4 | exact_complete | 2.237 | 2.107–3.290 |
| transport | 4 | exact_export | 2.035 | 1.812–2.305 |
| transport | 4 | exact_verified_replay | 2.953 | 2.750–3.731 |
| transport | 4 | empirical_prepare | 0.712 | 0.650–0.776 |
| transport | 4 | empirical_point_prepared | 0.333 | 0.312–0.495 |
| transport | 4 | empirical_bootstrap_prepared | 0.827 | 0.787–0.913 |
| transport | 4 | empirical_point | 0.996 | 0.924–1.290 |
| transport | 4 | empirical_bootstrap | 1.643 | 1.459–1.752 |

## Tutorials

Peak RSS is the maximum across seven timing runs. The last two columns identify the largest median stage increase in traced Python memory across three separate runs. Native allocations can fall outside the trace. The marketing mix tutorial uses three timing runs and one trace.

| Tutorial | Median ms | Range ms | Peak MiB | Stage | Traced KiB |
| --- | --- | --- | --- | --- | --- |
| application_component | 84.508 | 82.764–88.666 | 153.0 | execute_and_read_claim | 1793.1 |
| beyond_marketing_mix | 44,578.647 | 44,510.733–44,677.218 | 929.2 | materialize_fitted_report | 149415.4 |
| experiment_to_next_study | 138.009 | 136.287–155.138 | 131.7 | materialize_retained_report | 172.4 |
| joint_intervention_program | 35.678 | 34.392–71.349 | 111.1 | materialize_fitted_report | 307.7 |
| observational_study | 1,602.160 | 1,560.042–1,630.524 | 192.0 | weighted_ate_with_bootstrap | 1825.7 |
| programmable_policies | 50.166 | 47.608–56.552 | 111.2 | generate_training_rows_and_fit_gcm | 934.8 |
| replay_and_current_decisions | 23.653 | 23.061–32.144 | 117.8 | withdraw_cluster_and_verify_standing | 14.5 |
| research_from_day_zero | 127.593 | 121.917–219.546 | 161.5 | estimate_pilot | 2067.9 |
| when_assumptions_change | 303.200 | 297.980–309.983 | 168.0 | estimate_january | 1771.9 |

## Python overhead

Medians in milliseconds from [the stage probe](workflow_hotspots/python_regime_rd.py). Size counts regime periods or input rows. The RD override sets the resampling count. Estimation excludes the Python result wrapper.

| Case | Size | Override | Prepare | Estimate | Reasoning slots | Other wrapper |
| --- | --- | --- | --- | --- | --- | --- |
| regime | 2 | None | 1.641 | 0.544 | 0.719 | 0.787 |
| regime | 8 | None | 2.204 | 0.770 | 1.342 | 0.906 |
| regime | 16 | None | 3.061 | 1.071 | 2.251 | 1.185 |
| rd | 1000 | None | 0.828 | 2.926 | 0.326 | 0.566 |
| panel | 1000 | None | 2.426 | 1.399 | 1.161 | 0.581 |
| matching | 1000 | None | 0.910 | 0.943 | 0.268 | 0.539 |
| adjustment | 1000 | None | 0.914 | 0.467 | 0.352 | 0.598 |
| rd | 10000 | None | 1.243 | 24.113 | 0.434 | 0.674 |
| panel | 10000 | None | 18.110 | 11.939 | 8.560 | 1.635 |
| matching | 10000 | None | 1.230 | 5.443 | 0.342 | 0.618 |
| adjustment | 10000 | None | 1.189 | 0.778 | 0.672 | 0.618 |
| matching | 100000 | None | 3.092 | 58.443 | 0.430 | 0.718 |
| rd | 10000 | 0 | 1.236 | 2.038 | 0.413 | 0.594 |
| rd | 10000 | 50 | 1.190 | 7.332 | 0.447 | 0.668 |
| rd | 10000 | 100 | 1.342 | 13.124 | 0.473 | 0.688 |
| rd | 10000 | 200 | 1.361 | 24.851 | 0.470 | 0.708 |

The boundary, column and return probes report median microseconds per call. Return tracing runs separately.

| Probe | Operation | µs | Traced bytes |
| --- | --- | --- | --- |
| boundary | array | 335.21 | — |
| boundary | reverse | 410.71 | — |
| boundary | step | 165.0 | — |
| boundary | broadcast | 403.0 | — |
| boundary | list | 485.37 | — |
| boundary | graph | 2692.83 | — |
| boundary | rolling | 1060.54 | — |
| boundary | dose | 451.0 | — |
| boundary | analysis_weights | 0.34 | — |
| boundary | analysis_row_ids | 0.33 | — |
| boundary | discovery_row_ids | 0.35 | — |
| boundary | vector | 1578.13 | — |
| boundary | categorical | 5336.21 | — |
| columns | argmax | 149.42 | — |
| columns | fortran | 422.67 | — |
| columns | bins | 556.25 | — |
| columns | top_k | 543.83 | — |
| columns | cuped | 222.92 | — |
| columns | stratified | 1361.67 | — |
| columns | binary | 280.71 | — |
| columns | multi | 713.67 | — |
| columns | uplift | 1679.88 | — |
| columns | msm | 1411.54 | — |
| columns | msm_direct | 510.75 | — |
| columns | evalue | 227.21 | — |
| columns | ovb | 565.21 | — |
| columns | mediation | 4950.13 | — |
| columns | prior | 1445.17 | — |
| columns | predictive | 4222.88 | — |
| columns | direct_prior | 385.13 | — |
| columns | direct_predictive | 3423.21 | — |
| columns | ancova | 546.96 | — |
| columns | switchback | 932.83 | — |
| returns | select | 1.944 | 916 |
| returns | name | 0.143 | 54 |
| returns | mean | 0.144 | 0 |
| returns | sd | 0.143 | 0 |
| returns | q025 | 0.143 | 0 |
| returns | q975 | 0.139 | 0 |
| returns | posterior_dict | 58.179 | 192354 |
| returns | contrast | 0.317 | 144 |
| returns | cell | 1.417 | 39088 |
| returns | resumed | 1.325 | 39088 |
| returns | row_ids | 0.513 | 144 |
| returns | dr_ids | 5.225 | 23084 |
| returns | dr_scores | 6.271 | 24520 |
| returns | bayes | 14.725 | 63176 |
| returns | bootstrap | 123.154 | 521928 |
| returns | events | 71.291 | 263392 |
| returns | effect | 77.722 | 48511 |
| returns | predictive | 85.083 | 82246 |
| returns | joint_effect | 78.181 | 24743 |
| returns | joint_predictive | 86.681 | 33991 |
| returns | forecast | 193.875 | 13184 |
| returns | reconcile | 226.834 | 13478 |
| returns | law | 235.043 | 13446 |
| returns | replay | 195.25 | 12384 |

Prepared requests use the same result signature for each invocation. Preparation takes eleven samples. Fresh and retained execution each take 31 samples. All three columns show median microseconds.

| Request | Prepare µs | Fresh µs | Retained µs |
| --- | --- | --- | --- |
| categorical | 118.96 | 2109.17 | 2014.54 |
| vector | 91.46 | 546.46 | 436.75 |
| categorical-9000 | 2598.5 | 5625.08 | 3029.71 |
| vector-6000 | 279.92 | 1201.96 | 901.42 |
| multi-1200 | 330.08 | 2646.67 | 2324.38 |
| survival-1200 | 439.54 | 7486.54 | 7026.58 |
| latent | 97.83 | 392.12 | 266.17 |
| mediation | 105.12 | 468.92 | 352.71 |
| smoother | 120.58 | 234.12 | 156.08 |
| quadratic | 111.75 | 234.33 | 154.38 |
| band | 99.67 | 1757.38 | 1651.83 |
| fixed | 144.88 | 314.62 | 173.38 |
| constancy | 97.67 | 283.62 | 186.0 |
| review-transport | 312.0 | 290.58 | 60.79 |
| review-prior | 403.5 | 395.58 | 87.71 |
| review-policy | 371.38 | 551.83 | 206.38 |
| pilot-saturated | 69.33 | 133.21 | 109.71 |
| pilot-projected | 80.54 | 6122.58 | 6006.04 |

Native record generation uses prepared results. Live records include reasoning slots. Full records include the exported evidence.

| Case | Size | Live ms | Full ms |
| --- | --- | --- | --- |
| regime | 2 | 0.7525 | 1.0919 |
| regime | 8 | 1.8459 | 2.8510 |
| regime | 16 | 3.2443 | 5.1881 |
| rd | 1000 | 0.1761 | 0.1898 |
| panel | 1000 | 1.0700 | 1.2609 |
| matching | 1000 | 0.1681 | 0.1775 |
| adjustment | 1000 | 0.2310 | 0.2453 |
| rd | 10000 | 0.1905 | 0.2002 |
| panel | 10000 | 8.7360 | 10.3924 |
| matching | 10000 | 0.1591 | 0.1708 |
| adjustment | 10000 | 0.5417 | 0.5536 |
| matching | 100000 | 0.1545 | 0.1582 |

The snapshot also contains 45 focused probes under `probes` → `hotspots/`. Each output uses the labels and units defined in its [Python script](workflow_hotspots/). The records and bridge probes retain their output fingerprints.

## Native kernels

Median wall time per call across seven batches. Allocations are measured on one separate instrumented call. Peak extra live bytes measure incremental live allocations within that batch.

The sweep covers 1,907 configurations. For each operation the table shows the configuration with the longest median call in this run. All configurations and batch counts are in `probes` → `native_scaling.csv` in the [snapshot](latest.json).

| Operation | Cases | Configuration | ns/call | Peak extra bytes |
| --- | --- | --- | --- | --- |
| gather | 243 | source_values=8388608;output_values=8388608;pattern=shuffled;stride=2;impl=strided_fallback | 41,561,791.0 | 0 |
| standardize_and_reset | 11 | rows=1048576 | 3,466,000.0 | 0 |
| weighted_sum | 33 | rows=1048576;weights=mostly_zero | 1,041,500.0 | 0 |
| pairwise_l1 | 14 | rows=1536;output_cells=2359296 | 287,417.0 | 0 |
| covariance | 120 | rows=1048576;stride_x=1;stride_y=1;mask=no_mask | 3,018,250.0 | 0 |
| contingency_and_reset | 210 | rows=262144;x_levels=3;y_levels=5;occupancy=heavy_first_cell | 1,025,083.0 | 0 |
| partial_correlation | 640 | rows=8192;conditioners=6;batch=128;impl=native;workspace=reused | 1,404,167.0 | 1058640 |
| gram_xtx | 56 | rows=16384;columns=32 | 1,120,916.0 | 262160 |
| least_squares_qr | 112 | rows=16384;columns=32;workspace=fresh | 6,739,458.0 | 4336160 |
| dag_reachability | 432 | nodes=8192;fanout=8;target=miss;workspace=fresh | 72,375.0 | 33792 |
| survival_risk_set | 24 | arm_rows=2048;endpoint=rmst;delayed_entry=true;ipcw=true | 91,437.5 | 82048 |
| survival_bootstrap_interval | 6 | arm_rows=2048;endpoint=rmst;replicates=299 | 8,756,500.0 | 205712 |
| survival_bootstrap_band | 6 | arm_rows=2048;endpoint=rmst;replicates=399 | 11,303,791.0 | 204376 |

Native capability probes use the inputs exported by the Python workflow fixtures.

| Operation | Calls/batch | ns/call | Allocations | Bytes | Peak extra bytes |
| --- | --- | --- | --- | --- | --- |
| derivative_local_quadratic_influence | 13 | 18,054.5 | 3 | 44800 | 44800 |
| derivative_bias_corrected_influence | 10 | 22,979.1 | 4 | 83200 | 83200 |
| jacobian_gam_fit_fixed_penalty | 3 | 69,014.0 | 59 | 152330 | 85690 |
| jacobian_gam_gradient_at_coordinate | 2048 | 44.3 | 0 | 0 | 0 |
| jacobian_gam_derivative_basis | 1506 | 82.6 | 2 | 128 | 128 |
| fuzzy_rd_local_polynomial_rbc | 10 | 21,941.7 | 43 | 131200 | 44256 |
| regression_kink_local_polynomial_rbc | 7 | 32,821.4 | 67 | 263040 | 48576 |
| synthetic_simplex_with_placebos | 11 | 20,621.2 | 273 | 7107 | 1920 |
| synthetic_exact_randomization | 6 | 38,423.7 | 477 | 13701 | 1955 |
| synthetic_ridge_augmentation | 46 | 4,493.7 | 87 | 4859 | 2139 |
| iv_response_type_bounds | 1 | 149,458.0 | 0 | 0 | 0 |
| iv_read_binary_columns | 1 | 375,625.0 | 67 | 1081158 | 480448 |
| iv_aggregate_and_solve | 1 | 219,125.0 | 0 | 0 | 0 |
| iv_sample_bootstrap_200 | 1 | 57,967,792.0 | 427 | 32189072 | 328000 |
| iv_bayesian_endpoints_400 | 1 | 141,930,542.0 | 438 | 64048656 | 166400 |
| regime_ipw_cumulative_weights | 31 | 7,783.6 | 8 | 10464 | 8448 |
| regime_g_formula_fixed_q_value | 152 | 1,560.3 | 0 | 0 | 0 |
| regime_sequential_dr_backward_score | 33 | 7,428.0 | 1 | 6400 | 6400 |
| regime_crossfit_cells_and_refit_bootstrap_199 | 1 | 765,708.0 | 21 | 24776 | 16328 |
| regime_fixed_q_subject_score_interval | 310 | 768.4 | 0 | 0 | 0 |
| observation_recovery_exact_factor_evaluation | 12 | 18,079.9 | 105 | 10953 | 5812 |
| observation_recovery_two_recovered_effects | 4 | 40,500.0 | 480 | 41948 | 14147 |
| observation_recovery_whole_row_bca_2000 | 1 | 196,963,125.0 | 1201348 | 115914285 | 569252 |
| frontdoor_admg_general_id | 13 | 16,435.8 | 375 | 21328 | 13756 |
| predictive_binary_brier_score_pair_batch | 600 | 83.2 | 1 | 2048 | 2048 |
| predictive_serial_bartlett_variance | 246 | 969.3 | 2 | 4096 | 4096 |
| predictive_empirical_crps_sorted_batch | 23 | 978.3 | 0 | 0 | 0 |
| measurement_exposure_delta_correction | 2048 | 26.4 | 0 | 0 | 0 |
| measurement_detection_interpolated_correction | 76 | 3,116.8 | 1 | 8000 | 8000 |
| measurement_detection_monotone_envelope | 33 | 7,395.2 | 2 | 16000 | 16000 |
| adaptive_group_sequential_boundary_integration | 1 | 558,750.0 | 11 | 14664 | 12168 |
| adaptive_monitoring_boundary_crossing | 2048 | 2.3 | 0 | 0 | 0 |
| decision_reliability_paired_draw_ranking | 7 | 32,988.1 | 60 | 42034 | 21130 |
| decision_reliability_assess | 1 | 913,083.0 | 114 | 109971 | 22329 |
| decision_reliability_derive_intervals | 1 | 936,083.0 | 169 | 193584 | 22329 |

The [kernel limits probe](kernel_limits.rs) uses process CPU time on Darwin. The unit of work depends on the operation.

| Operation | Width | Units | Median ns | Giga units/s | Min ns | Max ns |
| --- | --- | --- | --- | --- | --- | --- |
| preframed_bytes | 8 | 1280214 | 716821.43 | 1.786 | 706448.28 | 723321.43 |
| canonical_bytes | 8 | 1280214 | 813240.00 | 1.574 | 800720.00 | 1282500.00 |
| preframed_bytes | 32 | 5120790 | 2851000.00 | 1.796 | 2819875.00 | 2988000.00 |
| canonical_bytes | 32 | 5120790 | 3220714.29 | 1.590 | 3189571.43 | 3253714.29 |
| preframed_bytes | 64 | 10241558 | 5702500.00 | 1.796 | 5655750.00 | 5801250.00 |
| canonical_bytes | 64 | 10241558 | 6415250.00 | 1.596 | 6365000.00 | 6533250.00 |
| store_bytes | 256 | 524288 | 8636.87 | 60.703 | 8311.59 | 8909.13 |
| pair_bytes | 256 | 524288 | 8730.69 | 60.051 | 8543.36 | 8990.11 |
| store_bytes | 512 | 2097152 | 34294.52 | 61.151 | 34146.76 | 35043.78 |
| pair_bytes | 512 | 2097152 | 34798.26 | 60.266 | 34227.35 | 36180.83 |
| store_bytes | 1024 | 8388608 | 138496.55 | 60.569 | 135006.71 | 144417.27 |
| pair_bytes | 1024 | 8388608 | 136938.78 | 61.258 | 135500.00 | 138331.03 |
| store_bytes | 2048 | 33554432 | 545675.68 | 61.492 | 539289.47 | 560805.56 |
| pair_bytes | 2048 | 33554432 | 550189.19 | 60.987 | 545351.35 | 555694.44 |
| register_updates | 16 | 65536 | 5907.86 | 11.093 | 5876.91 | 5951.80 |
| inverse_updates | 32 | 31744 | 4514.33 | 7.032 | 4467.72 | 4533.54 |
| inverse_updates | 64 | 258048 | 23346.56 | 11.053 | 22993.10 | 45387.76 |
| inverse_updates | 128 | 2080768 | 153603.05 | 13.546 | 151848.48 | 154823.08 |
| inverse_updates | 256 | 16711680 | 1478214.29 | 11.305 | 1473642.86 | 1493000.00 |

## Solver and compiler probes

Laplace fits use seven repetitions. Each fit checks the parameter, covariance and draw bits and diagnostics against an untimed fit.

| Model | Rows | Columns | Fresh workspace | CPU µs | Wall µs |
| --- | --- | --- | --- | --- | --- |
| logit | 20003 | 8 | true | 5401 | 5434 |
| logit | 20003 | 8 | false | 5464 | 5473 |
| logit | 20003 | 32 | true | 20061 | 20114 |
| logit | 20003 | 32 | false | 20235 | 20273 |
| logit | 20003 | 64 | true | 45482 | 45528 |
| logit | 20003 | 64 | false | 45479 | 45550 |
| logit | 1025 | 97 | true | 9318 | 9341 |
| logit | 1025 | 97 | false | 9343 | 9367 |
| gaussian | 20003 | 8 | true | 1498 | 1497 |
| gaussian | 20003 | 8 | false | 1263 | 1266 |
| gaussian | 20003 | 32 | true | 6605 | 6635 |
| gaussian | 20003 | 32 | false | 4429 | 4439 |
| gaussian | 20003 | 64 | true | 14484 | 14528 |
| gaussian | 20003 | 64 | false | 8850 | 8876 |
| gaussian | 1025 | 97 | true | 1945 | 1944 |
| gaussian | 1025 | 97 | false | 1211 | 1210 |

Resampling uses seven processes with byte-identical result streams.

| Resampling | Median µs |
| --- | --- |
| conditional-9-rmst | 1558 |
| conditional-9-cif | 1522 |
| conditional-257-rmst | 4997 |
| conditional-257-cif | 5067 |
| ordinary-rmst-interval | 2111 |
| ordinary-rmst-band | 2799 |
| ordinary-cif-interval | 2130 |
| ordinary-cif-band | 2825 |
| dense-rmst-interval | 2634 |
| dense-rmst-band | 3487 |
| dense-cif-interval | 2591 |
| dense-cif-band | 3500 |
| late-rmst-interval | 2474 |
| late-rmst-band | 3427 |
| late-cif-interval | 2480 |
| late-cif-band | 3418 |
| fixed-rmst-interval | 3514 |
| fixed-rmst-band | 4736 |
| fixed-cif-interval | 3779 |
| fixed-cif-band | 4959 |
| wide-rmst-interval | 19678 |
| wide-rmst-band | 26654 |
| wide-cif-interval | 19932 |
| wide-cif-band | 26944 |
| dcor-31-false | 3 |
| dcor-31-false-prepared | 1 |
| dcor-31-true | 9 |
| dcor-31-true-prepared | 1 |
| dcor-4096-false | 435 |
| dcor-4096-false-prepared | 258 |
| dcor-4096-true | 380 |
| dcor-4096-true-prepared | 231 |
| dcor-65536-false | 8786 |
| dcor-65536-false-prepared | 5544 |
| dcor-65536-true | 8363 |
| dcor-65536-true-prepared | 5361 |

| Factors | Construction µs | Evaluator compile µs |
| --- | --- | --- |
| 512 | 81 | 44 |
| 2048 | 320 | 179 |
| 8192 | 1335 | 690 |

| Compiler route | Median ns | Allocations | Bytes | Peak extra bytes |
| --- | --- | --- | --- | --- |
| resident_linear_100000x32 | 3323833 | 600 | 28229154 | 28115628 |
| aipw_batch_deferred_16 | 5297750 | 57396 | 9133240 | 943401 |
| cpdag_posterior_1_samples_one_structure | 32958 | 441 | 102725 | 31856 |
| cpdag_posterior_64_samples_one_structure | 47667 | 441 | 115507 | 32360 |
| static_pag_256_nodes | 91069666 | 252235 | 57243519 | 106824 |
| dag_wire_reverse_chain_4096_nodes | 456000 | 8262 | 1122868 | 791224 |
| longitudinal_history_20000x8 | 7192708 | 2 | 8256 | 8192 |
| portable_study_save_512x8 | 1147917 | 4515 | 2149215 | 323058 |
| portable_study_open_512x8 | 1037334 | 4159 | 2181353 | 296500 |
| mixed_latent_free_response_128_nodes | 98375 | 1272 | 162390 | 54787 |

Native preparation includes retained estimation. First and repeated record creation are timed separately. The probe checks encoded record bytes across twelve measurements and two warmups.

| Case | Prepare and estimate ms | First record ms | Repeated record ms |
| --- | --- | --- | --- |
| panel-1000 | 1.781916 | 0.627625 | 0.524354 |
| panel-10000 | 16.747979 | 5.839230 | 5.049666 |
| regime-2 | 0.651374 | 0.251000 | 0.244875 |
| regime-8 | 1.293688 | 0.558000 | 0.536126 |
| regime-16 | 2.078667 | 0.948084 | 0.920167 |

| Event stage | Paths | Median µs |
| --- | --- | --- |
| prepared_likelihood | 0 | 10.458 |
| fit_one_path | 1 | 329.292 |
| prepare_declared_forecast | 256 | 40.708 |
| declared_paths | 256 | 447.916 |
| paired_worlds | 256 | 2107.125 |
| paired_worlds_and_decision | 256 | 2175.084 |
| declared_paths | 1024 | 1765.75 |
| paired_worlds | 1024 | 8623.333 |
| paired_worlds_and_decision | 1024 | 8586.958 |
