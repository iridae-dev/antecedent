# Benchmark coverage by capability

The 3.2.0 benchmark coverage is mapped to Antecedent’s [capability inventory](../../docs/capabilities.md) and [supported analysis families](../../docs/supported-analyses.md). The table records the published measurements for each area and the limits of their coverage. Each link refers to a specific fixture and measurement boundary.

| Area | Measured route or composition | Measured operation or implementation | Limits of published coverage |
| --- | --- | --- | --- |
| Data ingest, missingness and column handling | [Projected Parquet to validated answer, resident inputs, updates and capacity](README.md#public-workflows-and-memory) | [Nullable Arrow/IPC materialization](cpu-cache-bandwidth.md#nullable-table-preparation), [gather and masked reductions](native-scaling-results.md) | Wider join, sort and group workloads and matched-route zero-copy versus copied comparisons. |
| Study compiler, plan handling and staged execution | [Compile and execute seven route families on matched inputs](native-results.md#compiler-and-execution-on-identical-route-fixtures) | [Expression lowering, plan encoding, replay and allocation traffic](README.md#compiler-and-plan-handling) | Separate dispatch and lowering timings in the specialist compilers for decisions, transport, survival and adaptive studies. |
| Graph primitives | [Discovery with changed evidence and graph review](tutorial-results.md#when-assumptions-change) | [DAG search by size, topology, target and workspace](native-scaling-results.md), [mixed/PAG separation and traversal](native-results.md#algorithm-and-scientific-unit-timings) | Stage timings for graph mutation, latent projection and class completion within a complete discovery or identification route. |
| Discovery and graph uncertainty | [PC review, graph drift, bootstrap stability and FCI](tutorial-results.md#when-assumptions-change) | [PCMCI and conditional-independence tests](native-results.md#algorithm-and-scientific-unit-timings), [graph-posterior sampling and publication](mcmc-performance.md) | Matched timings for skeleton search, orientation and graph-class publication, including LPCMCI and multi-context routes. |
| Identification and evidence repair | [Unidentified claims and repair ranking](tutorial-results.md#when-assumptions-change), [front-door distribution](capability-gap-results.md#front-door-identification) | [Minimal backdoor, recursive ID, sparse districts and hedge](native-results.md#algorithm-and-scientific-unit-timings), [front-door ADMG identification and allocation](capability-gap-results.md#front-door-identification) | Path-specific identification, nontrivial PAG/class enumeration and same-route repair-search scaling. |
| Static frequentist estimation and learners | [Weighted ATE, AIPW, regression and imputation](tutorial-results.md#observational-study), [DML and validation](README.md#scientific-units) | [Propensity bootstrap and matching](native-results.md#algorithm-and-scientific-unit-timings), [Gram and QR operations](native-scaling-results.md), [native cross-fit learners](3.2.0-review.md) | Separate timings for covariate projection, nuisance fitting, overlap checks and score aggregation on matched DML and overlap workflows. |
| Bayesian inference and posterior laws | [Conjugate, Laplace, HMC, posterior contrasts, sequential Bayes](README.md#bayesian-inference) | [Samplers, diagnostics, publication and posterior evaluation](README.md#samplers-diagnostics-publication-and-posterior-evaluation) | Matched fit, posterior functional evaluation and artifact timings across additional likelihoods and interval families, including graph-class mixtures. |
| Dose, conditional and derivative responses | [Dose grids and two-dose decision](route-stage-results.md#decisions), [conditional effects and scalar and multivariate derivative routes](capability-gap-results.md#response-derivatives) | [Kennedy curve and band](native-results.md#algorithm-and-scientific-unit-timings), [local quadratic influence, bias correction, GAM fit, basis and gradient](capability-gap-results.md#response-derivatives) | Separate timings for cross-fit nuisance estimates, conditional score aggregation and derivative bands in matched routes. |
| Temporal response and mediation | [Matched temporal and mediation compile/execute routes](native-results.md#compiler-and-execution-on-identical-route-fixtures) | [Sustained windows, multi-horizon response and Bayesian mediation](native-results.md#algorithm-and-scientific-unit-timings) | Matched route timings and native memory for conditional pulses and sustained effects, fixed-window observation policies and temporal class uncertainty. |
| Longitudinal regimes and treatment policy evaluation | [IPW, supplied-Q and fitted-Q g-formula, sequential DR and artifact replay](capability-gap-results.md#longitudinal-regimes) | [Cumulative weights, supplied-Q scoring, backward DR scores and 199 whole-subject refits](capability-gap-results.md#longitudinal-regimes) | Fitted treatment and censoring models, longer histories, dynamic or stochastic policy evaluation and longitudinal TMLE. |
| Quasi-experimental methods and matching | [DiD and public panel fits](3.2.0-review.md#public-python-workflows), [fuzzy RD/kink, synthetic control and binary IV](capability-gap-results.md#quasi-experimental-methods) | [Panel projection/Gram and fixed effects](3.2.0-review.md#fixed-effects-and-sensitivity-probes), [exact matching](native-results.md#algorithm-and-scientific-unit-timings), [local robust bias correction, donor fit, randomization, augmentation and IV bounds inference](capability-gap-results.md#quasi-experimental-methods) | History-matched inference, later panel estimators, and distinct IV and local-ratio inference designs. |
| Randomized designs and interference | [Study design, randomized estimates and factorial follow-up](tutorial-results.md#research-from-day-zero), [network interference example](README.md#complete-public-examples) | [Cluster interference simulation and native EVSI](native-results.md#algorithm-and-scientific-unit-timings) | Coverage across cluster counts and assignments, with separate timings for draw generation, exposure mapping and contrast and interval publication on matched inputs. |
| Survival and competing risks | [Prepare, estimate, and consume survival artifacts at three subject counts](survival-results.md#public-route-stages) | [Risk sets, delayed entry, fixed weighting and bootstrap/band allocation](survival-results.md#native-risk-sets-and-resampling) | Scaling by distinct event times, and native memory for fitted censoring and standardization variants. |
| Observation, selection and measurement error | [Complete-case estimates and imputation](tutorial-results.md#observational-study), [exact and sampled observation recovery](capability-gap-results.md#observation-recovery), [binary exposure and imperfect detection correction](capability-gap-results.md#measurement-error) | [Exact factor evaluation, sampled BCa and verified wire recovery](capability-gap-results.md#observation-recovery), [exposure correction and detection interpolation and envelopes](capability-gap-results.md#measurement-error) | Latent measurement, repeated or proxy measurement error, and recovery under distinct dependent missingness patterns. |
| Multi-population transport and external estimators | [Two-source exact response, empirical transport, and provider handoff](route-stage-results.md#transport) | [Classical identification, catalog search, exact evaluation, bootstrap and native heap](native-results.md#allocation-measurements) | Scaling across heterogeneous source catalogs and transport functionals. Separate timing for learned provider callbacks, adaptation, provenance validation and conditional transport. |
| Structural models, counterfactuals and policy programs | [Fit, forecast, paired policy replay, compile/rebind and callback](tutorial-results.md#programmable-policies) | [Counterfactual prediction, million-unit batches and policy sampling](native-results.md#algorithm-and-scientific-unit-timings) | Matched timings for abduction, action and prediction inside nested, path-specific and temporal counterfactual routes. |
| Cyclic and continuous dynamics | [Cyclic effects, fitting, discovery, ODE/SDE and replay](README.md#capability-compositions) | [Specialized equilibrium and fit cases](3.2.0-follow-up.md#cyclic-and-panel-fits) | Separate timings and allocations for solving, trajectory integration and path and functional retention on the same larger inputs. |
| Hawkes and event processes | [History to forecast, paired worlds and a decision](route-stage-results.md#hawkes-event-processes) | [Likelihood, fit, simulation and world integration with heap traffic](route-stage-results.md#native-timing-and-allocation) | Marked and multitype Hawkes, recursive refits, assessment, sequential updating, and screening of excitation alternatives. |
| Joint interventions and joint-law propagation | [Joint program fit, assignment checks, retargeting, experimental update and decision](tutorial-results.md#beyond-marketing-mix) | [Shared-draw contrast, report construction and replay](tutorial-results.md#joint-interventions) | Separate optimizer, sampler and propagation timings within one panel fit, plus native allocation measurements for cross-source dependence and invalidation and refresh. |
| Predictive assessment and forecasting | [Gaussian held-out scores, diagnostics and artifact verification](route-stage-results.md#predictive-assessment), [rolling Bernoulli and held-out ensemble assessment](capability-gap-results.md#predictive-laws) | [Gaussian CRPS](route-stage-results.md#predictive-assessment), [Brier batch, Bartlett variance and sorted ensemble CRPS](capability-gap-results.md#predictive-laws) | Diagnostic aggregation, other dependence and score families, and nowcast stages. |
| Attribution, validation and sensitivity | [Complete refutation, attribution and causal assumption drift](README.md#individual-refutations) | [Individual refuters, Shapley and mechanism refit measurements](native-results.md) | Matched mechanism fitting and reference distribution timings within attribution routes, plus additional sensitivity regions and anomaly variants. |
| Decisions, preferences and study design | [Compiled, paired-draw and replayed decisions with experimental updates](route-stage-results.md#decisions), [reliability analysis and verification](capability-gap-results.md#decision-reliability) | [Native inverse decisions and exact/Monte Carlo EVSI](native-results.md#algorithm-and-scientific-unit-timings), [ranking, reliability and selection-corrected intervals](capability-gap-results.md#decision-reliability) | Native allocation by contract stage, larger trade-off and multi-study sources, and preference learning. |
| Incremental state, recalculation and adaptive inference | [Retained refresh and experimental conditioning](tutorial-results.md#experiment-to-next-study), [three-look monitoring, final analysis, export and replay](capability-gap-results.md#adaptive-monitoring) | [Native append and allocations](native-results.md#allocations-across-preparation-estimation-interoperability-and-replay), [resource admission](README.md#public-workflows-and-memory), [boundary construction and crossing](capability-gap-results.md#adaptive-monitoring) | Change propagation and cache invalidation from snapshot through recalc, adaptive policy updates, resume and checkpoint scaling. |
| Artifacts, provider interoperability and evidence ledgers | [Independent consumer, history replay and source withdrawal](tutorial-results.md#replay-and-current-decisions) | [Compiler wire decode, compiled-study encoding and allocation](README.md#compiler-and-plan-handling), [I/O and artifact memory](README.md#public-workflows-and-memory) | Separate hashing, parsing, verification, recomputation and retained-size measurements across producer families. Revision and authority checking on larger evidence graphs. |

The native sweeps measure shared kernels in isolation. Linked route measurements describe the stages observed in those workflows.

## Exact unit identities in the raw results

At this revision the compiled [unit inventory](../../assurance/unit_index.json) lists **3,942 units**, of which **3,915 publish a product**. The report below counts exact unit IDs carried by the raw runtime benchmarks. It gives direct attribution to those published units. Many benchmark rows report a route, operation or kernel name without carrying the compiler’s unit ID, so the exact-ID count is a documented lower bound on attribution. The table above records coverage by capability family. The registry’s separate measurement evidence relates to scientific claims and support.

Run [coverage_inventory.py](coverage_inventory.py) to regenerate the denominator and match the emitted IDs. The table covers each matrix query, graphless family, capability prefix and interval-construction group by name.

| Inventory group | Product-publishing units | Raw benchmark unit IDs |
| --- | ---: | ---: |
| capability / `associational` | 20 | 0 |
| capability / `categorical_posterior_candidate` | 1 | 0 |
| capability / `cyclic` | 7 | 0 |
| capability / `design_based` | 140 | 0 |
| capability / `discovery` | 10 | 0 |
| capability / `graph_imputation` | 15 | 0 |
| capability / `joint_panel` | 7 | 0 |
| capability / `planning` | 21 | 0 |
| capability / `propagation_chain` | 156 | 0 |
| capability / `raw_native` | 15 | 2 |
| capability / `static_effect` | 4 | 0 |
| capability / `static_response` | 1 | 0 |
| capability / `structural` | 117 | 1 |
| capability / `temporal` | 20 | 1 |
| construction / `AnomalyAttribution` | 9 | 0 |
| construction / `ChangeAttribution` | 9 | 0 |
| construction / `Counterfactual` | 9 | 0 |
| construction / `InterventionResponse` | 54 | 0 |
| construction / `PulseEffect` | 54 | 0 |
| construction / `ResponseCurve` | 51 | 0 |
| construction / `SustainedEffect` | 54 | 0 |
| graphless / `association` | 6 | 0 |
| graphless / `complier_effect` | 3 | 0 |
| graphless / `continuous_dose_policy` | 2 | 0 |
| graphless / `difference_in_differences` | 13 | 0 |
| graphless / `history_match` | 2 | 0 |
| graphless / `interference` | 4 | 0 |
| graphless / `iv_bounds` | 2 | 1 |
| graphless / `local_polynomial_ratio` | 11 | 2 |
| graphless / `longitudinal_regime` | 12 | 3 |
| graphless / `policy_value` | 9 | 0 |
| graphless / `randomized_effect` | 19 | 0 |
| graphless / `sequential_contrast` | 2 | 0 |
| graphless / `survival` | 14 | 2 |
| graphless / `synthetic_control` | 4 | 0 |
| graphless / `temporal_design` | 32 | 0 |
| matrix / `AnomalyAttribution` | 144 | 0 |
| matrix / `AverageDerivative` | 144 | 1 |
| matrix / `AverageEffect` | 156 | 3 |
| matrix / `ChangeAttribution` | 144 | 0 |
| matrix / `ConditionalEffect` | 90 | 1 |
| matrix / `Counterfactual` | 144 | 0 |
| matrix / `DirectionalDerivative` | 144 | 1 |
| matrix / `Elasticity` | 144 | 1 |
| matrix / `InterferenceQuery` | 144 | 0 |
| matrix / `InterventionResponse` | 150 | 0 |
| matrix / `InterventionalDistribution` | 144 | 1 |
| matrix / `MediationEffect` | 90 | 0 |
| matrix / `NestedCounterfactualEffect` | 144 | 0 |
| matrix / `PathSpecificEffect` | 144 | 0 |
| matrix / `PointDerivative` | 144 | 1 |
| matrix / `PulseEffect` | 72 | 0 |
| matrix / `ResponseCurve` | 144 | 0 |
| matrix / `ResponseJacobian` | 144 | 1 |
| matrix / `SemiElasticity` | 144 | 1 |
| matrix / `SustainedEffect` | 72 | 0 |
| matrix / `TemporalConditionalPulse` | 72 | 0 |
| matrix / `TemporalConditionalSustained` | 72 | 0 |
| matrix / `TemporalMediationEffect` | 72 | 0 |
| matrix / `TransportQuery` | 144 | 0 |
| **Total** | **3,915** | **23** |

- `capability:raw_native.randomized_cumulative_incidence_ipcw`
- `capability:raw_native.randomized_survival_ipcw`
- `capability:structural.event_process`
- `capability:temporal.synthetic_control_point`
- `graphless:iv_bounds:binary_instrument:posterior_endpoint_quantiles:identified_set_endpoints_95_posterior_quantiles`
- `graphless:local_polynomial_ratio:fuzzy_jump:local_quadratic_cubic_rbc_hc0_delta:pointwise_95_normal_interval`
- `graphless:local_polynomial_ratio:regression_kink:local_quartic_slope_rbc_hc0_delta:pointwise_95_normal_interval`
- `graphless:longitudinal_regime:known_sequential_randomized_declared_retention:retention_weighted_sequential_ipw_scores:pointwise_95_normal_interval`
- `graphless:longitudinal_regime:known_sequential_randomized_two_period:fixed_known_q_g_formula_scores:conditional_q_pointwise_95_normal_interval`
- `graphless:longitudinal_regime:known_sequential_randomized_two_period:subject_excluded_q_sequential_dr_scores:conditional_q_pointwise_95_normal_interval`
- `graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals`
- `graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band`
- `matrix:AverageDerivative/Dag/explicit/Frequentist/none`
- `matrix:AverageEffect/Dag/explicit/Bayesian/none`
- `matrix:AverageEffect/Dag/explicit/Frequentist/full`
- `matrix:AverageEffect/Dag/explicit/Frequentist/none`
- `matrix:ConditionalEffect/Dag/explicit/Frequentist/none`
- `matrix:DirectionalDerivative/Dag/explicit/Frequentist/none`
- `matrix:Elasticity/Dag/explicit/Frequentist/none`
- `matrix:InterventionalDistribution/Admg/explicit/Frequentist/none`
- `matrix:PointDerivative/Dag/explicit/Frequentist/none`
- `matrix:ResponseJacobian/Dag/explicit/Frequentist/none`
- `matrix:SemiElasticity/Dag/explicit/Frequentist/none`
