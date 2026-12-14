# Benchmark coverage by capability

The **3.2.0 tip** evidence follows Antecedent’s [capability inventory](../../docs/capabilities.md) and [supported analysis families](../../docs/supported-analyses.md). The table shows where a reader can trace a complete route down to an operation or implementation, and where the report still has a hole. A linked result covers the named fixture. Other estimands, providers, input sizes, and inference methods in that family keep their own measurement status.

| Area | Measured route or composition | Measured operation or implementation | Remaining depth |
| --- | --- | --- | --- |
| Data ingest, missingness and column handling | [Projected Parquet to validated answer, resident inputs, updates and capacity](README.md#public-workflows-and-memory) | [Nullable Arrow/IPC materialization](cpu-cache-bandwidth.md#nullable-table-preparation), [gather and masked reductions](native-scaling-results.md) | Join, sort and group on wider real input shapes. Match zero-copy and copied paths to the same complete workload. |
| Study compiler, plan handling and staged execution | [Compile and execute seven route families on matched inputs](native-results.md#compiler-and-execution-on-identical-route-fixtures) | [Expression lowering, plan encoding, replay and allocation traffic](README.md#compiler-and-plan-handling) | Separate dispatch and lowering inside the specialist compilers for decisions, transport, survival and adaptive studies on their own fixtures. |
| Graph primitives | [Discovery with changed evidence and graph review](tutorial-results.md#when-assumptions-change) | [DAG search by size, topology, target and workspace](native-scaling-results.md), [mixed/PAG separation and traversal](native-results.md#algorithm-and-scientific-unit-timings) | Attribute time to graph mutation, latent projection and class completion inside a complete discovery or identification route. |
| Discovery and graph uncertainty | [PC review, graph drift, bootstrap stability and FCI](tutorial-results.md#when-assumptions-change) | [PCMCI and conditional-independence tests](native-results.md#algorithm-and-scientific-unit-timings), [graph-posterior sampling and publication](mcmc-performance.md) | Separate skeleton search, orientation and graph-class publication on the same fixtures, including LPCMCI and multi-context routes. |
| Identification and evidence repair | [Unidentified claims, alternative structural readings and repair ranking](tutorial-results.md#when-assumptions-change) | [Minimal backdoor, recursive ID, sparse districts and hedge](native-results.md#algorithm-and-scientific-unit-timings) | Add front-door and path-specific identification, nontrivial PAG/class enumeration and same-route repair-search scaling. |
| Static frequentist estimation and learners | [Weighted ATE, AIPW, regression and imputation](tutorial-results.md#observational-study), [DML and validation](README.md#scientific-units) | [Propensity bootstrap and matching](native-results.md#algorithm-and-scientific-unit-timings), [Gram and QR operations](native-scaling-results.md), [native cross-fit learners](3.2.0-review.md) | Isolate covariate projection, nuisance fitting, overlap checks and score aggregation in the same DML and overlap workflows. |
| Bayesian inference and posterior laws | [Conjugate, Laplace, HMC, posterior contrasts, sequential Bayes](README.md#bayesian-inference) | [Samplers, diagnostics, publication and posterior evaluation](README.md#samplers-diagnostics-publication-and-posterior-evaluation) | Match fit, posterior functional evaluation and artifact cost for more likelihoods and interval families, including graph-class mixtures. |
| Dose, conditional and derivative responses | [Dose grids, temporal response examples and the two-dose decision](route-stage-results.md#decisions) | [Kennedy curve and simultaneous band](native-results.md#algorithm-and-scientific-unit-timings) | Conditional effects, point/average derivatives, directional derivatives, response Jacobians, elasticity and semi-elasticity need their own stage results. |
| Temporal response and mediation | [Matched temporal and mediation compile/execute routes](native-results.md#compiler-and-execution-on-identical-route-fixtures) | [Sustained windows, multi-horizon response and Bayesian mediation](native-results.md#algorithm-and-scientific-unit-timings) | Conditional pulses and sustained effects, fixed-window observation policies and temporal class uncertainty need matched route and native memory evidence. |
| Longitudinal regimes and treatment policy evaluation | [Regime-value and policy-value executable examples](README.md#complete-public-examples) | [Temporal estimators and policy execution](native-results.md#algorithm-and-scientific-unit-timings) | Measure longitudinal IPW, g-formula and AIPW/longitudinal TMLE stages and resampling directly. Policy simulation is a different computation from policy value estimation. |
| Quasi-experimental methods and matching | [DiD workflow and public panel fits](3.2.0-review.md#public-python-workflows) | [Panel projection/Gram and fixed-effects probes](3.2.0-review.md#fixed-effects-and-sensitivity-probes), [exact matching](native-results.md#algorithm-and-scientific-unit-timings) | Matched native/public routes for IV, regression discontinuity/kink, synthetic control, history matching and later panel estimators. |
| Randomized designs and interference | [Study design, randomized estimates and factorial follow-up](tutorial-results.md#research-from-day-zero), [network interference example](README.md#complete-public-examples) | [Cluster interference simulation and native EVSI](native-results.md#algorithm-and-scientific-unit-timings) | Cross cluster counts and assignment designs. Separate draw generation, exposure mapping and contrast/interval publishing on the same input. |
| Survival and competing risks | [Prepare, estimate, and consume survival artifacts at three subject counts](survival-results.md#public-route-stages) | [Risk sets, delayed entry, fixed weighting and bootstrap/band allocation](survival-results.md#native-risk-sets-and-resampling) | Scale distinct event times and add fitted censoring/standardization, with native memory across those variants. |
| Observation, selection and measurement error | [Complete-case estimates, imputation and a missing-outcome sensitivity example](tutorial-results.md#observational-study) | [Regime-specific selection and sensitivity probes](README.md#scientific-units) | Direct timings and allocation for observation recovery, latent measurement, dependent missingness and repeated/proxy measurement error. |
| Multi-population transport and external estimators | [Two-source exact response, empirical transport, and provider handoff](route-stage-results.md#transport) | [Classical identification, catalog search, exact evaluation, bootstrap and native heap](native-results.md#allocation-measurements) | Scale heterogeneous source catalogs and transport functionals. Isolate learned provider callbacks, adaptation, provenance validation, and conditional transport. |
| Structural models, counterfactuals and policy programs | [Fit, forecast, paired policy replay, compile/rebind and callback](tutorial-results.md#programmable-policies) | [Counterfactual prediction, million-unit batches and policy sampling](native-results.md#algorithm-and-scientific-unit-timings) | Match abduction, action and prediction inside nested, path-specific and temporal counterfactual routes. |
| Cyclic and continuous dynamics | [Cyclic effects, fitting, discovery, ODE/SDE and replay](README.md#capability-compositions) | [Specialized equilibrium and fit cases](3.2.0-follow-up.md#cyclic-and-panel-fits) | Attribute allocations and time to solving, trajectory integration and path/functional retention on the same larger representative inputs. |
| Hawkes and event processes | [History to forecast, paired worlds and a decision](route-stage-results.md#hawkes-event-processes) | [Likelihood, fit, simulation and world integration with heap traffic](route-stage-results.md#native-timing-and-allocation) | Marked and multitype Hawkes, recursive refits, assessment, sequential updating, and screening of excitation alternatives. |
| Joint interventions and joint-law propagation | [Joint program fit, assignment checks, retargeting, experimental update and decision](tutorial-results.md#beyond-marketing-mix) | [Shared-draw contrast, report construction and replay](tutorial-results.md#joint-interventions) | Isolate the panel optimizer, sampler and propagation phases under one fit. Add cross-source dependence and invalidation/refresh scaling with native allocator evidence. |
| Predictive assessment and forecasting | [Held-out scores, diagnostics and artifact verification](route-stage-results.md#predictive-assessment) | [One Gaussian CRPS call](route-stage-results.md#predictive-assessment) | Isolate batched scoring, uncertainty and diagnostics. Add other predictive laws on the tip, dependence modes, rolling assessment and nowcast stages. |
| Attribution, validation and sensitivity | [Complete refutation, attribution and causal assumption drift](README.md#individual-refutations) | [Individual refuters, Shapley and mechanism refit measurements](native-results.md) | Match mechanism fitting and reference distribution to attribution runtime. Extend directly measured sensitivity regions and anomaly variants. |
| Decisions, preferences and study design | [Compiled, paired-draw and replayed decisions with experimental updates](route-stage-results.md#decisions) | [Native inverse decisions and exact/Monte Carlo EVSI](native-results.md#algorithm-and-scientific-unit-timings) | Native allocation by contract stage, larger trade-off and multi-study sources, preference learning, and decision reliability or confidence construction. |
| Incremental state, recalculation and adaptive inference | [Retained refresh, experimental conditioning and utility reuse](tutorial-results.md#experiment-to-next-study) | [Native append and allocations](native-results.md#allocations-across-preparation-estimation-interoperability-and-replay), [resource admission](README.md#public-workflows-and-memory) | Check change propagation and cache invalidation from snapshot through complete recalc. Add adaptive looks, resume, persistence and checkpoint scaling. |
| Artifacts, provider interoperability and evidence ledgers | [Independent consumer, history replay and source withdrawal](tutorial-results.md#replay-and-current-decisions) | [Compiler wire decode, compiled-study encoding and allocation](README.md#compiler-and-plan-handling), [I/O and artifact memory](README.md#public-workflows-and-memory) | Isolate hashing, parse, verification, actual recomputation and retained bytes across producer families. Benchmark revision and authority checking on larger evidence graphs. |

A shared kernel measured in the native sweeps remains a standalone control until a matched workflow measures its contribution. An estimator or scientific unit that lacks a result remains a separate gap.

## Exact unit identities in the raw results

At this revision the compiled [unit inventory](../../assurance/unit_index.json) lists **3,942 units**, of which **3,915 publish a product**. The report below counts exact unit IDs carried by the raw runtime benchmarks. It gives direct attribution to those published units. Many benchmark rows report a route, operation or kernel name without carrying the compiler’s unit ID, so the exact-ID count is a documented lower bound on attribution. Read family-level coverage from the table above. The registry’s separate measurement evidence relates to scientific claims and support.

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
| capability / `temporal` | 20 | 0 |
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
| graphless / `iv_bounds` | 2 | 0 |
| graphless / `local_polynomial_ratio` | 11 | 0 |
| graphless / `longitudinal_regime` | 12 | 0 |
| graphless / `policy_value` | 9 | 0 |
| graphless / `randomized_effect` | 19 | 0 |
| graphless / `sequential_contrast` | 2 | 0 |
| graphless / `survival` | 14 | 2 |
| graphless / `synthetic_control` | 4 | 0 |
| graphless / `temporal_design` | 32 | 0 |
| matrix / `AnomalyAttribution` | 144 | 0 |
| matrix / `AverageDerivative` | 144 | 0 |
| matrix / `AverageEffect` | 156 | 3 |
| matrix / `ChangeAttribution` | 144 | 0 |
| matrix / `ConditionalEffect` | 90 | 0 |
| matrix / `Counterfactual` | 144 | 0 |
| matrix / `DirectionalDerivative` | 144 | 0 |
| matrix / `Elasticity` | 144 | 0 |
| matrix / `InterferenceQuery` | 144 | 0 |
| matrix / `InterventionResponse` | 150 | 0 |
| matrix / `InterventionalDistribution` | 144 | 0 |
| matrix / `MediationEffect` | 90 | 0 |
| matrix / `NestedCounterfactualEffect` | 144 | 0 |
| matrix / `PathSpecificEffect` | 144 | 0 |
| matrix / `PointDerivative` | 144 | 0 |
| matrix / `PulseEffect` | 72 | 0 |
| matrix / `ResponseCurve` | 144 | 0 |
| matrix / `ResponseJacobian` | 144 | 0 |
| matrix / `SemiElasticity` | 144 | 0 |
| matrix / `SustainedEffect` | 72 | 0 |
| matrix / `TemporalConditionalPulse` | 72 | 0 |
| matrix / `TemporalConditionalSustained` | 72 | 0 |
| matrix / `TemporalMediationEffect` | 72 | 0 |
| matrix / `TransportQuery` | 144 | 0 |
| **Total** | **3,915** | **8** |

- `capability:raw_native.randomized_cumulative_incidence_ipcw`
- `capability:raw_native.randomized_survival_ipcw`
- `capability:structural.event_process`
- `graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals`
- `graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band`
- `matrix:AverageEffect/Dag/explicit/Bayesian/none`
- `matrix:AverageEffect/Dag/explicit/Frequentist/full`
- `matrix:AverageEffect/Dag/explicit/Frequentist/none`
