# Cross-language naming dictionary

Rust and Python expose the **same capabilities** with idiomatic shapes on each side;
neither API is a transliteration of the other. This page says where each Python name lives
(root, stage module or narrower module) and maps each capability to its Rust and Python
spelling. In the capability and identity tables, each row is one capability: read across for
the Rust entry point and the Python entry point that reach it.

## The shape

The day-1 lifecycle is one immutable chain: prepare, estimate, branch, export.

- `prepare(data, graph=..., query=..., inference=..., execution=...)` — validate, identify and own the inputs; nothing is fitted. Returns an immutable prepared study (`study.inspect()`, `study.report()`).
- `estimate(study)` — execute once and return a typed `Outcome` (`.value`, `.answer`, `.inspect()`, `.export()`, `.refusal`). The study is unchanged, so executing it again gives an independent outcome.
- `rebind(study, data=...)` / `reconfigure(study, ...)` — branch a new immutable study on new observations or new declarations; `branch.reuse` names what was retained or invalidated.
- `analyze(data, ...)` — the one-shot `estimate(prepare(...))`; the outcome retains its study as `outcome.study`.
- `load(artifact, expected=...)` — check that a portable execution is intact and return its recorded outcome; nothing is recomputed unless you pass `replay=True` or call `.replay()`.
- `identify(graph=..., query=...)` — identify only; the staged `Identification` continues with `.prepare(data, ...)` or the one-shot `.estimate(data, ...)`.

Scientific declarations go in `inference=Frequentist(...)` / `Bayesian(...)` (bootstrap or draws, `profile=`); seed, threads, cancellation, resource limits and observers go in one reusable `execution=Execution(...)`. A valid question that the declared structure cannot answer returns an `Outcome` with a typed `refusal` (or, with `on_refusal="describe"`, the same refusal beside a labelled `associational` outcome and an `evidence_plan`); invalid arguments and operational failures raise.

## Where a name lives

The root namespace (`import antecedent`) has an explicit `__all__` contract. Specialized families live on their stage modules; the namespace tests check the exported names directly.

The `experiment`, `factorial`, `policy`, `quasi`, and `survival` stage
modules add point-only randomized experiment, factorial, held-out policy,
DiD, staggered event-study, switchback, and survival utilities. `SwitchbackDesign` and
`SwitchbackEffect` describe unit-period assignments with known marginal
probabilities. Their native ITT estimator allows arbitrary dependence within
each sequence and uses an independent-sequence cluster sandwich standard
error; it requires at least two sequences and both arms observed across the
full schedule, and assumes no carryover from earlier assignments.
`SwitchbackEffect` also uses retained `analyze`, preserving sequence and
period identity. Its supported sequence-level Student interval has an exact
graphless support; sparse schedules remain point-only.
`experiment.ComplierEffect` adds the retained Bernoulli encouragement
CACE/LATE query with observed receipt, a positive first stage, and no interval;
its result is also outside the support matrix.
`FactorialRandomization` carries fixed four-cell 2×2 assignment through the
retained `RandomizedEffect` analysis. The result reports both marginal main
effects and their interaction with separate conservative cellwise variances;
it remains outside the support matrix and reports no interval.
`MultiArmExperimentDesign` carries three or more actions and their known
row-level assignment probabilities through retained `RandomizedEffect`
analysis. The result reports all action contrasts to the reference arm with
covariance-free variance bounds, observed arm support, and no interval or
support-matrix support.
`RandomizedEffect(..., ancova_covariates=("x1", "x2"))` complements
one-covariate CUPED with multiple pre-treatment covariates for independent
Bernoulli assignment. The query and artifact retain the covariate identities
and report point-only HC0 uncertainty. Same-sample CUPED is
`estimated_cuped=EstimatedCUPED(...)` on the same query.
The supported trial-IPW cell is
`antecedent.transport.advanced.TransportQuery`; the structural transport compiler is
`antecedent.transport.Transport` and is not a root export.
See [the Python workflow](start/first-analysis.md) for lifetime and report semantics.

The root set is: the seven verbs
above plus `diagnose_data` and `staleness`; the study, outcome and result types
(`PreparedAnalysis`, `Outcome`, `Refusal`, `AcceptedGraph`, `Identification`,
`AnalysisResult` and the `Analysis` union); the ten typed queries (`AverageEffect`, `PulseEffect`,
`SustainedEffect`, `InterventionalDistribution`, `PathSpecificEffect`,
`ConditionalEffect`, `MediationEffect`, `Counterfactual`,
`NestedCounterfactual`, `TemporalMediationEffect`) plus the eight
response-family queries
(`ResponseCurve`, `AverageDerivative`, `PointDerivative`, `Elasticity`,
`SemiElasticity`, `DirectionalDerivative`, `ResponseJacobian`,
`InterventionResponse`) plus the temporal targets (`TemporalQuery`,
`TemporalConditionalPulse`, `TemporalConditionalSustained`, with the
`FeedbackMechanism` declaration) plus the two attribution queries
(`AnomalyAttribution` with its `AnomalyReference`, `ChangeAttribution`) plus the
design query (`InterferenceQuery`); the five graph classes (`Dag`, `Cpdag`, `Pag`, `Admg`,
`TemporalDag`); the inference / identifier / estimator / latency / refute selectors
(`Frequentist`, `Bayesian`, `Identifier`, `Estimator`, `Latency`, `Refute`, with `Execution`, `ResourceLimits`, `CachePolicy`, `CancellationToken`, `RandomizationTestLimits` and `TemporalMaterializationLimits` for the execution policy, and `Checkpoint` with `CheckpointRefusal` for the state of an interrupted indexed-unit operation);
the `DataDiagnostics` declaration; the structural mass type `ClassPrior`; the two
error names most callers catch (`CausalError`, `ReviewRequired`); the root-exported stage
modules themselves; `build_flavor()`; and `__version__`.

**The rule for where a name lives**: if it's part of the day-1 workflow — run an
analysis, describe a query, hold a graph, catch an error — it's at the root. Anything
more specialized lives in the stage module that owns it, and you reach it by walking
the module path rather than importing it flat:

``antecedent.attribution``, ``antecedent.data``, ``antecedent.design``,
``antecedent.discovery``, ``antecedent.errors``, ``antecedent.experiment``,
``antecedent.estimation``, ``antecedent.extensibility``, ``antecedent.factorial``,
``antecedent.gcm``, ``antecedent.graph``, ``antecedent.policy``,
``antecedent.priors``, ``antecedent.quasi``, ``antecedent.regimes``, ``antecedent.state``, ``antecedent.survival``, and
``antecedent.validation``.

Each root-exported stage module has an explicit, separately checked `__all__`
surface. These contracts describe the actual names, rather than counts copied
into documentation.

Further modules are reachable as ``antecedent.<name>`` (nothing stops
`import antecedent; antecedent.population.AllRows` from working) but are deliberately
left off the frozen `__all__` list. Five are left off because their public content is
already re-exported above:

- ``antecedent.accepted_graph`` — `AcceptedGraph` is re-exported at root.
- ``antecedent.ids`` — the identifier / estimator / latency / refute selectors are
  re-exported at root.
- ``antecedent.query`` — the typed query classes (`AverageEffect`, `ResponseCurve`, …)
  are re-exported at root already.
- ``antecedent.inference`` — the `Frequentist` / `Bayesian` selector classes are
  re-exported at root already.
- ``antecedent.results`` — `AnalysisResult` is re-exported at root.

The other modules are left off because they're a narrower surface than the stage
modules — each one owns a single specialized concern that most callers never touch
directly:

- ``antecedent.artifacts`` — durable format-0.5 artifact encode/decode, an advanced
  serialization surface, not part of the day-1 workflow.
- ``antecedent.counterfactual`` — GCM counterfactual helpers (`fit_gcm`,
  `counterfactual_ite`), distinct from the root `Counterfactual` query type.
- ``antecedent.estimators`` — the typed `estimator_config=` front-end; a real,
  documented stage module, but its content (per-estimator dataclasses) has no
  root-level re-export the way queries/selectors do.
- ``antecedent.decision`` — a durable decision problem. `decision.Contract` names
  actions by stable ID with the `ScientificQuantity` inputs each utility reads and a
  closed utility `Expr` built with ordinary operators (`decision.x(0) * decision.x(1)`),
  hard `Constraint`s that exclude and never penalize, a `Criterion` and a structural
  policy. `contract.evaluate(joint_distribution)` accepts aligned joint draws for all
  criteria; checked static ATE and response-curve analysis results supply affine
  mean utility only. A retained program binding or unambiguous contract supplies
  units; explicit unit arguments resolve ambiguity. It returns a `Decision`
  (`verdict`, `actions`, `evpi`, `explain()`, `export()`);
  `decision.replay(bytes, contract=, source=)` recomputes a stored result exactly.
  Refusals raise `DecisionRefusal`, a `CausalUnsupportedError` with a registered
  `reason_code`.
- ``antecedent.external`` — bind a foreign provider's finite response grid to an
  identified query. `external.response(identification, outcome_units=...)` derives the
  required coordinates from the query (override with `quantities=`); `spec.bind(Response(...))`
  returns a `BoundExternalClaim` with `.inspect()`, `.export()`, `.lineage` and
  `.stages_behind()`, or refuses as `ExternalRefusal` (a `CausalUnsupportedError`
  with registered `reason_code`, `remedy`, `stage`, `offending`, `expected`,
  `supplied`). Trust uses the shared `ProviderTrust` vocabulary and never
  `native_supported`; the claim is never native estimation.
- ``antecedent.handoff`` — adjustment-set export for a caller-owned learner.
  ``handoff.adjustment`` returns an ``AdjustmentHandoff``; ``handoff.econml``,
  ``EconMLSpec``, and ``EconMLProviderAdapter`` are aliases. Antecedent identifies;
  the adapter refuses front-door, IV, general ID, partial ID, and
  graph-posterior results rather than inventing a set. Temporal results export
  certified offsets and trim boundaries. ``columns(layout="named")`` uses
  outcome / treatment / confounders / modifiers; the default layout is ``econml``.
- ``antecedent.extensibility.ProviderQuery`` — execute a previously registered
  Python provider through ``analyze(data, query=ProviderQuery(...))``. Its
  family-shaped output remains externally attested and is not translated into
  a native point or interval claim. ``ProviderRegistry.load_entry_point(name)``
  explicitly loads a separately installed ``antecedent.providers`` factory;
  package import does not scan or execute plugins.
- ``antecedent.learners`` — typed nuisance learners shared by estimators and
  transport providers.
- ``antecedent.matched`` — conditional odds ratio of matched case-control sets, point
  only (`matched_case_control_odds_ratio`); risk-scale estimands and intervals are
  typed refusals.
- ``antecedent.derived`` — derived-treatment declarations (source roles, transformation,
  legal values, causal-rule exclusions) and factorized-propensity AIPW over bounded
  binary joint cells, point only (`check_derived_treatment`, `factorized_joint_cells`);
  intervals, machine-learning nuisances and unsupported cells are typed refusals.
- ``antecedent.interference`` — randomization designs and exposure mappings for
  interference queries.
- ``antecedent.intervention`` — typed intervention specifications for
  `InterventionResponse`.
- ``antecedent.model`` — interventional sampling helpers.
- ``antecedent.observation`` — observation-mechanism specifications for latent
  scientific outcomes.
- ``antecedent.population`` — named predicates and custom target-distribution
  weights for `analyze()`.
- ``antecedent.prediction`` — portable fitted CATE predictions bound to a
  parent claim; no interval is implied. `FittedEffectModel` predicts CATE points
  but is not a direct decision source; checked native analysis results supply the
  supported analysis-to-decision handoff.
- ``antecedent.transport`` — single-source graphical transportability
  specifications.
- ``antecedent.transported_response`` — a response value carried to a target population
  with its transport receipt, and the decision made on it; ``antecedent.transported_constructors``
  builds those responses from checked inputs. Both are loaded on first access and listed by
  ``dir(antecedent)``.
- ``antecedent.transport_handoff`` — seal the connection of a transported claim to a callback
  input, and re-derive it in a fresh consumer.
- ``antecedent.discretized_composition`` — discretize a linear-Gaussian composition under a
  declared plan into an executable finite model, with its distance from the closed form.
- ``antecedent.inverse_sources`` — forward sources of an inverse query (composed, transported,
  discretized, associational observational), each with its own refusals.
- ``antecedent.transport.revalidation``, ``antecedent.transport.sensitivity`` and
  ``antecedent.transport.discovered`` — transport revalidation, sensitivity and
  discovered-graph routes; import them as submodules of ``antecedent.transport``.

Discovery algorithms follow the same rule: they are config dataclasses on
``antecedent.discovery``, not free `discover_*()` functions
(`PC`, `GES`, `LiNGAM`, `NOTEARS`, `FCI`, `RFCI`, `PCMCI`, `PCMCIPlus`, `LPCMCI`,
`JPCMCIPlus`, `RPCMCI`, and the graph-posterior family). Each one owns its own
`run()` (and, where a holdable graph artifact makes sense, `.accept()`):

```python
result = antecedent.discovery.PC(alpha=0.05).run(data, execution=antecedent.Execution(seed=1))
accepted = antecedent.discovery.PC(alpha=0.05).accept(data, execution=antecedent.Execution(seed=1))  # -> AcceptedGraph
```

Graph interchange is on the classes: ``Dag.from_dot`` / ``Dag.to_dot`` and the
JSON / GML / NetworkX peers, likewise on ``Cpdag`` / ``Pag`` / ``Admg`` — not free
`dag_from_*` / `dag_to_*` functions. These constructors round-trip variable names.

Public analysis results are nested ``AnalysisResult`` views. The native DTOs
live on ``antecedent._native`` only, which is an advanced FFI surface.

## Rust ↔ Python capability map

| Capability | Rust | Python |
|---|---|---|
| Day-1 import | `use antecedent::prelude::*` (`cargo add antecedent`) | `import antecedent` |
| Run analysis | `Study::tabular(data)…build()?.run(&ctx)` (or `::series` / `::series_multi` / `::panel` / `::events` for other modalities) | `antecedent.analyze(data, graph=…, query=…)` |
| Identify only (staged) | `Study::…identify_only()` (DAG/ADMG), or `Study::run` / `Study::prepare` for a `Cpdag` / `Pag` / temporal class, which retain the identification beside the estimate | `antecedent.identify(graph=…, query=…)` → `Identification.estimate(data)` or `.prepare(data)`; then `outcome.study.refute(suite=…)` — `Cpdag` / `Pag` / temporal classes use the typed-graph identifier |
| Named CPDAG | `Cpdag::from_named_edges` + `insert_undirected` | `Cpdag.from_directed_undirected(names, directed, undirected)` |
| Adjustment handoff | — | `antecedent.handoff.adjustment(result, modifiers=…, target_weights=…, outcome_functional=…, tool=…)` — point-identified backdoor / generalized adjustment; temporal specs carry offsets. `columns(layout="econml"\|"named")` defaults to EconML `Y`/`T`/`W`/`X`. `spec.attach(learner=…, learner_config=…, effect=…)` returns an `ExternalEstimate` receipt (attested, not re-verifiable); with `label="ate"` the scalar is bound through `external.bind` and `.claim` carries provider version, support labels and lineage (`learner_version=`, `outcome_units=`, `support=`). `handoff.econml` is an alias |
| Outcome functional | `OutcomeFunctional::{Mean, Exceedance, ExceedanceGrid}` | `antecedent.query.Mean` / `Exceedance` / `ExceedanceGrid` on `AverageEffect`, `ConditionalEffect`, `InterventionResponse` |
| Re-execute a carried retarget | `PreparedStudy::reexecute_retarget(section, ctx)` — the weights an exported contract carries; refuses `row_weights_bound_to_snapshot` on another snapshot or score table | `population.replay_retarget(completed, artifact)` — typed outcome using the completed immutable study and independently consumed artifact |
| Retarget prepared plan | `PreparedStudy::retarget(weights, depends_on, ctx)` — requires a frozen AllObserved iid AIPW or cell-AIPW score table; nonempty `depends_on` needs a directed graph (DAG or ADMG); nonconstant weights require nonempty `depends_on` | `PreparedAnalysis.retarget(weights, depends_on=names)` — same; `analyze(...).study` retains the prepared handle on supported routes; scores require a supported score-table estimator |
| Retarget a batch family | `PreparedBatch::retarget(&scores, &request, ctx)` with `estimate_scored` / `prepared_scores` — points, joint plug-in score covariance and named contrasts over one row snapshot; `BatchRetargetReport::simultaneous_interval(level, seed, draws, ctx)` is the family max-t band of a complete family | `estimation.prepare_many(...)` → immutable `PreparedBatch`; `ant.estimate(study)` → `Outcome[BatchResult]`; joint-cell `family=estimation.CellFamily(...)`; completed `batch.retarget(claims, contrasts)` → `Outcome[BatchRetarget]` (`RetargetClaim`, `RetargetContrast`; `to_rows()` tidy export; `BatchRetarget.simultaneous_interval()`) |
| Tiered background | `StudyBuilder::tiered_background(TieredBackground)` | `antecedent.graph.TieredBackground` / `WithinTier` as `analyze(..., graph=…)` |
| Cell-saturated joint AIPW | `EstimatorId::CellAipw` (`cell.aipw`) | `Estimator.CELL_AIPW` / `"cell.aipw"` |
| Average effect | `AverageEffectQuery` | `AverageEffect` |
| Continuous response | `ResponseQuery` / `ResponseFunctional` | `ResponseCurve` / `AverageDerivative` / `PointDerivative` / `Elasticity` / `SemiElasticity` |
| Vector response derivative | `ResponseFunctional::DirectionalDerivative` / `::Jacobian` | `DirectionalDerivative` / `ResponseJacobian` |
| Intervention response | `ResponseFunctional::InterventionResponse` | `InterventionResponse(..., intervention=intervention.Set/Shift/Bernoulli/Gaussian/Categorical(...))` |
| Bind a foreign response grid | `CheckedCausalContract` + `ExternalResponse` → `bind_external_result` → `BoundExternalClaim`; `ExternalClaimArtifact` (`antecedent-io`); refusals as `ExternalRefusal` | `antecedent.external.response(identification, outcome_units=...)` → `ExternalSpec.bind(Response(provider=ProviderObject(...), ...))` → `BoundExternalClaim` (`.inspect()`, `.export()`, `.lineage`); `ExternalSpec.load(bytes, expected_identity=claim.identity)`; refusals raise `ExternalRefusal` |
| Decision contract | `DecisionContract` / `DecisionAction` / `UtilityExpr` / `HardConstraint` / `DecisionCriterion` (`antecedent-design`); `evaluate_contract`, `evaluate_structural`; `DecisionContractArtifact` / `DecisionResultArtifact` | `antecedent.decision.Contract` / `Action` / `Expr` (`decision.x(i)`) / `Constraint` / `Criterion`; `Contract.evaluate(joint_distribution)` or a supported static ATE/response result → `Decision` (means permit affine expectation only); `Contract.load` / `.export()`; `decision.replay(...)`; refusals raise `DecisionRefusal` |
| Transported response | `TransportedResponse::{declared_point, declared_law, from_shifted_cohort}` with a `TransportReceipt` (`antecedent-design`) | `transported_response.TransportedResponse.declared_point` / `declared_law` / `from_shifted_cohort(cohort_source)` with a `TransportDeclaration`; `.receipt`, `.identity`, `.inspect()`; never native target data |
| Decide on a transported response | `BoundDecisionContract::evaluate_transported(&response, TransportedDemand, &SupportPolicy)` | `Contract.evaluate_transported(response, analysis=prepared, demand=, support_policy=)` (or `decision_robust.AdmissibleContract.evaluate_transported`) → `TransportedDecision` (`.decision`, `.receipt`, `.identity`); a law or interval refuses, the default policy refuses the extrapolative label |
| Forward source of an inverse query | `inverse_sources::{composed_source, cohort_source, transported_source, evaluate, seal, seal_per_action}`, `PreparedMechanismComposition::inverse_forward_source` | `inverse_sources.derive_composed_source` / `PreparedMechanismComposition.derive_inverse_source`, `cohort_forward_source`, `transported_forward_source` → `ForwardSource.evaluate` / `.seal` / `.seal_per_action`; `InverseResult.origin` |
| Observational scenarios (associational) | `inverse_sources::{evaluate_observational, verify_observational, inspect_observational}` | `inverse_sources.observational_scenarios(law, outcome, scenarios, threshold=)` → `ObservationalScenarioResult` (`ranks_actions=False`, `.verify(law)`) |
| Transport sensitivity (assumption range) | `transport_sensitivity::{transport_range, transport_sensitivity_artifact}` | `transport.sensitivity.transport_sensitivity(response, family=, bound=, grid_points=, reference=, reference_value=)` → `TransportSensitivity` (`.artifact` is a `SensitivityArtifact`) |
| Transport revalidation | `transport_revalidation::{TransportSceneBuilder, revalidate, TransportClaimState}` | `transport.revalidation.TransportScene.builder(...).source(...).transported(...).decision(...).build()`, `revalidate(previous, current, effects)`, `TransportClaimState.observe(scene)` → `TransportRevalidation` (`.claim(key)`, `.require_valid(key)`, `.export()`) |
| Discretized composition | `PreparedMechanismComposition::discretize` → `PreparedDiscretizedComposition` (`mean_contrast`, `refresh`, `export`), `consume_discretized_composition` | `PreparedMechanismComposition.discretize(levels)` / `discretized_composition.discretize` → `PreparedDiscretizedComposition` (`.mean_contrast`, `.refresh`, `.export`), `consume_discretized_composition(bytes, expected_identity)` |
| Whole-path uncertainty account | `CrossWorldExecution::whole_path_uncertainty(UnitSampling, ctx)` → `WholePathAccount` | `CrossWorldExecution.whole_path_uncertainty("fixed_units" \| "independent_sample")` → `WholePathAccount` (`.verify_against(execution)`; an uncalibrated spread, never an interval) |
| Transported claim handoff | `transport_handoff::{hand_to_callback, consume_for_callback}` | `transport_handoff.hand_to_callback(offer, callback, input)` / `consume_for_callback(bytes, callback, expected_identity=)` → `TransportHandoff` |
| Value objects and refusals of the transported routes | `ComposedActionQuery`, `ScenarioCondition`, `ObservationalScenarioQuery`, `ForwardOrigin`, `TransportIdentity`, `TransportedClaimOffer`, `DiscreteContrast`; refusals `TransportedRefusal`, `TransportRevalidationRefusal` | `inverse_sources.ComposedAction`, `ScenarioCondition`, `ObservationalScenario`, `ForwardOrigin`, `SourcedInverseResult`; `transport_handoff.TransportIdentity`, `TransportedClaimOffer`; `transport.revalidation.Calibration`, `ObservedEffect`; `discretized_composition.DiscreteContrast.ate` / `.mean_at`; refusals `transported_response.TransportedResponseRefusal`, `discretized_composition.DiscretizedCompositionRefusal` (both `StructuredRefusal`) |
| Study ranking | `antecedent-design` decision-value and native model objectives; checked prior-to-signal adapter | `design.rank_designs` returns one `DesignRankingResult` with an explicit basis: identification, EVSI/net value, structural sufficiency/cost, graph entropy, effect width, model distinction or callable-utility regret. `design.adapt_prior_to_signal` preserves native posterior lineage and overlap checks. See [design ranking](design-ranking.md). |
| Measured scalar adapters | Source-bound `MeasuredInference` / checked method-specific producers and independent consumers (`antecedent-io`) | `transport.advanced` joint Bayesian, learned joint, binary nested-Markov Bayesian/Fisher, dependent temporal and sampled-recovery methods return `inference.MeasuredInference` at their [exact measured scopes](population-time-uncertainty.md); `MeasuredInference.load` requires the retained source identity. |
| Provider trust (shared) | `ExternalTrustState` (`NativeSupported` / `ExternallyAttested` / `ExactRequestVerified`) | `ProviderTrust` (`native_supported` / `externally_attested` / `verified_extension`); a bound external claim is never `native_supported` |
| Observation mechanism | `ObservationSpec` + explicit `ObservationAssumption` | `antecedent.observation` specs attached to a response query |
| Structural transport (compiler) | μsID catalogs + exact/empirical/learned joints | `antecedent.transport.Transport(ResponseCurve\|AverageEffect, target=, evidence=)` on `analyze` / `identify` / `Identification.estimate`; `provider=` and `inference=TransportInference(...)` are opt-in; physical controls go in `execution=`. Evidence constructor is `transport.Evidence` / `transport.Source`. Theorem-stage types live in `antecedent.transport.advanced`. |
| Structural transport (trial-IPW cell) | `TransportQuery` + `SelectionDiagram` + `StudyBuilder::{selection_targets, transport_trial}` | `transport.advanced.TransportQuery(response, SelectionDiagram(...), source_experiments, trial=, selection_probability=, treatment_probability=)` on `analyze(data, graph=Admg, query=...)` — supported cell, not the compiler |
| Randomized interference | `InterferenceQuery` + `AssignmentDesign` + `ExposureMapping` + `StudyBuilder::interference` | `InterferenceQuery(design, exposure, contrast, network=, realized_assignment=)` on `analyze(data, graph=Dag or edges, query=...)`; designs and mappings in `antecedent.interference` |
| Longitudinal regime value | `LongitudinalRegime` + known sequential randomization on one outcome row per subject | `regimes.LongitudinalRegime(outcome, treatment_history, actions, treatment_probabilities, subject_ids, ...)` on graphless `analyze` / `prepare`; point-only and outside the support matrix |
| Temporal pulse / sustained | `TemporalEffectQuery` | `PulseEffect` / `SustainedEffect` |
| Temporal dose × horizon response | `ResponseQuery` + `TemporalResponseSpec` on `ResponseFunctional::MeanCurve` / `::InterventionResponse` | `ResponseCurve(..., horizons=…, policy=…, treatment_lag=…, max_history_lag=…)` / matching `InterventionResponse(..., horizons=…, …)` — keyword-only after treatment/outcome names; absent `horizons` = static Dag cell. `treatment_lag`, allowed policies, and the horizon cap are `query.temporal_response_spec`, supplied by Rust `TemporalResponseSpec::support`. Python does not spell `policy="dynamic"`; that remains a Rust `TemporalEffectQuery` policy. |
| Mediation (static) | `MediationQuery` | `MediationEffect` |
| Mediation (temporal) | `MediationQuery` + temporal data | `TemporalMediationEffect` |
| Counterfactual ITE | `CausalQuery::Counterfactual` / `gcm::counterfactual_ite` | `Counterfactual` on `analyze` / `FittedGcm.counterfactual_ite` |
| Anomaly / change attribution | `CausalQuery::AnomalyAttribution` / `ChangeAttribution` | `AnomalyAttribution` / `ChangeAttribution` on `analyze(data, graph=Dag or edges, query=...)`; identification `gcm.parametric`, estimator `gcm.fit` |
| Identifier strategy | `IdentifierId::BackdoorAdjustment` (`IdentifierId::ALL` lists every wire id) | `Identifier.BACKDOOR_ADJUSTMENT` / `"backdoor.adjustment"`; the enum mirrors every `IdentifierId` wire id one-for-one (`python/tests/test_enum_parity.py` fails on drift) |
| Estimator strategy | `EstimatorId::LinearAdjustmentAte` (`EstimatorId::ALL` lists every wire id) | `Estimator.LINEAR_ADJUSTMENT_ATE` / `"linear.adjustment.ate"`; the enum mirrors every `EstimatorId` wire id one-for-one, so `Estimator(result.estimate.estimator_id)` always resolves (`python/tests/test_enum_parity.py` fails on drift) |
| Per-estimator tuning | `EstimatorSpec::LinearAdjustmentAte { .. }` (builder setters) | `analyze(..., estimator_config={...})` — one table-driven dict kwarg; see `python/src/estimator_config.rs` for the estimator-id → valid-keys table |
| Discovery algorithm | `StudyBuilder::discovery(DiscoverySpec::pc(..), vars)` → `CausalQuery::Discover`; `CompiledExecution::run`, `accept_discovered` (the `discover_*` functions are hidden engines) | `antecedent.discovery.PC(...).run(...)` / `.accept(...)` (config dataclass, not a free `discover_*` function) |
| Accepted-graph session | `DiscoveryArtifact` / re-run identify+estimate | `AcceptedGraph.from_discovery(...)` / `.from_graph(...)`; `.review({edge: mark})`; `.pending`; `len()` / `iter()` / `in` |
| Target population | Rust `TargetPopulation` enum | `antecedent.population.AllRows` / `Treated` / `Untreated` / `Named` / `Rows` / `CustomDistribution` dataclasses (module not at root; `target_all()`-style constructors return these types) |
| Inference | `InferenceMode::Bayesian(BayesianConfig::…)` | `Bayesian(...)` / `Frequentist()` |
| Refutation suite | `RefuteSuite::…` | `Refute.FULL` / `"placebo"` / `"cheap"` / `"full"` — `refute=True` is rejected (`TypeError`); leave `refute` unset for the query's supported default. Function-valued `ResponseCurve` and temporal / class-aware `InterventionResponse` support validation `none`. Scalar Dag `InterventionResponse` supports cheap/full: `cell.aipw` on the cell-versus-control contrast; plugin g-comp cheap is overlap only and full omits E-value. |
| Tabular data | `TabularData::from_f64_columns` | `dict[str, array]` / pandas / Arrow |
| Named DAG | `Dag::from_named_edges(&schema, &[…])` | `Dag.from_edges(names, edges)` or edge list |
| d-separation | `Dag::is_d_separated` | `Dag.d_separated(x, y, z=…)` |
| Latent projection | `latent_project` | `Dag.latent_project(observed)` |
| External prior bank | `antecedent-prob::conjugate_moment_match` / `compose_external_priors` | `antecedent.priors.beta_from_moments` / `compose_external_priors` / `PriorCatalog` |
| Conjugate count posteriors | `antecedent-prob::conjugate_counts` (`PriorSpec::Beta` / `PriorSpec::Gamma`) | `antecedent.priors.beta_binomial_posterior` / `exceedance_posterior` / `gamma_poisson_posterior` |
| Power-prior discount from out-of-sample fit | `antecedent-prob::power_prior_alpha` | `antecedent.priors.select_alpha_linear` / `select_alpha_beta_binomial` / `select_alpha_gamma_poisson` |
| Safe consumption shape | withheld leftover / partial ID | `outcome.answer` (`kind` such as `point` / `bounds` / `partial` / `unavailable` / `refused`); the specialized `outcome.value.effect` / `.posterior` / `.response` are also readable and are not misuse-proof |
| Primary scalar effect | `result.effect()` | `result.effect` (`.ate` alias) |
| Rich result display | `Debug` / `Display` impls | `AnalysisResult.__repr__` / `_repr_html_` (amber callout when `unidentified_mass > 0`); HTML also on `Identification`, graphs, `CausalResponseView`, `ReviewRequired`; `ValidationView` supports `len()` / iteration / indexing / `.failed` / `.to_columns()`; `PosteriorView` supports `__array__` / `.interval()` |
| Errors | `CausalError` | `CausalError` (+ typed subclasses); `ReviewRequired` carries structured `pending_edges` |
| Latency tier | `LatencyMode::Interactive` | `Latency.INTERACTIVE` / `"interactive"` |
| Plan inspection | `result.logical_plan()` / `PreparedStudy::plan()` / `PreparedStudy::plan_view()` | `prepared.plan_view()` ([guide](guides/plan-view.md)) |
| Cyclic equilibrium and dynamic systems | `Study::prepare_cyclic(request, ctx)` / `Study::prepare_cyclic_family(&request, ctx)` on the common `PreparedStudy` handle | `antecedent.cyclic`: `LinearCyclicModel`, `EquilibriumModel`, `OdeSystem`, `OrnsteinUhlenbeck`, typed `World` of `Set` / `Shift` / `Soft`; `.worlds(...)` / `.prepare(...)` then `.interventions()` / `.execute()`; `consume_artifact(bytes, expected_identity=)` ([guide](guides/cyclic-systems.md)) |
| Joint intervention responses | `Study::prepare_joint_panel(data, request, ctx)` then `estimate(ctx)` | `antecedent.joint_panel.prepare(...)`, `.consume(artifact)`; experiment designs through `prepare_native_joint_design(recipe, ...)` ([guide](guides/joint-intervention-responses.md)) |
| Staleness and drift | `PreparedStudy::{staleness, staleness_baseline, staleness_plan}` with `StalenessPolicy` | `antecedent.drift.staleness(artifact, new_data, policy=StalenessPolicy(...))` → `StalenessReport` with a `reuse` / `refresh` / `reidentify` / `refuse` recommendation ([guide](guides/staleness.md)) |
| Readable report | `PreparedStudy::report(result, ctx, ReportFormat)` | `prepared.report("markdown")` or `"html"` ([guide](guides/plan-view.md#read-a-report)) |
| Host integration | `examples/rust/reference_host.rs`; versioned JSON Schema and stable refusal codes | `antecedent.host`: `schema()`, `refusal_codes()`, `claim_status`, `claim_response`, `error_response` ([embedding](guides/build/embedding.md)) |
| Stage modules | `antecedent::discovery`, `antecedent::gcm`, `antecedent::io` | `antecedent.discovery`, `antecedent.gcm`, `antecedent.graph` |

## Identity dictionary

One row per identity domain, including `target_weights`. Rendered from
`contract/identity.toml`.

<!-- generated:identity-dictionary:begin -->
| Capability | Rust | Python |
| --- | --- | --- |
| Target identity | target digest on the inspect/contract | `inspect().target_id` |
| Identification premises identity | identification digest over the population-free question, accepted structure (posterior atoms and weights), class prior, transport selection and the full optional evidence catalog (`source_experiments` only for legacy queries), and observation contract | `inspect().identification_id` |
| Identification product identity | identification-product digest | `inspect().identification_product_id` |
| Compiled program identity | program digest on the inspect/contract; covers the target population, so ATE and ATT are different programs | `result.program_id` / `inspect().program_id` — compiled program, not the execution claim; loaded (executed) study only for `claim_id` |
| Inference binding identity | inference-binding digest over prior contents, backend and likelihood, and numeric knobs (a response bandwidth moves this, not the program); independent of structure | `inspect().inference_binding_id` |
| Observation identity | observation digest | `inspect().observation_id` |
| Data snapshot identity | data-snapshot digest | `inspect().data_snapshot_id` |
| Execution identity | execution digest | `inspect().execution_id` |
| Execution claim identity | `StudyResult::claim` digest over the contract seal (identities, four slots, audit fields), the claim fields, and the executed result body | `result.claim_id` / `inspect().claim_id` / `contract["claim"]["claim_id"]` |
| Score reuse identity | score-reuse digest | `inspect().score_reuse_id` |
| Target-weight identity | target-weights digest | `inspect().target_weights_id` |
| Learned-trial artifact identity | `manifest.artifact_id` on `LearnedTrialWire` | n/a (artifact_id in the learned-trial artifact manifest) |
| Transport-certificate artifact identity | `manifest.artifact_id` on `TransportCertificateWire` | n/a (artifact_id in the transport-certificate artifact manifest) |
| Cyclic-solution identity | `CyclicContractWire.cyclic_solution`, bound as `CyclicSolution::Tag` on the program slot; comparing it does not solve the system | n/a (cyclic_solution in the cyclic family contract section) |
| Cyclic recovery identity | `CyclicContractWire.recovery` digest; the data-snapshot and identification-product layers of an experimental recovery bind it | n/a (recovery in the cyclic family contract section) |
| Obligation coordinate identity | `ObligationScope::Bound` coordinate digest; an obligation carried through a composition stays bound to the coordinate it was raised at | n/a (the scope of an obligation record) |
<!-- generated:identity-dictionary:end -->

Prefer package / module paths for stage depth; keep day-1 at the crate / package root.
Rust stage APIs are **not** re-exported at the crate root — use `antecedent::io::…`, `antecedent::discovery::…`, `antecedent::gcm::…`, etc.

## Sharp edges worth knowing

**Pulse / Sustained vs temporal `ResponseCurve`.** On supported `TemporalDag`
cells, `PulseEffect` and single-step `SustainedEffect` agree numerically with
the dose × horizon surface on the shared known-truth fixture, but standard
errors can differ: the surface uses analytic delta-method bands while the
contrast path uses the `Study` bootstrap configuration.

**Temporal empirical support.** `support.status` on a dose × horizon surface
summarizes `support.point_status` (fully supported / partially extrapolative /
outside), not the union of per-horizon treatment ranges. Static curves keep
worst-over-points.

**Temporal response refuters.** Scalar ATE refuters are not applicable to a
function-valued temporal surface; explicitly requesting one is not applicable.
Supported no-refutation runs surface the informational skip on
`CausalResponseView.validation` as check id
`refute.temporal_response.skipped`. Rust `Study` diagnostics carry the same
code. `PreparedAnalysis.refute` applies to `AverageEffect` and scalar Dag `InterventionResponse` only.

**`import antecedent.identify as m` binds the function, not the module.**
`__init__.py` does `from .identify import Identification, identify`, which
rebinds the `identify` attribute on the `antecedent` package to the **function**.
`import a.b as m` is spec'd as "import `a.b`, then `m = a.b`" — an attribute lookup
on the already-imported parent, not a `sys.modules` lookup — so
`import antecedent.identify as m` binds `m` to that function, not to the
`identify.py` module. `from antecedent.identify import Identification` still works
as expected, because `from X import Y` extracts `Y` directly off the
freshly-imported module object rather than walking `X`'s (possibly rebound)
attributes. In practice this rarely matters: everything `identify.py` exports
(`Identification`, `IdentifyResult`, `identify`, …) is
reachable without naming the module at all — `Identification` and
`identify` are already at the root, and `IdentifyResult` is
one `from antecedent.identify import ...` away. Staged validation uses
`Identification.estimate(..., refute=...)` or deferred `outcome.study.refute(suite=...)`.
