# Reach of measurement, composition, evidence and transport routes

The measurement, mechanism, evidence-ledger and counterfactual-transport routes
below describe the quantities and inference modes each family produces.
Consumers admit those outputs through their declarations. See
[composing producers and consumers](producer-consumer-matrix.md).

| Consumer | Owner of an adapter |
| --- | --- |
| decision | `analysis/decision_contract_facade.rs`, `analysis/decision_claims.rs` (antecedent-design decision contract) |
| inverse query | `analysis/inverse_query.rs` (finite-action, point-only) |
| sensitivity | `analysis/sensitivity_decision.rs` |
| design ranking | `analysis/design_ranking.rs` (antecedent-design) |
| counterfactual | `analysis/counterfactual_transport.rs`, `analysis/transported_counterfactual.rs` |
| transport | the transport routes under `analysis/` and the evidence catalog |
| temporal | the temporal facades under `analysis/` (`temporal_transport.rs`, temporal counterfactual) |
| composition | `analysis/composition.rs` and the composition bundle of antecedent-design |

## Measurement models

All five routes return a point with a delta-method standard error that
includes the uncertainty of the estimated measurement parameters. The
standard error is uncalibrated. `MeasurementEstimate::interval(level)` forms the
equal-tailed Wald interval `point -/+ z * standard_error` of the corrected functional
(`antecedent_estimate::measurement::corrected_functional_interval`); it refuses a level
outside (0, 1) (`measurement_model.interval_level`) and a record without a derived
standard error (`route_not_supported` / `measurement_model.interval_requires_estimate`).
`PreparedMeasurementModel::interval` always refuses with
`measurement_model.interval_requires_estimate`: a prepared model holds no corrected value
to put an interval around, so the interval is requested from the estimate. The Wald
interval is a delta-method construction, not a measured coverage statement.
The route card (`antecedent_contract::measurement::route_card`) lists each
route's allowed and refused operations, and a refused operation reads
`route_not_supported` / `measurement_model.operation_not_supported` with the
reason from the card.

| Route | Inference mode | Allowed downstream operation |
| --- | --- | --- |
| classical continuous error | point-only, uncalibrated SE | linear adjusted effect; linear functional of the corrected coefficients (`downstream_linear_functional`) |
| repeated measurements | point-only, uncalibrated SE | as above |
| binary misclassification | point-only, uncalibrated SE | latent prevalence; risk difference |
| probabilistic categorical | point-only, uncalibrated SE | latent prevalence; category outcome means |
| external latent posterior | point-only (provider posterior in, Rubin or posterior-mean substitution out), uncalibrated SE | linear adjusted effect; linear functional |

The measurement model refuses `condition_on_construct` and
`transport_to_other_population` with `measurement_model.operation_not_supported`. An
intervention on a representation's coordinates is
`measurement_model.operation_not_supported` or
`measurement_model.learned_coordinates_not_intervenable`; error that differs
by population or time is `measurement_model.differential_axis_unsupported`.
A model may be carried to another population only through
`antecedent_estimate::measurement_transport::transport_measurement_model`
under an explicit invariance declaration naming each error parameter the route
uses: the premise is a declaration and is never tested, the correction stays
point-only with its uncalibrated standard error, a differential population
needs the target population's own model, and the replicate route and an
external posterior (bound to its source snapshot) have nothing to carry. Every
route above still refuses the transport operation without that declaration,
and the refusal names the premise that would support it.

The artifact (`measurement_model_v1`) is consumed independently by
`consume_measurement_model_artifact`, whose `check_use` re-asks the contract
for the consumer's own population, regime, arm, representation and operation.
That is the only artifact consumer of the model.

Decision and inverse query take the corrected point through the mean adapters
(`MeasurementEstimate` to a `MeanSource` coordinate; the inverse query takes the same mean as a
`MeanClaim`): the caller declares the latent quantity's units, population and regime, the
adapter retains the model identity as provider and the data identity as snapshot, the standard
error stays behind, and an affine utility or a target mean is answered. Sensitivity and design
ranking refuse the point (it is not a `SensitivityArtifact`, a prior or a signal). The
composition bundle has no node kind for a measurement result.

## Mechanism composition

The linear-Gaussian family is exact given the declared mechanisms; the
delta-method variance of a linear contrast is first-order, holds residual
scales fixed and is uncalibrated. Finite tables are exact enumeration with no
uncertainty propagation (`mechanism_composition.uncertainty_family_unsupported`
for a request to propagate it).

| Route | Inference mode |
| --- | --- |
| interventional law (linear-Gaussian) | exact-given-declared (closed form) |
| mean contrast with variance | point-only + uncalibrated first-order variance |
| structural samples | exact draws from the composed law, named noise streams |
| finite intervention distribution | exact-finite (enumeration, truncated factorization) |
| interval or posterior of a composed functional | closed |

Refusal details: a conditioning request or a query of the other family is
`mechanism_composition.request_unsupported`; a mechanism fitted in another
population or regime without a declared admission is
`mechanism_composition.population_undeclared_transport` or
`mechanism_composition.regime_undeclared_invariance`; a selection arrow into
an admitted variable is
`mechanism_composition.population_selection_arrow_into_mechanism`; a horizon
difference is `mechanism_composition.quantity_horizon_mismatch`; a directed
cycle is `mechanism_composition.cycle_directed_cycle`; an interval is
`mechanism_composition.interval_route_closed`.

A selection arrow into a mechanism's variable (or into a latent cause it loads
on) is the statement that the mechanism differs, so it dominates a declared
invariance for the same variable; an invariance admits only what the diagram
is silent about. `antecedent_model::mechanism_transport::transport_linear_gaussian`
carries fitted additive-noise linear-Gaussian mechanisms of a source population
under that rule (a natively refitted target mechanism always wins and is never
averaged; finite tables are not carried and refuse with a pointer to the finite
counterfactual transport derivation). The composition refusal and the finite
counterfactual obstruction agree on the same fixtures (the obstruction
agreement test of antecedent-model), including a selection arrow into a shared
latent. The contrast variance of a carried composition is the first-order
source-fit variance only, labelled
`fitted_parameters_only_transport_assumption_not_propagated`; transport adds
no variance and no interval exists.
`antecedent_model::typed_mechanism_transport::transport_typed` extends the same
rule to nonlinear and non-Gaussian mechanisms: an invariant mechanism is carried,
a shifted one is used only from a target fit and refused without one, and a
declared invariance that target data reject is refused. See the
[transport guide](guides/mechanism-and-synthesis-transport.md#nonlinear-and-non-gaussian-mechanism-transport).

Connected consumers: `export` and `consume` of `mechanism_composition_v1`
replay the premises and one query to identical result bits.

A composed mechanism model reaches an inverse query through
`PreparedMechanismComposition::inverse_forward_source`: a linear-Gaussian
composition supplies a replayed mean per action (a quantile or probability is
refused `inverse_forward_source.composed_law_not_materialized`, an interval
`inverse_forward_source.interval_not_supported`), a finite-table composition
supplies the exact law of each action under the caller's coding of outcome
levels, and a composition with admitted mechanisms is a transported claim: it
needs the carrying receipt and an input policy that accepts a transported
input (`inverse_forward_source.transported_not_accepted`,
`not_supported`, otherwise), and its support label is extrapolative at
best. A composition can also be discretized into an exact finite SCM with a
computed mean-contrast error bound
(`PreparedMechanismComposition::discretize`; point-only, `discretized_scm.point_only`
for an interval or posterior). Declared independence between mechanisms is
decided from ledger rows by
`antecedent_contract::check_declared_independence_against_ledger`
(`mechanism_composition.posterior_dependence_evidence_overlap_unknown` when a
row set is undeclared).

Decision takes a composed response only as declared `MeanSource` coordinates (the outcome mean
under each action, with the plan identity as provider; `prepared.as_mean_source(quantity=...,
contrast=...)` requires the scientific coordinate and the selected contrast), so an affine
utility is answered and a quantile or probability criterion is refused; no decision-side adapter
carries the composed law. The composition bundle has no node kind for a composed model, so a
bundle cannot carry one. Structural samples reach no consumer beyond their own replay.

## Evidence ledger

Every combination is a point except the pooled interval, which is reported
with its calibration status. The dependence range is an assumption range and is
labelled so. Nothing is a posterior.

| Route | Inference mode |
| --- | --- |
| statistical pooling (inverse variance, declared covariance) | point-only, model-based variance |
| random effects (DerSimonian-Laird, REML) | point-only, variance conditional on the estimated tau squared |
| hierarchical borrowing | point-only posterior mean and variance under the declared finite prior |
| dependence range | assumption range (not an interval) |
| transported claim registration | identity-bearing registration, never native data |
| evidence reuse, repeated observation use | accounting only (mass counted once, flagged `data_reuse`) |
| pooled interval (`EvidenceLedger.pooled_interval`: Wald `z` for fixed-effect and declared-covariance pooling, Hartung-Knapp-Sidik-Jonkman `t` for random effects) | interval with its calibration status; refused (`route_not_supported`) for hierarchical borrowing and a dependence range |

The pooled interval is `EvidenceLedger.pooled_interval`, reported with its calibration
status. The
one connected consumer of the ledger is counted-table transport:
`overlap_declaration_from_ledger` derives the overlap declaration of count
tables from ledger sources, so that tables whose observations the ledger
knows are disjoint are independent, shared observations are shared units and
everything else is unknown. The transport identity of a transported claim is
supplied by the caller; the ledger refuses a source that would count as both
native and transported (`evidence_ledger.native_and_transported`).

A `point_only` pooled value is a decision claim and an inverse-query claim through the mean
adapters: the caller declares the pooled quantity (the ledger carries no estimand, units or
population) as one `MeanSource` coordinate, with the result identity as provider and the ledger
head as snapshot; an `assumption_range` envelope has no point and is refused, and the pooled
interval is not carried into a decision. A sensitivity input or a
design-ranking signal takes no pooled value, and the composition bundle has no ledger node kind
(its export preserves the carried and not-carried receipts). A mechanism's evidence id is read as a ledger source identifier by
`check_declared_independence_against_ledger`; a non-ledger id is unknown
evidence, never independent.

Transport-then-synthesize is delivered by
`antecedent_design::transported_synthesis::synthesize_transported` over the
ledger: a native claim and claims transported into the same target population
pool (generalized least squares with each transport's declared error counted
once through its identity), borrow (hierarchical, a transport that serves
several claims refused) or serve as the prior of a native likelihood. The
result is a model variance under the declared transport variances, never an
interval; an undeclared transport variance is refused
`transported_synthesis.transport_variance_undeclared` and the same
observations as native and transported are refused by the ledger.

## Counterfactual transport

The exact route is point-only on finite laws: exact finite-law evaluation with
no sampling uncertainty. Identification is sound and incomplete; a failure to
derive is `not_certified`, never a proof of non-transportability, and a
two-model witness that re-verifies by enumeration is the only obstruction.
The sampled route is a plug-in (or smoothed plug-in) point with an
uncalibrated delta-method standard error, or a structural range over a
declared unseen-mass family; the row has no interval route.

| Route | Inference mode |
| --- | --- |
| exact finite laws (identified) | exact-finite, point-only |
| proven obstruction | exact witness, no value |
| sampled plug-in point | point-only, uncalibrated delta-method SE |
| sampled unseen-mass envelope | structural range, no point |
| sampled interval | closed |

Refusal details: counted, empirical or posterior laws given to the exact
route are `counterfactual_transport.no_sampled_inference`; a cyclic graph
is `counterfactual_transport.graph_outside_contract`; a selected-sample law is
`counterfactual_transport.selected_sample_law`; an
undeclared table relation is `counterfactual_transport_sampled.overlap_unknown`.

A transported response (a value with a receipt of route, populations,
transport identities, assumptions and an extrapolative support label) is a
decision claim through
`BoundDecisionContract::evaluate_transported` and a forward source for the
inverse query through `antecedent::analysis::inverse_sources`; a point answers
an affine utility or a target mean and refuses a law
(`transported_decision.law_not_supplied`,
`inverse_forward_source.point_only_law_requested`) and an interval
(`not_supported`), and the default policy refuses the label
(`transported_decision.transported_not_accepted`). A bounded violation of the
transport premise gives an assumption range through the sensitivity artifact
surface (`transport_sensitivity`; additive or proportional shift, an
assumption range on a declared bound, never composed with a sampling
interval), and a changed source, diagram, target or calibration record is
classified still valid, recompute or withdrawn by `transport_revalidation`
(a calibration established at another target is withdrawn, never inherited).

| Route | Inference mode |
| --- | --- |
| transported response, point (cohort effect, policy, synthesis, declared) | point-only, extrapolative, receipt carried |
| transported response, law | transported law, receipt carried |
| cohort effect under a declared selection shift | point-only, labelled extrapolative |
| transported policy value (initial-state law shifted, selection diagram declared) | point-only, exact finite enumeration |
| period shift of a policy value (fixed horizon, time-invariant mechanisms) | point-only |
| adaptive trial as a transport source (recorded-probability standardization) | point-only, uncalibrated, no variance |
| discovered CPDAG class | structural envelope, never a point or interval |
| provider output as source evidence | point-only or not_measured, never native target data, never measured |
| discretized composition | point-only with a computed mean-contrast bound |
| whole-path cross-world spread (finite Markovian row) | uncalibrated spread, never added across estimands |

Temporal transport of a policy value is delivered by
`temporal_policy_transport`, not by the counterfactual route above. None of
these outputs is a composition bundle node kind, so a bundle cannot carry them. General
path-specific transport is not supported.

## Derived uncertainty, transported vertical and discovery routes

The derived-uncertainty, transported-measurement, transported-mechanism,
transported-cohort, and discovery families expose the following readouts.

| Route | Inference mode | Own consumer |
| --- | --- | --- |
| composed spread (linear moments, aligned functional) | uncalibrated spread, derived and not_measured | DIRECT (`propagation_artifact`: rebuilt from its bytes under the retained identity) |
| composed exceedance (probability, band, verdict; known-weight mixture) | uncalibrated spread, derived and not_measured | DIRECT (`propagation_artifact`) |
| transported spread (source sampling, target sampling, transport functional) | uncalibrated spread, all three pieces and their dependence named | DIRECT (`propagation_artifact`: replays to identical bits); REFUSED for decision-reliability, composition and inverse query |
| composed interval | no interval route; one needs an independent check of the composed construction | REFUSED (`published_route`: `not_supported`, with the mismatch named) |
| derived decision uncertainty (numerical, selection, rollout components) | derived and not_measured, components never combined | DIRECT (`decision_reliability_derived`: re-derived from the carried draws); REFUSED when published |
| repeated-measures or clustered procedure report | exact forms plus seeded simulation, derived and not_measured | REFUSED (`decision_reliability_derived`: no route) |
| transported cohort effect (facade over the fitted-effect transport) | point-only, extrapolative, typed receipt | DIRECT (`decision`: the existing cohort-mean source) |
| transported measurement estimate (carried or target-established error rates) | point-only, uncalibrated, typed receipt | DIRECT (`measurement_artifact`: the existing artifact replays) |
| transported mechanism composition (carried or refitted linear-Gaussian mechanisms) | point-only with a labelled parameter-only variance | DIRECT (`mechanism_composition_artifact`: replays to the same bits) |
| per-population discovery | structure only, nothing pooled, differences descriptive | DIRECT (`claim_set`: one claim per population) |
| sample-split discovery | structure on the discovery part; analysis part bound by a receipt | DIRECT (`evidence_ledger`: two disjoint sources; reuse refused) |

## Reading the table

- Apart from the two intervals below, frequentist and Bayesian modes are not
  supported for any row: each would need an independent check of its
  whole-method construction, and every such route refuses with a typed
  refusal. The Wald interval of a measurement
  estimate is the delta-method construction named in that section, and the
  pooled interval is the construction named in the evidence-ledger section; each
  is annotated with its calibration status, which says whether a coverage record
  measured it. A derived, not_measured statement (a composed
  spread, a decision-reliability numerical or selection interval, a
  whole-procedure adaptive report) is labelled `uncalibrated_spread` or
  `derived_not_measured` and is never support: publishing it refuses
  `not_supported`.
- Which paradigm each route supports, and the typed closed row for a missing
  one (`paradigm_parity.paradigm_not_supported`), is the parity table of
  `antecedent_model::discretized_scm::PARITY_TABLE`.
- The refusals named above, and their remedies, are listed in
  [refusal codes](reference/refusal-codes.md).
- The identities each route freezes are in
  [composition identities](architecture/composition-identities.md).
