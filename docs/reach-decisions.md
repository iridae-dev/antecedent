# Reach of bridge, cohort, observation, sequential, adaptive, predictive and reliability routes

These routes connect observations, actions, and decisions. Their inference
modes identify the uncertainty available to each consumer. See
[composing producers and consumers](producer-consumer-matrix.md) for admission
and [measurement and composition routes](reach-composition.md) for related
readouts.

| Consumer | What it takes | Owner of an adapter |
| --- | --- | --- |
| decision | an aligned joint law, a bound external claim or a `MeanSource` | `analysis/decision_contract_facade.rs`, `analysis/decision_claims.rs` |
| inverse query | a forward claim or a `MeanClaim` (finite-action, point-only) | `analysis/inverse_query.rs` |
| sensitivity | a `SensitivityArtifact` surface | `analysis/sensitivity_decision.rs` |
| design ranking | a typed `StatePrior` and signals | `analysis/design_ranking.rs` |
| counterfactual | an identified graph with finite laws | `analysis/counterfactual_transport.rs`, `analysis/transported_counterfactual.rs` |
| transport | the evidence catalog of population, regime and snapshot | the transport routes under `analysis/` |
| temporal | the temporal facades | `analysis/temporal_transport.rs`, temporal counterfactual |
| composition bundle | a bundle node kind | `composition_bundle` of antecedent-design |
| decision reliability carrier | per-draw utilities with stream identities (`DecisionDraws`) | `decision_reliability` of antecedent-design |

## Reading the decision and inverse-query cells

The point-only producers of this page reach `decision` and `inverse query`
the same way the measurement, composition and ledger producers do: the caller
declares the coordinate and the producer's own identity as provider and
snapshot in a `decision.MeanSource` or `inverse_query.MeanClaim`. The consumer
then answers the expectation of an affine utility and nothing else: no standard
error, regret, law or export is carried, and a quantile, probability or
nonlinear-utility contract is refused `decision_evaluation.mean_source_insufficient`
(`decision_contract_unsatisfied`). The one exception is the cohort decision
source, which has a native `MeanSource`.

## Scientific bridges

A bridge derives a new point mean of another quantity under declared
assumptions. A bridged claim has no law, no posterior and no draws.

| Route | Inference mode |
| --- | --- |
| latent construct and measured outcome | point-only (affine or misclassification correction) |
| stated preference and realized behavior | point-only |
| surrogate and terminal outcome | point-only (trial-level least squares inside the validated range) |
| predictive quantity and causal quantity | point-only |
| model parameter and intervention response | point-only (declared affine contrast) |
| scientific endpoint and decision utility | point-only (declared affine utility) |
| interval or posterior of a bridged value | closed interval |

Two pairs are closed whatever is declared: a model score as a probability
(`scientific_bridge.model_score_as_probability`) and a predictive importance as
a causal effect (`scientific_bridge.predictive_importance_as_causal_effect`).
An association offered as an intervention and a proxy offered as the construct
are refused by name. The artifact `scientific_bridge_v1` is consumed
independently by `consume_scientific_bridge_artifact`.

## Cohort decision source (fitted effect model to cohort mean)

A retained fitted effect model decides for a declared cohort. The only issued
quantity is the weighted mean treatment contrast, a point bound to the cohort
snapshot.

| Route | Inference mode |
| --- | --- |
| weighted cohort mean contrast, cohort of the model's own population | point-only, no standard error carried |
| cohort of another population under a declared covariate shift | point-only, labelled extrapolative; every row inside the retained support contract |
| probability, quantile, nonlinear utility | closed |
| interval of the cohort mean | Student-t interval (HC3) of a natively fitted linear effect, from `source.interval()`, with its calibration status; any other source refuses `cohort_decision.interval_requires_native_fit` or `cohort_decision.interval_not_supported` (`route_not_supported`) |

Rows outside the retained support contract refuse `cohort_decision.outside_support`
and a model with no support contract `cohort_decision.support_contract_absent`
(both `invalid_argument`).

**Reliability of a cohort decision.** A cohort decision output is a point-only
mean contrast: it has no law and no draws, so the reliability carrier has
nothing to take. A request for draws of the contrast is refused
`cohort_decision.joint_law_required`; the carrier's own entry does not accept a
cohort source (`CausalTypeError` from `decision_reliability.assess`), and a
hand-built carrier with fewer than four draws is refused
`decision_reliability.invalid_input`. To obtain a reliability statement the
caller supplies per-draw utilities from an aligned law (for example posterior
draws of the effect model's coefficients mapped through the cohort), with the
stream they came from. The coefficient covariance a compact linear model
retains is a different route and does not produce draws here. No adapter from a
cohort source to draws exists, because the source holds
no draws to adapt.

## Observation-conditioned queries

Exact given a declared finite model, or a point value of a fitted one. The
paired comparator `P(y | do(s))` is part of the same query family. The
artifact supports an observing-versus-intervening comparison.

| Route | Inference mode |
| --- | --- |
| conditioning, intervention, paired comparison on a composed finite model | exact finite (declared mechanisms) or point-only (fitted mechanisms) |
| measured signal through a declared measurement model | exact finite or point-only; premise: non-differential error |
| threshold crossing | exact finite |
| posterior update (finite space, Beta-Bernoulli) | exact finite |
| evidence required (Bayes factor, observations) | exact finite |
| interval or calibrated probability | closed interval |

An assigned or hypothetical value in a conditioning slot is
`observation_query.intervention_in_conditioning_slot`; a recorded indicator
read as the construct is `observation_query.measured_as_construct`.

## Sequential policy evaluation

A supplied contingent policy is evaluated on a declared finite model; it is
never searched for.

| Route | Inference mode |
| --- | --- |
| sequential g-formula (exact enumeration of histories) | exact finite, conditional on exchangeability, consistency and positivity |
| off-policy from logged trajectories | point value with a Wald interval, reported with its calibration status, and effective sample size |
| rollouts on common random streams | diagnostic: Monte Carlo estimate of the enumerated value, uncalibrated standard error |
| comparison of named policies, value of collecting evidence | point-only (ordering of supplied policies; EVSI cross-check) |
| interval or posterior of a policy value | closed interval |

A policy learned from the data under evaluation is
`sequential_evaluation.policy_change_refused`; a static reweighted score table
`sequential_evaluation.static_score_table`; an action taken in a reachable
history with no declared support `sequential_evaluation.action_not_supported`
(`history_support_violated`).

**Reliability of a sequential evaluation.** No adapter exists. A search of the code finds no producer of `DecisionDraws` outside the
decision-reliability module, and `RolloutEstimate` exposes only the mean, its
standard error, the rollout count, the seed and the stream scheme, not the
per-rollout utilities. An adapter would need the following values from each rollout.

| `DecisionDraws` field | Value from a rollout evaluation |
| --- | --- |
| candidate id | the policy identity |
| utilities | the total utility of rollout `r` of that policy, `r = 0..R-1` |
| segment | one `StreamId` for the evaluation (run seed = the rollout seed, label = the model identity and stream scheme), draws `[0, R)` |
| coupling | `shared_simulation` for policies on the same model and seed: every uniform is keyed by `(seed, rollout, time, role)`, so the policies see the same randomness |
| source | `known_law` (the declared finite model; parameter uncertainty is not propagated and the model's receipt says so) |
| within-stream | `independent` (rollouts are independent) |
| origin | `enumerated` (policies are supplied, never searched) |
| producer | `sequential_evaluation` |

Policies on different models or seeds are not one shared simulation and are
refused as `joint_law_required`. For off-policy evaluation the per-trajectory
weighted return `w_i G_i` of each policy would be the utility, with
`shared_simulation` over the one logged set; per-candidate weights go in the
utilities, because the carrier's importance weights are shared across
candidates. The exact g-formula enumerates outcomes and has no Monte Carlo error.

## Adaptive inference

Data from an experiment whose assignment adapts to outcomes are never analysed
as a fixed sample. Every route is point-only or a labelled diagnostic.

| Paradigm and route | Inference mode | Decision | Inverse query | Sensitivity | Design ranking | Counterfactual | Transport | Temporal | Composition bundle | Decision reliability carrier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bayesian posterior (Beta-Bernoulli, probability each arm is best, expected loss) | exact finite under the declared prior (quadrature, no draws) | ADAPTER (the declared arm mean, same declaration as the executed adaptive-weighting value) | ADAPTER | REFUSED (`CausalTypeError`) | REFUSED (`CausalTypeError`: a point is neither prior nor signal) | NO ROUTE | NO ROUTE (decision recorded below) | NO ROUTE | REFUSED (`adaptive_inference_result_v1` has no node kind) | NO ROUTE (quadrature: no draws, no numerical error) |
| decision-theoretic stopping | diagnostic (a stop or continue decision as a function of history) | NO ROUTE (no estimand value) | NO ROUTE | REFUSED | REFUSED | NO ROUTE | NO ROUTE | NO ROUTE | REFUSED | NO ROUTE |
| frequentist fixed-sample on adaptive data | closed | REFUSED `adaptive_inference.fixed_sample_on_adaptive_data` (`adaptive_design_ignored`) | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED |
| frequentist adaptive weighting | point-only, martingale plug-in variance, uncalibrated | ADAPTER (executed: arm mean 51/112 of a four-unit epsilon-greedy history) | ADAPTER | REFUSED | REFUSED | NO ROUTE | NO ROUTE (decision recorded below) | NO ROUTE | REFUSED | NO ROUTE (analytic variance: no draws) |
| frequentist group sequential | diagnostic (boundaries and first crossing, fixed randomization) | NO ROUTE (no estimand value) | NO ROUTE | REFUSED | REFUSED | NO ROUTE | NO ROUTE | NO ROUTE | REFUSED | NO ROUTE |
| anytime-valid confidence sequence | diagnostic (time-uniform sequence for bounded outcomes, uncalibrated as a whole procedure) | NO ROUTE | NO ROUTE | REFUSED | REFUSED | NO ROUTE | NO ROUTE | NO ROUTE | REFUSED | NO ROUTE |
| interval or guarantee of an adaptive procedure | closed interval | REFUSED `adaptive_inference.interval_names_no_quantity` (`not_supported`) | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED | REFUSED |

The monitoring contract (`adaptive_monitoring_contract_v1`) is a design record,
not a value: it reaches `decision` and `inverse query` as REFUSED
(`CausalTypeError`),
and a recalculation plan only by a caller-declared digest. A cell of the
procedure matrix that describes no procedure, or that has no method yet, refuses
`route_not_supported` with `adaptive_inference.cell_incoherent` or
`adaptive_inference.cell_not_delivered`;
a paradigm with no route for a supported cell is
`adaptive_inference.paradigm_not_supported_for_cell`.

## Predictive assessment

A score is the loss of a predictive law on realized observations under a
declared validation design. It is not a decision source, a causal claim or the
probability that a claim holds.

| Route | Inference mode |
| --- | --- |
| proper scores (log, CRPS, Brier, energy) | point-only |
| score differences of paired predictors | point-only, labelled statistic |
| calibration diagnostics (PIT, reliability, coverage, sharpness) | diagnostic, not_measured |
| interval or significance level of a score | closed interval |

Overlap with fitting data is checked through the evidence ledger:
`predictive_assessment.in_sample` and `predictive_assessment.overlap_unknown`.
An iid assumption on a rolling-origin or blocked design is
`predictive_assessment.iid_not_supported_for_dependent_design`
(`sampling_dependence_unknown`).

## Decision reliability

Reliability is a diagnostic of numbers computed from draws. All outputs are
point diagnostics labelled uncalibrated.

| Route | Inference mode |
| --- | --- |
| Monte Carlo error of utility, difference, threshold probability, `CVaR`, quantile | diagnostic (standard error and effective sample size, uncalibrated) |
| ranking statements (best, top-k, better than baseline) | diagnostic (Monte Carlo probability under the supplied law, uncalibrated) |
| selection-aware evaluation (bound, held-out, split) | diagnostic (expectation bound under Gaussian error; held-out point estimate) |
| ranking probability, confidence set or interval for a selected decision | interval with its calibration slot |
| one combined uncertainty number | closed |

The carrier declares dependence and does not infer it. Undeclared candidate
coupling or serial dependence is refused (`sampling_dependence_unknown`) and a
coupling the stream identities contradict is `joint_law_required`. The carrier
cannot prove that supplied values are draws of a law: a constant series
declared a posterior is accepted structurally and reports zero spread, so the
declaration of the source paradigm is the caller's.

## Decisions recorded

| Question | Decision | Typed refusal the user sees | Owner |
| --- | --- | --- | --- |
| Reliability of cohort decision outputs | not connected: a point-only mean contrast carries no law and no draws | `cohort_decision.joint_law_required` for a request for draws of the contrast; `CausalTypeError` from `decision_reliability.assess` for the source; remedy: supply per-draw utilities from an aligned law | none (nothing to adapt) |
| Reliability of sequential evaluation | rollouts and off-policy weighted returns can feed the carrier; no adapter exists | none: the carrier has no entry that takes an evaluation object (`CausalTypeError`) | `antecedent-design` `sequential_evaluation/rollout.rs` (expose the per-rollout utilities) and `analysis/sequential_evaluation.rs` (the mapping table above) |
| Transported policy evaluation | refused: a value is for the model's own population | `sequential_evaluation.transported_policy_contract_missing` (`transport_missing_evidence`): names the selection diagram with the mechanisms marked invariant and a target initial-state law with support overlap | counterfactual transport owner for the contract |
| Temporal transport of a policy value | refused: no time-invariance contract across periods is declared | `sequential_evaluation.temporal_transport_contract_missing` (`transport_missing_evidence`): names the time-invariance contract across periods | `analysis/temporal_transport.rs` owner |
| Fitted effect model for a cohort of another population | bounded route: declared covariate shift, every row inside the support contract, point-only, labelled extrapolative; a native-only inverse query policy refuses | `cohort_decision.shift_declaration_required`, `cohort_decision.shift_support_failure`, `inverse_forward_source.transported_not_accepted` | `antecedent-io-core` `cohort_decision` and `antecedent-design` `cohort_decision_input` |
| Bridge used in another population | bounded route, as a declaration: a stated transportability premise, labelled transported, unresolved obligation; no selection-diagram derivation | `scientific_bridge.transport_premise_missing`, `scientific_bridge.transport_premise_mismatch` | `antecedent-contract` `bridge` |
| Adaptive trial data as a transport source | refused: assignment depends on history, so selection is policy-driven and no selection-diagram contract states it; a fixed-design analysis of such data is refused | `adaptive_inference.fixed_sample_on_adaptive_data` (`adaptive_design_ignored`); a transport entry takes no adaptive result (`CausalTypeError`) | none; a route would need the adaptive-design contract expressed as a selection node in the transport catalog |
| Observational-scenario inversion (`P(X | Y)` scenarios compatible with an outcome) | closed: it is not an action and no interval or ranking of scenarios is supported | `inverse.observational_scenarios` (`inverse_functional_unsupported`) | none |

## Unconnected cells and owners

| Cell | Owner |
| --- | --- |
| sequential rollouts to the decision reliability carrier | `crates/antecedent-design/src/sequential_evaluation/rollout.rs` (per-rollout utilities) and `crates/antecedent/src/analysis/sequential_evaluation.rs` (adapter to `DecisionDraws`) |
| sequential off-policy weighted returns to the decision reliability carrier | `crates/antecedent-design/src/sequential_evaluation/offpolicy.rs` (per-trajectory weighted returns) and the same facade file |
| sequential comparison of named policies to the carrier (rollout comparisons only) | the same owners |

## Reading the tables

- Apart from the intervals the rows name (the cohort mean of a native fit and
  the published decision-reliability statements), frequentist and Bayesian
  guarantees are not supported for any row: each would need an independent check
  of its whole-method construction, and every such route refuses with a typed
  refusal.
- The refusals named above, and their remedies, are listed in
  [refusal codes](reference/refusal-codes.md).
- The page for each family: [scientific bridges](scientific-bridges.md),
  [observation queries](observation-queries.md),
  [sequential evaluation](sequential-evaluation.md),
  [adaptive inference](adaptive-inference.md),
  [predictive assessment](predictive-assessment.md) and
  [decision reliability](decision-reliability.md).
