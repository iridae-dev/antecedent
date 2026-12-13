# Composing producers and consumers

A consumer admits the operations, coordinates, reading, and evidence declared
by its input. A new producer that supplies that declaration uses the same
consumer path. The [generated composition admission matrix](composition.md#generated-composition-admission)
covers the declaration checks for ordered operation pairs and reachable triples.
A concrete route also checks the premises that depend on its evidence and
execution inputs.

The concrete artifact and boundary tests remain in
`python/tests/test_producer_consumer_matrix.py`. Each runs a specific declaration
and checks its own scientific value, provenance, or typed refusal.

## Findings

- **Typed input and exporter boundaries.** `Contract.evaluate` accepts only an aligned joint
  artifact, a bound external claim or a mean source. `design.DesignDecision` requires a
  typed prior and action utilities. Bundle exporters must accept the declared `artifact_id`
  keyword; an incompatible signature raises `CausalTypeError` before invocation. Errors
  raised inside a valid callback propagate with their original type. Exported bytes still
  pass the Rust verifier for the requested bundle node kind.
- **Identity-only binding.** `design.DesignDecision(contract="<identity>", actions=...)`
  binds a contract by identity string only and does not check the action set against it; a
  `Contract` object does check it.
- **Checked original prior adapter.** `design.adapt_prior_to_signal` invokes the Rust adapter over original catalog posterior bytes; canonical ranking retains its sampled prior, source digests, transport declaration and observation-overlap checks. Numerical artifact replay does not independently authenticate source origin or caller-declared historical observation identities. See `test_prior_signal_bridge.py`.
- **Declarative plans and executed adapters differ.** `plan_recalculation` compares
  caller-supplied digests. Executing family sessions bind checked native state and
  measure actual work; the plan alone supplies no evidence that a fit or provider
  exists. See [recalculation capabilities](recalculation-capabilities.md).
- **Point-only producers use checked scientific mean adapters.** Measurement results,
  composed mechanism models, ledger synthesis outcomes, transported counterfactuals,
  observation claims and propagated means expose `as_mean_source(...)`. The canonical
  `results.MeanSource` is accepted by decision and inverse-query consumers. A producer
  carrying complete compatible coordinates may enter directly; otherwise the adapter
  requires explicit quantity, units, population, regime and selected functional or
  contrast. It retains values, identities, evidence and lineage. Standard errors,
  variance, laws and samples do not become joint decision uncertainty; quantile and
  probability criteria still refuse `decision_evaluation.mean_source_insufficient`.
  A ledger dependence envelope has no point. A transported probability is the mean
  of its binary indicator, requiring an explicit compatible functional declaration.
- **Observation-query and scientific-bridge artifacts replay in bundles.**
  An `observation_query` or `scientific_bridge` artifact is replayed by its own consumer, and a
  parameter-redraw query or a bridge of draws publishes its aligned table, so a decision result
  rests on the node as on a distribution; a bridged mean publishes `mean_only` and cannot feed a
  law. A propagation chain (`propagation_chain` node) is replayed stage by stage. A version-2
  chain read as `posterior` or `predictive` retains its aligned output column and any row weights,
  and independent consumption replays them bit for bit. The bundle node still publishes only its
  summary. `chain_decision_v1` compiles that retained scalar law with a multi-action
  `DecisionContract`, retaining the contract and chain record and replaying the decision
  independently. Version 4 retains several aligned output columns with one common row-weight
  vector for a joint multi-coordinate decision. It is not yet a bundle decision node.
  A version-3 `assumption_envelope` chain retains per-draw lower and upper bounds under its
  declared interval assumptions, with optional row weights. Replay verifies those columns;
  `chain_robust_decision_v1` compiles their rowwise enclosures with a multi-action maximin
  contract, conservatively bounds nonlinear utilities and chance constraints, and replays
  the result. The bundle reports chain bounds as uncalibrated diagnostics and publishes no
  causal law or coverage.
- **A recalculation plan reads caller-declared stage digests.** The stage identity
  describes which input changed. A compatible artifact can carry a separate
  witness that its producer ran.
- **A decision-reliability report is a diagnostic, not a source.** `decision_reliability.assess`
  returns three separate uncertainty components over a finite candidate set, all labelled
  uncalibrated. For a decision or inverse query, the caller declares
  the decided candidate's expected utility as a `MeanSource` or `MeanClaim`, with the draws
  digest as snapshot and the candidate-set digest as provider; the standard error, the ranking
  probabilities and the winner's-curse bound are not carried, and a quantile or probability
  contract is refused `decision_evaluation.mean_source_insufficient`. Its artifact is not a
  bundle node kind; publishing a ranking probability or interval refuses `not_supported`.
- **Mean-only native producers remain mean-only.** Actual producer-issued aligned credible
  rows are retained when present; handcrafted views cannot create them. A joint law from a
  native Python response needs draws retained there; Rust supplies one from credible draws.

## Observation-conditioned query claims

An `observation_query_claim` is the answer to one observation-conditioned query: a probability
given recorded values, its interventional counterpart, a posterior or an evidence requirement. A
probability is not a law. It reaches the decision consumer only through two `MeanSource`
coordinates the caller declares (the conditional probability and the interventional probability
of the same event, with the claim identity as provider), which answers an affine utility only; a
quantile or probability contract is refused `decision_evaluation.mean_source_insufficient`.
Conditioning and intervention each retain their own claim identity. The interval and calibration routes are refused
(`observation_query.declared_model_has_no_sampling_interval`,
`observation_query.no_calibrated_probability`); see [observation-queries.md](observation-queries.md).

## Scientific bridge claims

A `scientific_bridge_claim` is a point-only mean of one scientific quantity derived
from a claim about another under declared assumptions ([scientific-bridges.md](scientific-bridges.md)).
A mean-valued claim retains its target quantity and reaches `decision` and `inverse_query`
directly when the consumer's scientific coordinates match. `claim.as_mean_source()` exposes
the canonical `results.MeanSource` explicitly, preserving the point, evidence, identity and
lineage. This adds no law or uncertainty support: `BridgedClaim.require_value_kind` refuses
predictive laws, posteriors, identified sets and joint outcome laws with
`scientific_bridge.value_kind_substitution`; quantile and probability criteria refuse
`decision_evaluation.mean_source_insufficient`. The original source remains inspectable and
the bridged interval remains closed (`scientific_bridge.interval_not_supported`).

## Fitted prediction boundary and the cohort-mean decision source

`CompactExport` includes the fitted model's support and mask declarations. The separate public `prediction.FittedEffectModel`
loads and verifies an executed parent analysis claim, then predicts CATE points from
its immutable fitted payload. Its `EffectPrediction` retains only point values and the
parent claim identity: it keeps no cohort snapshot, row identities, declared outcome
units or target-row support, and a bare prediction is not a `Contract.evaluate` source.
Prediction verification authenticates the parent model; it does not certify a new
cohort's support or create absolute potential-outcome means or a joint law.

The native cohort-mean contrast adapter closes that boundary for one operation. It
retains the verified fitted payload with the original query and contrast and the
producer's fitted-row support contract (a model without that contract is refused, not
assumed supported). It binds a cohort: strict named feature rows (none missing, none
extra), row identities, a cohort snapshot digest, a target population, finite
normalized weights and explicit outcome units. Every row is checked against the support
contract before anything is issued. It then issues one source-bound `mean_difference`
coordinate, the weighted mean of the conditional contrast, whose conditioning names the
cohort snapshot digest and whose parent claim, original diagnostics and assumptions are
preserved. The coordinate answers the expectation of an affine utility and nothing else.

| Request | Cohort-mean source |
| --- | --- |
| Expectation of an affine utility of the cohort-mean contrast | DIRECT: the one mean, point-only, no utility standard error or interval |
| Interval for the cohort mean | MEASURED for a natively fitted linear effect (Student-t, HC3, retained fit rows replayed by the consumer); REFUSED `route_not_supported` `cohort_decision.interval_requires_native_fit` for a declared export, `cohort_decision.interval_not_supported` for a shifted cohort or portable model |
| Probability, quantile, tail expectation, nonlinear utility | REFUSED: `decision_contract_unsatisfied`, `cohort_decision.law_not_supplied` (closed by logic: one expectation determines no law; per-draw cohort utilities under a declared shared law are the `DecisionDraws` carrier of the decision reliability routes) |
| Joint law with another quantity, or draws of the contrast | REFUSED: `joint_law_required`, `cohort_decision.joint_law_required` |
| Inverse query on the cohort-mean contrast | ADAPTER: the same mean as a finite-action forward source, point-only |
| Cohort from another population | ADAPTER under a declared covariate shift with every row inside the support contract; labelled `Extrapolative`; otherwise REFUSED `transport_missing_evidence`, `cohort_decision.shift_declaration_required` |

Trust follows the model's origin. A source built from a verified native analysis result
resolves as native: its numbers are recomputed from the retained payload and the cohort
rows, never read from a caller-supplied prediction. A source built from a caller-built
compact export is a declared model, resolves as an external attestation and is refused
where native is required. The export (`cohort_decision_source_v1`) embeds the model
payload, the cohort rows and the result; a consumer holding only the bytes and the
retained identity recomputes every number and refuses a changed row, weight,
coefficient, unit, population or parent, including a resealed container.

For a linear compact model that retains its coefficient covariance, the variance of
the weighted cohort-mean contrast `phibar' V phibar` is computable. It is reported as
an uncalibrated standard error on the source and is never passed to a decision input.
Its calibration is a whole-method design (cohort-weight and support-selection step
included) that has no independent construction check, so no interval is reported.


Composed Gaussian intervention queries publish an analytic univariate outcome
law for `outcome` coordinates. Inverse probability/quantile and quadratic utility
consumers read that law; the sealed inverse consumer replays the analytic functional.
Mean contrasts and mean coordinates retain point-only standing. Outcome variance
never grants a parameter posterior, calibrated interval, or joint intervention law.

Prepared fitted-mean retargeting uses a distinct producer/consumer contract:

| Producer | Consumer | Standing and refusals |
| --- | --- | --- |
| Successful prepared OLS/GLM AllObserved mean, zero bootstrap, no source weights/modifiers | Common `retarget` / `reexecute_retarget`, Rust and Python | Same frozen rows/coding/roles; original estimator covariance conditional on fixed Q; no DR label or outcome law. Fresh metadata, changed source and illegal weight parents refuse. |
| Contracted adjusted retarget result (`adjusted_fit_reuse`) | Independent analysis-result reader | Rehashes typed fit/row/design and target-weight bindings; does not numerically replay a fit from metadata. A matching live prepared handle can reexecute. |

| Producer | Consumer | Standing and refusals |
| --- | --- | --- |
| `JointSensitivityIntervalArtifact::checked`; Python `transport.advanced.export_joint_sensitivity_interval` on an executed z baseline | Rust `consume` / `consume_with_limits`; Python artifact `replay` / `consume_joint_sensitivity_interval` | Separate v1 interval: range v3 is unchanged. Replays the exact stored seed, box, count-table procedure and numbers. Current calibration is derived independently of stored historical annotation. Excess limits, unsupported versions/procedures and resealed numerical edits refuse. Broader MNAR/MSM sampling composition is not provided. |

The compiled robust slice uses an explicit joint scenario source. Rust
`JointScenarioCarrier::consume` checks an independently retained source digest;
`CompiledRobustDecision::consume` recomputes the robust readout under an
independently compiled compatible owner. Python exposes these through
`decision_robust` and `ant.load(..., context=antecedent.artifacts.LoadContext(robust_source=owner))`.
The source/result frames are separately versioned. Their identities retain
support, completion counts, declared dependence, unfinished search and unresolved
mass; replay preserves conditional scenario standing and grants no posterior or
native verification of the supplied laws. Missing joint structure, marginal-only
sources, incompatible owners and altered numerical readouts refuse.
