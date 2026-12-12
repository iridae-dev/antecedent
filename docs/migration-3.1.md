# Migrate from 3.0 to 3.1

The [2.4 to 3.0 guide](migration.md) still applies. These are the 3.1 calls. Each block is self-contained and checks the value or refusal it describes.

## Declare a slope the trial estimates

`estimate_cuped_effect(outcomes, covariate, assignment, propensity)` still runs, warns, and does not go through the compiler. Declare the same covariate on the query. The compiled estimator is `randomized.estimated_cuped_ht_itt` (`Estimator.RANDOMIZED_ESTIMATED_CUPED_HT_ITT`). The result publishes the pooled slope as `adjustment_coefficient` and names the route in `uncertainty`. `estimate_ancova_effect` is the same query with `ancova_covariates=(...)`; the coefficient on each covariate is `effect.adjustment_coefficients`, `(name, coefficient)` pairs in declaration order, equal to the direct call's.

Nuisance models you supply are a different declaration: [Use your own outcome and treatment models](tutorials/external-learners.md). `analyze_trial_aipw` and `analyze_joint_cells` are the compiled forms of those learner routes.

<!-- exec: migrate-cuped -->
```python
import warnings

import numpy as np

import antecedent as ant
from antecedent import interference
from antecedent.experiment import (
    EstimatedCUPED,
    ExperimentDesign,
    RandomizedEffect,
    estimate_cuped_effect,
)
from antecedent.outcomes import require_success

rows = 40
assigned = [i % 2 == 0 for i in range(rows)]
baseline = np.sin(0.2 * np.arange(rows))
outcome = 1.0 + 1.5 * baseline + np.asarray(assigned, dtype=float)
design = ExperimentDesign(
    interference.BernoulliAssignment(0.5),
    assigned,
    [f"u{i}" for i in range(rows)],
    [f"r{i}" for i in range(rows)],
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", FutureWarning)
    direct = estimate_cuped_effect(outcome, baseline, assigned, 0.5)
assert any("estimate_cuped_effect" in str(item.message) for item in caught)
fit = require_success(
    ant.analyze(
        {"outcome": outcome, "baseline": baseline},
        query=RandomizedEffect(
            "outcome", design, estimated_cuped=EstimatedCUPED("baseline")
        ),
        refute="none",
    )
)
effect = fit.randomized_effect
assert effect.adjustment_coefficient == direct.adjustment_coefficient
assert "estimated_cuped" in effect.uncertainty
assert (
    ant.Estimator.RANDOMIZED_ESTIMATED_CUPED_HT_ITT
    == "randomized.estimated_cuped_ht_itt"
)
```

## Compile the decision, then run it

`Contract.compile` binds the contract to a prepared study and states the demand before any fit. `execute` is the fit. On this line, the higher dose ranks first.

<!-- exec: migrate-decision -->
```python
import numpy as np

import antecedent as ant
from antecedent import decision
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

dose = np.linspace(0.0, 2.0, 48)
prepared = ant.prepare(
    {"t": dose, "y": 0.5 + 1.5 * dose},
    graph=[("t", "y")],
    query=ant.ResponseCurve("t", "y", grid=[0.5, 1.5]),
    inference=ant.Frequentist(bootstrap=0),
    refute="none",
)


def mean_at(value: float) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id="y",
        variable_name="y",
        role="outcome",
        units="points",
        population_id="target",
        regime_id=f"do(t={value})",
        horizon=0,
        functional_id="mean",
    )


contract = decision.Contract(
    actions=(
        decision.Action("low", inputs=(mean_at(0.5),), utility=decision.x(0)),
        decision.Action("high", inputs=(mean_at(1.5),), utility=decision.x(0)),
    ),
    utility_units="points",
    criterion=decision.Criterion.expected_utility(),
    target_population="target",
)
compiled = require_success(contract.compile(prepared))
assert compiled.representation == "mean"
decided = require_success(compiled.execute())
assert decided.choice == "high"
assert decided.standing == "best"
assert (
    decided.statement
    == "Action high ranks first on expected utility of a frequentist point estimate."
)
```

`standing` and `statement` are the words on every decision result. `best` is a unique first rank. The wire names added for trade-off ranges (`ClassPriorIdentityWire::Uniform`, `ClassPriorIdentityWire::Annotated`, `StructuralWeightBasisWire::PosteriorWithDeclaredClassPrior`, `StructuralWeightBasisWire::SampledClassMeasure`, `JointDesignInference::IndependentUnitBootstrap`) are new variants. Existing wire bytes, labels, and identities are unchanged.

## Resume the study, or load the claim

`save_compiled_study` writes the program. `open_study` with that identity can estimate again, and the resumed estimate equals the sealed claim. A container that is not that program opens without an estimate. `load` of an analysis artifact reads the claim and does not restore the study. Pass the identity the consumer retained (`artifacts.artifact_identity`) as `retained_identity=`.

<!-- exec: migrate-resume -->
```python
import antecedent as ant
from antecedent import compiled_study

outcome = ant.analyze(
    {"a": [0.0, 0.0, 1.0, 1.0], "y": [0.0, 0.0, 2.0, 2.0]},
    graph=[("a", "y")],
    query=ant.AverageEffect("a", "y"),
    inference=ant.Frequentist(bootstrap=0),
    refute="none",
)
assert outcome.answer.value == 2.0
saved = outcome.study.save_compiled_study()
resumed = compiled_study.open_study(saved.data, saved.expected_identity)
assert resumed.resumable
assert resumed.estimate == resumed.claim_estimate == 2.0

opaque = compiled_study.write(b"opaque", ())
opened = compiled_study.open_study(opaque.data, opaque.expected_identity)
assert opened.resumable is False
assert opened.estimate is None

artifact = outcome.export()
kept = ant.artifacts.artifact_identity(artifact.data)
loaded = ant.load(
    artifact.data, expected=artifact.expectation, retained_identity=kept
)
assert loaded.study is None
assert loaded.answer.value == 2.0
```

## Read a resource refusal

A limit that stops the work before a scientific result exists raises `errors.CausalResourceError`. The message names the pool. An admission budget of `memory_bytes=0` says `admission wait`. The registered code [`execution_resource_limit`](reference/refusal-codes.md) is that refusal when a route reports a reason code. No effect follows from either form.

<!-- exec: migrate-resource -->
```python
import antecedent as ant
from antecedent.errors import CausalResourceError
from antecedent.execution import ResourceLimits

try:
    ant.prepare(
        {"t": [0.0, 1.0, 0.0, 1.0], "y": [0.0, 2.0, 0.0, 2.0]},
        graph=[("t", "y")],
        query=ant.AverageEffect("t", "y"),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
        execution=ant.Execution(limits=ResourceLimits(memory_bytes=0)),
    )
except CausalResourceError as refusal:
    assert "admission wait" in str(refusal)
else:
    raise AssertionError("a zero memory budget must refuse")
```

## A law that states no support mask

`DecisionInput.from_distribution` reads the artifact's mask as coordinate support. An artifact with no mask states no coordinate. Without a native execution record behind the law, each coordinate is `missing_evidence`.

<!-- exec: migrate-mask -->
```python
import numpy as np

from antecedent import composition
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)


def coordinate(regime: str) -> ScientificQuantity:
    return ScientificQuantity.of(
        "outcome", "y", units="units", population="target", regime=regime
    )


identity = DistributionIdentity(
    semantic="interventional_predictive",
    quantities=(coordinate("do(a=0)"), coordinate("do(a=1)")),
    alignment="joint",
    source_id="study",
    provider_id="caller",
    rng_id="deterministic_exact",
    snapshot_id="snap",
    causal_contract_id="checked-contract",
)
law = JointDistributionArtifact(
    identity,
    np.array([[1.0, 3.0], [2.0, 4.0]]),
    calibration="not_measured",
    trust="externally_attested",
)
source = composition.DecisionInput.from_distribution("law", law)
assert [item.status for item in source.support] == [
    "missing_evidence",
    "missing_evidence",
]
```

## Recalculation receipt version

A recalculation receipt records its planner rule in the version word. Version 1 is the first-change rule, and its bytes are the bytes from before this release, so an older reader still accepts it. Version 2 is the removal-first rule, written when a removed input sat beside an earlier change. `RECALC_RECEIPT_ARTIFACT_VERSION` is 1 and `RECALC_RECEIPT_REMOVAL_FIRST_VERSION` is 2. `planner_rule_of_version` maps those two words and refuses any other. A reader older than this release refuses a version 2 receipt.

## Read a result's measurement and citations

A result's evidence is `citations()` and `measurement`. The per-family `calibration` accessors and `method_provenance` keep returning what they did and warn until 4.0.

```python
outcome = ant.analyze(data, graph=graph, query=query)

# before
outcome.method_provenance.records
outcome.value.calibration.status

# after
outcome.citations()                                  # the published sources, once each
antecedent.citations.provenance_of(outcome).records  # the records, when you need ids and digests
outcome.measurement                                  # what the unit's records say about each product
outcome.measurement.reason                           # why nothing is measured, when nothing is
```

`result.calibration` and `RepeatedMeasuresPosterior.calibration` and `JointDistributionArtifact.calibration` warn and point to `measurement`. The `calibration` fields of the family results that carry a `measurement` warn the same way when user code reads them (`ComposedInterval`, `JointResponseLaw`, `EffectConstancyResult`, `TrialConfidenceSet`, `SplitReceipt.whole_method_calibration`, `AnalysisBinding.whole_method_calibration`, and the candidate and learner results of the transport routes, which now also have `measurement`); the stored value, construction, `repr`, `==`, `to_dict()`, `dataclasses.asdict`, pickling and `match` patterns are unchanged and do not warn. The `calibration` of `TemporalDesignEstimate`, `AssociationEstimate` and `AssociationPrediction` points to the `measurement` of the result that carries them. The same holds for `QuasiRolloutEstimate`, `IvBoundsEstimate`, `PeriodHistoryMatchEstimate.calibration_measured` and `SequentialContrastEstimate.calibration_measured`. `ConsumedRanking`, `StudyRanking`, `PlanningResult`, `IntegratedScheduleDecision`, `TargetRefutation` and the predictive-assessment `Diagnostics`, `DistributionDrift`, `ScoreDifference` and `ScoreInterval` (including `calibration_sha`) have their own `measurement`, and their `calibration` warns toward it. `MatchedCaseControlResult.interval_calibration`, `MeasuredCrossWorldInterval`, `DiscretizedContrast`, `CrossFittedPolicyValueCandidate`, `PremiseAssessment`, `BridgeTransportDecision`, `CyclicDecisionResult`, `TransportDecisionResult`, `TemporalPathResult`, `SamplingAssumptionUnion`, `BridgedDistribution` and `RefusalReport` carry a `measurement` that names the unit their route runs under (none for a result replayed from an artifact), and their `calibration` warns toward it. `RepeatedMeasuresReport` and `RepeatedMeasuresPosterior` answer the unit of the repeated-measures procedure. A `calibration` a caller declares (a node's declared guarantee, an interface contract label) is an input, not a status, and is not deprecated. `result.inspect().calibration` also warns when user code reads it and names `result.measurement`; rendering the inspection and `to_dict()` are unchanged and do not warn. In Rust, call `StudyResult::citations()` and `StudyResult::measurement()`; each family result that had a `calibration()` has a `measurement()`.

## Read a family result's evidence through `measurement`

The result families below carry a `measurement` that names the unit their route runs under and reports what the measurement records say about it. Their `calibration` members keep returning what they did and warn toward `measurement` until 4.0; the stored value, construction, `repr`, `==`, `to_dict()`, `dataclasses.asdict` and pickling are unchanged and do not warn.

- `CategoricalEffects.calibration`, `CategoricalPosterior.calibration` and `MonotonicityTest.calibration`.
- `PosteriorResult.calibration`, `HierarchicalPosterior.calibration`, `StoppingResult.calibration`, `StudyRank.calibration` and `ConsumedChoiceResult.calibration` of choice inference; `OperatingCharacteristics` and a study ranking carry `measurement`.
- `MediationEffects.calibration` and `MediationInterval.calibration`.
- `BridgedClaimInterval.calibration`, `PropagatedUncertainty.calibration`, `TrialBridgeConfidenceInterval.calibration_status` and `BridgeIntervalDecision.decision_calibration`.
- `DesignRankingResult.calibration`, for each route that produces one.
- `PreparedDiscretizedComposition.calibration`.
- `SplitEffectInterval.calibration`.
- `OffPolicyInterval.calibration`.
- `PooledDifferentialCorrection.calibration`.
- `LatentClassEffects.calibration`.
- `MultiLevelEffect.calibration`.
- `ObservationalSurvivalEffect.calibration`.
- `JointEffects.calibration` of vector treatment.
- `ChoiceEstimate.interval_calibration`.

In Rust, `CategoricalTreatment::measurement()`, `ChoiceInferenceOutcome::measurement()`, `NonlinearMediation::measurement()`, `BridgedClaimInterval::measurement()`, `TrialBridgeConfidenceInterval::measurement()`, `BridgeIntervalDecision::measurement()`, `DesignRankingEvaluation::measurement()`, `PreparedDiscretizedComposition::measurement()`, `SplitAnalysisEffect::measurement()`, `OffPolicyEstimate::measurement()`, `PooledDifferentialRun::measurement()`, `LatentClassEffects::measurement()`, `MultiLevelTreatment::measurement()`, `ObservationalSurvivalEffect::measurement()` and `VectorTreatment::measurement()` replace the status reads. `categorical_treatment_calibration()`, `design_ranking_calibration()`, `vector_treatment_calibration()`, `decision_calibration()` and the mediation artifact's `current_interval_calibration()` are deprecated. Public fields such as `SplitEffectInterval::calibration` keep their value and are read through `measurement()` on the owning result.

```python
result.measurement.unit
```

## Evaluate a treatment regime through a `LongitudinalRegime`

`regimes.evaluate_regime_value`, `regimes.evaluate_sequential_gformula` and `regimes.evaluate_sequential_doubly_robust` warn. Their replacement is a `LongitudinalRegime` query run through `analyze`. The result's `longitudinal_regime` carries the same value, probability minima, `subject_count`, `fold_ownership` and `crossfit_status` as the deprecated result. `fold_ownership` is `None` when the query declared no `fold_ids`.

A `regime=` callback becomes `LongitudinalRegime.from_dynamic_rule(...)`. It calls `rule(t, past_actions, covariates_through_t)` once per subject and period, with the old callback's arguments, and freezes the resulting action matrix. `covariate_history` becomes `predecision_covariates` and may be omitted for a rule that reads only the period and past actions. Because the rule is caller code that artifacts cannot replay, the query asks for `rule_id`, `rule_version` and `rule_provenance`. The rule is not called for periods after a declared dropout.

```python
# before
direct = regimes.evaluate_sequential_doubly_robust(
    outcomes, observed[:, -1], observed, treated, treat_when_low, q, propensity,
    subject_ids=ids, fold_ids=folds, prediction_fold_ids=folds, covariate_history=scores,
)

# after
query = LongitudinalRegime.from_dynamic_rule(
    outcome="y", treatment_history=treated, rule=treat_when_low, predecision_covariates=scores,
    rule_id="treat_when_low", rule_version="1", rule_provenance="example script",
    treatment_probabilities=propensity, subject_ids=ids, method="sequential_dr",
    q_predictions=q, observation_history=observed, fold_ids=folds,
    prediction_fold_ids=folds, excluded_fold_predictions=True,
)
result = require_success(ant.analyze({"y": outcomes}, query=query)).longitudinal_regime
```

The deprecated doubly robust call accepted `prediction_fold_ids` and recorded that they matched `fold_ids`. The query also needs `excluded_fold_predictions=True`. That flag is your attestation that each Q prediction came from a model trained without that subject's fold. Antecedent cannot verify it from the predictions. The augmentation is only valid for held-out predictions. The declaration is part of the query's identity, and it chooses the excluded-fold interval policy. Passing equal fold IDs alone does not declare it, so a query that omits the flag is refused with a message saying so.

## Estimate IPCW survival through `known_censoring`

`survival.estimate_survival_ipcw` and `survival.estimate_cumulative_incidence_ipcw` warn. Their replacement is a `SurvivalOutcome` or `CompetingRisksOutcome` run through `analyze`, with the censoring survival matrix given directly as `KnownCensoringSurvival.from_matrix(times, matrix)`. You build no data columns. The result's `survival` carries `minimum_censoring_survival`, `minimum_event_risk_set_control` and `minimum_event_risk_set_treated`, equal to the deprecated result's fields on the same inputs. A value below the positivity floor refuses as `positivity_violated`; a row that does not start at one or increases refuses as `invalid_argument`. The matrix is a row-aligned declaration on the query: `rebind` reuses it for a table with the same number of rows and refuses another row count as `invalid_argument`; replace it with `reconfigure(study, query=...)`, or use named columns to read the probabilities from the rebound table.

The same rule holds for every query family: `rebind(study, data=...)` and `estimate(study, data=...)` keep every declaration, including the query. Row-aligned arrays held on the query (a policy value's assignment, recommendations, nuisance predictions and subject ids, a longitudinal regime's histories, sequential-contrast folds, a design's realized assignment) are reused when the new table has the same number of rows. A table with another row count refuses with `invalid_argument`, naming the declaration, its length and the table's rows; prepare a new study, or replace the declaration on the same rows with `reconfigure(study, query=...)`. A held-out `PolicyValue` study no longer refuses a rebind on the same rows.

```python
# before
direct = survival.estimate_survival_ipcw(data, query, times=times, censoring_survival=g)

# after
query = SurvivalOutcome(
    "duration", "event", "treated", tau, randomized=True,
    observation_assumption=IndependentGiven(()),
    known_censoring=KnownCensoringSurvival.from_matrix(times, g),
)
estimate = ant.analyze(data, query=query).value.survival
```

## Bound a confounder from a study, or from summary numbers

`validation.omitted_variable_bias`, `omitted_variable_bias_vector` and `omitted_variable_bias_posterior` warn. For a study the library estimated, `validation.sensitivity_range(study, "omitted_variable_bias")` fits the adjustment and benchmarks itself. It takes the prepared study, the outcome of `estimate` or the result that outcome holds; a result knows its study. For a coefficient, standard error and residual degrees of freedom computed elsewhere, the replacement is `validation.supplied_omitted_variable_bias`, with `supplied_omitted_variable_bias_vector` for one summary per label and `supplied_omitted_variable_bias_posterior` for coefficient draws with their bias scale. They take the arguments of the deprecated functions and return the same numbers, with the identity of the compiled program under `summary["program"]`. A non-positive standard error is refused as before. `evalue`, `evalue_vector` and `evalue_posterior` have the same two replacements, `sensitivity_range` and `supplied_evalue`, `supplied_evalue_vector` and `supplied_evalue_posterior`.

```python
# before
direct = validation.omitted_variable_bias(0.8, 0.2, 120.0, benchmarks=[("age", 0.05, 0.1)])

# after
supplied = validation.supplied_omitted_variable_bias(0.8, 0.2, 120.0, benchmarks=[("age", 0.05, 0.1)])
```

## Read mediation summaries and posterior draws computed elsewhere

`validation.mediation_sensitivity_posterior` warns. For draws of the regression summaries computed outside the library, the replacement is `validation.supplied_mediation_sensitivity_posterior`; for a mediation study the library estimated, it is `validation.sensitivity_range(study, "mediation_posterior")`. `validation.mediation_sensitivity_vector` and `mediation_path_sensitivity` fit raw columns and warn toward `validation.sensitivity_vector_range` over one `ant.MediationEffect` study per outcome; for the regression summaries or the three path coefficients of each outcome computed outside the library, the replacements are `validation.supplied_mediation_sensitivity_vector` and `validation.supplied_mediation_sensitivity_paths`. They take the summaries of the deprecated functions and return the same numbers and ranges, with the identity of the compiled program under `summary["program"]`. `validation.msm_parameter_sensitivity` takes subject weights from any weighting scheme; it warns toward `validation.sensitivity_range(study, "msm_parameters")` on a longitudinal regime study the library fitted, and for an outcome, exposure columns and weights computed outside the library the replacement is `validation.supplied_msm_parameter_sensitivity`, which takes the deprecated function's arguments plus `execution` and returns the same numbers and range with `summary["program"]` set. `validation.prior_sensitivity_target` and `posterior_predictive_target` warn toward `refute_target` on a Bayesian study; for draws and replicated targets computed outside the library, the replacements are `validation.supplied_prior_sensitivity_target` and `validation.supplied_posterior_predictive_target`, which return the same `TargetCheck` with `program` set to the identity of the compiled program.

```python
# before
direct = validation.prior_sensitivity_target(labels, baseline, alternatives)

# after
check = validation.supplied_prior_sensitivity_target(labels, baseline, alternatives)
```

`AssumptionRange.calibration` warns toward `AssumptionRange.measurement`, which reports what the measurement records say about the unit the range was computed under; a range of a deprecated direct function reports that it ran under none. `SensitivityResult.measurement` and `TargetCheck.measurement` read the same.

## Name the mechanism-discrepancy protocol `protocol`

In `antecedent.mechanism_discrepancy` the measurement protocol (node, node unit, parents, protocol id) is now `MeasurementProtocol`, and the argument and field that hold it are `protocol`. `result.measurement` now means what it means on every result: what the measurement records say about the products of the unit the diagnostic runs under (`propagation_chain.mechanism_discrepancy_diagnostic`). That is a change of meaning, not only of name: code that read `result.measurement.node` or `result.measurement.parents` must read `result.protocol`.

`mechanism_discrepancy.Measurement` still resolves to `MeasurementProtocol` and warns. The keyword `measurement=` of `diagnose_mechanism_discrepancy`, `Sample`, `Sample.from_rows` and `Sample.from_summary` still works for `protocol=` and warns; passing both refuses. `result.calibration` warns and points to `result.measurement`. In Rust, `MechanismDiscrepancyArtifact::measurement()` replaces `mechanism_discrepancy_calibration()`, and `MechanismDiscrepancyReportWire::protocol` holds what its `measurement` field held.

```python
# before
declared = md.Measurement("V", "mg", parents=[("x", "cm")], protocol_id="protocol-1")
result = md.diagnose_mechanism_discrepancy(source=source, target=target, measurement=declared)
result.measurement.node        # "V": the protocol
result.calibration             # "not_measured"

# after
declared = md.MeasurementProtocol("V", "mg", parents=[("x", "cm")], protocol_id="protocol-1")
result = md.diagnose_mechanism_discrepancy(source=source, target=target, protocol=declared)
result.protocol.node           # "V": the protocol
result.measurement             # what the unit's records say about each product
```

## Answer a saturation design's three effects and a categorical difference in differences from one study

`interference.estimate_saturation_effects` and `quasi.estimate_categorical_did` return several contrasts from one call, and they warn. Each has a replacement that prepares one study over all of its contrasts, so the combined result keeps the lifecycle of any other query: `prepare`, `estimate`, `rebind`, `reconfigure` and `export`.

For a saturation design, make `SaturationContrasts` the `functional` of the `InterferenceQuery`. `analyze` returns a `SaturationEffectsResult`: `direct`, `spillover` and `total` are the compiled results of each effect, and `effect(name)` gives one as the `SaturationEffectEstimate` the deprecated function returned. The numbers are the deprecated function's, field by field, because both run the same exact kernel on the same unit table. `analyze` adds what a compiled result carries (exposure probabilities, a pointwise interval when its support gate passes, and the measurement and citations of each effect). The effects share no fit and no covariance is reported, as before.

```python
# before
effects = interference.estimate_saturation_effects(
    data, assignment=assignment, edges=edges, design=design, partial_interference=partial,
    exposure=interference.NeighborFraction(), outcome="y",
    reference_neighbor_exposure=0.5, low_neighbor_exposure=0.0, high_neighbor_exposure=1.0,
)
effects.total.hajek

# after
query = ant.InterferenceQuery(
    design, interference.NeighborFraction(),
    interference.SaturationContrasts("y", 0.5, 0.0, 1.0),
    network=edges, realized_assignment=assignment, partial_interference=partial,
)
effects = require_success(ant.analyze(data, graph=[], query=query))
effects.effect("total").hajek
```

For a categorical treatment, wrap the `DifferenceInDifferences`, `PanelDifferenceInDifferences` or `AugmentedPanelDiD` query in `quasi.CategoricalDifferenceInDifferences`, with the `reference` level, optionally the `levels` to contrast (every other observed level by default) and, for the augmented panel, the per-level `nuisance` columns. `analyze` returns a `CategoricalDidResult` with the `reference`, `design`, `assumptions`, the `contrasts` as the deprecated result held them and `contrast(level)`. Each contrast is fitted on the rows of its level and the reference by the compiled panel contrast, so the estimates, standard errors and subject counts equal the deprecated function's. The 2x2 form runs as a repeated cross-section, one sampled subject per row: its estimates and counts are unchanged and it now also reports the cluster-robust standard error that the point-only direct path left empty. The contrasts are not a joint model and no covariance between them is reported. A `rebind` keeps the prepared reference and levels; a level the new rows add is refused.

```python
# before
fit = quasi.estimate_categorical_did(data, design, reference="a", nuisance=columns)
fit.contrast("b").estimate

# after
query = quasi.CategoricalDifferenceInDifferences(design, reference="a", nuisance=columns)
fit = require_success(ant.analyze(data, query=query))
fit.contrast("b").estimate
```

In both, `ant.prepare` returns a study whose `members` are the compiled studies of each contrast (`study.members["total"]`), so a coordinate can be inspected, refuted or exported on its own, and `result.export()` returns one result artifact per contrast.

## Counterfactual contrasts of a fitted model keep their direct method unless the compiler refits that model

`FittedGcm.counterfactual_contrasts` warns only for a model the `Counterfactual` query refits: one fitted on a supplied graph from the candidates that route selects from (`candidates=["linear", "interactions", "additive_spline"]`) with the default selection rule. The route fits those heterogeneity-capable candidates itself, so a model fitted from the standard candidates alone can select different mechanisms, and therefore different unit effects, than the query returns. That model, and a model with its own constraints, splits or an accepted discovered structure, keeps the method without a warning. To move a standard-candidate model onto the compiled route, refit it with the candidates above first.

## Record external callback receipts on a finite-scenarios decision

`robust(kind="finite_scenarios", receipts=...)` retained the `ExternalReceipt`s of values an external callback supplied. `joint_scenario_carrier(study, contract, claims, joint_structure=..., exhaustive=..., receipts=...)` takes the same receipts. They enter the source's identity, survive `export()` and loading, and appear as `receipts` on the carrier and on every compiled result read from it; `native_verified` stays `False`. A carrier without receipts keeps the identity and bytes it had. A receipt must name a scenario that has draws and a scenario has one receipt.

The compiled finite-scenarios route also differs from the direct call in what it needs: a study to anchor the contract, a `joint_structure` declaration and an `exhaustive` declaration. A scenario whose draws are independent marginals is kept as declared, as the direct call keeps it, and the decision reads it as the direct call does: rows that cannot answer the contract leave that scenario unevaluated under `joint_law_required`, its mass is reported and the decision is incomplete.

## Continue a selective search after a compiled resume

`resume_compiled` returns a `CompiledResume` whose `session` is the live `SelectiveDiscovery` the deprecated `SelectiveDiscovery.resume` returned: it holds the resumed statistics, and `run`, `plan`, `export_state`, `add_claims`, the `request_*` methods, `outcome` and `retained_statistics` work on it as before. `outcome` and `report` are unchanged.

## Replay a trial-compatible confidence set under a retained identity

`replay_trial_compatible_transport_confidence_set` takes `retained_identity=` like the deprecated `verify_trial_compatible_transport_confidence_set_against`: pass `antecedent.artifacts.artifact_identity(receipt)` computed when the receipt was produced. The receipt is bound to it before it is read; without one the replay warns that it admitted an unbound artifact.

## Declare a repeated cross-section without a subject column, and one propensity for every row

A repeated cross-section has no repeated subjects. `PanelDifferenceInDifferences.repeated_cross_section(outcome, None, treated, post)` makes every row its own subject, so data that has no subject column run through `analyze`, as they did through `estimate_did`. Naming a subject column still works.

`ObservedExposureDesign(propensity_from=0.5, propensity_to=0.5, ...)` takes one number for every row, as `estimate_observational_network_exposure` did; it is stored as that many equal values. `assume_network_exchangeability=True` stays required: it declares that no unmeasured network-exposure confounding remains, which Antecedent cannot check.

## Read the cross-fitted nuisances of your own folds

`external_learners.cross_fit_aipw` returned the out-of-fold control-arm outcome, treated-arm outcome and propensity predictions of an explicit fold assignment and no estimate. `external_learners.analyze_ate(data, edges, treatment, outcome, learners=Learners(outcome_learner, treatment_learner), fold_ids=ids, estimator="dml")` cross-fits the same learners on those folds inside the compiled study and returns the effect with `result.control`, `result.treated`, `result.propensity` and `result.fold_ids`. With deterministic learners and the same folds the four vectors equal what `cross_fit_aipw` returned. `fold_ids` holds one non-negative id (at most 65535) per row of `data`; the largest id plus one is the fold count, every fold must keep an analysed row, and it excludes `folds`. It is accepted for `estimator="dml"` and `"dr_learner"`; the `aipw` estimator keeps its five study-assigned folds, so ask for the AIPW nuisances with `estimator="dml"` and `score="aipw"`. `result.propensity` is the out-of-fold propensity exactly as the learner returned it, before the overlap clip the score table applies, for weighted and unweighted fits alike; `weights=` is accepted as it was.

## Randomized exposure support and score-ranked uplift

`interference.estimate` under Bernoulli or complete randomization returned `support` with the units observed at each exposure level and `partial_interference_checked`. The compiled `analyze(...).interference.support` now carries the same `from_exposed_units`, `to_exposed_units` and `partial_interference_checked` for those designs; the cluster counts stay `None`, as they were.

`policy.uplift_by_score` ranked scores into bins with no requirement on how the scores were fitted, and a bin count above half the rows returned single-row bins with `nan` standard errors. `PolicyValue(uplift_scores=..., uplift_bin_count=...)` requires every bin to hold at least two evaluation rows, so a bin count above half the rows is refused. Scores that came from a model trained on other subjects go with `uplift_training_subject_ids` disjoint from the evaluation subjects. Scores cross-fitted on the evaluated rows themselves, where each row's score comes from a model that excluded that row's fold, go with the same fold declaration the outcome predictions use, with no training subjects: `PolicyValue(..., uplift_scores=scores, uplift_bin_count=4, fold_ids=folds, prediction_excluded_fold_ids=folds)` returns the bin contrasts `policy.uplift_by_score` returned for those scores. Scores that are neither disjoint from the evaluation subjects nor declared fold-excluded are refused, as are fold ids that differ from the excluded fold ids or cover fewer than two folds.
