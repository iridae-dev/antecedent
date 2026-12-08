"""Held-out behavioral calibration, declared transport, and uncertainty propagation.

Training and target hold-out rows are distinct. Their conditional behavior rates
are 1/4 and 3/4; a target preference mean of 1/2 maps to 1/2. Their Brier score
is 3/16. This fixture does not establish invariance in a real population.
"""

from antecedent import decision
from antecedent import measurement_models as mm
from antecedent import predictive_assessment as pa
from antecedent import scientific_bridge as sb
from antecedent.artifacts import artifact_identity
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

TRAIN = ((0, 0), (0, 0), (0, 0), (0, 1), (1, 0), (1, 1), (1, 1), (1, 1))
HELD_OUT = ((1, 1), (0, 1), (1, 0), (0, 0), (1, 1), (0, 0), (1, 1), (0, 0))
# Separate measurement validation and target survey rows (IDs 16..31).
# Each pair is (true stated preference, recorded survey response).
MEASUREMENT_VALIDATION = (
    (0, 0),
    (0, 1),
    (0, 0),
    (0, 0),
    (1, 1),
    (1, 0),
    (1, 1),
    (1, 1),
)
SURVEY = (0, 0, 0, 0, 1, 1, 1, 1)
TRAIN_IDS = pa.keys("people", map(str, range(8)))
HELD_IDS = pa.keys("people", map(str, range(8, 16)))
MEASUREMENT_IDS = pa.keys("people", map(str, range(16, 24)))
SURVEY_IDS = pa.keys("people", map(str, range(24, 32)))


def assess_held_out(*, fit_ids=TRAIN_IDS, target=None):
    """Score held-out realized behavior, enforcing overlap by row identity."""
    rates = tuple(
        sum(y for x, y in TRAIN if x == group) / sum(x == group for x, _ in TRAIN)
        for group in (0, 1)
    )
    behavior = target or pa.Target("behavior", "target-population", "probability")
    observations = pa.Observations(
        behavior, HELD_IDS, "category", [y for _, y in HELD_OUT]
    )
    predictor = pa.Predictor(
        "behavioral-link",
        [pa.Bernoulli(rates[x]) for x, _ in HELD_OUT],
        pa.Target("behavior", "target-population", "probability"),
        source=pa.LawSource.provider(
            provider_id="example-analyst",
            object_id="conditional-rates",
            version_id="1",
            snapshot_id="training-rows-0-7",
            request_id="behavior-held-out",
        ),
        fit=pa.FitDeclaration.fitted_on(fit_ids),
    )
    return pa.assess(
        observations,
        [predictor],
        pa.ValidationDesign.held_out_split(),
        scores=("brier",),
        dependence=pa.Dependence.iid(),
        require_held_out=True,
    )


def measurement_transport(*, include_invariance=True, include_inputs=False):
    """Correct a target survey using independently paired validation observations."""
    true_ones = [recorded for true, recorded in MEASUREMENT_VALIDATION if true == 1]
    true_zeros = [recorded for true, recorded in MEASUREMENT_VALIDATION if true == 0]
    sensitivity = sum(true_ones) / len(true_ones)
    specificity = 1 - sum(true_zeros) / len(true_zeros)
    model = mm.MeasurementModel(
        indicator=mm.MeasurementVariable(
            "survey_response", "noisy_misclassified", "binary"
        ),
        construct=mm.MeasurementVariable("preference", "latent_scientific", "binary"),
        parameters=mm.BinaryParameters(
            (
                mm.BinaryRates(
                    sensitivity,
                    specificity,
                    sensitivity * (1 - sensitivity) / len(true_ones),
                    specificity * (1 - specificity) / len(true_zeros),
                ),
            ),
            min_youden=0.1,
        ),
        population_id="training-population",
        regime_id="observational",
        evidence=mm.ParameterEvidence.validation_sample(
            "measurement-validation-16-23", units=len(MEASUREMENT_VALIDATION)
        ),
        structure="non_differential",
    )
    analysis = mm.AnalysisBinding(
        construct_id="preference",
        population_id="target-population",
        regime_id="observational",
    )
    structure = (
        mm.InvarianceDeclaration(
            "training-population",
            "target-population",
            "analyst",
            ("sensitivity", "specificity"),
        )
        if include_invariance
        else None
    )
    result = require_success(
        mm.transport_measurement_model(
            [model],
            analysis,
            mm.BinaryPrevalenceRows(
                "people",
                [(str(24 + i), bool(value)) for i, value in enumerate(SURVEY)],
                validation=mm.BinaryValidationRows(
                    "people",
                    [
                        (str(16 + i), bool(reference), bool(recorded))
                        for i, (reference, recorded) in enumerate(
                            MEASUREMENT_VALIDATION
                        )
                    ],
                ),
            ),
            structure=structure,
        )
    )
    replay = require_success(
        mm.consume_measurement_model_artifact(
            bytes(result.export("survey-measurement")), result.estimate.model_identity
        )
    )
    if include_inputs:
        return result, replay, model, analysis, structure
    return result, replay


def bridge_contract(assessment_identity, *, include_transport=True):
    """A mapping with an explicit, unresolved cross-population premise."""
    source = ScientificQuantity.outcome(
        "preference",
        units="probability",
        population="target-population",
        regime="observational",
        functional="mean",
    )
    target = ScientificQuantity.outcome(
        "behavior",
        units="probability",
        population="target-population",
        regime="observational",
        functional="mean",
    )
    groups = tuple([y for x, y in TRAIN if x == group] for group in (0, 1))
    rates = tuple(sum(group) / len(group) for group in groups)
    variances = tuple(
        rate * (1 - rate) / len(group)
        for rate, group in zip(rates, groups, strict=True)
    )
    fit_scope = sb.Scope("training-population", "observational")
    target_scope = sb.Scope("target-population", "observational")
    premise = sb.TransportabilityPremise(
        "link-invariant",
        "The conditional preference-to-behavior relationship is stable across populations.",
        fit_scope,
        target_scope,
        evidence=assessment_identity,
    )
    contract = sb.BridgeContract(
        kind="preference_realized_behavior",
        source=source,
        source_class="stated_preference",
        target=target,
        target_class="realized_behavior",
        evidence_scope=fit_scope,
        mapping=sb.AffineMapping(rates[0], rates[1] - rates[0]),
        mapping_uncertainty=sb.MappingUncertainty(
            "training-rows-0-7",
            intercept_variance=variances[0],
            slope_variance=sum(variances),
            intercept_slope_covariance=-variances[0],
        ),
        source_dependence=sb.SourceDependence.independent(
            "disjoint-training-measurement-and-survey-rows"
        ),
        assumptions=(
            sb.Assumption(
                "behavioral-link",
                "behavioral_linkage",
                "The fitted conditional means apply to this preference measure.",
                evidence=assessment_identity,
            ),
        ),
        transport=premise if include_transport else None,
    )
    return contract, source, target


def run():
    assessment = assess_held_out()
    replay = pa.consume_predictive_assessment_artifact(
        bytes(assessment.export("held-out")), assessment.identity
    )
    measurement, measurement_replay, model, analysis, structure = measurement_transport(
        include_inputs=True
    )
    contract, _, target = bridge_contract(assessment.identity.digest)
    measurement_bytes = bytes(measurement.export("survey-measurement"))
    prepared = sb.prepare_scientific_bridge(contract)
    claim, receipt = prepared.derive_measurement(
        measurement_bytes,
        retained_identity=artifact_identity(measurement_bytes),
        model_identity=measurement.estimate.model_identity,
        models=[model],
        analysis=analysis,
        structure=structure,
        transport_identity=measurement.identity,
    )
    claim.propagated_uncertainty()
    consumed = prepared.consume_measurement(
        receipt, retained_identity=artifact_identity(receipt)
    )
    choice = decision.Contract(
        actions=(
            decision.Action("hold", (target,), 0.0 * decision.x(0)),
            decision.Action("offer", (target,), decision.x(0) - 0.45),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target-population",
    )
    verdict = require_success(choice.evaluate(claim))
    return assessment, replay, measurement, measurement_replay, claim, consumed, verdict


if __name__ == "__main__":
    assessment, _, _, _, claim, _, verdict = run()
    print("held-out:", assessment.report.predictor("behavioral-link").overlap.label)
    print("bridged mean:", claim.value, "transported:", claim.transported)
    print("propagated variance:", claim.propagated_variance)
    print("selected:", verdict.selected)

    # Independent references, computed from the raw rows rather than the library's outputs.
    rate = {
        g: sum(y for x, y in TRAIN if x == g) / sum(x == g for x, _ in TRAIN)
        for g in (0, 1)
    }
    assert rate == {0: 0.25, 1: 0.75}
    brier = sum((rate[x] - y) ** 2 for x, y in HELD_OUT) / len(HELD_OUT)
    assert abs(brier - 3 / 16) < 1e-12
    sensitivity = sum(r for t, r in MEASUREMENT_VALIDATION if t) / sum(
        t for t, _ in MEASUREMENT_VALIDATION
    )
    specificity = 1 - sum(r for t, r in MEASUREMENT_VALIDATION if not t) / sum(
        not t for t, _ in MEASUREMENT_VALIDATION
    )
    prevalence = (sum(SURVEY) / len(SURVEY) + specificity - 1) / (
        sensitivity + specificity - 1
    )
    expected_mean = rate[0] + (rate[1] - rate[0]) * prevalence
    assert abs(expected_mean - 0.5) < 1e-12
    assert abs(claim.value - expected_mean) < 1e-9
    assert claim.transported is True
    assert claim.propagated_variance is not None and claim.propagated_variance > 0.0
    # Offering pays `mean - 0.45` against a zero-utility hold, so it is selected exactly when
    # the bridged mean exceeds the cost.
    assert verdict.selected == (("offer",) if expected_mean > 0.45 else ("hold",))
