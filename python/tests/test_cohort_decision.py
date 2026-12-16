"""A fitted effect model decides for a cohort: actual DR-learner producer, cohort adapter,
affine contract with hand-calculated cohort means and utilities, fresh-process replay and the
negative gates.

Oracle. The data are ``y = t (effect + 0.4 z) + z`` with a randomized binary treatment, so the
true conditional contrast is ``tau(z) = effect + 0.4 z``. The cohort rows and weights are fixed
in the test; the expected cohort mean is the weighted sum of the model's own CATE predictions
(computed here in numpy) and, within the estimator's tolerance, of the truth.
"""

from __future__ import annotations

import json
import subprocess
import sys

import antecedent as ac
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import cohort_decision as cd
from antecedent import decision
from antecedent import inverse_query as iq
from antecedent.compact_export import CompactExport, Intercept, Linear, Numeric, Quantity
from antecedent.errors import CausalTypeError, CausalValueError
from antecedent.estimators import DRLearner
from antecedent.outcomes import Outcome, require_success
from antecedent.prediction import FittedEffectModel

Z = [-0.8, 0.0, 0.5]
W = [0.25, 0.25, 0.5]
ROW_TOLERANCE = 1e-9


def source_data(effect: float = 2.0):
    rng = np.random.default_rng(19)
    z = np.tile(np.linspace(-1.0, 1.0, 21), 80)
    treatment = rng.binomial(1, 0.5, len(z)).astype(float)
    return {"z": z, "t": treatment, "y": treatment * (effect + 0.4 * z) + z}


def fitted_result(effect: float = 2.0):
    return require_success(
        ac.analyze(
            source_data(effect),
            graph=[("z", "t"), ("z", "y"), ("t", "y")],
            query=ac.AverageEffect(treatment="t", outcome="y"),
            estimator=DRLearner(),
            inference=ac.Frequentist(bootstrap=0),
            refute=False,
            execution=ac.Execution(seed=3),
        )
    )


@pytest.fixture(scope="module")
def model() -> FittedEffectModel:
    return fitted_result().fitted_model_from_source(source_data())


@pytest.fixture(scope="module")
def other_model() -> FittedEffectModel:
    return fitted_result(3.0).fitted_model_from_source(source_data(3.0))


def cohort(z=Z, w=W, population: str = "target", snapshot: str = "clinic-2026-q1"):
    return cd.CohortBinding(
        snapshot_id=snapshot, population=population, columns={"z": list(z)}, weights=list(w)
    )


def affine_contract(source: cd.CohortDecisionSource, slope: float, offset: float):
    return decision.Contract(
        actions=(
            decision.Action(
                "treat", inputs=(source.quantity,), utility=decision.x(0) * slope + offset
            ),
            decision.Action("wait", inputs=(source.quantity,), utility=decision.x(0) * 0.0),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population=source.quantity.population_id,
    )


def compact_model() -> CompactExport:
    return CompactExport.build(
        response=Quantity(
            "y",
            units="mmHg",
            role="outcome",
            regime="contrast:do(t=1)-do(t=0)",
            functional="conditional_mean_difference",
        ),
        inputs=[Numeric("z", -1.0, 1.0, units="1")],
        terms=[Intercept(), Linear("z")],
        coefficients=[2.0, 0.4],
        covariance=[[0.04, -0.01], [-0.01, 0.09]],
    )


# --------------------------------------------------------------------------- the producer path


def test_producer_to_cohort_to_affine_contract_matches_the_hand_calculation(model) -> None:
    source = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    assert source.is_native
    assert source.parent_claim == model.parent_claim
    # Hand calculation from the model's own CATE points.
    points = np.asarray(require_success(model.predict({"z": Z})).values)
    expected_mean = float(np.dot(W, points))
    assert source.mean_contrast == pytest.approx(expected_mean, abs=ROW_TOLERANCE)
    assert source.row_contrasts == pytest.approx(tuple(points), abs=ROW_TOLERANCE)
    # ... and, within the estimator's tolerance, the structural truth 2 + 0.4 * 0.0 + ...
    truth = 2.0 + 0.4 * float(np.dot(W, Z))
    assert source.mean_contrast == pytest.approx(truth, abs=1e-4), source.mean_contrast
    assert source.support["rows_outside"] == 0
    assert source.support_status == "supported"
    assert source.quantity.functional_id == "mean_difference"
    assert source.quantity.regime_id == "contrast:do(t=1)-do(t=0)"
    assert source.quantity.conditioning[0].value_id == cohort().digest

    # Affine utilities: 5 x - 2 and the do-nothing action; computed by hand from the mean.
    contract = affine_contract(source, 5.0, -2.0)
    for declared_source in (
        source,
        source.mean_source,
        Outcome(value=source),
        Outcome(value=source.mean_source),
    ):
        evaluated = require_success(contract.evaluate(declared_source))
        plan = contract.prepare(declared_source)
        for _ in range(2):
            assert require_success(plan.run())._body == evaluated._body
        by_id = {a.id: a for a in evaluated.actions}
        assert by_id["treat"].expected_utility == pytest.approx(5.0 * expected_mean - 2.0, abs=1e-8)
        assert by_id["wait"].expected_utility == pytest.approx(0.0, abs=1e-12)
        assert by_id["treat"].standard_error is None and evaluated.evpi is None
        assert evaluated.selected == ("treat",)
    # A loss-making utility waits.
    hold = require_success(affine_contract(source, 1.0, -10.0).evaluate(source))
    assert hold.selected == ("wait",)
    # A pure Rust-issued mean source: a hand-edited one is refused.
    tampered = decision.MeanSource(
        coordinates=source.mean_source.coordinates,
        means=(source.mean_contrast + 1.0,),
        provider_id=source.mean_source.provider_id,
        snapshot_id=source.mean_source.snapshot_id,
        causal_contract_id=source.mean_source.causal_contract_id,
        _original_cohort=source,
    )
    with pytest.raises(CausalValueError):
        require_success(contract.evaluate(tampered))
    with pytest.raises(CausalValueError):
        contract.prepare(tampered)


def test_probability_quantile_nonlinear_and_joint_law_requests_are_refused(model) -> None:
    source = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    contract = affine_contract(source, 5.0, -2.0)
    squared = decision.Contract(
        actions=(
            decision.Action(
                "treat", inputs=(source.quantity,), utility=decision.x(0) * decision.x(0)
            ),
            contract.actions[1],
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    with pytest.raises(decision.DecisionRefusal) as nonlinear:
        require_success(squared.evaluate(source))
    assert nonlinear.value.reason_code == "decision_contract_unsatisfied"
    for criterion in (
        decision.Criterion.threshold_probability(1.0),
        decision.Criterion.quantile(0.5),
    ):
        asked = decision.Contract(
            actions=contract.actions,
            utility_units="utility",
            criterion=criterion,
            target_population="target",
        )
        with pytest.raises(decision.DecisionRefusal) as law:
            require_success(asked.evaluate(source))
        assert law.value.reason_code == "decision_contract_unsatisfied"
    for kind, code, detail in (
        (
            "probability",
            "decision_contract_unsatisfied",
            reason_details.cohort_decision.LAW_NOT_SUPPLIED,
        ),
        (
            "quantile",
            "decision_contract_unsatisfied",
            reason_details.cohort_decision.LAW_NOT_SUPPLIED,
        ),
        (
            "nonlinear_utility",
            "decision_contract_unsatisfied",
            reason_details.cohort_decision.LAW_NOT_SUPPLIED,
        ),
        ("joint_law", "joint_law_required", reason_details.cohort_decision.JOINT_LAW_REQUIRED),
    ):
        with pytest.raises(cd.CohortDecisionRefusal) as refused:
            source.refuse(kind)
        assert (refused.value.reason_code, refused.value.detail) == (code, detail)
        assert refused.value.remedy
    with pytest.raises(cd.CohortDecisionRefusal) as interval:
        source.interval()
    assert interval.value.reason_code == "route_not_supported"
    assert interval.value.detail == reason_details.cohort_decision.INTERVAL_NOT_SUPPORTED


def test_the_source_replays_in_a_fresh_process_under_the_retained_identity(model, tmp_path) -> None:
    source = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    artifact = tmp_path / "cohort.ant"
    artifact.write_bytes(bytes(source.export()))
    code = """
import json, sys
from pathlib import Path
import antecedent as ac
from antecedent import cohort_decision as cd

def forbidden(*args, **kwargs):
    raise AssertionError('replay cannot analyze or refit')
ac.analyze = forbidden
replayed = cd.consume_cohort_decision_source(
    Path(sys.argv[1]).read_bytes(),
    expected_identity=sys.argv[2],
    parent_claim=sys.argv[3],
    population='target',
    outcome_units='mmHg',
    cohort_digest=sys.argv[4],
)
print(json.dumps({
    'mean': replayed.mean_contrast,
    'identity': replayed.identity,
    'native': replayed.is_native,
}))
"""
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(artifact),
            source.identity,
            model.parent_claim,
            cohort().digest,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    replayed = json.loads(child.stdout)
    assert replayed["mean"] == source.mean_contrast
    assert replayed["identity"] == source.identity
    assert replayed["native"] is True


# ----------------------------------------------------------------------- the negative gates


def test_missing_or_outside_support_and_schema_unit_population_contrast_are_refused(
    model,
) -> None:
    # Outside the fitted support: the row is named.
    with pytest.raises(cd.CohortDecisionRefusal) as outside:
        model.decision_source(
            cohort=cd.CohortBinding(
                snapshot_id="s",
                population="target",
                columns={"z": [0.0, 1.5]},
                row_ids=["patient-a", "patient-b"],
            ),
            outcome_units="mmHg",
        )
    assert outside.value.reason_code == "invalid_argument"
    assert outside.value.detail == reason_details.cohort_decision.OUTSIDE_SUPPORT
    assert "patient-b" in str(outside.value.offending)
    assert outside.value.remedy
    # Missing and extra features.
    with pytest.raises(cd.CohortDecisionRefusal) as missing:
        model.decision_source(
            cohort=cd.CohortBinding(
                snapshot_id="s", population="target", columns={"age": [40.0]}, weights=[1.0]
            ),
            outcome_units="mmHg",
        )
    assert missing.value.reason_code == "schema_mismatch"
    assert missing.value.detail == reason_details.cohort_decision.FEATURE_SCHEMA_MISMATCH
    with pytest.raises(cd.CohortDecisionRefusal) as extra:
        model.decision_source(
            cohort=cd.CohortBinding(
                snapshot_id="s",
                population="target",
                columns={"z": [0.0], "age": [40.0]},
                weights=[1.0],
            ),
            outcome_units="mmHg",
        )
    assert extra.value.detail == reason_details.cohort_decision.FEATURE_SCHEMA_MISMATCH
    # Units are required and never inferred.
    with pytest.raises(CausalValueError):
        model.decision_source(cohort=cohort(), outcome_units="")
    # Another population needs a declared shift; without it the premise is named.
    foreign = cohort(population="clinic_b")
    with pytest.raises(cd.CohortDecisionRefusal) as population:
        model.decision_source(cohort=foreign, outcome_units="mmHg")
    assert population.value.reason_code == "transport_missing_evidence"
    assert population.value.detail == reason_details.cohort_decision.SHIFT_DECLARATION_REQUIRED
    # A different contrast than the one the decision names.
    with pytest.raises(cd.CohortDecisionRefusal) as contrast:
        model.decision_source(
            cohort=cohort(), outcome_units="mmHg", expected_contrast="contrast:do(t=2)-do(t=0)"
        )
    assert contrast.value.detail == reason_details.cohort_decision.CONTRAST_MISMATCH
    # Invalid cohorts are refused at binding.
    with pytest.raises(cd.CohortDecisionRefusal) as weights:
        cd.CohortBinding(
            snapshot_id="s", population="target", columns={"z": [0.0, 1.0]}, weights=[0.5, 0.6]
        )
    assert weights.value.detail == reason_details.cohort_decision.WEIGHTS_NOT_NORMALIZED
    with pytest.raises(cd.CohortDecisionRefusal) as nonfinite:
        cd.CohortBinding(snapshot_id="s", population="target", columns={"z": [float("nan")]})
    assert nonfinite.value.detail == reason_details.cohort_decision.COHORT_INVALID
    # NumPy normally coerces this mixed sequence to strings; binding must retain the caller's
    # types so numeric values cannot silently become categorical levels.
    with pytest.raises(CausalTypeError, match="mixes levels and numbers"):
        cd.CohortBinding(snapshot_id="s", population="target", columns={"z": [1, "high"]})
    with pytest.raises(CausalTypeError, match="row_id"):
        cd.CohortBinding(snapshot_id="s", population="target", columns={"z": [1.0]}, row_ids=[17])


def test_a_cohort_source_is_decided_under_a_support_policy_with_the_hand_calculated_utilities(
    model,
) -> None:
    from antecedent import composition

    source = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    expected_mean = float(np.dot(W, np.asarray(require_success(model.predict({"z": Z})).values)))

    treat = source.decide(
        affine_contract(source, 5.0, -2.0), composition.SupportPolicy.require_all()
    )
    by_id = {o.id: o for o in treat.outcomes}
    assert by_id["treat"].expected_utility == pytest.approx(5.0 * expected_mean - 2.0, abs=1e-8)
    assert by_id["wait"].expected_utility == pytest.approx(0.0, abs=1e-12)
    assert by_id["treat"].standard_error is None
    assert treat.verdict.kind == "uniquely_optimal" and treat.verdict.actions == ("treat",)
    assert {d.id: d.status for d in treat.dispositions} == {
        "treat": "evaluated",
        "wait": "evaluated",
    }
    # The same decision as Contract.evaluate reaches by the mean-source route.
    assert require_success(affine_contract(source, 5.0, -2.0).evaluate(source)).selected == (
        "treat",
    )
    # A loss-making utility waits.
    hold = source.decide(affine_contract(source, 1.0, -10.0))
    assert hold.verdict.actions == ("wait",)
    assert {o.id: o.expected_utility for o in hold.outcomes}["treat"] == pytest.approx(
        expected_mean - 10.0, abs=1e-8
    )

    # A nonlinear utility is not answerable from a mean: unevaluated under comparison, a typed
    # refusal under require_all, never an approximation.
    nonlinear = decision.Contract(
        actions=(
            decision.Action(
                "treat", inputs=(source.quantity,), utility=decision.x(0) * decision.x(0)
            ),
            decision.Action("wait", inputs=(source.quantity,), utility=decision.x(0) * 0.0),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population=source.quantity.population_id,
    )
    with pytest.raises(composition.CompositionRefusal):
        source.decide(nonlinear, composition.SupportPolicy.require_all())
    compared = source.decide(nonlinear)
    assert {d.id: d.status for d in compared.dispositions}["treat"] == "unevaluated"
    assert compared.verdict.kind == "only_one_evaluated"

    # The support policy decides actions of an extrapolative (declared-shift) source.
    shift = cd.CovariateShift("target", "clinic_b", ("z",))
    shifted = model.decision_source(
        cohort=cohort(population="clinic_b"), outcome_units="mmHg", shift=shift
    )
    contract = affine_contract(shifted, 5.0, -2.0)
    with pytest.raises(cd.CohortDecisionRefusal) as unaccepted:
        shifted.decide(contract)
    assert unaccepted.value.detail == reason_details.cohort_decision.EXTRAPOLATIVE_NOT_ACCEPTED
    accepted = shifted.accept_extrapolative()
    strict = accepted.decide(contract)
    assert strict.verdict.kind == "no_supported_action" and strict.outcomes == ()
    assert {d.status for d in strict.dispositions} == {"unsupported"}
    with pytest.raises(composition.SupportRefusal):
        accepted.decide(contract, composition.SupportPolicy.require_all())
    relaxed = accepted.decide(contract, composition.SupportPolicy(weakest_support="extrapolative"))
    assert relaxed.verdict.actions == ("treat",)

    with pytest.raises(CausalTypeError):
        source.decide("not a contract")  # type: ignore[arg-type]


def test_a_declared_shift_is_extrapolative_and_must_be_accepted(model) -> None:
    foreign = cohort(population="clinic_b")
    shift = cd.CovariateShift("target", "clinic_b", ("z",))
    source = model.decision_source(cohort=foreign, outcome_units="mmHg", shift=shift)
    assert source.support_status == "extrapolative"
    assert source.quantity.population_id == "clinic_b"
    assert any("declared covariate shift" in line for line in source.assumptions)
    contract = affine_contract(source, 5.0, -2.0)
    with pytest.raises(cd.CohortDecisionRefusal) as unaccepted:
        require_success(contract.evaluate(source))
    assert unaccepted.value.detail == reason_details.cohort_decision.EXTRAPOLATIVE_NOT_ACCEPTED
    with pytest.raises(cd.CohortDecisionRefusal) as refused:
        contract.prepare(source)
    assert refused.value.detail == unaccepted.value.detail
    accepted = require_success(contract.evaluate(source.accept_extrapolative()))
    plan = contract.prepare(source.accept_extrapolative())
    assert require_success(plan.run())._body == accepted._body
    assert accepted.selected == ("treat",)
    # The shifted cohort must still lie inside the fitted support.
    with pytest.raises(cd.CohortDecisionRefusal) as beyond:
        model.decision_source(
            cohort=cohort(z=[0.0, 3.0], w=[0.5, 0.5], population="clinic_b"),
            outcome_units="mmHg",
            shift=shift,
        )
    assert beyond.value.reason_code == "transport_support_failure"
    # A declaration naming other modifiers is not certified.
    with pytest.raises(cd.CohortDecisionRefusal) as wrong:
        model.decision_source(
            cohort=foreign,
            outcome_units="mmHg",
            shift=cd.CovariateShift("target", "clinic_b", ("z", "age")),
        )
    assert wrong.value.reason_code == "transport_not_certified"
    # An inverse query does not take a transported mean.
    with pytest.raises(cd.CohortDecisionRefusal) as inverse:
        source.forward_claim()
    assert inverse.value.reason_code == "decision_contract_unsatisfied"
    assert inverse.value.detail == reason_details.inverse_forward_source.TRANSPORTED_NOT_ACCEPTED


def test_changed_rows_weights_cohort_wrong_parent_and_resealed_artifacts_are_refused(
    model, other_model
) -> None:
    base = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    artifact = bytes(base.export())
    retained = base.identity
    # A changed weight and a changed row are different cohorts and different identities.
    for changed in (cohort(w=[0.5, 0.25, 0.25]), cohort(z=[-0.8, 0.0, 0.4])):
        other = model.decision_source(cohort=changed, outcome_units="mmHg")
        assert other.identity != retained
        assert other.cohort_digest != base.cohort_digest
        with pytest.raises(cd.CohortDecisionRefusal) as swapped:
            cd.consume_cohort_decision_source(
                bytes(other.export()), expected_identity=retained, cohort_digest=base.cohort_digest
            )
        assert swapped.value.detail == reason_details.cohort_decision.COHORT_CHANGED
        # Without the cohort expectation the consistently resealed artifact is another identity.
        with pytest.raises(cd.CohortDecisionRefusal) as resealed:
            cd.consume_cohort_decision_source(bytes(other.export()), expected_identity=retained)
        assert resealed.value.detail == reason_details.cohort_decision.IDENTITY_UNEXPECTED
    # A different parent claim.
    foreign = other_model.decision_source(cohort=cohort(), outcome_units="mmHg")
    assert foreign.parent_claim != base.parent_claim
    with pytest.raises(cd.CohortDecisionRefusal) as parent:
        cd.consume_cohort_decision_source(
            bytes(foreign.export()),
            expected_identity=foreign.identity,
            parent_claim=base.parent_claim,
        )
    assert parent.value.detail == reason_details.cohort_decision.WRONG_PARENT_IDENTITY
    with pytest.raises(cd.CohortDecisionRefusal) as load:
        FittedEffectModel.load(
            bytes(other_model.export()), expected_parent_claim=model.parent_claim
        )
    assert load.value.detail == reason_details.cohort_decision.WRONG_PARENT_IDENTITY
    # Other retained expectations are typed gates.
    for field, detail in (
        ("population", reason_details.cohort_decision.POPULATION_MISMATCH),
        ("outcome_units", reason_details.cohort_decision.UNITS_MISMATCH),
        ("contrast", reason_details.cohort_decision.CONTRAST_MISMATCH),
    ):
        with pytest.raises(cd.CohortDecisionRefusal) as gate:
            cd.consume_cohort_decision_source(
                artifact, expected_identity=retained, **{field: "something-else"}
            )
        assert gate.value.detail == detail
    # A corrupted container is refused before any number is read.
    corrupted = bytearray(artifact)
    corrupted[len(corrupted) // 2] ^= 0xFF
    with pytest.raises(cd.CohortDecisionRefusal):
        cd.consume_cohort_decision_source(bytes(corrupted), expected_identity=retained)
    with pytest.raises(cd.CohortDecisionRefusal) as foreign_bytes:
        cd.consume_cohort_decision_source(b"not an artifact", expected_identity=retained)
    assert foreign_bytes.value.reason_code == "invalid_argument"


# ------------------------------------------------------------- compact model and the variance


def test_a_declared_compact_model_carries_the_uncalibrated_variance_and_is_never_native() -> None:
    export = compact_model()
    source = cd.decision_source_from_compact_export(export, cohort=cohort(), outcome_units="mmHg")
    # Oracle: tau = 2 + 0.4 z; z_bar = 0.25 * -0.8 + 0.5 * 0.5 = 0.05; mean = 2.02.
    zbar = float(np.dot(W, Z))
    assert source.mean_contrast == pytest.approx(2.0 + 0.4 * zbar, abs=1e-12)
    assert not source.is_native
    # Variance of the weighted mean: phibar' V phibar with phibar = (1, z_bar).
    variance = 0.04 + 2 * (-0.01) * zbar + 0.09 * zbar**2
    diagnostic = source.uncalibrated_standard_error
    assert diagnostic is not None
    assert diagnostic.value == pytest.approx(variance**0.5, abs=1e-12)
    assert diagnostic.calibration == "calibration not_measured"
    # A double-sum oracle agrees.
    phi = np.array([[1.0, z] for z in Z])
    v = np.array([[0.04, -0.01], [-0.01, 0.09]])
    total = sum(W[i] * W[j] * phi[i] @ v @ phi[j] for i in range(len(Z)) for j in range(len(Z)))
    assert diagnostic.value == pytest.approx(float(total) ** 0.5, abs=1e-12)
    # It never reaches the decision, and the interval route is closed.
    decided = require_success(affine_contract(source, 5.0, -2.0).evaluate(source))
    assert all(a.standard_error is None for a in decided.actions)
    with pytest.raises(cd.CohortDecisionRefusal) as closed:
        source.interval()
    assert closed.value.reason_code == "route_not_supported"
    # An export of an absolute mean is not a contrast; a retained identity is required.
    absolute = CompactExport.build(
        response=Quantity("y", units="mmHg", role="outcome"),
        inputs=[Numeric("z", -1.0, 1.0, units="1")],
        terms=[Intercept(), Linear("z")],
        coefficients=[2.0, 0.4],
        covariance=[[0.04, 0.0], [0.0, 0.09]],
    )
    with pytest.raises(cd.CohortDecisionRefusal) as not_contrast:
        cd.decision_source_from_compact_export(absolute, cohort=cohort(), outcome_units="mmHg")
    assert not_contrast.value.detail == reason_details.cohort_decision.CONTRAST_NOT_DECLARED
    with pytest.raises(cd.CohortDecisionRefusal) as units:
        cd.decision_source_from_compact_export(export, cohort=cohort(), outcome_units="g/dL")
    assert units.value.detail == reason_details.cohort_decision.UNITS_MISMATCH
    # A portable (analysis result) model has no variance diagnostic.


def test_a_portable_model_has_no_variance_diagnostic_and_feeds_an_inverse_query(model) -> None:
    source = model.decision_source(cohort=cohort(), outcome_units="mmHg")
    assert source.uncalibrated_standard_error is None
    contract = affine_contract(source, 5.0, -2.0)
    target = 5.0 * source.mean_contrast - 2.0 - 0.5
    answered = require_success(
        iq.InverseQuery(contract, ("wait", "treat"), (iq.target_mean(target),)).evaluate(
            source.forward_claim()
        )
    )
    assert answered.feasible_actions == ("treat",)
    with pytest.raises(iq.InverseQueryRefusal) as refused:
        require_success(
            iq.InverseQuery(contract, ("wait", "treat"), (iq.target_quantile(0.5, 1.0),)).evaluate(
                source.forward_claim()
            )
        )
    assert refused.value.detail == reason_details.decision_evaluation.MEAN_SOURCE_INSUFFICIENT
    with pytest.raises(CausalTypeError):
        require_success(
            iq.InverseQuery(contract, ("wait", "treat"), (iq.target_mean(target),)).evaluate(source)
        )


def _native_fit(n: int = 400):
    rng = np.random.default_rng(23)
    x = rng.uniform(-2.0, 2.0, n)
    t = (np.arange(n) % 2).astype(float)
    y = 2.0 + x + t * (1.0 + 0.5 * x) + rng.normal(0.0, 0.5, n)
    return x, cd.fit_native_cohort_effect(
        outcome=y,
        treatment=t,
        features={"x": x},
        outcome_name="y",
        treatment_name="t",
        outcome_units="mmHg",
        population="target",
    )


def test_a_native_fit_reports_its_interval_with_calibration_status() -> None:
    x, fit = _native_fit()
    assert (fit.rows, fit.width) == (400, 4)
    binding = cd.CohortBinding(
        snapshot_id="clinic",
        population="target",
        columns={"x": [float(v) for v in x[:80]]},
        weights=[1.0 / 80.0] * 80,
    )
    source = cd.decision_source_from_native_fit(fit, cohort=binding, outcome_units="mmHg")
    # The interval is always reported; calibration is only an annotation on it.
    measured = source.interval(level=0.95)
    scalar = measured.scalars[0]
    assert scalar.calibration in (
        "calibrated",
        "outside_measured_scope",
        "measured_below_nominal",
        "not_measured",
    )
    assert scalar.interval[0] < scalar.point < scalar.interval[1]
    # The point route is unchanged and never carries an interval by itself. Oracle: the cohort
    # mean of the interaction model's contrast, from an independent least-squares fit.
    n = len(x)
    t = (np.arange(n) % 2).astype(float)
    rng = np.random.default_rng(23)
    rng.uniform(-2.0, 2.0, n)
    y = 2.0 + x + t * (1.0 + 0.5 * x) + rng.normal(0.0, 0.5, n)
    beta = np.linalg.lstsq(np.column_stack([np.ones(n), x, t, t * x]), y, rcond=None)[0]
    assert source.mean_contrast == pytest.approx(
        beta[2] + beta[3] * float(np.mean(x[:80])), abs=1e-8
    )
    with pytest.raises(CausalValueError):
        source.interval(level=1.0)


def _student_t_quantile(p: float, df: float) -> float:
    """Cornish-Fisher expansion of the Student-t quantile (error ~1e-9 at df ~ 400)."""
    from statistics import NormalDist

    z = NormalDist().inv_cdf(p)
    return (
        z
        + (z**3 + z) / (4 * df)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
    )


def test_the_native_cohort_interval_matches_an_independent_hc3_student_t_construction() -> None:
    x, fit = _native_fit()
    n = len(x)
    cohort_x = x[:80]
    binding = cd.CohortBinding(
        snapshot_id="clinic",
        population="target",
        columns={"x": [float(v) for v in cohort_x]},
        weights=[1.0 / 80.0] * 80,
    )
    source = cd.decision_source_from_native_fit(fit, cohort=binding, outcome_units="mmHg")
    # Independent construction: OLS on [1, x, t, t*x], HC3 covariance, Student-t with n - p df.
    t = (np.arange(n) % 2).astype(float)
    rng = np.random.default_rng(23)
    rng.uniform(-2.0, 2.0, n)
    y = 2.0 + x + t * (1.0 + 0.5 * x) + rng.normal(0.0, 0.5, n)
    design = np.column_stack([np.ones(n), x, t, t * x])
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ y
    resid = y - design @ beta
    leverage = np.einsum("ij,jk,ik->i", design, bread, design)
    meat = design.T @ (design * (resid**2 / (1.0 - leverage) ** 2)[:, None])
    covariance = bread @ meat @ bread
    direction = np.array([0.0, 0.0, 1.0, float(np.mean(cohort_x))])
    point = float(direction @ beta)
    standard_error = float(np.sqrt(direction @ covariance @ direction))
    radius = _student_t_quantile(0.975, n - 4) * standard_error
    scalar = source.interval(level=0.95).scalars[0]
    assert scalar.point == pytest.approx(point, abs=1e-8)
    assert scalar.interval[0] == pytest.approx(point - radius, abs=1e-6)
    assert scalar.interval[1] == pytest.approx(point + radius, abs=1e-6)


def test_a_declared_compact_export_is_point_only_with_its_own_detail() -> None:
    x, fit = _native_fit()
    binding = cd.CohortBinding(
        snapshot_id="clinic", population="target", columns={"x": [0.0, 0.5]}, weights=[0.5, 0.5]
    )
    source = cd.decision_source_from_native_fit(fit, cohort=binding, outcome_units="mmHg")
    plain = cd.consume_cohort_decision_source(
        bytes(source.export()), expected_identity=source.identity, outcome_units="mmHg"
    )
    with pytest.raises(cd.CohortDecisionRefusal) as refused:
        plain.interval()
    assert refused.value.reason_code == "route_not_supported"
    assert refused.value.detail == reason_details.cohort_decision.INTERVAL_REQUIRES_NATIVE_FIT


def test_a_native_fit_is_the_declared_ols_with_hc3_covariance_and_refuses_bad_designs() -> None:
    n = 400
    rng = np.random.default_rng(23)
    x = rng.uniform(-2.0, 2.0, n)
    t = (np.arange(n) % 2).astype(float)
    y = 2.0 + x + t * (1.0 + 0.5 * x) + rng.normal(0.0, 0.5, n)
    fit = cd.fit_native_cohort_effect(
        outcome=y,
        treatment=t,
        features={"x": x},
        outcome_name="y",
        treatment_name="t",
        outcome_units="mmHg",
        population="target",
    )
    # Independent OLS on the declared basis and its treatment interaction, with HC3.
    design = np.column_stack([np.ones(n), x, t, t * x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ beta
    bread = np.linalg.inv(design.T @ design)
    leverage = np.einsum("ij,jk,ik->i", design, bread, design)
    scaled = design * (residual / (1.0 - leverage))[:, None]
    covariance = bread @ (scaled.T @ scaled) @ bread
    assert (fit.rows, fit.width) == (n, 4)
    # The fit reports the treatment block of the interaction model: [t, t * x].
    assert list(fit.coefficients) == pytest.approx(list(beta[2:]), abs=1e-8)
    assert list(fit.covariance) == pytest.approx(list(covariance[2:, 2:].ravel()), rel=1e-6)
    # The cohort mean of the effect is the interaction model's contrast at the cohort's mean x.
    binding = cd.CohortBinding(
        snapshot_id="clinic",
        population="target",
        columns={"x": [0.0, 0.5]},
        weights=[0.5, 0.5],
    )
    source = cd.decision_source_from_native_fit(fit, cohort=binding, outcome_units="mmHg")
    assert source.mean_contrast == pytest.approx(beta[2] + beta[3] * 0.25, abs=1e-8)
    # Mismatched columns and a design singular in the intercept are refused, not fitted.
    for kwargs in (
        {"outcome": y[:-1], "treatment": t, "features": {"x": x}},
        {"outcome": y, "treatment": t, "features": {"x": np.ones(n)}},
    ):
        with pytest.raises(cd.CohortDecisionRefusal) as refused:
            cd.fit_native_cohort_effect(
                outcome_name="y",
                treatment_name="t",
                outcome_units="mmHg",
                population="target",
                **kwargs,  # type: ignore[arg-type]
            )
        assert refused.value.detail == reason_details.cohort_decision.NATIVE_FIT_REFUSED
