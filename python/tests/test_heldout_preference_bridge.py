"""Independent, fixed-row oracle for the held-out preference bridge example."""

import runpy
from dataclasses import replace
from pathlib import Path

import pytest
from antecedent import predictive_assessment as pa
from antecedent import scientific_bridge as sb
from antecedent.errors import CausalUnsupportedError
from antecedent.measurement_models import MeasurementModelRefusal
from antecedent.outcomes import require_success
from antecedent.predictive_assessment import PredictiveAssessmentRefusal

EXAMPLE = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "examples/python/heldout_preference_bridge.py")
)


def test_heldout_bridge_measurement_transport_and_decision_replay():
    groups = [
        set(EXAMPLE[name]) for name in ("TRAIN_IDS", "HELD_IDS", "MEASUREMENT_IDS", "SURVEY_IDS")
    ]
    assert sum(map(len, groups)) == len(set.union(*groups)) == 32
    assessment, replay, measurement, measurement_replay, claim, bridge_replay, verdict = EXAMPLE[
        "run"
    ]()
    prediction = assessment.report.predictor("behavioral-link")
    assert prediction.overlap.label == "held_out_verified"
    assert prediction.score("brier").mean == pytest.approx(3 / 16)
    assert replay.report == assessment.report
    assert measurement.point == pytest.approx(0.5)
    assert measurement_replay.point == pytest.approx(measurement.point)
    # Independent delta method: survey binomial variation plus two independently
    # validated error rates; all gradients have magnitude one at this fixture.
    source_variance = (1 / 4 / 8) / (1 / 2) ** 2 + 2 * (3 / 4 * 1 / 4 / 4)
    assert measurement.estimate.standard_error**2 == pytest.approx(source_variance)
    assert measurement.receipt.carried and measurement.receipt.support == "extrapolative"
    assert claim.value == pytest.approx(0.5)
    assert claim.transported
    assert bridge_replay.claim.value == pytest.approx(claim.value)
    # For A + B X, the fitted A and B have covariance -3/64; X is
    # independent of the fit. Include Var(B) Var(X), not only delta terms.
    expected_variance = (
        3 / 64 + (1 / 2) ** 2 * 6 / 64 + 2 * (1 / 2) * (-3 / 64)
        + (1 / 2) ** 2 * source_variance + (6 / 64) * source_variance
    )
    assert claim.propagated_variance == pytest.approx(expected_variance)
    assert bridge_replay.claim.propagated_variance == pytest.approx(expected_variance)
    assert claim.propagation.reading == "uncalibrated_spread"
    assert claim.propagation.calibration == "not_measured"
    assert verdict.selected == ("offer",)
    assert {a.id: a.expected_utility for a in verdict.actions} == pytest.approx(
        {"hold": 0.0, "offer": 0.05}
    )


def test_overlap_and_incompatible_scope_keep_typed_refusals():
    with pytest.raises(PredictiveAssessmentRefusal) as overlap:
        EXAMPLE["assess_held_out"](fit_ids=EXAMPLE["HELD_IDS"])
    assert overlap.value.reason_code == "evidence_double_counted"
    with pytest.raises(PredictiveAssessmentRefusal) as scope:
        EXAMPLE["assess_held_out"](target=pa.Target("behavior", "other-population", "probability"))
    assert scope.value.reason_code == "quantity_semantics_mismatch"
    with pytest.raises(MeasurementModelRefusal) as missing:
        EXAMPLE["measurement_transport"](include_invariance=False)
    assert missing.value.reason_code == "transport_missing_evidence"
    contract, source, _ = EXAMPLE["bridge_contract"]("assessment", include_transport=False)
    with pytest.raises(CausalUnsupportedError) as bridge:
        require_success(
            sb.prepare_scientific_bridge(contract).derive(
                sb.SourceClaim.declared("survey", 0.5, source)
            )
        )
    assert bridge.value.reason_code == "bridge_assumption_missing"


def test_transport_premise_must_bind_the_target_scope():
    contract, _, _ = EXAMPLE["bridge_contract"]("assessment")
    assert contract.transport is not None
    wrong = replace(contract.transport, applies_to=sb.Scope("other-population", "observational"))
    with pytest.raises(CausalUnsupportedError) as caught:
        require_success(sb.prepare_scientific_bridge(replace(contract, transport=wrong)))
    assert caught.value.reason_code == "bridge_binding_mismatch"
    assert caught.value.detail == "scientific_bridge.transport_premise_mismatch"


def test_uncertain_bridge_requires_declared_dependence():
    contract, source, _ = EXAMPLE["bridge_contract"]("assessment")
    with pytest.raises(CausalUnsupportedError) as caught:
        require_success(
            sb.prepare_scientific_bridge(replace(contract, source_dependence=None)).derive(
                sb.SourceClaim.declared("survey", 0.5, source, standard_error=0.1)
            )
        )
    assert caught.value.reason_code == "sampling_dependence_unknown"
    assert caught.value.detail == "scientific_bridge.source_dependence_missing"
