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
    assert measurement.receipt.carried and measurement.receipt.support == "extrapolative"
    assert claim.value == pytest.approx(0.5)
    assert claim.transported
    assert bridge_replay.claim.value == pytest.approx(claim.value)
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
