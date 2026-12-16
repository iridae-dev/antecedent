"""Checked transport terminals retain declarations and repeat the original review gates."""

import json

import pytest
from antecedent import Execution, decision
from antecedent import transported_response as tr
from antecedent.errors import CausalCancelledError, CausalTypeError, CausalUnsupportedError
from antecedent.outcomes import require_success
from antecedent.state import CancellationToken
from antecedent.transport import sensitivity

from test_transport_z import fixture
from test_transported_decision import (
    accepting,
    admissible,
    contract,
    effect,
    point,
    prepared_analysis,
)


def _cancelled():
    token = CancellationToken()
    token.cancel()
    return Execution(cancel=token)


def test_bound_and_supplied_programs_have_distinct_authority():
    response = point(2.0)
    analysis = prepared_analysis()
    question = contract()
    direct = require_success(
        tr.evaluate_transported(question, response, analysis=analysis, support_policy=accepting())
    )
    bound = tr.prepare(question, response, analysis=analysis, support_policy=accepting())
    supplied = tr.prepare_supplied(question, response, support_policy=accepting())
    with pytest.raises(CausalTypeError, match="ordinary"):
        tr.prepare_supplied(admissible(default_weakest_support="supported"), response)
    for plan in (bound, supplied):
        with pytest.raises(CausalCancelledError):
            require_success(plan.run(execution=_cancelled()))
    for _ in range(2):
        result = require_success(bound.run())
        assert result.identity == direct.identity
        assert result.bound_identity == direct.bound_identity
        assert bytes(result.export()) == bytes(direct.export())
        plain = require_success(supplied.run())
        assert not hasattr(plain, "bound_identity")
        assert plain.native_target_data is False
        assert plain.inference == "point_only"
        assert plain.receipt == direct.receipt
        for action in ("treat", "wait", "hold"):
            expected = direct.decision.outcome(action).expected_utility.hex()
            assert plain.decision.outcome(action).expected_utility.hex() == expected
            assert result.decision.outcome(action).expected_utility.hex() == expected


def test_admissibility_and_support_are_not_consumed_at_preparation():
    response = point(2.0)
    analysis = prepared_analysis()
    strict = admissible(default_weakest_support="supported")
    bound = tr.prepare(strict, response, analysis=analysis, support_policy=accepting())
    with pytest.raises(decision.DecisionRefusal) as fresh:
        require_success(
            tr.evaluate_transported(strict, response, analysis=analysis, support_policy=accepting())
        )
    plain = tr.prepare_supplied(contract(), response)
    for _ in range(2):
        with pytest.raises(decision.DecisionRefusal) as refusal:
            require_success(bound.run())
        assert refusal.value.reason_code == fresh.value.reason_code
        assert refusal.value.detail == fresh.value.detail
        with pytest.raises(decision.DecisionRefusal) as unsupported:
            require_success(plain.run())
        assert unsupported.value.reason_code == "decision_contract_unsatisfied"


@pytest.mark.parametrize("family", ["additive_shift", "proportional_shift"])
def test_range_reseals_exact_artifact(family):
    response = point(2.0)
    options = {
        "family": family,
        "bound": 0.25,
        "grid_points": 17,
        "reference": effect("clinic_b", "keep"),
        "reference_value": 2.2,
        "route": "cohort_decision",
    }
    direct = sensitivity.transport_sensitivity(response, **options)
    plan = sensitivity.prepare(response, **options)
    with pytest.raises(CausalCancelledError):
        plan.run(execution=_cancelled())
    for _ in range(2):
        result = plan.run()
        assert result.identity == direct.identity
        assert result.decision_source is not direct.decision_source
        assert bytes(result.export()) == bytes(direct.export())
        assert [x.hex() for x in result.upper] == [x.hex() for x in direct.upper]
        assert [x.hex() for x in result.lower] == [x.hex() for x in direct.lower]


@pytest.mark.parametrize("empirical", [False, True])
def test_mechanism_retains_estimated_baseline_after_stage_changes(empirical):
    stage = fixture(empirical)[3]
    with pytest.raises(CausalUnsupportedError) as missing:
        stage.prepare_mechanism_sensitivity(0.2, 0.4)
    assert missing.value.reason_code == "not_executed"
    require_success(stage.estimate())
    expected = json.dumps(stage.mechanism_sensitivity(0.2, 0.4), sort_keys=True)
    plan = stage.prepare_mechanism_sensitivity(0.2, 0.4)
    require_success(stage.estimate(seed=71))
    for _ in range(2):
        assert json.dumps(plan.run(), sort_keys=True) == expected


def test_fresh_range_and_prepared_range_refuse_the_same_missing_route():
    response = point(2.0)
    options = {
        "family": "additive_shift",
        "bound": 0.25,
        "grid_points": 3,
        "reference": effect("clinic_b", "keep"),
        "reference_value": 2.2,
    }
    with pytest.raises(tr.TransportedResponseRefusal) as fresh:
        sensitivity.transport_sensitivity(response, **options)
    with pytest.raises(tr.TransportedResponseRefusal) as prepared:
        sensitivity.prepare(response, **options).run()
    assert fresh.value.reason_code == prepared.value.reason_code
    assert fresh.value.detail == prepared.value.detail
    assert str(fresh.value) == str(prepared.value)
