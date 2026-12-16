"""Reviewed preferences must stay bound to the exact version used for a decision."""

import json

import pytest
from antecedent import decision
from antecedent import decision_learning as dl
from antecedent.errors import CausalValueError
from antecedent.outcomes import require_success

import test_preference_learning as fixture


def test_preparation_preserves_the_reviewed_version_and_rejects_rebinding():
    records = dl.Records((fixture.AT_MOST_ONE,), "target", fixture.POOLED)
    initial = dl.CompatibleSet().accept(fixture.MODEL, records)
    reviewed = initial.acknowledge(*initial.pending)
    source = fixture._source()
    first = fixture._contract(initial).prepare(source)
    second = fixture._contract(reviewed).prepare(source)
    assert first.accepted_identity == initial.identity
    assert second.accepted_identity == reviewed.identity
    assert first.accepted_identity != second.accepted_identity
    for plan, handle in ((first, initial), (second, reviewed)):
        expected = require_success(fixture._contract(handle).evaluate(source))
        assert bytes(require_success(plan.run()).export()) == bytes(expected.export())
    reviewed._summary["model"]["parameters"][0]["upper"] += 0.125
    with pytest.raises(ValueError, match="differs from the accepted preferences"):
        fixture._contract(reviewed).prepare(source)


def test_prepared_weighted_estimate_uses_its_own_measure_and_sealed_artifact():
    accepted = dl.ChoiceModel(draws=500, seed=7).accept(fixture.TWO, fixture._noisy_records())
    contract = fixture._contract(
        accepted, with_cost=False, policy=decision.TradeoffPolicy.weighted()
    )
    source = fixture._source()
    expected = require_success(contract.evaluate(source))
    plan = contract.prepare(source)
    assert plan.accepted_identity == accepted.identity
    for _ in range(2):
        actual = require_success(plan.run())
        assert json.dumps(actual._body, sort_keys=True, allow_nan=False) == json.dumps(
            expected._body, sort_keys=True, allow_nan=False
        )
        assert bytes(actual.export()) == bytes(expected.export())
    declared = decision.Measure(points=({"harm_weight": 1.0},), assumption="analyst")
    with pytest.raises(CausalValueError, match="carry their own measure"):
        contract.prepare_evaluation(source, measure=declared)


def test_accepted_ranges_keep_explicit_viewpoints_and_structural_claims():
    from antecedent.decision_robust import Claim

    accepted = dl.AcceptedPreferences.declared(fixture.TWO)
    contract = fixture._contract(accepted, with_cost=False)
    law = fixture._source()
    measure = decision.Measure(points=({"harm_weight": 1.0},), assumption="analyst")
    structures = decision.Structures.graph_dependent(
        [Claim.evaluated("first", law), Claim.evaluated("second", fixture._source())]
    )
    for source, options in ((law, {"measure": measure}), (structures, {})):
        expected = require_success(contract.evaluate(source, **options))
        plan = contract.prepare_evaluation(source, **options)
        assert plan.accepted_identity == accepted.identity
        actual = require_success(plan.run())
        assert actual._body == expected._body
        if source is law:
            assert bytes(actual.export()) == bytes(expected.export())
