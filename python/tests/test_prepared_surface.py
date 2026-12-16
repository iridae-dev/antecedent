"""Parity of retained sensitivity decisions with the checked one-shot calls."""

import json

import pytest
from antecedent import Execution, design
from antecedent import sensitivity_decision as sd
from antecedent.errors import CausalCancelledError
from antecedent.outcomes import require_success
from antecedent.state import CancellationToken

from test_sensitivity_decision import _frozen


def cancelled():
    token = CancellationToken()
    token.cancel()
    return Execution(cancel=token)


@pytest.mark.parametrize("bounds", [None, (0.0, 1.0), (1.0, 2.0)])
def test_retained_surface_repeats_switch_and_sampling_diagnostics(bounds):
    artifact = _frozen()
    contract = artifact.contract()
    fresh = require_success(sd.decide(contract, artifact, range=bounds))
    plan = sd.prepare(contract, artifact, range=bounds)
    with pytest.raises(CausalCancelledError):
        plan.run(execution=cancelled())
    for _ in range(2):
        result = require_success(plan.run())
        assert result is not fresh
        assert json.dumps(result._body, sort_keys=True) == json.dumps(fresh._body, sort_keys=True)
        assert result.explain() == fresh.explain()


def test_surface_refusal_matches_original_operation():
    surface = _frozen()
    contract = surface.contract()
    options = {"sampling_composition": "combine"}
    fresh = sd.decide(contract, surface, **options)
    plan = sd.prepare(contract, surface, **options)
    assert fresh.refusal is not None
    assert plan.run().refusal == fresh.refusal


def test_retained_confounder_prior_rechecks_frame_after_cancellation():
    surface = _frozen()
    prior = design.ConfounderPrior("analyst", "pilot", (1, 0, 2))
    fresh = design.confounder_decision(surface, prior, contract_identity="study")
    plan = design.prepare(design.confounder_decision, surface, prior, contract_identity="study")
    with pytest.raises(CausalCancelledError):
        plan.run(execution=cancelled())
    for _ in range(2):
        actual = plan.run()
        assert actual == fresh
        assert json.dumps(actual.outcome, sort_keys=True) == json.dumps(
            fresh.outcome, sort_keys=True
        )
    incomplete = design.ConfounderPrior("analyst", "pilot", (1, 1))
    with pytest.raises(sd.SensitivityRefusal) as expected:
        design.confounder_decision(surface, incomplete)
    with pytest.raises(sd.SensitivityRefusal) as refused:
        design.prepare(design.confounder_decision, surface, incomplete).run()
    assert refused.value.reason_code == expected.value.reason_code
    assert refused.value.detail == expected.value.detail
