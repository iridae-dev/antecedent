"""Compiled adaptive interval replay bound to an affine decision, without a draw-law claim."""

from dataclasses import replace

import pytest
from antecedent import adaptive_inference as ai
from antecedent import decision
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError, CausalValueError
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

from test_adaptive_inference import prepare, thompson_design


def _quantity():
    return ScientificQuantity(
        "outcome:y",
        "success",
        "outcome",
        "probability",
        "target",
        "do(arm=treatment)",
        0,
        "success_probability",
    )


def test_adaptive_decision_uses_replayed_final_look_and_retains_interval():
    session = prepare(thompson_design())
    measured = require_success(session.compiled_interval(ai.BayesianPosterior(look=1)))
    source = ai.AdaptiveDecisionSource.from_measured(measured, quantity=_quantity())
    replay = ai.AdaptiveDecisionSource.from_artifact(
        bytes(source.export()),
        expected=measured.expected_identity,
        quantity=_quantity(),
        retained_identity=artifact_identity(bytes(source.export())),
    )
    assert replay.identity == source.identity
    scalar = replay.measured.scalars[0]
    assert scalar.interval[0] < scalar.point < scalar.interval[1]
    report = replay.measured.source_report()
    declaration = report["contract"]["declaration"]
    assert len(declaration["assigned_arm"]) == len(declaration["availability"]["available_at_look"])
    assert len(declaration["assignment_probability_bits"]) == len(declaration["assigned_arm"])
    assert len(declaration["interim_analyses"]) == 2
    assert declaration["stopping_rule"]["spec"] == "posterior_probability_best"
    contract = decision.Contract(
        (
            decision.Action("hold", (_quantity(),), 0.0 * decision.x(0)),
            decision.Action("act", (_quantity(),), decision.x(0) - 0.5),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        horizon=0,
    )
    mean_source = replay.as_mean_source()
    answer = require_success(contract.evaluate(mean_source))
    assert require_success(contract.evaluate(replay)).selected == answer.selected
    with pytest.raises(CausalValueError, match="retained producer binding"):
        require_success(contract.evaluate(replace(mean_source, means=(0.99,))))
    with pytest.raises(CausalError, match="not a posterior draw law"):
        replay.as_posterior()
    assert answer.selected == (("act",) if scalar.point > 0.5 else ("hold",))
    with pytest.raises(CausalValueError, match="second arm"):
        ai.AdaptiveDecisionSource.from_measured(
            measured, quantity=replace(_quantity(), regime_id="do(arm=control)")
        )
    with pytest.raises(CausalValueError, match="last look"):
        ai.AdaptiveDecisionSource.from_measured(
            require_success(session.compiled_interval(ai.BayesianPosterior(look=0))),
            quantity=_quantity(),
        )
    altered = bytearray(bytes(source.export()))
    altered[-1] ^= 1
    with pytest.raises(CausalError):
        ai.AdaptiveDecisionSource.from_artifact(
            bytes(altered),
            expected=measured.expected_identity,
            quantity=_quantity(),
            retained_identity=artifact_identity(bytes(source.export())),
        )
