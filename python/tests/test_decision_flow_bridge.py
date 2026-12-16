"""The practitioner decision flow: analyze -> decide -> rank studies, with typed bridges.

Hand oracles:

* ``E[Y | do(a)] = 2a`` on the grid ``-0.5, 0, 0.5`` (the simulated slope is 2 with small noise),
  so with utility = the mean the action reading ``do(a = 0.5)`` (about +1) beats the one reading
  ``do(a = -0.5)`` (about -1);
* the frozen guess decision (binary state, prior 1/2): ``wait = 1 - theta``, ``treat =
  theta``; signals of accuracy 3/4 and 5/8 have ``EVSI = 1/4`` and ``1/8`` and, with a utility-unit
  cost 1/10, net values ``3/20`` and ``1/40``;
* the marginal sensitivity strata of the module docstring: identified ATE
  ``0.5 * (0.8 - 0.4) + 0.5 * (0.5 - 0.3) = 0.3``.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import (
    AverageEffect,
    ResponseCurve,
    analyze,
    decision,
    estimate,
    msm_sensitivity,
    rebind,
)
from antecedent import _reason_details as reason_details
from antecedent import design as dr
from antecedent import sensitivity_decision as sd
from antecedent.errors import CausalTypeError, CausalUnsupportedError, CausalValueError
from antecedent.external import ExternalRefusal
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.msm_sensitivity import MsmStratum, OutcomeLaw
from antecedent.outcomes import require_success

from test_design_ranking import UTILITY_MAP, _guess_candidate, _quantity, _signal

GRID = [-0.5, 0.0, 0.5]


def _curve_data(seed: int = 23) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=400)
    return {"a": a, "y": 2.0 * a + rng.normal(scale=0.2, size=400)}


def _curve_result():
    return analyze(_curve_data(), query=ResponseCurve("a", "y", grid=GRID), graph=[("a", "y")])


def _analysis(data, **kwargs):
    """The successful specialized result of ``analyze`` (``Outcome.value``)."""
    return require_success(analyze(data, **kwargs))


def _mean_contract(result, criterion: decision.Criterion | None = None) -> decision.Contract:
    low = ScientificQuantity.from_response_dose(result, -0.5, outcome_units="mmHg")
    high = ScientificQuantity.from_response_dose(result, 0.5, outcome_units="mmHg")
    return decision.Contract(
        actions=(
            decision.Action("low", inputs=(low,), utility=decision.x(0)),
            decision.Action("high", inputs=(high,), utility=decision.x(0)),
        ),
        utility_units="mmHg",
        criterion=criterion or decision.Criterion.expected_utility(),
        target_population="target",
    )


# -------------------------------------------------- analyze -> inspect -> contract.evaluate(result)


def test_analyze_then_contract_evaluate_takes_the_result_directly() -> None:
    result = _curve_result()
    assert isinstance(result.value.claim(), str)
    contract = _mean_contract(result)

    decided = require_success(contract.evaluate(result, outcome_units="mmHg", dose_units="mg"))

    by_id = {action.id: action for action in decided.actions}
    # E[Y | do(a)] = 2a on the grid: the observed deviation is 7e-3 (noise 0.2, n = 400), so 0.03
    # excludes a slope off by more than 6 percent that the former 0.15 band admitted.
    assert by_id["high"].expected_utility == pytest.approx(1.0, abs=0.03)
    assert by_id["low"].expected_utility == pytest.approx(-1.0, abs=0.03)
    assert decided.selected == ("high",)
    # A mean grid has no outcome draws: no regret, no replayable export.
    assert decided.evpi is None
    with pytest.raises(CausalUnsupportedError) as export:
        bytes(decided.export())
    assert export.value.reason_code == "route_not_supported"


def test_result_evaluate_matches_the_native_claim_path() -> None:
    from antecedent import program_claims

    result = _curve_result()
    contract = _mean_contract(result)
    program = program_claims.ProgramBinding.from_response(
        result, outcome_units="mmHg", dose_units="mg"
    )
    via_result = require_success(contract.evaluate(result, program=program))
    source = program_claims.native_claim(result, program).as_decision_source(contract).source
    via_source = require_success(contract.evaluate(source))
    # Both paths must also give the hand value 2a at a = -0.5, 0.5, not merely agree.
    assert [a.expected_utility for a in via_result.actions] == pytest.approx([-1.0, 1.0], abs=0.03)
    assert [a.expected_utility for a in via_result.actions] == [
        a.expected_utility for a in via_source.actions
    ]


def test_result_evaluate_uses_contract_declared_units_and_original_numeric_scale() -> None:
    result = _curve_result()
    contract = _mean_contract(result)
    automatic = require_success(contract.evaluate(result))
    explicit = require_success(
        contract.evaluate(result, outcome_units="mmHg", dose_units="native_numeric_scale")
    )
    assert automatic.selected == explicit.selected == ("high",)
    assert [a.expected_utility for a in automatic.actions] == pytest.approx([-1.0, 1.0], abs=0.03)
    assert [a.expected_utility for a in automatic.actions] == [
        a.expected_utility for a in explicit.actions
    ]


def test_analyze_retains_declared_program_for_decision() -> None:
    result = analyze(
        _curve_data(),
        query=ResponseCurve("a", "y", grid=GRID),
        graph=[("a", "y")],
        outcome_units="mmHg",
        dose_units="mg",
    )
    assert result.value.program_binding.dose_units == "mg"
    assert require_success(_mean_contract(result).evaluate(result)).selected == ("high",)
    branch = rebind(result.study, data=_curve_data(seed=45))
    refreshed = estimate(branch)
    assert refreshed.value.program_binding.dose_units == "mg"
    assert require_success(_mean_contract(refreshed).evaluate(refreshed)).selected == ("high",)
    # The original answer and its retained binding are unchanged by the branch.
    assert result.value.program_binding.dose_units == "mg"


def test_a_mean_response_refuses_a_distributional_criterion_by_name() -> None:
    result = _curve_result()
    contract = _mean_contract(result, decision.Criterion.quantile(0.5))
    with pytest.raises(ExternalRefusal) as refused:
        require_success(contract.evaluate(result, outcome_units="mmHg", dose_units="mg"))
    assert refused.value.detail == reason_details.native_claims.SOURCE_NOT_SUPPLIED
    assert refused.value.reason_code == "decision_contract_unsatisfied"
    assert refused.value.expected.endswith("joint_draws,marginal_draws")
    assert refused.value.supplied == "mean"


def test_scalar_effect_evaluates_only_its_original_contrast_coordinate() -> None:
    scalar = _analysis(_curve_data(), query=AverageEffect("a", "y"), graph=[("a", "y")])
    effect = ScientificQuantity.from_effect(scalar, outcome_units="mmHg")
    contract = decision.Contract(
        actions=(
            decision.Action("act", (effect,), decision.x(0)),
            decision.Action("wait", (effect,), decision.x(0) * 0.0),
        ),
        utility_units="mmHg",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    decided = require_success(contract.evaluate(scalar))
    assert decided.selected == ("act",)
    # The effect is the least-squares slope of y on a (a -> y is unconfounded), computed here
    # independently of the product: 1.99407928... (truth 2, noise 0.2).
    data = _curve_data()
    slope = float(np.polyfit(data["a"], data["y"], 1)[0])
    assert scalar.estimate.ate == pytest.approx(slope, abs=1e-9)
    assert decided.actions[0].expected_utility == pytest.approx(slope, abs=1e-9)
    assert decided.actions[1].expected_utility == pytest.approx(0.0, abs=1e-12)
    assert decided.original_execution is scalar._raw
    plan = contract.prepare(scalar)
    for _ in range(2):
        replayed = require_success(plan.run())
        assert replayed.original_execution is scalar._raw
        assert replayed._body == decided._body
    assert decided.original_execution.estimate.se_analytic == scalar.estimate.se_analytic
    assert decided.evpi is None
    with pytest.raises(CausalUnsupportedError):
        bytes(decided.export())
    with pytest.raises(decision.DecisionRefusal):
        require_success(_mean_contract(_curve_result()).evaluate(scalar))


def test_scalar_effect_rejects_changed_value_and_joint_law_criteria() -> None:
    from antecedent.results._report import copy_model

    scalar = _analysis(_curve_data(), query=AverageEffect("a", "y"), graph=[("a", "y")])
    effect = ScientificQuantity.from_effect(scalar, outcome_units="mmHg")
    action = decision.Action("act", (effect,), decision.x(0))
    contract = decision.Contract(
        (action, decision.Action("wait", (effect,), decision.x(0) * 0.0)),
        "mmHg",
        decision.Criterion.expected_utility(),
        "target",
    )
    changed = copy_model(scalar, estimate=copy_model(scalar.estimate, ate=99.0))
    with pytest.raises(ExternalRefusal) as refused:
        require_success(contract.evaluate(changed))
    assert refused.value.detail == reason_details.native_claims.PROJECTION_MISMATCH
    assert refused.value.reason_code == "invalid_argument"
    distributional = decision.Contract(
        (action, decision.Action("wait", (effect,), decision.x(0) * 0.0)),
        "mmHg",
        decision.Criterion.quantile(0.5),
        "target",
    )
    with pytest.raises(decision.DecisionRefusal):
        require_success(distributional.evaluate(scalar))


def test_evaluate_argument_errors_name_the_accepted_sources() -> None:
    contract = _mean_contract(_curve_result())
    with pytest.raises(CausalTypeError) as wrong:
        contract.evaluate("draws")  # type: ignore[arg-type]
    for accepted in ("JointDistributionArtifact", "BoundExternalClaim", "MeanSource", "analyze"):
        assert accepted in str(wrong.value)
    with pytest.raises(CausalTypeError, match="apply only when evaluating an analysis result"):
        contract.evaluate("draws", dose_units="mg")  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError, match="JointDistributionArtifact"):
        decision.replay(b"", contract=contract, source="draws")  # type: ignore[arg-type]
    with pytest.raises(CausalTypeError, match="JointDistributionArtifact"):
        decision.source_digest("draws")  # type: ignore[arg-type]


# --------------------------------------------------------- contract -> DesignDecision -> ranking


def _state() -> ScientificQuantity:
    return _quantity("state")


def _guess_contract() -> decision.Contract:
    state = _state()
    return decision.Contract(
        actions=(
            decision.Action("guess0", inputs=(state,), utility=1.0 - decision.x(0)),
            decision.Action("guess1", inputs=(state,), utility=decision.x(0)),
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )


def test_design_decision_from_contract_extracts_the_affine_utilities_and_ranks() -> None:
    contract = _guess_contract()
    declared = dr.DesignDecision.from_contract(contract, prior=dr.StatePrior.draws([0.0, 1.0]))
    assert declared.actions == (
        dr.ActionUtility("guess0", 1.0, -1.0),
        dr.ActionUtility("guess1", 0.0, 1.0),
    )
    assert declared.contract is contract

    ranked = dr.rank_designs(
        [_guess_candidate("cand-1", 0.75), _guess_candidate("cand-2", 0.625)],
        decision=declared,
        signal=_signal(),
        cost_map=UTILITY_MAP,
    )
    assert [c.id for c in ranked.candidates] == ["cand-1", "cand-2"]
    assert ranked.candidates[0].evsi == pytest.approx(0.25, abs=1e-12)
    assert ranked.candidates[0].net_value == pytest.approx(0.15, abs=1e-12)
    assert ranked.candidates[1].net_value == pytest.approx(0.025, abs=1e-12)
    assert ranked.decision_contract_identity == contract.identity


def test_design_decision_lowers_fixed_named_values_and_refuses_ranged_preferences() -> None:
    state = _state()
    attribute = decision.attribute("state", units=state.units)
    offset = decision.attribute("offset", units="utility")
    sign = decision.attribute("sign", units="unitless")
    actions = (
        decision.Action("guess0", inputs={"state": state, "offset": 1.0, "sign": -1.0}),
        decision.Action("guess1", inputs={"state": state, "offset": 0.0, "sign": 1.0}),
    )
    fixed = decision.Contract(
        actions=actions,
        target_population="target",
        value=decision.Value(offset + sign * attribute, units="utility"),
    )
    prior = dr.StatePrior.draws([0.0, 1.0])
    declared = dr.DesignDecision.from_contract(fixed, prior=prior)
    ordinary = dr.DesignDecision.from_contract(_guess_contract(), prior=prior)
    assert declared.contract is fixed
    assert declared.actions == ordinary.actions
    ranked = require_success(
        dr.rank_designs(
            [_guess_candidate("cand-1", 0.75)],
            decision=declared,
            signal=_signal(),
            cost_map=UTILITY_MAP,
        )
    )
    assert ranked.decision_contract_identity == fixed.identity
    assert ranked.candidates[0].evsi == pytest.approx(0.25, abs=1e-12)

    weight = decision.tradeoff(
        "weight", units="unitless", lower=0.5, upper=1.5, assumption="preference_panel"
    )
    ranged = decision.Contract(
        actions=actions,
        target_population="target",
        value=decision.Value(offset + weight * sign * attribute, units="utility"),
    )
    with pytest.raises(decision.PreferenceRefusal) as refused:
        dr.DesignDecision.from_contract(ranged, prior=prior)
    assert refused.value.reason_code == "route_not_supported"
    assert refused.value.detail == reason_details.preference_contract.NO_ORDINARY_FORM


def _from_contract_refusal_cases() -> dict:
    state, other = _state(), _quantity("other")
    prior = dr.StatePrior.draws([0.0, 1.0])
    guess_actions = _guess_contract().actions

    def contract(actions, **declared):
        return decision.Contract(
            actions=actions,
            utility_units="utility",
            criterion=declared.pop("criterion", decision.Criterion.expected_utility()),
            target_population="target",
            **declared,
        )

    square = contract(
        (
            decision.Action("flat", inputs=(state,), utility=decision.const(1.0)),
            decision.Action("square", inputs=(state,), utility=decision.x(0) * decision.x(0)),
        )
    )
    two = contract(
        (
            decision.Action("a", inputs=(state,), utility=decision.x(0)),
            decision.Action("b", inputs=(other,), utility=decision.x(0)),
        )
    )
    quantile = contract(guess_actions, criterion=decision.Criterion.quantile(0.5))
    constrained = contract(
        guess_actions, constraints=(decision.Constraint("c", decision.x(0), 1.0, "utility"),)
    )
    from_contract = dr.DesignDecision.from_contract
    return {
        "non_affine_action_is_named": (
            lambda: from_contract(square, prior=prior),
            CausalValueError,
            "'square' utility is not affine",
        ),
        "two_state_quantities_need_state": (
            lambda: from_contract(two, prior=prior),
            CausalValueError,
            "state= is required",
        ),
        "other_state_quantity_is_not_affine": (
            lambda: from_contract(two, prior=prior, state=state),
            CausalValueError,
            "'b' utility is not affine",
        ),
        "criterion_must_be_expected_utility": (
            lambda: from_contract(quantile, prior=prior),
            CausalValueError,
            "expected utility",
        ),
        "hard_constraints_are_refused": (
            lambda: from_contract(constrained, prior=prior),
            CausalValueError,
            "hard constraints",
        ),
        "non_contract_is_a_type_error": (
            lambda: from_contract("contract-1", prior=prior),
            CausalTypeError,
            "decision.Contract",
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "non_affine_action_is_named",
        "two_state_quantities_need_state",
        "other_state_quantity_is_not_affine",
        "criterion_must_be_expected_utility",
        "hard_constraints_are_refused",
        "non_contract_is_a_type_error",
    ],
)
def test_from_contract_refuses_what_it_cannot_lower_to_an_affine_expected_utility(case) -> None:
    call, error, match = _from_contract_refusal_cases()[case]
    with pytest.raises(error, match=match):
        call()


def _belief(semantic: str = "parameter_posterior") -> JointDistributionArtifact:
    quantities = (_state(), _quantity("other"))
    identity = DistributionIdentity(
        semantic=semantic,  # type: ignore[arg-type]
        quantities=quantities,
        alignment="joint",
        source_id="study",
        provider_id="provider",
        rng_id="deterministic_exact",
        snapshot_id="snapshot",
        causal_contract_id="checked-contract",
    )
    return JointDistributionArtifact(identity, np.array([[0.0, 5.0], [1.0, 6.0]]))


def test_state_prior_from_distribution_reads_one_coordinate_of_a_belief() -> None:
    belief = _belief()
    assert dr.StatePrior.from_distribution(belief, 0) == dr.StatePrior.draws([0.0, 1.0])
    assert dr.StatePrior.from_distribution(belief, _quantity("other")) == dr.StatePrior.draws(
        [5.0, 6.0]
    )
    with pytest.raises(CausalValueError, match="not a belief"):
        dr.StatePrior.from_distribution(_belief("bootstrap"), 0)
    with pytest.raises(CausalValueError, match="outside"):
        dr.StatePrior.from_distribution(belief, 2)
    with pytest.raises(CausalTypeError, match="JointDistributionArtifact"):
        dr.StatePrior.from_distribution([0.0, 1.0], 0)  # type: ignore[arg-type]


# --------------------------------------------------------------------- ScientificQuantity factories


def test_scientific_quantity_factories_default_only_conventional_fields() -> None:
    made = ScientificQuantity.outcome("y", units="mmHg", population="target", regime="do(a=1)")
    assert made == ScientificQuantity(
        variable_id="y",
        variable_name="y",
        role="outcome",
        units="mmHg",
        population_id="target",
        regime_id="do(a=1)",
        horizon=0,
        functional_id="mean",
        conditioning=(),
        transform_id="identity",
    )
    assert (
        ScientificQuantity.treatment(
            "a", units="mg", population="target", regime="observational", variable_id="schema:a"
        ).variable_id
        == "schema:a"
    )
    assert (
        ScientificQuantity.utility(
            "u", units="qaly", population="p", regime="r", horizon=3, functional="median"
        ).horizon
        == 3
    )
    # Scientific meaning is never defaulted.
    with pytest.raises(TypeError, match="population"):
        ScientificQuantity.outcome("y", units="mmHg")  # type: ignore[call-arg]
    with pytest.raises(CausalValueError, match="units"):
        ScientificQuantity.outcome("y", units=" ", population="target", regime="r")
    with pytest.raises(CausalValueError, match="horizon"):
        ScientificQuantity.outcome("y", units="u", population="p", regime="r", horizon=-1)


def test_scientific_quantity_from_response_equals_the_native_coordinates() -> None:
    result = _curve_result()
    coordinates = ScientificQuantity.from_response(result, outcome_units="mmHg")
    assert coordinates == result.value.response_coordinates(outcome_units="mmHg")
    assert [q.regime_id for q in coordinates] == ["do(a=-0.5)", "do(a=0)", "do(a=0.5)"]
    assert (
        ScientificQuantity.from_response_dose(result, 0.0, outcome_units="mmHg") == coordinates[1]
    )
    with pytest.raises(CausalValueError, match="not a grid point"):
        ScientificQuantity.from_response_dose(result, 0.25, outcome_units="mmHg")
    with pytest.raises(CausalValueError, match="outcome_units"):
        ScientificQuantity.from_response(result, outcome_units="")
    with pytest.raises(CausalTypeError, match="response-curve"):
        ScientificQuantity.from_response("y", outcome_units="mmHg")


# --------------------------------------------------------------------------- sensitivity naming


def test_decision_and_sensitivity_share_one_expression_type() -> None:
    assert sd.Expr is decision.Expr
    assert sd.const is decision.const
    assert sd.maximum is decision.maximum
    assert sd.minimum is decision.minimum
    assert not hasattr(sd, "Utility")
    assert not hasattr(sd, "Action")

    action = sd.SensitivityAction("treat", sd.quantity("ate") - sd.const(0.1))
    assert action._wire()["id"] == "treat"
    # Each declaration refuses the other's leaf.
    with pytest.raises(CausalTypeError, match="decision.Action"):
        sd.SensitivityAction("bad", decision.x(0))
    with pytest.raises(CausalTypeError, match="SensitivityAction"):
        decision.Action("bad", inputs=(_state(),), utility=sd.quantity("ate"))


# ----------------------------------------------------------------------------- msm table helper


def test_msm_strata_from_a_plain_table() -> None:
    by_hand = [
        MsmStratum(0.5, 0.50, OutcomeLaw.binary(0.8), OutcomeLaw.binary(0.4)),
        MsmStratum(0.5, 0.25, OutcomeLaw.binary(0.5), OutcomeLaw.binary(0.3)),
    ]
    columns = {
        "mass": [0.5, 0.5],
        "propensity": [0.50, 0.25],
        "treated": [0.8, 0.5],
        "control": [0.4, 0.3],
    }
    assert list(MsmStratum.table(columns)) == by_hand
    rows = [
        dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)
    ]
    assert list(MsmStratum.table(rows)) == by_hand

    renamed = {"p_x": [0.5, 0.5], "e": [0.50, 0.25], "y1": [0.8, 0.5], "y0": [0.4, 0.3]}
    strata = MsmStratum.table(renamed, mass="p_x", propensity="e", treated="y1", control="y0")
    result = msm_sensitivity.msm_ate_sensitivity(strata, 3.0)
    assert result.identified == pytest.approx(0.3, abs=1e-12)

    law = {"values": [0.0, 2.0], "probabilities": [0.5, 0.5]}
    (one,) = MsmStratum.table(
        {"mass": [1.0], "propensity": [0.5], "treated": [law], "control": [0.5]}
    )
    assert one.treated == OutcomeLaw((0.0, 2.0), (0.5, 0.5))

    with pytest.raises(CausalValueError, match="no column 'propensity'"):
        MsmStratum.table({"mass": [1.0], "treated": [0.5], "control": [0.5]})
    with pytest.raises(CausalValueError, match="differ in length"):
        MsmStratum.table(
            {"mass": [1.0], "propensity": [0.5, 0.5], "treated": [0.5], "control": [0.5]}
        )
    with pytest.raises(CausalTypeError, match="mapping of columns"):
        MsmStratum.table(3.0)


def test_empirical_msm_result_handoff_keeps_sample_bounds_distinct() -> None:
    data = {
        "a": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        "y": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
    }
    result = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    sensitivity = result.msm_sensitivity(data=data, lambda_max=2.0)
    assert sensitivity.identified == pytest.approx(0.5)
    assert sensitivity.input_basis == "empirical_plugin"
    assert sensitivity.sample_id.startswith("blake3:")
    assert sensitivity.uncertainty.sampling_interval == "sampling interval: not reported"
    assert "Empirical plug-in" in sensitivity.explain()
    effect = ScientificQuantity.from_effect(result, outcome_units="probability")
    artifact = sensitivity.to_sensitivity_artifact(
        effect=effect,
        actions=(
            sd.SensitivityAction("act", sd.quantity(effect.variable_id)),
            sd.SensitivityAction("wait", sd.const(0.0)),
        ),
        causal_contract_id="declared-msm-assumptions",
    )
    assert artifact.provenance.source_kind == "empirical_msm_plugin"
    assert artifact.provenance.provider_snapshot == sensitivity.sample_id
    assert isinstance(artifact.uncertainty.sampling, sd.SamplingWithheld)
    assert (
        require_success(sd.decide(artifact.contract(), artifact)).outcome.kind == "invariant_action"
    )


def test_empirical_msm_refuses_missing_arm_and_changed_adjustment() -> None:
    data = {"a": np.array([0.0, 0.0, 1.0, 1.0]), "y": np.array([0.0, 1.0, 1.0, 1.0])}
    result = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    with pytest.raises(CausalUnsupportedError, match="both treatment arms"):
        result.msm_sensitivity(data={"a": [0.0, 0.0], "y": [0.0, 1.0]}, lambda_max=2.0)
    with pytest.raises(CausalValueError, match="checked adjustment"):
        result.msm_sensitivity(data=data, lambda_max=2.0, adjustment=["y"])


@pytest.mark.parametrize("adjustment", ["a", b"a", [["a"]], [1], [""], 4])
def test_empirical_msm_adjustment_errors_are_domain_errors(adjustment) -> None:
    data = {"a": np.array([0.0, 0.0, 1.0, 1.0]), "y": np.array([0.0, 1.0, 1.0, 1.0])}
    result = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    with pytest.raises(CausalTypeError, match="adjustment"):
        result.msm_sensitivity(data=data, lambda_max=2.0, adjustment=adjustment)


def test_empirical_msm_support_is_bounded_by_the_memory_limit_not_a_count() -> None:
    from antecedent import Execution, ResourceLimits
    from antecedent.errors import CausalResourceError

    data = {"a": np.tile([0.0, 1.0], 300), "y": np.repeat(np.arange(300, dtype=float), 2)}
    result = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    # More distinct outcomes than any fixed count the model once read are admitted.
    result.msm_sensitivity(data=data, lambda_max=2.0)
    starved = Execution(limits=ResourceLimits(memory_bytes=1024))
    with pytest.raises((CausalValueError, CausalResourceError)):
        result.msm_sensitivity(data=data, lambda_max=2.0, execution=starved)


@pytest.mark.parametrize(
    "units,population", [("", "target"), ("x" * 257, "target"), ("mmHg", "other")]
)
def test_original_scalar_source_rejects_invalid_unit_or_population_declarations(
    units, population
) -> None:
    result = _analysis(_curve_data(), query=AverageEffect("a", "y"), graph=[("a", "y")])
    with pytest.raises(CausalValueError):
        result._raw.effect_source_json(units, population, result.as_point())


def test_scalar_decision_exposes_original_diagnostics_not_modified_wrapper() -> None:
    from antecedent.results._report import copy_model

    original = _analysis(_curve_data(), query=AverageEffect("a", "y"), graph=[("a", "y")])
    effect = ScientificQuantity.from_effect(original, outcome_units="mmHg")
    changed = copy_model(
        original,
        estimate=copy_model(original.estimate, se_analytic=99.0),
        diagnostics=["invented diagnostic"],
    )
    contract = decision.Contract(
        (
            decision.Action("act", (effect,), decision.x(0)),
            decision.Action("wait", (effect,), decision.x(0) * 0.0),
        ),
        "mmHg",
        decision.Criterion.expected_utility(),
        "target",
    )
    decided = require_success(contract.evaluate(changed))
    assert decided.original_execution is original._raw
    assert decided.original_execution.estimate.se_analytic == original.estimate.se_analytic
    assert decided.original_execution.estimate.se_analytic != 99.0
    assert "invented diagnostic" not in decided.original_execution.diagnostics
    nonlinear = decision.Contract(
        (
            decision.Action("act", (effect,), decision.x(0) * decision.x(0)),
            decision.Action("wait", (effect,), decision.x(0) * 0.0),
        ),
        "mmHg",
        decision.Criterion.expected_utility(),
        "target",
    )
    with pytest.raises(decision.DecisionRefusal) as refused:
        require_success(nonlinear.evaluate(original))
    assert refused.value.reason_code == "decision_contract_unsatisfied"


def test_empirical_msm_rejects_altered_query_even_with_same_numeric_estimate() -> None:
    from antecedent.results._report import copy_model

    data = {"a": [0.0, 0.0, 1.0, 1.0], "y": [0.0, 1.0, 1.0, 1.0]}
    original = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    changed = copy_model(original, query=AverageEffect("different_treatment", "y"))
    with pytest.raises(CausalValueError, match="original native source"):
        changed.msm_sensitivity(data=data, lambda_max=2.0)


def test_empirical_msm_digest_matches_canonical_sample_and_changes_with_data() -> None:
    import numpy as np
    from antecedent._digest import canonical_digest

    data = {"a": [0.0, 0.0, 1.0, 1.0], "y": [0.0, 1.0, 1.0, 1.0]}
    original = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    first = original.msm_sensitivity(data=data, lambda_max=2.0)
    rows = np.array(list(zip(data["a"], data["y"], strict=True)))
    expected = canonical_digest(
        "antecedent.msm.empirical_sample.v2", {"columns": ["a", "y"], "rows": rows}
    )
    assert first.sample_id == f"blake3:{expected}"
    second = original.msm_sensitivity(
        data={"a": data["a"], "y": [0.0, 0.0, 1.0, 1.0]}, lambda_max=2.0
    )
    assert second.sample_id != first.sample_id
    assert first.identified == pytest.approx(0.5)
    assert second.identified == pytest.approx(1.0)


def test_effect_quantity_factory_preserves_original_contrast_declaration() -> None:
    result = _analysis(_curve_data(), query=AverageEffect("a", "y"), graph=[("a", "y")])
    effect = ScientificQuantity.from_effect(result, outcome_units="mmHg")
    assert effect.units == "mmHg" and effect.population_id == "target"
    assert effect.functional_id == "mean_difference"
    with pytest.raises(CausalValueError):
        ScientificQuantity.from_effect(result, outcome_units="")


def test_empirical_msm_function_keeps_supplemental_sample_identity() -> None:
    data = {
        "a": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        "y": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0],
    }
    result = _analysis(data, query=AverageEffect("a", "y"), graph=[("a", "y")])
    sensitivity = msm_sensitivity.from_analysis(result, data=data, lambda_max=2.0)
    assert sensitivity.identified == pytest.approx(0.5)
    assert sensitivity.input_basis == "empirical_plugin"
    assert sensitivity.sample_id.startswith("blake3:")
    assert sensitivity.uncertainty.sampling_interval == "sampling interval: not reported"
    with pytest.raises(CausalUnsupportedError, match="both treatment arms"):
        msm_sensitivity.from_analysis(
            result, data={"a": [0.0, 0.0], "y": [0.0, 1.0]}, lambda_max=2.0
        )


def test_contract_decision_requires_the_full_signal_state_coordinate() -> None:
    from dataclasses import replace

    declared = dr.DesignDecision.from_contract(
        _guess_contract(), prior=dr.StatePrior.draws([0.0, 1.0])
    )
    assert declared.state == _state()
    for tampered in (
        replace(declared, state=None),
        replace(declared, state=replace(_state(), horizon=14)),
        replace(declared, actions=(dr.ActionUtility("guess0", 2.0, -1.0), declared.actions[1])),
    ):
        with pytest.raises(CausalValueError, match="contract-derived decision"):
            tampered._wire()
    candidate = _guess_candidate("cand-1", 0.75)
    matching = require_success(dr.rank_designs([candidate], decision=declared, signal=_signal()))
    renamed = replace(_signal(), state=replace(_state(), variable_name="display label"))
    require_success(dr.rank_designs([candidate], decision=declared, signal=renamed))
    assert matching.best.evsi == pytest.approx(0.25)
    consumed = require_success(
        dr.consume(bytes(matching.export()), expected_identity=matching.expectation())
    )
    assert consumed.decision_state == _state()
    for changed in (
        replace(_state(), population_id="another-population"),
        replace(_state(), horizon=14),
        replace(_state(), variable_id="schema:other"),
    ):
        bad_signal = replace(_signal(), state=changed)
        with pytest.raises(CausalUnsupportedError, match="signal state"):
            require_success(dr.rank_designs([candidate], decision=declared, signal=bad_signal))
        with pytest.raises(CausalUnsupportedError, match="signal state"):
            require_success(
                dr.rank_designs(
                    [replace(candidate, signal=bad_signal)], decision=declared, signal=_signal()
                )
            )


def test_external_provider_attested_coordinates_are_checked() -> None:
    from dataclasses import replace

    declared = dr.DesignDecision.from_contract(
        _guess_contract(), prior=dr.StatePrior.draws([0.0, 1.0])
    )
    candidate = _guess_candidate("cand-1", 0.75)
    provider = replace(
        candidate.provider,
        attested_state=_state(),
        attested_observation=_signal().observation,
        attested_request_fingerprint=_signal().fingerprint("cand-1", 1),
    )
    candidate = replace(candidate, provider=provider)
    result = require_success(dr.rank_designs([candidate], decision=declared, signal=_signal()))
    assert result.best.provider_trust == "externally_attested"
    wrong_request = replace(
        provider, attested_request_fingerprint=_signal().fingerprint("other", 1)
    )
    with pytest.raises(CausalUnsupportedError, match="fingerprint"):
        require_success(
            dr.rank_designs(
                [replace(candidate, provider=wrong_request)], decision=declared, signal=_signal()
            )
        )
    bad = replace(provider, attested_state=replace(_state(), horizon=14))
    with pytest.raises(CausalUnsupportedError, match="attested coordinates"):
        require_success(
            dr.rank_designs([replace(candidate, provider=bad)], decision=declared, signal=_signal())
        )


def test_prepared_response_decision_retains_evidence_and_mean_only_restrictions():
    import json

    response = _curve_result()
    contract = _mean_contract(response)
    options = dict(outcome_units="mmHg", dose_units="mg")
    fresh = require_success(contract.evaluate(response, **options))
    plan = contract.prepare_evaluation(response, **options)
    for _ in range(2):
        actual = require_success(plan.run())
        assert json.dumps(actual._body, sort_keys=True, allow_nan=False) == json.dumps(
            fresh._body, sort_keys=True, allow_nan=False
        )
        assert len(actual.source_evidence) == len(fresh.source_evidence) == 1
        for left, right in zip(actual.source_evidence, fresh.source_evidence, strict=True):
            assert bytes(left.export()) == bytes(right.export())
            assert left.diagnostics == right.diagnostics
        with pytest.raises(CausalUnsupportedError):
            bytes(actual.export())
