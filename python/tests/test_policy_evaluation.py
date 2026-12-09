from __future__ import annotations

from fractions import Fraction

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalValueError


def _top_k_policy():
    return ant.policy.BinaryPolicy.top_k(
        [0.5, 1.0, 1.0, 3.0], 2, available=[True, True, False, True]
    ).actions


def _multi_action_top_score_policy():
    from antecedent.policy import MultiActionPolicy

    return MultiActionPolicy.from_scores(
        [[0.4, 0.6, 0.6], [0.8, 0.7, 0.1]],
        ("control", "A", "B"),
        available=[[True, True, False], [True, True, True]],
    ).recommendations


@pytest.mark.parametrize(
    ("select", "expected"),
    [
        (_top_k_policy, (False, True, False, True)),
        (_multi_action_top_score_policy, ("A", "control")),
    ],
    ids=["binary-top-k", "multi-action-top-score"],
)
def test_score_selection_is_deterministic_and_respects_availability(select, expected):
    assert select() == expected


@pytest.mark.parametrize(
    "propensity,costs",
    [
        (0.5, 0.5),
        (Fraction(1, 2), Fraction(1, 2)),
        (np.float32(0.5), np.float64(0.5)),
        ([0.5] * 4, [0.5] * 4),
        ((0.5,) * 4, (0.5,) * 4),
        (np.full(4, 0.5), np.full(4, 0.5)),
    ],
    ids=["float", "fraction", "numpy-scalar", "list", "tuple", "numpy-array"],
)
def test_binary_policy_evaluation_uses_heldout_randomized_rows_and_costs(propensity, costs):
    assignment = [True, False, True, False]
    outcome = 5.0 + 2.0 * np.asarray(assignment, dtype=np.float64)
    policy = ant.policy.BinaryPolicy([True, True, False, False], costs=costs)

    result = ant.policy.evaluate_policy(
        {"y": outcome},
        outcome="y",
        assignment=assignment,
        propensity=propensity,
        policy=policy,
    )

    assert result.policy_value == pytest.approx(5.75)
    assert result.reference_value == pytest.approx(5.0)
    assert result.incremental_value == pytest.approx(0.75)
    assert result.relative_value_gap == pytest.approx(-0.75)
    assert result.treatment_rate == pytest.approx(0.5)
    assert result.total_treatment_cost == pytest.approx(1.0)
    assert result.uncertainty == "point_only"


@pytest.mark.parametrize("rate,count", [(0.29, 29), (0.57, 57), (0.58, 58)])
def test_rate_capacity_respects_decimal_boundary_for_policy_and_reference(rate, count):
    actions = [True] * count + [False] * (100 - count)
    policy = ant.policy.BinaryPolicy(actions, max_treatment_rate=rate)
    kwargs = dict(outcome="y", assignment=[True, False] * 50, propensity=0.5)
    result = ant.policy.evaluate_policy(
        {"y": [1.0] * 100}, policy=policy, reference=policy, **kwargs
    )
    assert result.treatment_rate == pytest.approx(rate)
    too_low = ant.policy.BinaryPolicy(actions, max_treatment_rate=np.nextafter(rate, 0.0))
    with pytest.raises(ValueError, match="capacity"):
        ant.policy.evaluate_policy({"y": [1.0] * 100}, policy=too_low, **kwargs)
    with pytest.raises(ValueError, match="capacity"):
        ant.policy.evaluate_policy({"y": [1.0] * 100}, policy=policy, reference=too_low, **kwargs)


def _evaluate_binary(policy, **kwargs):
    return ant.policy.evaluate_policy(
        {"y": [1.0, 2.0, 3.0, 4.0]},
        outcome="y",
        assignment=[True, False, True, False],
        propensity=kwargs.pop("propensity", 0.5),
        policy=policy,
        **kwargs,
    )


def _binary_rows_mismatch():
    return ant.policy.evaluate_policy(
        {"y": [1.0, 2.0]},
        outcome="y",
        assignment=[True, False],
        propensity=0.5,
        policy=ant.policy.BinaryPolicy([True]),
    )


def _multi_action_args():
    from antecedent.policy import MultiActionPolicy

    return dict(
        evaluation_data={"y": [1.0, 2.0, 3.0]},
        outcome="y",
        assignment=["A", "B", "control"],
        propensities=[[1 / 3] * 3] * 3,
        policy=MultiActionPolicy(("control", "A", "B"), ["A", "A", "B"]),
    )


def _multi_action_unavailable():
    from antecedent.policy import evaluate_multi_action_policy

    return evaluate_multi_action_policy(**_multi_action_args(), available=[[True, False, True]] * 3)


def _multi_action_capacity():
    from antecedent.policy import MultiActionPolicy, evaluate_multi_action_policy

    policy = MultiActionPolicy(("control", "A", "B"), ["A", "A", "B"], capacities=[3, 1, 3])
    return evaluate_multi_action_policy(**{**_multi_action_args(), "policy": policy})


def _multi_action_zero_propensity():
    from antecedent.policy import evaluate_multi_action_policy

    return evaluate_multi_action_policy(
        **{**_multi_action_args(), "propensities": [[0.0, 0.5, 0.5]] * 3}
    )


@pytest.mark.parametrize(
    ("refuse", "error", "message"),
    [
        (
            lambda: _evaluate_binary(
                ant.policy.BinaryPolicy([True, True, False, False], max_treatment_rate=0.25)
            ),
            ValueError,
            "capacity",
        ),
        (
            lambda: _evaluate_binary(
                ant.policy.BinaryPolicy([True, True, False, False], costs=0.5, budget=0.5)
            ),
            ValueError,
            "budget",
        ),
        (
            lambda: _evaluate_binary(
                ant.policy.BinaryPolicy([True, True, False, False]),
                available=[False, True, True, True],
            ),
            ValueError,
            "unavailable",
        ),
        (
            lambda: _evaluate_binary(
                ant.policy.BinaryPolicy([True, True, False, False]), propensity=1.0
            ),
            ValueError,
            "propensities",
        ),
        (
            lambda: ant.policy.BinaryPolicy([0, 1]),  # type: ignore[list-item]
            CausalValueError,
            "bool values",
        ),
        (_binary_rows_mismatch, CausalValueError, "match evaluation row count"),
        (_multi_action_unavailable, ValueError, "unavailable"),
        (_multi_action_capacity, ValueError, "capacity"),
        (_multi_action_zero_propensity, ValueError, "propensity"),
    ],
    ids=[
        "binary-capacity",
        "binary-budget",
        "binary-unavailable-action",
        "binary-propensity-support",
        "binary-non-bool-recommendation",
        "binary-row-mismatch",
        "multi-action-unavailable",
        "multi-action-capacity",
        "multi-action-positivity",
    ],
)
def test_policy_evaluation_fails_closed_on_invalid_policies_and_support(refuse, error, message):
    with pytest.raises(error, match=message):
        refuse()


def test_multi_action_policy_native_value_uses_action_propensities_and_reference():
    from antecedent.policy import MultiActionPolicy, evaluate_multi_action_policy

    labels = ("control", "A", "B")
    assigned = ["control", "A", "B"] * 3
    outcomes = [1.0, 2.0, 4.0] * 3
    policy = MultiActionPolicy(labels, ["control"] * 3 + ["A"] * 3 + ["B"] * 3)
    reference = MultiActionPolicy(labels, ["control"] * 9)
    result = evaluate_multi_action_policy(
        {"y": outcomes},
        outcome="y",
        assignment=assigned,
        propensities=np.full((9, 3), 1.0 / 3.0),
        policy=policy,
        reference=reference,
    )
    assert result.policy_value == pytest.approx(7.0 / 3.0)
    assert result.reference_value == pytest.approx(1.0)
    assert result.incremental_value == pytest.approx(4.0 / 3.0)
    assert result.treatment_rate == pytest.approx(2.0 / 3.0)
    assert result.uncertainty == "point_only"


def test_uplift_view_recovers_effect_by_heldout_score_rank():
    assignment = [True, False] * 4
    scores = [9, 8, 7, 6, 3, 2, 1, 0]
    effects = np.array([5.0] * 4 + [1.0] * 4)
    outcome = effects * np.asarray(assignment, dtype=float)
    result = ant.policy.uplift_by_score(
        {"y": outcome},
        outcome="y",
        assignment=assignment,
        propensity=0.5,
        scores=scores,
        bins=2,
    )
    assert [item.effect for item in result] == pytest.approx([5.0, 1.0])
    assert [item.evaluation_rows for item in result] == [4, 4]


def test_top_k_actions_refuses_a_k_that_is_not_a_non_negative_integer():
    from antecedent import _native

    scores = np.array([0.1, 0.9, 0.5])
    assert list(_native.top_k_actions(scores, 1)) == [False, True, False]
    for bad in (-1, -(2**70), "2", 1.5, None):
        with pytest.raises(ValueError, match="non-negative integer"):
            _native.top_k_actions(scores, bad)
