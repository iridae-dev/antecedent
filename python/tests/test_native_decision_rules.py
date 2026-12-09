"""Policy decision rules, uplift binning and relation linearization are read from Rust."""

from __future__ import annotations

import pytest
from antecedent import decision
from antecedent.errors import CausalValueError
from antecedent.policy import BinaryPolicy, MultiActionPolicy


def test_top_k_breaks_ties_by_input_order_and_respects_availability() -> None:
    policy = BinaryPolicy.top_k([3.0, 5.0, 5.0, 1.0], 2)
    assert list(policy.actions) == [False, True, True, False]
    masked = BinaryPolicy.top_k([3.0, 5.0, 5.0, 1.0], 2, available=[True, False, True, True])
    assert list(masked.actions) == [True, False, True, False]
    with pytest.raises(CausalValueError):
        BinaryPolicy.top_k([1.0, 2.0], 3)


def test_from_scores_takes_the_first_maximum_of_the_available_actions() -> None:
    policy = MultiActionPolicy.from_scores(
        [[1.0, 3.0, 3.0], [2.0, 2.0, 9.0]],
        ["a", "b", "c"],
        available=[[True, True, True], [True, True, False]],
    )
    assert list(policy.recommendations) == ["b", "a"]


def test_a_relation_reads_its_linear_form_from_rust() -> None:
    harm = decision.tradeoff("harm", units="u", lower=0.0, upper=1.0, assumption="a")
    cost = decision.tradeoff("cost", units="u", lower=0.0, upper=1.0, assumption="a")
    rel = harm >= 2 * cost
    assert dict(rel.terms) == {"harm": 1.0, "cost": -2.0}
    assert rel.bound == 0.0


def test_score_ties_ignore_the_sign_of_zero_and_huge_k_is_a_value_error() -> None:
    assert list(BinaryPolicy.top_k([-0.0, 0.0], 1).actions) == [True, False]
    assert list(BinaryPolicy.top_k([0.0, -0.0], 1).actions) == [True, False]
    with pytest.raises(CausalValueError):
        BinaryPolicy.top_k([1.0, 2.0], 2**64)


def test_default_uplift_bins_come_from_the_engine() -> None:
    from antecedent import _native

    assert [_native.default_uplift_bin_count(rows) for rows in (1, 3, 8, 20, 500)] == [
        0,
        1,
        4,
        10,
        10,
    ]


def test_propensity_rows_are_checked_by_the_engine_tolerance() -> None:
    from antecedent import _native

    _native.require_propensity_rows([[0.5, 0.5], [0.25, 0.75 + 5e-9]])
    for rows in ([[0.5, 0.5 + 5e-8]], [[0.0, 1.0]], [[1.5, -0.5]]):
        with pytest.raises(CausalValueError, match="sum to one"):
            _native.require_propensity_rows(rows)


def test_a_relation_names_its_parameters_and_refuses_an_attribute() -> None:
    harm = decision.attribute("harm", units="events")
    weight = decision.tradeoff("w", units="u", lower=0.0, upper=1.0, assumption="a")
    with pytest.raises(CausalValueError, match="not an attribute"):
        decision.relation("reads_an_attribute", weight >= harm)


def test_a_hard_constraint_reads_attributes_and_arithmetic_only() -> None:
    from antecedent import _native

    wire = _native.constraint_expression_wire(
        '{"add": [{"attribute": "harm"}, {"const": 1.0}]}', ["cost", "harm"]
    )
    assert wire == '{"add":[{"input":1},{"const":1.0}]}'
    for node, match in (
        ('{"exp": {"attribute": "harm"}}', "cannot read exp"),
        ('{"parameter": "w"}', "cannot read parameter"),
        ('{"attribute": "missing"}', "which the value lacks"),
    ):
        with pytest.raises(CausalValueError, match=match):
            _native.constraint_expression_wire(node, ["cost", "harm"])
