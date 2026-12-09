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
