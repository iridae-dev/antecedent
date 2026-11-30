"""Intervention constructor contracts (no native estimation)."""

from __future__ import annotations

import pytest
from antecedent.errors import CausalValueError
from antecedent.intervention import Bernoulli, Categorical, Gaussian, Sequence, Set, Shift, Soft


def test_boundary_specifications_construct():
    Set("a", 1.0)
    Shift("a", -0.5)
    Bernoulli("a", 0.0)
    Bernoulli("a", 1.0)
    Gaussian("a", 0.0, 0.25)
    Categorical("a", [0.25, 0.75])
    Soft("a", "constant", parameters=[1.0])
    Soft("a", "additive_shift", parameters=[-0.25])
    Soft("a", "replacement")
    Sequence([Set("a", 1.0)])


@pytest.mark.parametrize(
    ("build", "match"),
    [
        pytest.param(lambda: Set("", 1.0), "non-empty string", id="set-empty-name"),
        pytest.param(lambda: Set("a", float("inf")), "finite", id="set-infinite"),
        pytest.param(lambda: Shift("a", float("nan")), "finite", id="shift-nan"),
        pytest.param(lambda: Bernoulli("a", 1.5), r"\[0, 1\]", id="bernoulli-range"),
        pytest.param(lambda: Gaussian("a", 0.0, 0.0), "positive", id="gaussian-scale"),
        pytest.param(lambda: Categorical("a", []), "non-empty", id="categorical-empty"),
        pytest.param(
            lambda: Categorical("a", [-0.1, 1.1]), "non-negative", id="categorical-negative"
        ),
        pytest.param(
            lambda: Categorical("a", [0.0, 0.0]), "positive total mass", id="categorical-mass"
        ),
        pytest.param(lambda: Soft("a", ""), "mechanism", id="soft-empty-mechanism"),
        pytest.param(
            lambda: Soft("a", "replacement", parameters=[float("nan")]),
            "finite",
            id="soft-nan-parameter",
        ),
        pytest.param(
            lambda: Soft("a", "constant", parameters=[1.0, 2.0]),
            "exactly one",
            id="soft-parameter-count",
        ),
        pytest.param(lambda: Sequence([]), "must not be empty", id="sequence-empty"),
    ],
)
def test_constructor_guards_refuse_invalid_specifications(build, match):
    with pytest.raises(CausalValueError, match=match):
        build()
