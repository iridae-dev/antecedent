"""The direct target-native checks warn and name the compiled refuter, and still return the same
answers on known cases: the derivative of ``sin`` is ``cos``, a line has no curvature, and an
observed target in the middle of symmetric replicates sits at the stated tail fraction.

The compiled replacement (``PreparedAnalysis.refute_target``) runs the same kernels on the study's
own fitted response and draws; its twin equality with the kernels is asserted in Rust
(``crates/antecedent/src/analysis/target_validation/native_twin_tests.rs``)."""

from __future__ import annotations

import math

import pytest
from antecedent import validation as v
from antecedent._deprecation import AntecedentDeprecationWarning

_POINTS = [0.1, 0.7, 1.3]
_DRAWS = [[0.0]] * 4
_REPLICATED = [[-1.0], [-0.5], [0.5], [1.0]]

# Each case: the deprecated call, the name its warning must carry, and whether it passes.
_DEPRECATED_CALLS = [
    (
        lambda: v.derivative_consistency(math.sin, _POINTS, [math.cos(x) for x in _POINTS]),
        "derivative_consistency",
        True,
    ),
    (
        lambda: v.derivative_consistency(
            math.sin, _POINTS, [math.cos(x) + 0.1 for x in _POINTS], tolerance=1e-3
        ),
        "refute_target",
        False,
    ),
    (
        lambda: v.local_linearity(lambda x: 2 * x + 1, [0.0, 0.5], step=0.5),
        "local_linearity",
        True,
    ),
    (
        lambda: v.local_linearity(lambda x: math.exp(5 * x), [0.0, 0.5], step=0.5),
        "local_linearity",
        False,
    ),
    (
        lambda: v.posterior_predictive_target(["a"], [1.0], _DRAWS, _REPLICATED, alpha=0.5),
        "posterior_predictive_target",
        True,
    ),
]


@pytest.mark.parametrize(
    ("call", "warned_name", "passes"),
    _DEPRECATED_CALLS,
    ids=[
        "derivative-consistent",
        "derivative-inconsistent",
        "local-linearity-line",
        "local-linearity-curved",
        "posterior-predictive-target",
    ],
)
def test_a_deprecated_target_check_warns_and_keeps_its_answer(call, warned_name, passes):
    with pytest.warns(AntecedentDeprecationWarning, match=warned_name):
        check = call()
    assert bool(check.passed) is passes


def test_posterior_predictive_target_keeps_its_tail_fraction():
    with pytest.warns(AntecedentDeprecationWarning, match="posterior_predictive_target"):
        check = v.posterior_predictive_target(["a"], [1.0], _DRAWS, _REPLICATED, alpha=0.5)
    assert check.p_value == 0.5
