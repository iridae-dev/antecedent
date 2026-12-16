"""The direct marginal-structural-model sensitivity warns, and the supplied-rows program reproduces it.

``validation.supplied_msm_parameter_sensitivity`` (an outcome, exposure columns and subject
weights computed outside the library, from any weighting scheme) compiles a program of its own
family and calls the same kernels as the deprecated ``msm_parameter_sensitivity`` on the same
inputs, so every number and the range (target and identity included) are the direct call's.
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import validation as v
from antecedent._deprecation import AntecedentDeprecationWarning

from _prepared_sensitivity import checked


def _rows():
    n = 400
    i = np.arange(n)
    dose = (i % 5).astype(float)
    trend = np.sin(0.37 * i)
    outcome = 1.0 + 0.5 * dose + 0.05 * trend + 0.8 * np.sin(1.3 * i)
    weights = 0.5 + (i % 3) * 0.5
    return outcome, dose, trend, weights


def _same(compiled, direct):
    summary = dict(compiled.summary)
    assert len(summary.pop("program")) == 64
    assert summary == direct.summary
    assert compiled.range == direct.range
    assert compiled.method == direct.method


def test_the_supplied_rows_entry_warns_and_the_compiled_program_reproduces_it():
    outcome, dose, trend, weights = _rows()
    args = (
        outcome.tolist(),
        [dose.tolist(), trend.tolist()],
        weights.tolist(),
        ["dose", "trend"],
    )
    for kwargs in ({}, {"q": 0.75, "alpha": 0.1, "r2yz_extreme": 0.5}, {"temporal": True}):
        compiled = checked(v.supplied_msm_parameter_sensitivity, *args, **kwargs)
        with pytest.warns(AntecedentDeprecationWarning, match="supplied_msm_parameter_sensitivity"):
            direct = v.msm_parameter_sensitivity(*args, **kwargs)
        _same(compiled, direct)
    assert compiled.range.assumption == "sequential_exchangeability_partial_r2"
    assert compiled.range.measurement.unit.endswith(
        "design_based.supplied_msm_parameter_sensitivity"
    )
    # One parameter is a scalar average effect: the family changes the target, not the numbers.
    single = v.supplied_msm_parameter_sensitivity(
        outcome.tolist(), [dose.tolist()], weights.tolist(), ["dose"]
    )
    with pytest.warns(AntecedentDeprecationWarning):
        direct = v.msm_parameter_sensitivity(
            outcome.tolist(), [dose.tolist()], weights.tolist(), ["dose"]
        )
    _same(single, direct)


def test_the_supplied_weights_are_held_fixed_and_the_fit_is_weighted_least_squares():
    outcome, dose, trend, weights = _rows()
    n = len(outcome)
    result = v.supplied_msm_parameter_sensitivity(
        outcome.tolist(), [dose.tolist(), trend.tolist()], weights.tolist(), ["dose", "trend"]
    )
    design = np.column_stack([np.ones(n), dose, trend])
    sw = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(design * sw[:, None], outcome * sw, rcond=None)
    assert result.summary["estimate"] == pytest.approx(beta[1:], abs=1e-9)
    bread = np.linalg.inv(design.T @ (design * weights[:, None]))
    resid = outcome - design @ beta
    meat = design.T @ (design * (weights * resid)[:, None] ** 2)
    se = np.sqrt(np.diag(bread @ meat @ bread) * n / (n - 3))[1:]
    assert result.summary["standard_error"] == pytest.approx(se, rel=1e-9)
    neff = weights.sum() ** 2 / (weights**2).sum()
    assert result.summary["dof"][0] == pytest.approx(neff - 3)
    assert result.range.break_even == pytest.approx(min(result.summary["robustness_value"]))
    # Another weighting scheme gives another fit and another program identity.
    other = v.supplied_msm_parameter_sensitivity(
        outcome.tolist(),
        [dose.tolist(), trend.tolist()],
        (weights**2).tolist(),
        ["dose", "trend"],
    )
    assert other.summary["program"] != result.summary["program"]
    assert other.summary["estimate"] != result.summary["estimate"]


def test_a_supplied_rows_refusal_is_the_direct_refusal():
    outcome, dose, _trend, weights = _rows()
    bad = (outcome.tolist(), [dose.tolist()], (-weights).tolist(), ["dose"])
    with (
        pytest.warns(AntecedentDeprecationWarning),
        pytest.raises((ValueError, ant.CausalError), match="non-negative weights") as direct,
    ):
        v.msm_parameter_sensitivity(*bad)
    with pytest.raises((ValueError, ant.CausalError), match="non-negative weights") as compiled:
        v.supplied_msm_parameter_sensitivity(*bad)
    assert type(compiled.value) is type(direct.value)
    assert str(compiled.value) == str(direct.value)
    with pytest.raises((ValueError, ant.CausalError)):
        v.supplied_msm_parameter_sensitivity(
            outcome.tolist(), [dose.tolist()], weights.tolist()[:-1], ["dose"]
        )
