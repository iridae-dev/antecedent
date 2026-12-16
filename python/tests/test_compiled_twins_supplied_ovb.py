"""The direct omitted-variable-bias functions warn, and the supplied-summary programs reproduce them.

``validation.supplied_omitted_variable_bias``, ``supplied_omitted_variable_bias_vector`` and
``supplied_omitted_variable_bias_posterior`` (summaries computed outside the library) compile a
program of their own family and call the same kernel as the deprecated direct functions on the
same inputs, so every number and the range (target and identity included) are the direct call's.
``sensitivity_range`` reads a study's own result whether it is given the study, the retained
outcome or the result the outcome holds.
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import validation as v
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.outcomes import require_success

from _prepared_sensitivity import checked


def _same(compiled, direct):
    summary = dict(compiled.summary)
    assert len(summary.pop("program")) == 64
    assert summary == direct.summary
    assert compiled.range == direct.range
    assert compiled.method == direct.method


def test_the_supplied_summary_entry_warns_and_the_compiled_program_reproduces_it():
    benchmarks = [("age", 0.05, 0.1), ("income", 0.12, 0.02)]
    for kwargs in (
        {},
        {"q": 0.75, "alpha": 0.1, "r2yz_extreme": 0.5},
        {"benchmarks": benchmarks, "kd": 2.0},
        {"benchmarks": benchmarks, "kd": 2.0, "ky": 3.0, "r2yz_extreme": 0.4},
    ):
        compiled = checked(v.supplied_omitted_variable_bias, 0.8, 0.2, 120.0, **kwargs)
        with pytest.warns(AntecedentDeprecationWarning, match="supplied_omitted_variable_bias"):
            direct = v.omitted_variable_bias(0.8, 0.2, 120.0, **kwargs)
        _same(compiled, direct)
    assert len(compiled.summary["benchmarks"]) == 2
    # The partial R2 of the treatment is t^2 / (t^2 + dof).
    t = 0.8 / 0.2
    assert compiled.summary["partial_r2_treatment"] == pytest.approx(t * t / (t * t + 120.0))


def test_the_supplied_summary_vector_and_posterior_entries_warn_and_reproduce_the_direct_ones():
    for model in (None, "mediation", "marginal_structural"):
        compiled = checked(
            v.supplied_omitted_variable_bias_vector,
            [0.8, -0.5],
            [0.2, 0.15],
            [120.0, 90.0],
            ["a", "b"],
            q=0.75,
            model=model,
        )
        with pytest.warns(
            AntecedentDeprecationWarning, match="supplied_omitted_variable_bias_vector"
        ):
            direct = v.omitted_variable_bias_vector(
                [0.8, -0.5], [0.2, 0.15], [120.0, 90.0], ["a", "b"], q=0.75, model=model
            )
        _same(compiled, direct)

    coefficients = [[0.8 + 0.001 * i for i in range(400)], [0.5 + 0.0005 * i for i in range(400)]]
    bias_scale = [[1.4] * 400, [0.9] * 400]
    for model in (None, "marginal_structural"):
        compiled = checked(
            v.supplied_omitted_variable_bias_posterior,
            coefficients,
            bias_scale,
            ["a", "b"],
            level=0.9,
            r2yz_extreme=0.5,
            model=model,
        )
        with pytest.warns(
            AntecedentDeprecationWarning, match="supplied_omitted_variable_bias_posterior"
        ):
            direct = v.omitted_variable_bias_posterior(
                coefficients, bias_scale, ["a", "b"], level=0.9, r2yz_extreme=0.5, model=model
            )
        _same(compiled, direct)


def test_a_supplied_summary_refusal_is_the_direct_refusal():
    for bad in ((0.5, -1.0, 100.0), (0.5, 0.0, 100.0), (0.5, 0.2, 1.0)):
        with (
            pytest.warns(AntecedentDeprecationWarning),
            pytest.raises(ant.CausalError, match="standard error") as direct,
        ):
            v.omitted_variable_bias(*bad)
        with pytest.raises(ant.CausalError, match="standard error") as compiled:
            v.supplied_omitted_variable_bias(*bad)
        assert type(compiled.value) is type(direct.value)
        assert str(compiled.value) == str(direct.value)
    with pytest.raises(ant.CausalError):
        v.supplied_omitted_variable_bias(0.5, 0.2, 100.0, benchmarks=[("x", 1.0, 0.1)])
    with pytest.raises(ant.CausalError):
        v.supplied_omitted_variable_bias_vector([0.5, 0.4], [0.2], [100.0, 100.0], ["a", "b"])


def _study():
    rng = np.random.default_rng(11)
    n = 400
    x = rng.normal(size=n)
    t = 0.7 * x + rng.normal(size=n)
    y = 1.0 + 1.5 * t + 0.8 * x + rng.normal(size=n)
    return ant.prepare(
        {"t": t, "y": y, "x": x},
        graph=[("x", "t"), ("x", "y"), ("t", "y")],
        query=ant.AverageEffect("t", "y"),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
        execution=ant.Execution(seed=3),
    )


def test_sensitivity_range_accepts_the_study_the_outcome_and_the_result():
    study = _study()
    outcome = ant.estimate(study)
    result = require_success(outcome)
    from_outcome = v.sensitivity_range(outcome, "omitted_variable_bias")
    from_result = v.sensitivity_range(result, "omitted_variable_bias")
    from_study = v.sensitivity_range(study, "omitted_variable_bias")
    assert from_result == from_outcome
    assert from_study.summary["estimate"] == from_result.summary["estimate"]
    report = require_success(v.refute_target(result, checks=v.TargetRefutationSpec(suite="cheap")))
    assert report.reports
    with pytest.raises(ant.errors.CausalTypeError):
        v.sensitivity_range(object(), "omitted_variable_bias")
