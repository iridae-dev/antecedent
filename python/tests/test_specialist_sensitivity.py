import antecedent as ant
import numpy as np
import pytest
from antecedent.attrition_bounds import randomized_attrition_bounds
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.estimators import LinearAdjustment
from antecedent.experiment import ExperimentDesign, RandomizedEffect
from antecedent.interference import CompleteRandomization
from antecedent.outcomes import require_success
from antecedent.validation import (
    omitted_variable_bias_contour,
    omitted_variable_bias_profile,
    retained_omitted_variable_bias_profile,
)


def test_attrition_reports_endpoints_and_sampling_separately():
    result = randomized_attrition_bounds(
        [0, 0, 1, 1], [0.0, None, float("nan"), 1.0], outcome_support=(0.0, 1.0), level=0.95
    )
    assert result.identified_set.lower == 0.0
    assert result.identified_set.upper == 1.0
    assert result.arm_sizes == (2, 2)
    assert result.arm_observed == (1, 1)
    assert result.sampling_interval is not None
    assert result.sampling_interval.method == "hoeffding_union_bound"
    assert result.sampling_interval.lower == -1.0


def test_ovb_profile_grouped_rows_and_supplied_contour():
    x1 = [1, -1, 1, -1, 1, -1, 1, -1]
    x2 = [1, 1, -1, -1, 1, 1, -1, -1]
    u = [1, 1, 1, 1, -1, -1, -1, -1]
    noise = [1, -1, -1, 1, 1, -1, -1, 1]
    treatment = [a + 2 * b + 4 * c for a, b, c in zip(x1, x2, u, strict=True)]
    outcome = [3 * d + 2 * a + b + e for d, a, b, e in zip(treatment, x1, x2, noise, strict=True)]
    axes = {"treatment_grid": [0.0, 0.05], "outcome_grid": [0.0, 1.0]}
    profile = omitted_variable_bias_profile(
        {"d": treatment, "y": outcome, "x1": x1, "x2": x2},
        treatment="d",
        outcome="y",
        covariates=["x1", "x2"],
        benchmark_groups={"block": ["x1", "x2"]},
        multipliers=[(0.05, 0.05), (0.1, 0.1)],
        **axes,
    )
    assert profile.estimate == pytest.approx(3.0)
    assert [row.name for row in profile.benchmarks] == ["block", "block"]
    assert profile.benchmarks[0].observed_treatment_r2 == pytest.approx(5 / 21)
    assert profile.benchmarks[0].observed_outcome_r2 == pytest.approx(89 / 110)
    supplied = omitted_variable_bias_contour(
        profile.estimate, profile.standard_error, profile.dof, **axes
    )
    assert supplied == profile.contour
    assert supplied.points[-1].adjusted_t is None


def test_randomized_query_reuses_column_bound_design_and_original_denominators():
    query = RandomizedEffect(
        "y",
        ExperimentDesign(CompleteRandomization(2), "assigned", "id", "id"),
    )
    data = {
        "assigned": [False, False, True, True],
        "id": ["a", "b", "c", "d"],
        "y": [0.0, None, None, 1.0],
    }
    result = query.attrition_bounds(data, outcome_support=(0.0, 1.0))
    assert result.sampling_interval is None
    with pytest.raises(CausalValueError, match="independent superpopulation units"):
        query.attrition_bounds(data, outcome_support=(0.0, 1.0), level=0.95)
    sampled = query.attrition_bounds(
        data,
        outcome_support=(0.0, 1.0),
        level=0.95,
        sampling="independent_superpopulation_units",
    )
    assert sampled.sampling_interval is not None
    assert sampled.identified_set == result.identified_set
    assert result.arm_sizes == (2, 2)
    assert result.arm_observed == (1, 1)
    assert result.identified_set.lower == 0.0
    assert result.identified_set.upper == 1.0


def test_prepared_ovb_profile_uses_exact_retained_result():
    rng = np.random.default_rng(42)
    x = rng.normal(size=200)
    d = (rng.random(200) < 0.5 + 0.2 * np.tanh(x)).astype(float)
    y = 2 * d + 0.5 * x + rng.normal(size=200)
    study = ant.prepare(
        {"x": x, "d": d, "y": y},
        graph=[("x", "d"), ("x", "y"), ("d", "y")],
        query=ant.AverageEffect("d", "y"),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
    )
    outcome = ant.estimate(study)
    retained = retained_omitted_variable_bias_profile(
        outcome,
        treatment_grid=[0.0, 0.15],
        outcome_grid=[0.0, 0.20],
        benchmark_groups={"baseline": ["x"]},
    )
    direct = omitted_variable_bias_profile(
        {"x": x, "d": d, "y": y},
        treatment="d",
        outcome="y",
        covariates=["x"],
        treatment_grid=[0.0, 0.15],
        outcome_grid=[0.0, 0.20],
        benchmark_groups={"baseline": ["x"]},
    )
    assert retained.program
    assert retained.original_executions == 0
    assert retained.benchmarks == direct.benchmarks
    assert retained.contour == direct.contour


def test_retained_ovb_refuses_weighted_fit_with_same_point_estimate():
    x = np.tile([-1.0, -1.0, 1.0, 1.0], 10).repeat(2)
    d = np.tile([0.0, 1.0, 0.0, 1.0], 10).repeat(2)
    y = 2.0 * d + 0.5 * x + np.tile([-1.0, 1.0], 40)
    outcome = ant.analyze(
        {"x": x, "d": d, "y": y, "w": 2.0 + x},
        graph=[("x", "d"), ("x", "y"), ("d", "y")],
        query=ant.AverageEffect("d", "y"),
        estimator=LinearAdjustment(weights="w"),
        inference=ant.Frequentist(bootstrap=0),
        refute="none",
    )
    estimate = require_success(outcome).estimate
    assert estimate.ate == pytest.approx(2.0)
    assert estimate.sampling_weights is not None
    with pytest.raises(CausalUnsupportedError, match="requires an unweighted"):
        retained_omitted_variable_bias_profile(
            outcome,
            treatment_grid=[0.0, 0.15],
            outcome_grid=[0.0, 0.20],
        )
