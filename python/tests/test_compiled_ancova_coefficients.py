"""The compiled ANCOVA result publishes the per-covariate coefficients the direct call returns."""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent import interference
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.outcomes import require_success


def _data(n: int):
    assigned = [(i * 7 + i // 5) % 2 == 0 for i in range(n)]
    x1 = np.sin(0.17 * np.arange(n)) + 0.01 * np.arange(n)
    x2 = np.cos(0.11 * np.arange(n))
    outcome = (
        2.0
        + 1.3 * x1
        - 0.7 * x2
        + 0.4 * np.sin(0.29 * np.arange(n))
        + 1.4 * np.asarray(assigned, dtype=float)
    )
    design = ant.experiment.ExperimentDesign(
        interference.BernoulliAssignment(0.5),
        assigned,
        [f"unit-{i}" for i in range(n)],
        [f"row-{i}" for i in range(n)],
    )
    return {"outcome": outcome, "baseline_a": x1, "baseline_b": x2}, design


@pytest.mark.usefixtures("raw_native_diagnostics")
def test_compiled_ancova_publishes_the_direct_per_covariate_coefficients():
    data, design = _data(400)
    covariates = ("baseline_b", "baseline_a")
    with pytest.warns(AntecedentDeprecationWarning, match="estimate_ancova_effect"):
        direct = ant.experiment.estimate_ancova_effect(
            data, outcome="outcome", design=design, covariates=covariates
        )
    query = ant.experiment.RandomizedEffect("outcome", design, ancova_covariates=covariates)
    fit = require_success(ant.analyze(data, query=query, refute="none")).randomized_effect
    assert fit.adjustment_coefficients == direct.adjustment_coefficients
    assert tuple(name for name, _ in fit.adjustment_coefficients) == covariates


def test_a_compiled_result_without_covariates_has_no_adjustment_coefficients():
    data, design = _data(400)
    query = ant.experiment.RandomizedEffect("outcome", design)
    fit = require_success(ant.analyze(data, query=query, refute="none")).randomized_effect
    assert fit.adjustment_coefficients == ()
