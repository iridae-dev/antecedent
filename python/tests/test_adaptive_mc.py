"""Production contexts evaluate the requested Monte Carlo effort.

Python dual of the Rust `production_replicates` conformance tests: the
production context carries no early-stop budget, so the replicate and draw
counts users get are the counts the calibration gates certify.
"""

from __future__ import annotations

import math
import random

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success

from _scm import confounded_scm


def _mediation_scm(n: int = 500, seed: int = 11):
    rng = random.Random(seed)
    a = np.empty(n, dtype=np.float64)
    m = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        ai = 1.0 if rng.random() < 0.5 else 0.0
        mi = 0.8 * ai + rng.gauss(0.0, 0.5)
        a[i] = ai
        m[i] = mi
        y[i] = ai + 0.6 * mi + rng.gauss(0.0, 0.6)
    return {"a": a, "m": m, "y": y}, [("a", "m"), ("a", "y"), ("m", "y")]


def _assert_full(result, requested: int) -> None:
    assert result.performance.bootstrap_replicates_requested == requested
    assert result.performance.bootstrap_replicates_ok == requested
    assert not result.performance.early_stopped
    assert result.estimate.se_bootstrap is not None
    assert math.isfinite(result.estimate.se_bootstrap)


def _ate_case(estimator):
    data, edges = confounded_scm(n=500, seed=19)
    kwargs = {} if estimator is None else {"estimator": estimator}
    return data, edges, antecedent.AverageEffect(treatment="t", outcome="y"), kwargs


def _mediation_case(contrast):
    data, edges = _mediation_scm()
    query = antecedent.MediationEffect("a", "y", mediators=["m"], contrast=contrast)
    return data, edges, query, {}


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: _ate_case(None), id="ate-default"),
        pytest.param(lambda: _ate_case("propensity.weighting"), id="ate-propensity-weighting"),
        pytest.param(lambda: _ate_case("aipw"), id="ate-aipw"),
        pytest.param(lambda: _mediation_case("total"), id="mediation-total"),
        pytest.param(lambda: _mediation_case("mediated"), id="mediation-mediated"),
    ],
)
def test_static_queries_evaluate_requested_bootstrap(build):
    data, edges, query, kwargs = build()
    result = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=query,
            inference=antecedent.Frequentist(bootstrap=199),
            refute=False,
            execution=antecedent.Execution(seed=5),
            **kwargs,
        )
    )
    _assert_full(result, 199)


def test_bayesian_laplace_materializes_requested_draws():
    data, edges = confounded_scm(n=500, seed=19)
    max_draws = 256
    result = require_success(
        antecedent.analyze(
            data,
            graph=edges,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(backend="laplace", n_draws=max_draws),
            refute=False,
            execution=antecedent.Execution(seed=9),
        )
    )
    assert result.performance.n_draws == max_draws
    assert not result.performance.early_stopped
    assert result.posterior is not None
    assert math.isfinite(result.ate)
