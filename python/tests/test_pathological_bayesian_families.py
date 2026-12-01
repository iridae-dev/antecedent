"""Pathological-but-valid Bayesian families: each finds its known value or refuses with its code."""

from __future__ import annotations

import antecedent as ac
import numpy as np
import pytest
from antecedent.outcomes import require_success

BAYES = ac.Bayesian(backend="conjugate", n_draws=256, prior_scale=10.0)


def _run(data, graph, query):
    return require_success(
        ac.estimate(
            ac.prepare(
                data,
                query=query,
                graph=graph,
                inference=BAYES,
                refute="none",
                execution=ac.Execution(seed=3),
            )
        )
    )


def test_conditional_constant_modifier_recovers_the_slope():
    n = 120
    t = np.tile([0.0, 1.0], n // 2)
    w = np.ones(n)
    y = 1.0 + 2.0 * t + np.linspace(-0.1, 0.1, n)
    data = {"t": t, "w": w, "y": y}
    graph = [("t", "y"), ("w", "y")]
    # A constant modifier is collinear with the intercept column, but the effect is still the
    # slope 2 of y = 1 + 2 t (the modifier carries no heterogeneity): it must be found, not
    # silently replaced by a refusal or a different number.
    result = _run(data, graph, ac.ConditionalEffect("t", "y", "w"))
    assert result.estimate.estimator_id == "conditional.bayesian"
    assert result.ate == pytest.approx(2.0, abs=0.05)


def test_conditional_effect_over_missing_outcome_rows_uses_the_complete_cases():
    n = 160
    t = np.tile([0.0, 1.0], n // 2).astype(np.float64)
    w = np.linspace(-1.0, 1.0, n)
    y = 1.0 + 2.0 * t + 0.5 * t * w
    y = y.copy()
    y[::7] = np.nan
    data = {"t": t, "w": w, "y": y}
    # y = 1 + 2 t + 0.5 t w with w centred: the average effect is 2 on the complete cases.
    result = _run(data, [("t", "y"), ("w", "y")], ac.ConditionalEffect("t", "y", "w"))
    assert result.ate == pytest.approx(2.0, abs=0.05)


def _constant_mediator():
    n = 200
    t = np.tile([0.0, 1.0], n // 2)
    m = np.ones(n)
    y = 0.2 * np.r_[0, t[:-1]] + np.linspace(-0.05, 0.05, n)
    data = {"t": t, "m": m, "y": y}
    graph = [("t", 1, "m", 0), ("t", 1, "y", 0), ("m", 0, "y", 0)]
    # A constant mediator column is collinear with the intercept: the design is rank deficient.
    return data, graph, ac.TemporalMediationEffect("t", "m", "y"), "design_rank_deficient"


def _tiny_response_sample():
    t = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    y = 2.0 * t
    # Six complete rows are below the continuous-response floor of twenty rows.
    return {"t": t, "y": y}, [("t", "y")], ac.ResponseCurve("t", "y", grid=[0.0, 1.0]), None


def _short_sequential_series():
    n = 12
    t = np.linspace(0.0, 1.0, n)
    y = np.r_[0.0, 2.0 * t[:-1]]
    graph = [("t", 1, "y", 0), ("t", 2, "y", 0)]
    # Twelve points of a linear ramp make the two lagged treatments collinear.
    return (
        {"t": t, "y": y},
        graph,
        ac.SustainedEffect("t", "y", window=(-2, -1)),
        ("design_rank_deficient"),
    )


@pytest.mark.parametrize(
    "case",
    [_constant_mediator, _tiny_response_sample, _short_sequential_series],
    ids=["constant-mediator", "tiny-response-sample", "short-sequential-series"],
)
def test_degenerate_designs_are_refused_with_an_estimate_error(case):
    data, graph, query, reason_code = case()
    with pytest.raises(ac.errors.CausalEstimateError) as caught:
        _run(data, graph, query)
    if reason_code is not None:
        assert caught.value.reason_code == reason_code
