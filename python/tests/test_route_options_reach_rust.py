"""Options the Rust study honours reach it on every route that supports them.

A query field or ``estimator_config`` key that one prepare route forwards and
another drops (or refuses although Rust would honour it) is a capability the
Python API does not reach. Each test changes one option and checks that the
executed study changed accordingly.
"""

from __future__ import annotations

from typing import Any

import antecedent as ant
import numpy as np
import pytest
from antecedent.discovery import DbnPosterior, ExactDagPosterior
from antecedent.outcomes import require_success


def _series(n: int = 600, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.9 * x[i - 1] + 0.3 * rng.normal()
    return {"x": x, "y": y}


def _continuous(n: int = 900, seed: int = 4) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = z + rng.normal(size=n)
    y = 1.5 * t + np.sin(t) + z + rng.normal(size=n)
    return {"z": z, "t": t, "y": y}


def _curve(result: Any) -> list[float]:
    return [float(v) for v in np.asarray(result.response.values).flatten()]


@pytest.mark.parametrize(
    ("query_type", "options"),
    [
        (ant.PulseEffect, {"graph": [("x", 1, "y", 0)]}),
        (ant.SustainedEffect, {"graph": [("x", 1, "y", 0)]}),
        (ant.PulseEffect, {"graph": [("x", 1, "y", 0)], "inference": ant.Bayesian(n_draws=200)}),
        (
            ant.PulseEffect,
            {"discovery": DbnPosterior(max_lag=1), "inference": ant.Bayesian(n_draws=200)},
        ),
    ],
    ids=["pulse", "sustained", "pulse-bayesian", "pulse-dbn-posterior"],
)
def test_temporal_control_level_sets_the_contrast(query_type: Any, options: dict) -> None:
    """A linear lagged effect scales with ``active_level - control_level``."""
    data = _series()
    if "discovery" in options:
        # Discovery executes explicitly; preparation consumes its reviewed posterior.
        options = {
            **options,
            "discovery": options["discovery"].run(data, execution=ant.Execution(seed=3)),
        }

    def effect(control: float) -> float:
        query = query_type("x", "y", treatment_lag=1, control_level=control, active_level=1.0)
        return float(
            require_success(
                ant.analyze(
                    data, query=query, refute=False, execution=ant.Execution(seed=3), **options
                )
            ).ate
        )

    full, half = effect(0.0), effect(0.5)
    assert full == pytest.approx(0.9, abs=0.1)
    assert half == pytest.approx(full / 2, rel=0.05)


def test_response_nuisance_options_reach_the_static_curve() -> None:
    data = _continuous()
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.ResponseCurve("t", "y", grid=[-1.0, 0.0, 1.0])
    base = require_success(ant.analyze(data, graph=graph, query=query, refute=False))
    default_folds = require_success(
        ant.analyze(data, graph=graph, query=query, refute=False, estimator_config={"folds": 5})
    )
    other = require_success(
        ant.analyze(
            data,
            graph=graph,
            query=query,
            refute=False,
            estimator_config={"folds": 3, "nuisance_basis": 8},
        )
    )
    assert _curve(default_folds) == _curve(base)
    assert _curve(other) != _curve(base)


def test_curve_refuter_takes_its_own_replicate_count() -> None:
    data = _continuous()
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.ResponseCurve("t", "y", grid=[-1.0, 0.0, 1.0])

    def placebo(**options: Any) -> Any:
        result = require_success(
            ant.analyze(
                data,
                graph=graph,
                query=query,
                inference=ant.Frequentist(bootstrap=0),
                **options,
            )
        )
        return next(c for c in result.validation.checks if c.id == "curve.placebo_treatment")

    assert placebo().replicates == 24
    assert placebo(curve_refutation_replicates=12).replicates == 12


def test_response_options_reach_a_class_envelope_and_a_graph_posterior() -> None:
    data = _continuous()
    query = ant.ResponseCurve("t", "y", grid=[-1.0, 0.0, 1.0])
    cpdag = ant.Cpdag.from_directed_undirected(
        ["z", "t", "y"], [("z", "y"), ("t", "y")], [("z", "t")]
    )
    for route in (
        {"graph": cpdag},
        {"discovery": ExactDagPosterior().run(data, execution=ant.Execution(seed=1))},
    ):
        base = require_success(ant.analyze(data, query=query, refute=False, **route))
        other = require_success(
            ant.analyze(data, query=query, refute=False, estimator_config={"folds": 3}, **route)
        )
        assert _curve(other) != _curve(base), route
        with pytest.raises(ValueError, match="unknown response estimator_config keys"):
            require_success(
                ant.analyze(data, query=query, refute=False, estimator_config={"nope": 1}, **route)
            )


def test_derivatives_take_the_nuisance_options() -> None:
    data = _continuous()
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageDerivative("t", "y")
    base = require_success(ant.analyze(data, graph=graph, query=query, refute=False))
    other = require_success(
        ant.analyze(data, graph=graph, query=query, refute=False, estimator_config={"folds": 3})
    )
    assert float(other.estimate) != float(base.estimate)
    with pytest.raises(ValueError, match="prepared derivatives accept only"):
        require_success(
            ant.analyze(
                data,
                graph=graph,
                query=query,
                refute=False,
                estimator_config={"export_row_diagnostics": True},
            )
        )


def test_derivative_stability_takes_its_own_replicate_count() -> None:
    data = _continuous(n=400)
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageDerivative("t", "y")

    def stability(**options: Any) -> Any:
        result = require_success(
            ant.analyze(data, graph=graph, query=query, refute="full", **options)
        )
        return next(c for c in result.validation.checks if c.id == "derivative.bootstrap_stability")

    default = stability()
    assert default.replicates == 49
    again = stability(stability_replicates=49)
    assert again.replicates == 49 and again.statistic == default.statistic
    assert stability(stability_replicates=7).replicates == 7
    with pytest.raises(Exception, match="stability_replicates"):
        stability(stability_replicates=1)


def test_interference_rerandomization_takes_its_own_replicate_count() -> None:
    from antecedent import interference

    # A four-unit ring under Bernoulli(1/2): the exposure law is exact, so the unbiasedness
    # check computes its mean and draws nothing, whatever the count.
    data = {"y": np.array([1.0, 3.0, 2.0, 4.0])}
    query = interference.InterferenceQuery(
        interference.BernoulliAssignment(0.5),
        interference.NeighborCount(),
        interference.ExposureContrast(
            "y", interference.ExposureLevel(1.0, 0.0), interference.ExposureLevel(0.0, 2.0)
        ),
        network=[(0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0), (0, 3)],
        realized_assignment=[False, True, False, True],
    )

    def unbiasedness(**options: Any) -> Any:
        result = require_success(ant.analyze(data, graph=[], query=query, refute="full", **options))
        return result.validation["interference.randomization_unbiasedness"]

    assert unbiasedness(rerandomization_replicates=7) == unbiasedness()
    with pytest.raises(Exception, match="rerandomization_replicates"):
        unbiasedness(rerandomization_replicates=1)


def test_intervention_response_identifier_reaches_the_plan() -> None:
    rng = np.random.default_rng(9)
    n = 600
    z = rng.normal(size=n)
    a = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-z))).astype(float)
    b = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-0.5 * z))).astype(float)
    y = a + b + 0.5 * z + 0.3 * rng.normal(size=n)
    data = {"z": z, "a": a, "b": b, "y": y}
    graph = [("z", "a"), ("z", "b"), ("z", "y"), ("a", "y"), ("b", "y")]
    query = ant.InterventionResponse(
        "y", intervention=[ant.intervention.Set("a", 1.0), ant.intervention.Set("b", 1.0)]
    )

    def run(identifier: str | None) -> Any:
        return require_success(
            ant.analyze(
                data,
                graph=graph,
                query=query,
                estimator="cell.aipw",
                identifier=identifier,
                refute=False,
            )
        )

    omitted, named = run(None), run("response.backdoor")
    # The named identifier is recorded in the compiled program; the strategy is the same.
    assert named.program_id != omitted.program_id
    assert named.answer == omitted.answer
    with pytest.raises((ValueError, ant.errors.CausalCompileError)) as refused:
        run("generalized.adjustment")
    assert isinstance(refused.value, ant.errors.StrategyIncompatible)
    assert refused.value.reason_code == "strategy_incompatible"
    assert "response.backdoor" in str(refused.value)
