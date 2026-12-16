"""Model studies bind the native inputs once and fit on every estimate."""

import struct

import antecedent as ant
import numpy as np
import pytest
from antecedent import model_operations as mo
from antecedent.outcomes import require_success

EDGES = [("x", "m"), ("m", "y"), ("x", "y")]
QUERIES = [
    mo.ArrowStrengths(),
    mo.PopulationContrast("x", "y", 0.5),
    mo.DoSampling("kde", "y", {"m": 1.5}, 200, bandwidth=0.3),
    mo.DoSampling("mcmc", "y", {"m": 1.5}, 200, burn_in=50, thin=2),
    mo.DoSampling("weighting", "y", {"m": 1.5}, 200),
    mo.FittedModelEvaluation(alpha=0.1, n_permutations=6),
    mo.InterventionalMean("y", {"x": 2.0}, 300),
    mo.SimultaneousCounterfactual("y", {"x": 1.0}, {"m": 0.5}),
    mo.NestedCounterfactualMean("y", {"x": 0.0}, {"x": 1.0}, ["m"]),
]


def table(seed):
    rng = np.random.default_rng(seed)
    x, u, v = rng.normal(size=(3, 800))
    m = 1.0 + 0.8 * x + 0.5 * u
    return {"x": x, "m": m, "y": 0.5 * m + 0.2 * x + 0.4 * v}


def bits(value):
    if isinstance(value, float):
        return struct.pack("!d", value)
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    if isinstance(value, (tuple, list)):
        return tuple(bits(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return tuple(
        (name, bits(field))
        for name in sorted(dir(value))
        if not name.startswith("_") and not callable(field := getattr(value, name))
    )


def signature(result):
    route = result.route
    return (
        result.kind,
        result.program_identity,
        result.program_route,
        None
        if route is None
        else (
            sorted(route.contract.items()),
            sorted(route.claim.items()),
            sorted(route.inspect().items()),
        ),
        bits(result.value),
    )


@pytest.mark.parametrize("query", QUERIES)
def test_retained_operation(query):
    data = table(11)
    policy = ant.Execution(seed=5, threads=1)
    plan = ant.prepare(data, graph=EDGES, query=query, execution=policy)
    data["x"][:] = 0
    for study, seed, execution in (
        (plan, 11, policy),
        (plan.rebind(data=table(23)), 23, policy),
        (
            plan.reconfigure(execution=ant.Execution(seed=17, threads=1)),
            11,
            ant.Execution(seed=17, threads=1),
        ),
        (plan, 11, policy),
    ):
        expected = mo.analyze_model_operation(
            table(seed), graph=EDGES, query=query, execution=execution, inapplicable={}
        )
        assert signature(require_success(study.estimate())) == signature(expected)


def test_repeated_estimation_skips_the_native_builder(monkeypatch):
    from antecedent import _native

    plan = ant.prepare(table(11), graph=EDGES, query=mo.ArrowStrengths())

    def unexpected(*args, **kwargs):
        pytest.fail("the model study was rebuilt during execution")

    monkeypatch.setattr(_native, "model_operation_arrow_strengths", unexpected)
    first = require_success(plan.estimate())
    second = require_success(plan.estimate())
    assert first.value is not second.value
    assert signature(first) == signature(second)
