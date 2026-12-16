"""Measure standalone inverse questions with the optimized package and python/tests on PYTHONPATH."""

from statistics import median
from time import perf_counter_ns

import test_inverse_sources as sources
from test_inverse_query import _law, _query, iq, require_success


def compare(name, fresh, prepare, signature):
    expected = signature(require_success(fresh()))
    setup = []
    for _ in range(9):
        start = perf_counter_ns()
        plan = prepare()
        setup.append((perf_counter_ns() - start) / 1000)
    calls = (fresh, plan.run)
    times = ([], [])
    for i in range(51):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            outcome = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert signature(require_success(outcome)) == expected
            del outcome
    a, b = map(median, times)
    print(f"| {name} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")


def supplied(n):
    law = _law()
    query = _query(iq.target_quantile(0.5, 1.0))
    scenarios = [iq.Scenario.evaluated(str(i), law, 1 / n) for i in range(n)]
    compare(
        f"Supplied law, {n} scenarios",
        lambda: query.evaluate(law, scenarios=scenarios),
        lambda: query.prepare(law, scenarios=scenarios),
        lambda result: bytes(result.export()),
    )


def baseline(n):
    points = [iq.EnumeratedPoint(str(i), i / n) for i in range(n)]
    compare(
        f"Mean baseline, {n} points",
        lambda: iq.finite_enumeration_baseline(points, 0.5),
        lambda: iq.prepare_baseline(points, 0.5),
        lambda result: tuple(result.items()),
    )


for count in (1, 8):
    supplied(count)
for count in (10, 1000):
    baseline(count)
source = require_success(
    sources.src.derive_composed_source(
        sources.compose(sources.gaussian_chain()), sources.gaussian_actions()
    )
)
request = sources.query(("0", "1", "2"), [iq.target_mean(5.0)])
compare(
    "Composed source",
    lambda: source.evaluate(request),
    lambda: source.prepare(request),
    lambda result: (
        result.origin,
        tuple(v.value.hex() for a in result.actions for v in a.point_values),
        result.selected,
    ),
)
law = sources.observed_law()
outcome = sources.observed("y", "outcome")
scenarios = [sources.x_is_one()]
compare(
    "Observational",
    lambda: sources.src.observational_scenarios(law, outcome, scenarios, threshold=1.0),
    lambda: sources.src.prepare(law, outcome, scenarios, threshold=1.0),
    lambda result: result._handle.summary_json(),
)
