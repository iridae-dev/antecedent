"""Time cross-world fitting and exact law evaluation with python/tests on PYTHONPATH."""

from statistics import median
from time import perf_counter_ns

import test_counterfactual_id as identification
import test_cross_world as edges
from antecedent import cross_world


def compare(name, fresh, prepare):
    expected = fresh().artifact
    setup = []
    for _ in range(7):
        start = perf_counter_ns()
        plan = prepare()
        setup.append((perf_counter_ns() - start) / 1000)
    calls = (fresh, plan.run)
    times = ([], [])
    for i in range(21):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            effect = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert effect.artifact == expected
            del effect
    a, b = map(median, times)
    print(f"| {name} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")


def contrast(n, mechanism):
    graph = edges.mediation_dag()
    data = edges.linear_data(n) if mechanism == "linear_gaussian" else edges.non_separable_data(n)[0]
    query = edges.intervention([("x", "y")])
    compare(
        f"{mechanism}, {n} rows",
        lambda: cross_world.path_specific_effect(graph, data, query, mechanism=mechanism),
        lambda: cross_world.prepare(graph, data, query, mechanism=mechanism),
    )


def evaluate(**law):
    identified = identification.prepare()
    compare(
        next(iter(law)),
        lambda: identified.evaluate(**law),
        lambda: identified.prepare(**law),
    )


for size in (300, 10_000):
    for mode in ("linear_gaussian", "non_separable_basis"):
        contrast(size, mode)
evaluate(probabilities=identification.observational(identification.frontdoor_model(0.0)))
evaluate(counts=[30, 12, 7, 21, 9, 14, 25, 18])
