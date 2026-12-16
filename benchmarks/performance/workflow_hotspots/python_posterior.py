"""Measure checked posterior searches independently of graph consumers."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution, discovery

execution = Execution(seed=73, threads=1)


def signature(result):
    if isinstance(result, discovery.ExactDagMarginals):
        return result.log_evidence.hex(), np.asarray(
            result.edge_marginal_matrix()
        ).tobytes()
    return (
        result.algorithm
        if result.algorithm.startswith("pooled_imputations")
        else (result.claim, result.contract),
        result.adjacency,
        np.asarray(result.weights).tobytes(),
        np.asarray(result.edge_marginals).tobytes(),
    )


def measure(width, method, count):
    tables = [
        {
            str(i): x
            for i, x in enumerate(np.random.default_rng(seed).normal(size=(width, 400)))
        }
        for seed in range(42, 42 + count)
    ]
    inputs = {"data": tables[0]} if count == 1 else {"imputations": tables}

    setup = []
    for _ in range(11):
        start = perf_counter_ns()
        study = discovery.prepare(method=method, execution=execution, **inputs)
        setup.append((perf_counter_ns() - start) / 1000)
    expected = signature(method.run(execution=execution, **inputs))
    samples = [[], []]
    for i in range(31):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            result = study.run() if j else method.run(execution=execution, **inputs)
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert signature(result) == expected
            del result
    a, b = map(median, samples)
    print(
        f"| {count} | {type(method).__name__}-{width} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
    )


for width, method in [
    (3, discovery.ExactDagPosterior()),
    (3, discovery.ExactPagPosterior()),
    (7, discovery.ExactDagPosterior()),
    (3, discovery.DbnPosterior(max_lag=1)),
]:
    measure(width, method, 1)

for width, method in [
    (3, discovery.ExactDagPosterior()),
    (7, discovery.ExactDagPosterior()),
    (3, discovery.DbnPosterior(max_lag=1)),
    (2, discovery.OrderMcmc()),
]:
    measure(width, method, 3)
