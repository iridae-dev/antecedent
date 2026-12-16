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
        result.claim,
        result.contract,
        result.adjacency,
        np.asarray(result.weights).tobytes(),
        np.asarray(result.edge_marginals).tobytes(),
    )


for width, method in [
    (3, discovery.ExactDagPosterior()),
    (3, discovery.ExactPagPosterior()),
    (7, discovery.ExactDagPosterior()),
    (3, discovery.DbnPosterior(max_lag=1)),
]:
    data = {
        str(i): x
        for i, x in enumerate(np.random.default_rng(42).normal(size=(width, 400)))
    }
    setup = []
    for _ in range(11):
        start = perf_counter_ns()
        study = discovery.prepare(data, method=method, execution=execution)
        setup.append((perf_counter_ns() - start) / 1000)
    expected = signature(method.run(data, execution=execution))
    samples = [[], []]
    for i in range(31):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            result = study.run() if j else method.run(data, execution=execution)
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert signature(result) == expected
            del result
    a, b = map(median, samples)
    print(
        f"| {type(method).__name__}-{width} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
    )
