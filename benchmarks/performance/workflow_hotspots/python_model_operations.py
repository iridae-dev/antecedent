"""Measure full preparation and repeated model estimates, always including fitting."""

from statistics import median
from time import perf_counter_ns

import antecedent as ant
import numpy as np
from antecedent import model_operations as mo
from antecedent.outcomes import require_success

execution = ant.Execution(seed=5, threads=1)
edges = [("x", "m"), ("m", "y"), ("x", "y")]


def signature(answer):
    if answer.kind == "arrow_strengths":
        values = [
            (s.strength.hex(), s.coefficient.hex(), s.variance_contribution.hex())
            for s in answer.arrow_strengths
        ]
    elif answer.kind == "population_do_contrast":
        values = answer.contrast.contrast.hex(), answer.contrast.stderr.hex()
    else:
        values = answer.mean.hex()
    return answer.program_identity, values


for n in (400, 4000):
    x, u, v = np.random.default_rng(11).normal(size=(3, n))
    m = 1.0 + 0.8 * x + 0.5 * u
    data = {"x": x, "m": m, "y": 0.5 * m + 0.2 * x + 0.4 * v}
    for query in (
        mo.ArrowStrengths(),
        mo.PopulationContrast("x", "y", 0.5),
        mo.InterventionalMean("y", {"x": 2.0}, 300),
    ):
        options = {"graph": edges, "query": query, "execution": execution}
        setup = []
        for _ in range(11):
            start = perf_counter_ns()
            study = ant.prepare(data, **options)
            setup.append((perf_counter_ns() - start) / 1000)
        expected = signature(require_success(ant.analyze(data, **options)))
        samples = [[], []]
        for i in range(21):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                answer = require_success(
                    study.estimate() if j else ant.analyze(data, **options)
                )
                samples[j].append((perf_counter_ns() - start) / 1000)
                assert signature(answer) == expected
                del answer
        a, b = map(median, samples)
        print(
            f"| {type(query).__name__} | {n} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |",
            flush=True,
        )
