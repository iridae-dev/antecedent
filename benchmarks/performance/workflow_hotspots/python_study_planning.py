"""Run with python/tests on PYTHONPATH to reuse the mixed-source fixture."""

from statistics import median
from time import perf_counter_ns

from antecedent import Execution
from antecedent.transport import advanced as transport
from test_study_planning import BASE, CANDIDATES, catalog, graph, query

for count in (1, 2, 3):
    inputs = {
        "graph": graph(),
        "query": query(),
        "catalog": catalog(BASE),
        "candidates": CANDIDATES[:count],
        "execution": Execution(seed=2, threads=1),
    }
    setup = []
    for _ in range(11):
        start = perf_counter_ns()
        study = transport.prepare(transport.plan_studies, **inputs)
        setup.append((perf_counter_ns() - start) / 1000)
    expected = bytes(transport.plan_studies(**inputs).export())
    samples = [[], []]
    for i in range(30):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            answer = study.run() if j else transport.plan_studies(**inputs)
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert bytes(answer.export()) == expected
            del answer
    a, b = map(median, samples)
    print(f"| {count} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")
