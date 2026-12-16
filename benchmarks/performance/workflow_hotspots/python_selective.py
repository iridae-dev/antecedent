"""Use python/tests on PYTHONPATH. Check both work reports and raw outcomes."""

import hashlib
import json
import sys
from dataclasses import fields, is_dataclass, replace
from statistics import median
from time import perf_counter_ns

from antecedent import Execution
from antecedent import selective_discovery as sd
from test_per_population_discovery import CONTRACT, chain, collider
from test_selective_discovery import contract, sample, series, temporal

policy = Execution(threads=1)


def signature(adapter, report, grouped):
    outcomes = (
        [adapter.outcome(k) for k in ("north", "south")]
        if grouped
        else [adapter.outcome]
    )

    def encode(value):
        if is_dataclass(value):
            return {f.name: getattr(value, f.name) for f in fields(value)}
        return dict(value)

    return json.dumps([report, *outcomes], sort_keys=True, default=encode).encode()


def measure(label, kind, request, data, change=False):
    grouped = kind == "population"

    def driver():
        return sd.PerPopulationDiscovery() if grouped else sd.SelectiveDiscovery(kind)

    direct = driver()
    operation = direct.compiled_run if grouped else direct.run
    requests = [request, replace(request, alpha=0.005)] if change else [request]
    if "--signatures" in sys.argv:
        for declaration in requests + [request]:
            report = operation(declaration, data, execution=policy)
            print(label, hashlib.sha256(signature(direct, report, grouped)).hexdigest())
        return
    bound = driver()
    plans = []
    setup = []
    for i in range(10):
        start = perf_counter_ns()
        plan = bound.prepare(requests[i % len(requests)], data, execution=policy)
        setup.append((perf_counter_ns() - start) / 1000)
        if i < len(requests):
            plans.append(plan)
    pairs = [[], []]
    for i in range(21):
        # Balance both execution order and alpha independently.
        order = (i // 2) % 2
        k = i % len(requests)
        results = []
        for j in (order, 1 - order):
            start = perf_counter_ns()
            report = (
                plans[k].run() if j else operation(requests[k], data, execution=policy)
            )
            elapsed = (perf_counter_ns() - start) / 1000
            if i:
                pairs[j].append(elapsed)
            results.append(signature(bound if j else direct, report, grouped))
            del report
        assert results[0] == results[1]
    a, b = map(median, pairs)
    print(f"| {label} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")


measure("PC repeated", "static", contract(), sample(10000, 11))
measure(
    "FCI varying alpha", "static", contract(algorithm="fci"), sample(10000, 11), True
)
measure("PCMCI varying alpha", "temporal", temporal(), series(2000, 21), True)
measure(
    "Two populations", "population", CONTRACT, {"north": chain(1), "south": collider(2)}
)
