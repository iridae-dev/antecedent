"""Measure reconciliation through NumPy delivery and through full report access.

Use the same optimized binding and thread limits as the comparative suite.
The fixed stream, new seeds and disabled cache run in separate groups.
"""

from dataclasses import replace
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import CachePolicy, Execution
from antecedent import nowcast as nc


def fixture():
    eye = np.eye(3)
    names = ["total", "a", "b"]
    declaration = nc.NowcastDeclaration(
        model=nc.StateSpace(
            transition=eye,
            disturbance_loading=eye,
            state_cov=eye,
            initial_mean=[0.0] * 3,
            initial_cov=eye,
        ),
        clock=1,
        latent=[nc.LatentSeries.selecting(name, 3, i) for i, name in enumerate(names)],
        observed=[
            nc.ObservedSeries("obs" + name, name, "end_of_window", values=[value], variance=1.0)
            for name, value in zip(names, [6.0, 1.0, 3.0], strict=True)
        ],
        targets=[nc.WeightedTarget(name, [(name, 0, 1.0)]) for name in names],
        scope=nc.Scope("population", "regime", "units"),
    )
    return nc.nowcast(declaration, execution=Execution(threads=1))


def measure(result, n, mode):
    policy = CachePolicy.disabled() if mode == "disabled" else CachePolicy.bounded(4_000_000)
    forecast = result.prepare(execution=Execution(threads=1, cache=policy))
    plan = nc.ReconciliationPlan(["a", "b"], [nc.StructureRow.sum_of("total", ["a", "b"])], draws=n)
    elapsed = []
    digest = sha256()
    for i in range(-3, 101):
        request = replace(plan, seed=9766501 + (i if mode == "changing" else 0))
        start = perf_counter_ns()
        output = forecast.reconcile(request)
        draws = output.draws
        delivered = perf_counter_ns()
        report = (output.content_digest, output.law_identity, output.max_violation.hex())
        finish = perf_counter_ns()
        if i >= 0:
            elapsed.append(((delivered - start) / 1000, (finish - start) / 1000))
            digest.update(draws.tobytes())
            digest.update(repr(report).encode())
        del output, draws
    array, full = (median(column) for column in zip(*elapsed, strict=True))
    print(n, mode, f"{array:.2f}", f"{full:.2f}", digest.hexdigest())
    return digest.digest()


if __name__ == "__main__":
    source = fixture()
    for size in (1000, 10000):
        fixed = measure(source, size, "fixed")
        disabled = measure(source, size, "disabled")
        assert fixed == disabled
        measure(source, size, "changing")
