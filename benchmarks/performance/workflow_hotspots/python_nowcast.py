"""Fresh and retained nowcast, forecast draw and reconciliation timings."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution
from antecedent import nowcast as nc
from antecedent.law_plan import LawPlan, NowcastNode, ReconcileNode

policy = Execution(seed=73, threads=1)


def compare(label, prepare, fresh, retained, signature):
    setup = []
    for _ in range(11):
        start = perf_counter_ns()
        study = prepare()
        setup.append((perf_counter_ns() - start) / 1000)
    expected = signature(fresh())
    assert signature(retained(study)) == expected
    samples = [[], []]
    for i in range(31):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            output = retained(study) if j else fresh()
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert signature(output) == expected
            del output
    a, b = map(median, samples)
    print(f"| {label} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")


def benchmark(periods, draws):
    names = ["total", "a", "b"]
    eye = np.eye(3)
    declaration = nc.NowcastDeclaration(
        model=nc.StateSpace(
            transition=eye,
            disturbance_loading=eye,
            state_cov=eye,
            initial_mean=[0.0] * 3,
            initial_cov=eye,
        ),
        clock=periods,
        latent=[nc.LatentSeries.selecting(name, 3, i) for i, name in enumerate(names)],
        observed=[
            nc.ObservedSeries(
                "obs" + name,
                name,
                "end_of_window",
                values=[value] * periods,
                variance=1.0,
            )
            for name, value in zip(names, [6.0, 1.0, 3.0], strict=True)
        ],
        targets=[nc.WeightedTarget(name, [(name, 0, 1.0)]) for name in names],
        scope=nc.Scope("population", "regime", "units"),
    )
    plan = nc.ReconciliationPlan(
        bottom=["a", "b"],
        aggregates=[nc.StructureRow.sum_of("total", ["a", "b"])],
        covariance=nc.ErrorCovariance.identity(),
        draws=draws,
        seed=73,
    )
    compare(
        f"filter-{periods}",
        lambda: nc.prepare(declaration, execution=policy),
        lambda: nc.nowcast(declaration, execution=policy),
        lambda study: study.run(),
        lambda r: bytes(r.export()),
    )
    graph = LawPlan(
        [NowcastNode("forecast", declaration), ReconcileNode("coherent", "forecast", plan)],
        output="coherent",
    )
    compare(
        f"graph-{periods}-{draws}",
        lambda: graph.prepare(execution=policy),
        lambda: graph.run(execution=policy),
        lambda study: study.run(),
        lambda r: bytes(r.export()),
    )
    result = nc.nowcast(declaration, execution=policy)

    def prepare():
        return result.prepare(execution=policy)

    compare(
        f"draw-{periods}-{draws}",
        prepare,
        lambda: result.draws(draws, seed=73, execution=policy),
        lambda f: f.draws(draws, seed=73),
        lambda x: x.tobytes(),
    )
    compare(
        f"reconcile-{periods}-{draws}",
        prepare,
        lambda: result.reconcile(plan, execution=policy),
        lambda f: f.reconcile(plan),
        lambda r: (
            r.law_identity,
            r.source_law_identity,
            r.draws.tobytes(),
            r.max_violation.hex(),
        ),
    )


for shape in [(1, 1000), (1, 10000), (100, 10000)]:
    benchmark(*shape)
