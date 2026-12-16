"""Fresh and retained bootstrap stability, including binding-level policy checks."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution, discovery

execution = Execution(seed=73, threads=1)


def signature(table):
    return (
        table.inspect(),
        table.reference_frequency.hex(),
        table.replicates_failed,
        [(edge.source, edge.target, edge.frequency.hex()) for edge in table.edges],
        [(s.count, s.frequency.hex()) for s in table.structures],
    )


for n in (400, 10_000):
    rng = np.random.default_rng(42)
    x, y, z = rng.normal(size=(3, n))
    data = {"x": x, "y": y + x + np.roll(x, 1), "z": z}
    for base in (discovery.PC(fdr=False), discovery.PCMCI(max_lag=1)):
        method = discovery.BootstrapStability(base, replicates=20)
        setup = []
        for _ in range(11):
            start = perf_counter_ns()
            plan = discovery.prepare(data, method=method, execution=execution)
            setup.append((perf_counter_ns() - start) / 1000)
        expected = signature(method.run(data, execution=execution))
        samples = [[], []]
        for i in range(21):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                result = plan.run() if j else method.run(data, execution=execution)
                samples[j].append((perf_counter_ns() - start) / 1000)
                assert signature(result) == expected
                del result
        a, b = map(median, samples)
        print(
            f"| {base.kind} | {n} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
        )
