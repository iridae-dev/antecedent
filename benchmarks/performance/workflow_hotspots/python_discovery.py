"""Measure fresh and prepared Python searches on identical columns, with diagnostics."""
import sys
from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Discover, Execution, discovery, prepare

execution = Execution(seed=73, threads=1)
for n in (1000, 10000):
    z, t, y = np.random.default_rng(3).uniform(-1, 1, (3, n))
    t += 0.8 * z
    y += 1.5 * t + 0.6 * z
    table = {"z": z, "t": t, "y": y}
    for config in (discovery.PC, discovery.FCI, discovery.GES, discovery.PCMCI):
        method = config(fdr=False) if config != discovery.GES else config()
        root = "--root" in sys.argv
        setup_times = []
        for _ in range(11):
            start = perf_counter_ns()
            study = (
                prepare(Discover(table, method=method), execution=execution)
                if root
                else discovery.prepare(table, method=method, execution=execution)
            )
            setup_times.append((perf_counter_ns() - start) / 1000)
        setup = median(setup_times)
        baseline = method.run(table, execution=execution)
        assert study.run().contract == baseline.contract
        samples = [[], []]
        for i in range(31):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                result = study.run() if j else method.run(table, execution=execution)
                samples[j].append((perf_counter_ns() - start) / 1000)
                assert result.claim == baseline.claim
                del result
        a, b = map(median, samples)
        print(f"| {config.__name__}-{n} | {setup:.1f} | {a:.1f} | {b:.1f} | {a/b:.2f}× |")
