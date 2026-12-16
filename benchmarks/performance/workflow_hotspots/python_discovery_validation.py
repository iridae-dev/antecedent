"""Fresh and retained temporal validation, including program identity."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution
from antecedent import discovery_validation as dv

execution = Execution(seed=73, threads=1)


def signature(report):
    if isinstance(report, float):
        return report.hex()
    if isinstance(report, dict):
        return {key: signature(value) for key, value in report.items()}
    if isinstance(report, (tuple, list)):
        return type(report)(map(signature, report))
    return report


for n in (400, 10_000):
    rng = np.random.default_rng(42)
    x, y, z = rng.normal(size=(3, n))
    data = {"x": x, "y": y + x + np.roll(x, 1), "z": z}
    for check, options in [
        ("alpha", {"alphas": [0.01, 0.05, 0.10]}),
        ("block_bootstrap", {"replicates": 20, "block_size": 20}),
        ("environment_holdout", {"n_discovery": 1}),
    ]:
        observations = (
            [data, {k: v[::-1].copy() for k, v in data.items()}]
            if check == "environment_holdout"
            else data
        )
        setup = []
        for _ in range(11):
            start = perf_counter_ns()
            plan = dv.prepare(observations, check, execution=execution, **options)
            setup.append((perf_counter_ns() - start) / 1000)
        expected = signature(
            dv.validate_discovery(observations, check, execution=execution, **options)
        )
        samples = [[], []]
        for i in range(21):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                result = (
                    plan.run()
                    if j
                    else dv.validate_discovery(
                        observations, check, execution=execution, **options
                    )
                )
                samples[j].append((perf_counter_ns() - start) / 1000)
                assert signature(result) == expected
                del result
        a, b = map(median, samples)
        print(
            f"| {check} | {n} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
        )
