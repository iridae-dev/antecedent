"""Time the complete outcome and evidence for shared-law utility draws."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution
from antecedent import decision_reliability as dr
from antecedent.outcomes import require_success

execution = Execution(seed=19, threads=1)


def signature(value):
    if isinstance(value, dr.DecisionReliability):
        return bytes(value.export())
    return value.raw


for size in (400, 10_000):
    rng = np.random.default_rng(42)
    draws = dr.DecisionDraws.from_arrays(
        {
            name: rng.normal(loc=mean, size=size)
            for name, mean in zip("ABC", (2.5, 2.0, 1.5), strict=True)
        },
        stream=dr.StreamId(
            run_seed=1, purpose="selection", replicate=0, label="states"
        ),
        source="known_law",
        coupling="shared_simulation",
        within_stream="independent",
    )
    for operation in (dr.rank, dr.assess, dr.derive_uncertainty):
        request = (
            dr.RankingRequest()
            if operation is dr.rank
            else dr.ReliabilityRequest(ranking=dr.RankingRequest())
        )
        setup = []
        for _ in range(7):
            start = perf_counter_ns()
            study = dr.prepare(operation, draws, request, execution=execution)
            setup.append((perf_counter_ns() - start) / 1000)
        expected = signature(
            require_success(operation(draws, request, execution=execution))
        )
        samples = [[], []]
        for i in range(15):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter_ns()
                answer = require_success(
                    study.run() if j else operation(draws, request, execution=execution)
                )
                samples[j].append((perf_counter_ns() - start) / 1000)
                assert signature(answer) == expected
                del answer
        a, b = map(median, samples)
        print(
            f"| {operation.__name__} | {size} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |",
            flush=True,
        )
