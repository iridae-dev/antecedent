"""With python/tests on PYTHONPATH, compare sensitivity bindings with --baseline."""

import hashlib
import json
import sys
from statistics import median
from timeit import timeit

from antecedent import design
from antecedent import sensitivity_decision as sd
from antecedent.outcomes import require_success
from test_sensitivity_decision import _artifact, _point


def measure(n, confounder):
    grid = [float(i) for i in range(n)]
    artifact = _artifact(
        grid,
        [_point("ua", list(reversed(grid))), _point("ub", grid)],
        [
            sd.SensitivityAction("A", sd.quantity("ua")),
            sd.SensitivityAction("B", sd.quantity("ub")),
        ],
    )
    contract = artifact.contract()
    prior = design.ConfounderPrior("analyst", "pilot", (1,) * n)

    def fresh():
        if confounder:
            return design.confounder_decision(artifact, prior)
        return require_success(sd.decide(contract, artifact))

    def bind():
        if confounder:
            return design.prepare(design.confounder_decision, artifact, prior)
        return sd.prepare(contract, artifact)

    def signature(result):
        data = (
            (
                result._wire(),
                result.outcome,
                result.prior_identity,
                result.artifact_identity,
                result.source_digests,
            )
            if confounder
            else result._body
        )
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()

    expected = signature(fresh())
    calls = [fresh]
    if "--baseline" not in sys.argv:
        prepared = bind()

        def run():
            return prepared.run() if confounder else require_success(prepared.run())

        assert all(signature(run()) == expected for _ in range(2))
        calls.extend([bind, run])
    samples = [[] for _ in calls]
    for batch in range(15):
        for i in range(len(calls)):
            index = (i + batch) % len(calls)
            samples[index].append(timeit(calls[index], number=5) * 1e6 / 5)
    print(
        f"{'value' if confounder else 'decision'}-{n}",
        expected,
        *(round(median(series), 1) for series in samples),
    )


for size in (3, 101):
    for value in (False, True):
        measure(size, value)
