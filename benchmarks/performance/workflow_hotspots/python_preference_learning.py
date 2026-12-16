"""Measure fit, acceptance and explicit relearning with python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_preference_learning as fixture
from antecedent import decision_learning as dl
from antecedent.outcomes import require_success


def signature(value):
    report = json.dumps(value.to_dict(), sort_keys=True, allow_nan=False).encode()
    return report + (
        bytes(value.export()) if isinstance(value, dl.AcceptedPreferences) else b""
    )


def compare(label, operation, *args):
    def fresh():
        return require_success(operation(*args))

    expected = signature(fresh())
    print(label, hashlib.sha256(expected).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(dl, "prepare"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = dl.prepare(operation, *args)
            preparation.append((perf_counter_ns() - start) / 1000)
        print("prepare", median(preparation))
        calls.append(lambda: require_success(program.run()))
        times.append([])
    for i in range(31):
        for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
            start = perf_counter_ns()
            value = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert signature(value) == expected
            del value
    print("execution", *map(median, times))


records = dl.Records((fixture.AT_MOST_ONE,), "target", fixture.POOLED)
for label, learner, model, data in (
    ("Range", dl.CompatibleSet(), fixture.MODEL, records),
    (
        "Choice",
        dl.ChoiceModel(draws=500, seed=7),
        fixture.TWO,
        fixture._noisy_records(),
    ),
):
    accepted = learner.accept(model, data)
    compare(label + "Learn", learner.learn, model, data)
    compare(label + "Accept", learner.accept, model, data)
    compare(label + "Relearn", accepted.relearn, data)
