"""Measure the study-bound EVSI lifecycle with python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_design_ranking_for_study as fixtures
from antecedent.design import study_ranking as sr


def signature(value):
    return (
        value.lowered_program_identity,
        bytes(value.result.export()),
        json.dumps(value.result.to_dict(), sort_keys=True, allow_nan=False),
    )


def compare(count):
    args = (fixtures._study_of(), fixtures._bet(), [fixtures._study(str(i)) for i in range(count)])
    options = {"signal": fixtures._signal(), "rng_seed": 77}

    def fresh():
        return sr.evaluate_for_study(*args, **options)

    expected = signature(fresh())
    print(count, hashlib.sha256(repr(expected).encode()).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(sr, "prepare"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = sr.prepare(*args, **options)
            preparation.append((perf_counter_ns() - start) / 1000)
        print("prepare", median(preparation))
        calls.append(program.run)
        times.append([])
    for i in range(31):
        for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
            start = perf_counter_ns()
            value = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert signature(value) == expected
            del value
    print("execution", *map(median, times))


for size in (1, 2, 8):
    compare(size)
