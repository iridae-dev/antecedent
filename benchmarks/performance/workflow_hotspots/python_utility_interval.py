"""Time interval construction with python/tests and the optimized binding on PYTHONPATH."""

import json
from statistics import median
from time import perf_counter_ns

import test_decision_robust as fixtures
from antecedent import decision_robust as dr

args = (fixtures._contract(), "A", [(-2.75, 4.25)])


def fresh():
    return dr.IdentifiedUtility.from_inputs(*args)


expected = json.dumps(fresh()._wire(), sort_keys=True, allow_nan=False)
print(expected)
calls = [fresh]
if hasattr(dr, "PreparedUtilityInterval"):
    preparation = []
    for _ in range(31):
        start = perf_counter_ns()
        program = dr.IdentifiedUtility.prepare(*args)
        preparation.append((perf_counter_ns() - start) / 1000)
    print("prepare", median(preparation))
    calls.append(program.run)
times = [[] for _ in calls]
for i in range(101):
    for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
        start = perf_counter_ns()
        result = calls[j]()
        times[j].append((perf_counter_ns() - start) / 1000)
        assert json.dumps(result._wire(), sort_keys=True, allow_nan=False) == expected
        del result
print("execution", *map(median, times))
