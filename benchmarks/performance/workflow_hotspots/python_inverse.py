"""Finite-action inverse planning. Include python/tests on PYTHONPATH."""

import hashlib
import json
import sys
from statistics import median
from time import perf_counter_ns

from antecedent import Execution, inverse
from test_inverse_outcome import _actions, _forward


def signature(report):
    # JSON round trips finite binary64 values including negative zero.
    return json.dumps(report._payload, sort_keys=True, allow_nan=False).encode()


for size in (5, 100, 1000):
    grid = [2.0 * i / (size - 1) for i in range(size)]
    forward = _forward(grid=grid)
    options = {
        "actions": _actions(grid),
        "query": inverse.TargetMean(3.0),
        "execution": Execution(seed=4, threads=1),
    }
    reference = inverse.inverse_outcome(forward, **options)
    expected = signature(reference)
    assert reference.verify()
    if "--signatures" in sys.argv:
        print(size, hashlib.sha256(expected).hexdigest())
        continue
    setup = []
    for _ in range(9):
        start = perf_counter_ns()
        study = inverse.prepare(forward, **options)
        setup.append((perf_counter_ns() - start) / 1000)
        del study
    study = inverse.prepare(forward, **options)
    samples = [[], []]
    for i in range(24):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            report = study.run() if j else inverse.inverse_outcome(forward, **options)
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert signature(report) == expected
            assert report.verify()
            del report
    a, b = map(median, samples)
    print(f"| {size} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")
