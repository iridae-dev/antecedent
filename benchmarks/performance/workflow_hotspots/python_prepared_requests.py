"""Run with python/tests on PYTHONPATH. --baseline needs only the earlier one-shot API."""

import hashlib
import sys
import time
from functools import partial
from statistics import median

from antecedent.transport import advanced
from test_prepared_nested_pilot import pilots
from test_prepared_requests import cases, signature


def benchmark(name, fresh, prepare, baseline=False):
    expected = signature(fresh())
    times = [[], [], []]
    if not baseline:
        for _ in range(11):
            start = time.perf_counter_ns()
            program = prepare()
            times[0].append(time.perf_counter_ns() - start)
    for i in range(31):
        for slot in [1] if baseline else ([1, 2] if i % 2 else [2, 1]):
            op = fresh if slot == 1 else program.run
            start = time.perf_counter_ns()
            value = op()
            times[slot].append(time.perf_counter_ns() - start)
            assert signature(value) == expected, name
    print(
        name,
        hashlib.sha256(expected).hexdigest(),
        *(round(median(t) / 1000, 2) if t else "-" for t in times),
        flush=True,
    )


if __name__ == "__main__":
    for case in cases():
        benchmark(case.name, case.fresh, case.prepare, "--baseline" in sys.argv)
    if "--baseline" not in sys.argv:
        for label, options in pilots():
            benchmark(
                "pilot-" + label,
                partial(advanced.binary_nested_markov_pilot, **options),
                partial(
                    advanced.prepare, advanced.binary_nested_markov_pilot, **options
                ),
            )
