"""Compare fresh calls to explicit preparation and execution.

Put python/tests on PYTHONPATH. Use --baseline on builds without prepared calls.
"""

import sys
from functools import partial
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

from antecedent.transport import sensitivity
from test_prepared_requests import cases, signature
from test_transported_decision import effect, point


def compare(name, fresh, prepare):
    def explicit():
        return prepare().run()

    expected = signature(fresh())
    times = [[], []]
    previous = "--baseline" in sys.argv
    for i in range(151):
        for slot in (1,) if previous else ((1, 0) if i % 2 else (0, 1)):
            op = (explicit, fresh)[slot]
            start = perf_counter_ns()
            value = op()
            times[slot].append(perf_counter_ns() - start)
            assert signature(value) == expected
    print(
        name,
        sha256(expected).hexdigest(),
        *(round(median(t) / 1000, 2) if t else "-" for t in times),
        flush=True,
    )


if __name__ == "__main__":
    for case in cases():
        if case.name in {"vector", "vector-6000", "constancy"}:
            compare(case.name, case.fresh, case.prepare)
    response = point(2.0)
    for count in (3, 101):
        options = {
            "family": "additive_shift",
            "bound": 0.5,
            "grid_points": count,
            "reference": effect("clinic_b", "keep"),
            "reference_value": 2.2,
            "route": "cohort_decision",
        }
        compare(
            f"range-{count}",
            partial(sensitivity.transport_sensitivity, response, **options),
            lambda options=options: sensitivity.prepare(response, **options),
        )
