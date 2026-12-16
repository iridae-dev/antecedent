"""Profile prepared stages and fingerprint results of the specialist DR/RD fixtures.

Run in the specialist environment with benchmarks/comparative on PYTHONPATH.
The comparison itself still uses specialist.py and the default scientific options.
"""

import json
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import antecedent as ant
import specialist
from antecedent.outcomes import require_success


def fingerprint(result):
    """Fingerprint exact floats (including signed zero) and complete execution evidence."""
    view = result.to_dict()
    for clock in ("wall_time_ns", "stage_timings"):
        view["performance"].pop(clock, None)
    # Python's finite float JSON representation round-trips the binary64 value.
    digest = sha256(json.dumps(view, sort_keys=True, allow_nan=False).encode())
    digest.update(result._execution.execution_record_json().encode())
    return digest.hexdigest()


def probe(factory, size, bootstrap=None):
    # Capture the regular fixture's arguments outside timing. Only the fixture
    # module is patched, never the numerical engine or scientific declarations.
    requests = []

    def capture(data, **options):
        requests.append((data, options))
        return ant.analyze(data, **options)

    class Capture:
        analyze = staticmethod(capture)

        def __getattr__(self, name):
            return getattr(ant, name)

    with (
        patch.object(specialist, "ant", Capture()),
        patch.object(specialist, "timed", lambda label, ours, *_: ours()),
    ):
        factory(size)
    ((data, options),) = requests
    if bootstrap is not None:
        options["inference"] = ant.Frequentist(bootstrap=bootstrap)
    times = []
    first = None
    for _ in range(14):
        begin = perf_counter_ns()
        study = ant.prepare(data, **options)
        bound = perf_counter_ns()
        result = require_success(ant.estimate(study))
        end = perf_counter_ns()
        times.append(((bound - begin) / 1e6, (end - bound) / 1e6))
        if first is None:
            first = fingerprint(result)
        del study, result
    repeated = require_success(ant.analyze(data, **options))
    if fingerprint(repeated) != first:
        raise ValueError("the fresh and explicitly prepared reports differ")
    prepare, estimate = (median(values) for values in zip(*times[2:], strict=True))
    print(factory.__name__, size, bootstrap, f"{prepare:.3f}", f"{estimate:.3f}", first)


if __name__ == "__main__":
    for periods in (2, 8, 16):
        probe(specialist.regime, periods)
    for n in (1000, 10000):
        probe(specialist.rd, n)
    # Isolate resampling cost without changing the published default case.
    for count in (0, 50, 100, 200):
        probe(specialist.rd, 10000, count)
