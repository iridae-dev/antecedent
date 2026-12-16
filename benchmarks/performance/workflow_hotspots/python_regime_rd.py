"""Profile prepared stages and fingerprint results of the comparative estimator fixtures.

Run in the specialist environment with benchmarks/comparative on PYTHONPATH.
Output columns are fixture, size, bootstrap override, preparation, execution outside
the wrapper, reasoning slots, other wrapping (all ms), and result fingerprint.
The comparison itself uses the original runners and default scientific options.
"""

import json
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import antecedent as ant
import domains
import specialist
from antecedent import _from_raw, estimation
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
    measure(factory.__name__, size, data, options, bootstrap)


def measure(label, size, data, options, bootstrap=None):
    if bootstrap is not None:
        options["inference"] = ant.Frequentist(bootstrap=bootstrap)
    times = []
    first = None
    # Time the actual wrappers, leaving native execution and every check in place.
    elapsed = {}

    def timed(fn):
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            value = fn(*args, **kwargs)
            elapsed[fn.__name__] = perf_counter_ns() - start
            return value

        return measured

    with (
        patch.object(estimation, "_wrap_ate", timed(estimation._wrap_ate)),
        patch.object(_from_raw, "_execution_slots", timed(_from_raw._execution_slots)),
    ):
        for _ in range(14):
            elapsed.clear()
            begin = perf_counter_ns()
            study = ant.prepare(data, **options)
            bound = perf_counter_ns()
            result = require_success(ant.estimate(study))
            end = perf_counter_ns()
            wrap = elapsed["_wrap_ate"]
            slots = elapsed["_execution_slots"]
            times.append((bound - begin, end - bound - wrap, slots, wrap - slots))
            if first is None:
                first = fingerprint(result)
            del study, result
    repeated = require_success(ant.analyze(data, **options))
    if fingerprint(repeated) != first:
        raise ValueError("the fresh and explicitly prepared reports differ")
    stages = (f"{median(values) / 1e6:.3f}" for values in zip(*times[2:], strict=True))
    print(label, size, bootstrap, *stages, first)


if __name__ == "__main__":
    for periods in (2, 8, 16):
        probe(specialist.regime, periods)
    for n in (1000, 10000):
        probe(specialist.rd, n)
        probe(specialist.panel, n)
        probe(specialist.matching, n)
        adjustment = domains.effects(n, specialist.SEED, False)[0]
        measure("adjustment", n, adjustment.data, adjustment.kwargs)
    probe(specialist.matching, 100000)
    # Isolate resampling cost without changing the published default case.
    for count in (0, 50, 100, 200):
        probe(specialist.rd, 10000, count)
