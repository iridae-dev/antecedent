"""Profile prepared stages and fingerprint results of the comparative estimator fixtures.

Run in the specialist environment with benchmarks/comparative on PYTHONPATH.
Output columns are fixture, size, bootstrap override, preparation, execution outside
the wrapper, reasoning slots, other wrapping (all ms), and result fingerprint.
With --records, time only native live and full record generation in ms, followed
by SHA-256 fingerprints of the result, live record and exported artifact.
With --bridge, compare JSON plus decoding against direct Python containers
for live and full records, in that order. Times are median milliseconds.
The comparison itself uses the original runners and default scientific options.
"""

import argparse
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


def fixture(factory, size):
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
    return data, options


def measure_records(label, size, data, options):
    result = require_success(ant.analyze(data, **options))
    record = result._execution.execution_record_json
    samples = {True: [], False: []}
    expected = {mode: record(slots_only=mode) for mode in samples}
    for i in range(24):
        for mode in (True, False) if i % 2 else (False, True):
            start = perf_counter_ns()
            text = record(slots_only=mode)
            elapsed = perf_counter_ns() - start
            if text != expected[mode]:
                raise ValueError(f"{label} changed its execution record")
            samples[mode].append(elapsed)
            del text
    print(
        label,
        size,
        *(f"{median(times) / 1e6:.4f}" for times in samples.values()),
        fingerprint(result),
        sha256(expected[True].encode()).hexdigest(),
        sha256(bytes(result.export())).hexdigest(),
    )


def measure_bridge(label, size, data, options):
    """Time both handoffs on one immutable execution with alternating order."""
    result = require_success(ant.analyze(data, **options))
    native = result._execution
    medians = []
    for mode in (True, False):
        samples = {False: [], True: []}
        expected = json.loads(native.execution_record_json(slots_only=mode))
        direct = native.execution_record(slots_only=mode)
        # Compare ordered scalar representations including signed zero and integer width.
        if json.dumps(direct, allow_nan=False) != json.dumps(expected, allow_nan=False):
            raise ValueError(f"{label} changed its record representation")
        for i in range(24):
            for use_direct in (True, False) if i % 2 else (False, True):
                start = perf_counter_ns()
                if use_direct:
                    record = native.execution_record(slots_only=mode)
                else:
                    record = json.loads(native.execution_record_json(slots_only=mode))
                elapsed = perf_counter_ns() - start
                if record != expected:
                    raise ValueError(f"{label} changed its record")
                samples[use_direct].append(elapsed)
                del record
        medians.extend(median(values) / 1e6 for values in samples.values())
    print(label, size, *(f"{value:.4f}" for value in medians), fingerprint(result))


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
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--records", action="store_true")
    group.add_argument("--bridge", action="store_true")
    args = parser.parse_args()
    run = (
        measure_bridge if args.bridge else measure_records if args.records else measure
    )
    for periods in (2, 8, 16):
        run("regime", periods, *fixture(specialist.regime, periods))
    for n in (1000, 10000):
        for factory in (specialist.rd, specialist.panel, specialist.matching):
            run(factory.__name__, n, *fixture(factory, n))
        adjustment = domains.effects(n, specialist.SEED, False)[0]
        run("adjustment", n, adjustment.data, adjustment.kwargs)
    run("matching", 100000, *fixture(specialist.matching, 100000))
    if run is measure:
        # Isolate resampling cost without changing the published default case.
        for count in (0, 50, 100, 200):
            measure("rd", 10000, *fixture(specialist.rd, 10000), bootstrap=count)
