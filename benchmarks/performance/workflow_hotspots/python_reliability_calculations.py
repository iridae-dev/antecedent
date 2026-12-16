"""Measure standalone decision diagnostics against the equivalent fields of a full assessment."""

import hashlib
import json
import random
import sys
from functools import partial
from statistics import median
from time import perf_counter_ns

from antecedent import decision_reliability as dr
from antecedent.outcomes import require_success


def fingerprint(record):
    data = json.dumps(dict(record), allow_nan=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def measure(label, expected, call, extract, *args, **kwargs):
    signature = fingerprint(expected)
    if "--baseline" in sys.argv:
        print(label, signature)
        return
    prepare = partial(dr.prepare, call, *args, **kwargs)
    calls = {
        "fresh": partial(call, *args, **kwargs),
        "prepare": prepare,
        "run": prepare().run,
    }
    times = {key: [] for key in calls}
    for iteration in range(24):
        keys = list(calls)
        offset = iteration % len(keys)
        for key in keys[offset:] + keys[:offset]:
            start = perf_counter_ns()
            result = calls[key]()
            duration = perf_counter_ns() - start
            if key != "prepare":
                assert fingerprint(extract(require_success(result))) == signature
            if iteration >= 3:
                times[key].append(duration / 1000)
            del result
    print(
        label,
        signature,
        {key: round(median(values), 2) for key, values in times.items()},
    )


def benchmark(n, count):
    rng = random.Random(37)
    columns = {f"a{i:03}": [rng.random() for _ in range(n)] for i in range(count)}
    draws = dr.DecisionDraws.from_arrays(
        columns,
        stream=dr.StreamId(
            run_seed=37, purpose="selection", replicate=0, label="benchmark"
        ),
        source="known_law",
        coupling="shared_simulation",
        within_stream="independent",
    )
    report = require_success(dr.assess(draws)).report
    estimates = [item.estimate for item in report.monte_carlo_error.candidates]
    bound = report.selection_uncertainty.selected.winners_curse
    assert bound is not None
    measure(
        f"sampled-{n}",
        estimates[0],
        getattr(dr, "sampled_decision_estimate", None),
        lambda record: record.estimate,
        columns["a000"],
        dependence="independent",
    )
    measure(
        f"selection-{count}",
        bound,
        getattr(dr, "selection_aware_winners_curse", None),
        lambda record: record,
        estimates,
        n_considered=count,
        noise_dependence=bound.noise_dependence,
        in_sample_value=bound.in_sample_value,
    )


benchmark(32, 2)
benchmark(1000, 16)
