"""Measure experiment planning and prior adaptation with python/tests on PYTHONPATH."""

import hashlib
import json
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns

import antecedent as ant
import test_prior_signal_bridge as prior
from antecedent import design
from antecedent.design import planning


def signature(result):
    if isinstance(result, design.CheckedPriorSignal):
        return result.diagnostics, bytes(prior.rank(result).export()).hex()
    return asdict(result)


def compare(label, operation, *args, **kwargs):
    def fresh():
        return operation(*args, **kwargs)

    expected = json.dumps(signature(fresh()), sort_keys=True, allow_nan=False)
    print(label, hashlib.sha256(expected.encode()).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(design, "PreparedExperiment"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = design.prepare(operation, *args, **kwargs)
            preparation.append((perf_counter_ns() - start) / 1000)
        print("prepare", median(preparation))
        calls.append(program.run)
        times.append([])
    for i in range(31):
        for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
            start = perf_counter_ns()
            value = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert (
                json.dumps(signature(value), sort_keys=True, allow_nan=False)
                == expected
            )
            del value
    print("execution", *map(median, times))


assumptions = planning.Assumptions.continuous(1.0, effect=0.3)
for goal in (
    planning.Evaluate(200),
    planning.SampleSize(),
    planning.MinimumDetectableEffect(200),
):
    compare(
        type(goal).__name__,
        design.plan_experiment,
        planning.Complete(),
        planning.Assumptions.continuous(1.0)
        if isinstance(goal, planning.MinimumDetectableEffect)
        else assumptions,
        planning.Power(),
        goal,
    )
compare(
    "Simulation",
    planning.operating_characteristics,
    planning.Complete(),
    assumptions,
    200,
    simulation=planning.Simulation(replicates=64, seed=5),
)
for resolution in (2, 1024):
    compare(
        f"Prior{resolution}",
        design.adapt_prior_to_signal,
        prior.catalog(),
        query=ant.AverageEffect("t", "y"),
        sources=[
            design.PriorSignalSource(
                "historic", "ate", "target", ("original-study",), ("obs:1",)
            )
        ],
        signal=design.BinomialSignal(),
        state=prior.quantity(),
        target_population="target",
        prior_id="historic-prior",
        resolution=resolution,
    )
