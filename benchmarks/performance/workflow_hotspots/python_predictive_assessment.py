"""Fresh and repeated predictive operations. Pass --baseline for a pre-change binding."""

import hashlib
import random
import sys
from functools import partial
from statistics import median
from time import perf_counter_ns

from antecedent import predictive_assessment as pa


def bits(value):
    if isinstance(value, pa.PredictiveAssessment):
        return bytes(value.export())
    if isinstance(value, pa.DistributionDrift):
        return (
            value.ks_distance.hex() + value.population_stability_index.hex()
        ).encode()
    if isinstance(value, pa.PredictiveReport):
        return repr(
            [(p.name, [s.per_case for s in p.scores]) for p in value.predictors]
        ).encode()
    return value.hex().encode()


def measure(label, fresh, prepare):
    operations = {}
    if fresh is not None:
        operations["fresh"] = fresh
    if "--baseline" not in sys.argv:
        operations["prepare"] = prepare
        operations["run"] = prepare().run
    if not operations:
        return
    signature = None
    samples = {name: [] for name in operations}
    names = list(operations)
    for index in range(24):
        offset = index % len(names)
        for key in names[offset:] + names[:offset]:
            start = perf_counter_ns()
            result = operations[key]()
            duration = perf_counter_ns() - start
            if key != "prepare":
                current = hashlib.sha256(bits(result)).hexdigest()
                if signature is None:
                    signature = current
                assert signature == current
            if index >= 3:
                samples[key].append(duration / 1000)
            del result
    print(
        label,
        signature,
        {key: round(median(values), 2) for key, values in samples.items()},
    )


def benchmark(n):
    rng = random.Random(37)
    left = [rng.random() for _ in range(n)]
    right = [rng.random() for _ in range(n)]
    target = pa.Target("outcome", "cohort", "mmHg")
    obs = pa.Observations(target, pa.keys("cohort", range(n)), "real", left)
    predictors = [
        pa.Predictor(
            name,
            [pa.Gaussian(mean, 0.4)] * n,
            target,
            fit=pa.FitDeclaration.not_fitted(),
        )
        for name, mean in (("a", 0.4), ("b", 0.6))
    ]
    args = (obs, predictors, pa.ValidationDesign.held_out_split())
    options = {"scores": ["log_score", "crps"], "dependence": pa.Dependence.iid()}
    measure(
        f"assess-{n}",
        partial(pa.assess, *args, **options),
        lambda: pa.prepare(*args, **options),
    )
    measure(
        f"diagnostics-{n}",
        None,
        lambda: pa.prepare_calibration_diagnostics(*args, **options),
    )
    measure(
        f"variance-{n}",
        None,
        lambda: pa.prepare_score_difference_variance(left, pa.Dependence.iid()),
    )
    measure(
        f"drift-{n}",
        partial(pa.distribution_drift, left, right),
        lambda: pa.prepare_distribution_drift(left, right),
    )
    case = ("crps", pa.EmpiricalSample(left), 0.4)
    measure(
        f"case-{n}", partial(pa.score_case, *case), lambda: pa.prepare_case_score(*case)
    )


for n in (32, 1000):
    benchmark(n)
finite = ("brier", pa.Bernoulli(0.7), {"kind": "category", "probabilities": [0.6, 0.4]})
measure(
    "finite",
    partial(pa.exact_expected_score, *finite),
    lambda: pa.prepare_exact_expected_score(*finite),
)
