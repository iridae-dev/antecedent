"""Time compilation and repeated execution of supplied-evidence validation programs."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import validation as v


def compare(operation, *args):
    setup = []
    for _ in range(11):
        start = perf_counter_ns()
        study = v.prepare(operation, *args)
        setup.append((perf_counter_ns() - start) / 1000)
    expected = operation(*args)
    assert study.run() == expected
    samples = [[], []]
    for i in range(31):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            output = study.run() if j else operation(*args)
            samples[j].append((perf_counter_ns() - start) / 1000)
            assert output == expected
            assert output.measurement == expected.measurement
            del output
    a, b = map(median, samples)
    print(
        f"| {operation.__name__} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
    )


rng = np.random.default_rng(73)
labels = ["a", "b"]
draws = rng.normal(size=(1000, 2)).tolist()
replicated = rng.normal(size=(1000, 2)).tolist()
compare(v.matched_design_sensitivity, rng.normal(size=100).tolist())
compare(v.supplied_evalue, 4.0)
compare(v.supplied_omitted_variable_bias, 0.8, 0.2, 120.0)
compare(
    v.supplied_mediation_sensitivity_vector,
    [0.7, 0.4],
    [1.5, 1.4],
    [1.0, 1.0],
    [0.2, 0.3],
    [1.4, 1.8],
    labels,
)
compare(
    v.supplied_msm_parameter_sensitivity,
    rng.normal(size=1000).tolist(),
    rng.normal(size=(2, 1000)).tolist(),
    [1.0] * 1000,
    labels,
)
compare(v.supplied_prior_sensitivity_target, labels, draws, {"wide": replicated})
compare(v.supplied_posterior_predictive_target, labels, [0.1, 1.05], draws, replicated)
