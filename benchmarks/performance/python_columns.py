"""Measure validation, experiment and policy boundaries with a development extension."""

from dataclasses import fields, is_dataclass
from hashlib import sha256
from statistics import median
from timeit import repeat

import numpy as np
from antecedent import _native as n
from antecedent import policy
from antecedent import validation as v

assert n.build_flavor() == "development"
print(n.__file__)


def bits(value):
    """Include exact floats and public dataclass fields, excluding runtime measurement."""
    if isinstance(value, float):
        return np.float64(value).tobytes()
    if is_dataclass(value):
        return tuple(
            (f.name, bits(getattr(value, f.name)))
            for f in fields(value)
            if f.name != "_measurement"
        )
    if isinstance(value, dict):
        return tuple((k, bits(x)) for k, x in sorted(value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(map(bits, value))
    return value


def measure(label, call):
    digest = sha256(repr(bits(call())).encode()).hexdigest()
    timing = median(repeat(call, number=1, repeat=7))
    print(label, round(timing * 1e6, 2), digest, flush=True)


size = 8192
rng = np.random.default_rng(42)
x, y, z = rng.normal(size=(3, size))
p = np.full(size, 0.5)
a = (z > 0).tolist()
b = (x > 0).tolist()
mat = rng.normal(size=(size, 12))
fmat = np.asfortranarray(mat)
indices = np.arange(size)
blocks = (indices % 8).astype(str).tolist()
assigned = (indices % 4).tolist()
probs = np.full((size, 4), 0.25)

measure("argmax", lambda: n.argmax_available_actions(mat))
measure("fortran", lambda: n.argmax_available_actions(fmat))
measure("bins", lambda: n.descending_score_bins(x, 10))
measure("top_k", lambda: n.top_k_actions(x, 500))
measure("cuped", lambda: n.estimate_cuped_effect(y, x, a, p))
measure("stratified", lambda: n.estimate_stratified_effect(y, a, blocks))
measure("binary", lambda: n.evaluate_binary_policy(y, a, b, p))
measure("multi", lambda: n.evaluate_multi_action_policy(y, assigned, assigned, probs))
measure(
    "uplift",
    lambda: policy._uplift_by_score_direct(
        {"y": y}, outcome="y", assignment=a, propensity=p, scores=x
    ),
)
w = np.abs(z) + 1
measure("msm", lambda: v.supplied_msm_parameter_sensitivity(y, [x, z], w, ["x", "z"]))
measure("msm_direct", lambda: v.msm_parameter_sensitivity(y, [x, z], w, ["x", "z"]))
t = np.linspace(0, 0.1, 1024)
draws = [1.5 + t]
measure("evalue", lambda: v.supplied_evalue_posterior(draws, ["a"]))
measure(
    "ovb",
    lambda: v.supplied_omitted_variable_bias_posterior([0.6 + t], [1.1 + t], ["a"]),
)
measure(
    "mediation",
    lambda: v.supplied_mediation_sensitivity_posterior(
        [0.55 + t], [1.1 + t], [0.85 + t], [t], [0.85 + t], ["a"]
    ),
)

labels = ["a", "b"]
baseline = np.column_stack((x, y))
replicated = np.asfortranarray(baseline + 0.02)
alternatives = {"wide": replicated, "reverse": baseline[::-1]}
measure(
    "prior", lambda: v.supplied_prior_sensitivity_target(labels, baseline, alternatives)
)
measure(
    "predictive",
    lambda: v.supplied_posterior_predictive_target(labels, x[:2], baseline, replicated),
)
measure(
    "direct_prior", lambda: v.prior_sensitivity_target(labels, baseline, alternatives)
)
measure(
    "direct_predictive",
    lambda: v.posterior_predictive_target(labels, x[:2], baseline, replicated),
)
measure("ancova", lambda: n.estimate_ancova_effect(y, a, fmat[:, :3]))
measure("switchback", lambda: n.estimate_switchback_effect(y, a, blocks, p))
