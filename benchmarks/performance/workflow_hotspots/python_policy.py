"""Fresh compilation and retained execution. Export checks are outside timings."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution
from antecedent import composition_bundle as cb
from antecedent import decision_reliability as dr
from antecedent import observational_policy as op
from antecedent import sequential_evaluation as se
from antecedent.outcomes import require_success


def measure(module, operation, label, *args, **kwargs):
    setup = []
    for _ in range(7):
        start = perf_counter_ns()
        study = module.prepare(operation, *args, **kwargs)
        setup.append((perf_counter_ns() - start) / 1000)
    samples = [[], []]
    expected = None
    for i in range(15):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            answer = study.run() if j else operation(*args, **kwargs)
            if module is not op:
                answer = require_success(answer)
            samples[j].append((perf_counter_ns() - start) / 1000)
            artifact = bytes(answer.export())
            if expected is None:
                expected = artifact
            assert artifact == expected
            del answer
    a, b = map(median, samples)
    print(
        f"| {label} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |",
        flush=True,
    )


policy = Execution(seed=2, threads=1)
for n in (300, 1200, 10000):
    rng = np.random.default_rng(6)
    z = rng.normal(size=n)
    a = (rng.uniform(size=n) < 0.1 + 0.8 / (1 + np.exp(-z))).astype(float)
    y = 1 + z + 1.5 * z * a + 0.5 * rng.normal(size=n)
    graph = [("z", "a"), ("z", "y"), ("a", "y")]
    if n == 300:
        w = np.sin(np.arange(n) * 0.31)
        measure(
            op,
            op.compile_policy_subsampling,
            "100 refits, 300 rows",
            y,
            a,
            support=[0.0, 1.0],
            objective="maximize",
            adjust={"z": z, "w": w},
            graph=graph + [("w", "y")],
            treatment_name="a",
            outcome_name="y",
            information=["z"],
            subsample_rows=150,
            replicates=100,
            folds=3,
            execution=policy,
        )
    else:
        measure(
            op,
            op.policy_value,
            f"Held out, {n} rows",
            y,
            a,
            support=[0.0, 1.0],
            objective="maximize",
            evaluation="held_out",
            evaluation_fraction=0.4,
            adjust={"z": z},
            graph=graph,
            treatment_name="a",
            outcome_name="y",
            execution=policy,
        )


def commit(label, utility):
    return se.Action(
        label, "commit", transition=((1.0, 0.0), (0.0, 1.0)), immediate_utility=utility
    )


model = se.FiniteModel(
    population="p",
    regime="r",
    period="t",
    state_variable="state",
    states=("a", "b"),
    initial=(0.5, 0.5),
    horizon=1,
    actions=(commit("a", (2.0, 0.0)), commit("b", (0.0, 1.0))),
    terminal_utility=(0.0, 0.0),
    label="test",
)
policies = [
    se.Policy.deterministic("a", {(): 0}),
    se.Policy.deterministic("b", {(): 1}),
]
for size in (128, 1024):
    measure(
        dr,
        dr.sequential_policy_reliability,
        f"{size} rollouts",
        model,
        policies,
        unit="utility",
        seed=5,
        rollouts=size,
        execution=policy,
    )
r = require_success(
    dr.sequential_policy_reliability(
        model, policies, unit="utility", seed=5, rollouts=128, execution=policy
    )
)
bundle = (
    cb.Bundle.builder().add_sequential_policy_reliability(r, execution=policy).build()
)
measure(
    cb,
    cb.compile_sequential_reliability_node_bundle,
    "Bundle replay, 128 rollouts",
    bundle,
    execution=policy,
)
