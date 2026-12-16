"""Measure checked composition and compare exact reports and lazy artifact bytes."""

import hashlib
import json
import statistics
import sys
import time
from functools import partial

import numpy as np
from antecedent import composition as comp
from antecedent import decision
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success


def inputs(size):
    kind = "outcome" if size else "mean"
    quantities = tuple(
        ScientificQuantity(
            variable_id="y",
            variable_name="y",
            role="outcome",
            units="units",
            population_id="target",
            regime_id=f"do(a={i})",
            horizon=0,
            functional_id=kind,
        )
        for i in range(3)
    )
    contract = decision.Contract(
        actions=tuple(
            decision.Action(label, inputs=(quantity,), utility=decision.x(0))
            for label, quantity in zip(
                ("wait", "treat", "extend"), quantities, strict=True
            )
        ),
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    if size:
        identity = DistributionIdentity(
            semantic="interventional_predictive",
            quantities=quantities,
            alignment="joint",
            source_id="study",
            provider_id="lab",
            rng_id="deterministic_exact",
            snapshot_id="sample",
            causal_contract_id="checked-contract",
        )
        draws = np.random.default_rng(42).standard_normal((size, 3))
        source = comp.DecisionInput.from_distribution(
            "law",
            JointDistributionArtifact(
                identity,
                draws,
                supported=(True, True, True),
                calibration="not_measured",
                trust="unverified",
            ),
        )
    else:
        source = comp.DecisionInput.from_means(
            "grid",
            quantities[:2],
            [-0.0, 1.25],
            provider_id="lab",
            snapshot_id="sample",
            causal_contract_id="checked-contract",
            evidence=comp.TrustEvidence.attested("lab"),
        )
    return contract, source


def signature(result):
    value = require_success(result)
    if isinstance(value, comp.SupportedDecision):
        return hashlib.sha256(
            json.dumps(value.to_dict(), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
    digest = hashlib.sha256(
        repr((value.value, value.standard_error, value.source_mode)).encode()
    )
    artifact = value.source_artifact
    if artifact is not None:
        digest.update(bytes(artifact.export()))
    return digest.hexdigest()


def measure(op, count, expected=None):
    timings = []
    for _ in range(count):
        start = time.perf_counter_ns()
        result = op()
        timings.append(time.perf_counter_ns() - start)
        if expected is not None:
            assert signature(result) == expected
        del result
    return statistics.median(timings) / 1000


def main():
    for size in (0, 128, 10000):
        contract, source = inputs(size)
        functional = (
            comp.Functional.probability(0.1) if size else comp.Functional.expectation()
        )
        for op, args in [
            (comp.evaluate_with_support, (contract, [source])),
            (comp.evaluate_functional, (contract, "treat", functional, source)),
        ]:
            fresh = partial(op, *args)
            expected = signature(fresh())
            print(size, op.__name__, expected)
            print("fresh", measure(fresh, 31, expected))
            if "--baseline" not in sys.argv:
                prepare = partial(comp.prepare, op, *args)
                plan = prepare()
                assert signature(plan.run()) == expected
                print("prepare", measure(prepare, 15))
                print("run", measure(plan.run, 31, expected))


if __name__ == "__main__":
    main()
