"""Time ordinary decision scoring with the optimized binding and python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_decision as joint
import test_decision_flow_bridge as bridge
import test_decision_robust as robust
from antecedent import decision
from antecedent.outcomes import require_success


def compare(label, contract, source, export, **kwargs):
    def fresh():
        return require_success(contract.evaluate(source, **kwargs))

    def signature(result):
        report = json.dumps(result._body, sort_keys=True, allow_nan=False).encode()
        artifacts = (
            bytes(result.export())
            if export
            else b"".join(
                bytes(evidence.export()) for evidence in result.source_evidence
            )
        )
        return report + artifacts

    expected = signature(fresh())
    print(label, hashlib.sha256(expected).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(contract, "prepare_evaluation"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = contract.prepare_evaluation(source, **kwargs)
            preparation.append((perf_counter_ns() - start) / 1000)
        print("prepare", median(preparation))
        calls.append(lambda: require_success(program.run()))
        times.append([])
    for i in range(31):
        for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
            start = perf_counter_ns()
            value = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert signature(value) == expected
            del value
    print("execution", *map(median, times))


for count in (1, 1000):
    compare(
        f"Law{count}",
        joint._contract(),
        joint._source(joint.P * count, joint.Q * count),
        True,
    )
curve = bridge._curve_result()
compare(
    "Response",
    bridge._mean_contract(curve),
    curve,
    False,
    outcome_units="mmHg",
    dose_units="mg",
)
scalar = bridge._analysis(
    bridge._curve_data(), query=bridge.AverageEffect("a", "y"), graph=[("a", "y")]
)
effect = bridge.ScientificQuantity.from_effect(scalar, outcome_units="mmHg")
contract = decision.Contract(
    (
        decision.Action("act", (effect,), decision.x(0)),
        decision.Action("wait", (effect,), decision.x(0) * 0.0),
    ),
    "mmHg",
    decision.Criterion.expected_utility(),
    "target",
)
compare("Effect", contract, scalar, False)
compare(
    "Structures",
    robust._base(),
    decision.Structures.graph_dependent(robust._claims((5.0, 3.0), (1.0, 4.0))),
    True,
)
