"""Measure exact and certified decisions with python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_decision_value_contract as cases
from antecedent import decision
from antecedent.outcomes import require_success


def compare(label, contract, source, export=False, **kwargs):
    def fresh():
        return require_success(contract.evaluate(source, **kwargs))

    def signature(result):
        report = json.dumps(result._body, sort_keys=True, allow_nan=False).encode()
        return report + (bytes(result.export()) if export else b"")

    expected = signature(fresh())
    print(label, hashlib.sha256(expected).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(decision, "PreparedTradeoff"):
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


value = cases._range_value(0.5, 1.5)
exact = cases._value_contract(value)
certified = cases._value_contract(
    decision.Value(decision.exp(0.1 * cases.BENEFIT) - cases.HARM, units="qaly")
)
law = cases._source()
structures = decision.Structures.weighted_atoms(
    (
        cases.Claim.evaluated("direct", law, probability=0.6),
        cases.Claim.evaluated(
            "stronger",
            cases._source([[1.0, 0.0, 1.0, 0.0], [5.0, 1.0, 1.0, 0.0]]),
            probability=0.4,
        ),
    )
)
for name, contract in [("Exact", exact), ("Certified", certified)]:
    compare(name, contract, law, export=True)
    compare(name + "Structures", contract, structures)
compare(
    "Viewpoints",
    exact,
    law,
    export=True,
    measure=decision.Measure.viewpoints(
        {"clinician": {"harm_weight": 0.75}, "patient": {"harm_weight": 1.25}},
        assumption="panel_viewpoints",
    ),
)
columns = tuple(
    cases._quantity(q.variable_id, q.units, q.regime_id, "mean") for q in cases.COLUMNS
)
actions = tuple(
    decision.Action(name, inputs={"benefit": columns[i], "harm": columns[i + 1]})
    for name, i in [("treat", 0), ("wait", 2)]
)
means = cases.MeanSource(
    columns, (2.0, 0.5, 1.0, 0.0), "grid", "grid-1", "checked-contract"
)
compare("Means", cases._value_contract(value, actions=actions), means)
