"""Measure standalone decision preparation with python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_decision_robust as fixtures
from antecedent import decision_robust as dr
from antecedent.outcomes import require_success


def signature(result):
    report = json.dumps(result.to_dict(), sort_keys=True, allow_nan=False).encode()
    return report + (
        bytes(result.export()) if isinstance(result, dr.RobustDecision) else b""
    )


def compare(label, operation, *args, **kwargs):
    def fresh():
        return require_success(operation(*args, **kwargs))

    expected = signature(fresh())
    print(label, hashlib.sha256(expected).hexdigest())
    calls = [fresh]
    times = [[]]
    if hasattr(dr, "prepare"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = dr.prepare(operation, *args, **kwargs)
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


contract = fixtures._contract()
claims = fixtures._claims((5.0, 3.0), (1.0, 4.0))
compare("Point", dr.point_claim, contract, claims[0])
compare("Graphs", dr.graph_dependent, contract, claims)
compare(
    "Weighted",
    dr.weighted_atoms,
    fixtures._contract("bayes_over_structures"),
    fixtures._claims((5.0, 3.0), (1.0, 4.0), probabilities=(0.5, 0.5)),
)
compare(
    "Intervals",
    dr.identified_sets,
    contract,
    [dr.IdentifiedUtility("A", 2.0, 5.0), dr.IdentifiedUtility("B", 1.0, 3.0)],
)
compare(
    "ManyGraphs",
    dr.graph_dependent,
    contract,
    [dr.Claim.evaluated(str(i), fixtures._law(1.0 + i, 5.0)) for i in range(32)],
)
