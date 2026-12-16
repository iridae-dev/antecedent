"""Measure checked failure construction, inspection and compiled obligation derivation.

Run with --baseline against the earlier binding, then without it against the new binding.
Compare fingerprints across builds as well as within each build.
"""

import hashlib
import json
import sys
from statistics import median
from time import perf_counter_ns

from antecedent import Admg, Dag, repair


def fingerprint(rows):
    wire = json.dumps([row.to_dict() for row in rows], sort_keys=True, allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


def measure(label, graph, observed, finding=None):
    def contract():
        return repair.FailureContract(graph, "t", "y", "study", observed, finding)

    checked = contract()
    expected = fingerprint(repair.obligations(checked))
    calls = {
        "construct": contract,
        "fresh": lambda: repair.obligations(contract()),
        "inspect": lambda: repair.obligations(checked),
    }
    if "--baseline" not in sys.argv:
        prepared = repair.prepare_obligations(checked)
        calls.update(
            prepare=lambda: repair.prepare_obligations(checked),
            compile_run=lambda: repair.prepare_obligations(checked).run(),
            run=prepared.run,
        )
    samples = {key: [] for key in calls}
    for index in range(35):
        keys = list(calls)
        offset = index % len(keys)
        for key in keys[offset:] + keys[:offset]:
            start = perf_counter_ns()
            result = calls[key]()
            elapsed = perf_counter_ns() - start
            if key not in ("construct", "prepare"):
                assert fingerprint(result) == expected
            if index >= 4:
                samples[key].append(elapsed / 1000)
            del result
    print(label, expected, {key: round(median(values), 2) for key, values in samples.items()})


dag = Dag.from_edges(["t", "y", "z"], [("t", "y"), ("z", "t"), ("z", "y")])
measure("projected", dag, ["t", "y"])
measure("sensitivity", dag, ["t", "y", "z"], repair.SensitivityFinding("e_value", 1.4))
admg = Admg.from_edges(["t", "w", "y"], [("t", "w"), ("w", "y")], [("t", "y"), ("w", "y")])
measure("hedge", admg, ["t", "w", "y"])
