"""Time bounded transport catalog searches. Use --baseline with the prior wheel."""

import hashlib
import json
import statistics
import sys
import time

from antecedent import Admg
from antecedent.errors import CausalResourceError
from antecedent.transport import advanced as transport


def encoded(report):
    return json.dumps(report, sort_keys=True, allow_nan=False).encode()


def observed_result(operation):
    try:
        return operation()
    except CausalResourceError as exc:
        return {"refusal": type(exc).__name__, "message": str(exc)}


def measure(operation, count, expected=None):
    samples = []
    for _ in range(count):
        start = time.perf_counter_ns()
        result = observed_result(operation) if expected is not None else operation()
        samples.append(time.perf_counter_ns() - start)
        if expected is not None:
            assert encoded(result) == expected
        del result
    return statistics.median(samples) / 1000


def main():
    proof = transport.identify_classical(
        Admg.from_edges(["x", "y"], [("x", "y")]),
        transport.SelectionDiagram("source", "target", ["y"]),
        outcomes=["y"],
        treatments=["x"],
    )
    for size, observed, steps in [
        (0, True, 100000),
        (16, False, 100000),
        (64, True, 100000),
        (16, False, 1),
    ]:
        regimes = [
            transport.EvidenceRegime(
                f"future-{i}",
                "source",
                kind="experimental",
                interventions=["x"],
                measured=["y"],
                evidence_kind="proposed",
            )
            for i in range(size)
        ]
        if observed:
            regimes.append(
                transport.EvidenceRegime("obs", "target", measured=["x", "y"])
            )
        catalog = transport.EvidenceCatalog(regimes=regimes)

        def fresh(catalog=catalog, steps=steps):
            return transport.inspect_catalog(proof, catalog, max_steps=steps)

        def prepare(catalog=catalog, steps=steps):
            return transport.prepare(
                transport.inspect_catalog, proof, catalog, max_steps=steps
            )

        report = observed_result(fresh)
        if steps == 1:
            assert report == {
                "refusal": "CausalResourceError",
                "message": "transport.identification_budget",
            }
        else:
            assert report["outcome"] == (
                "identified" if observed else "missing_evidence"
            )
        expected = encoded(report)
        print(size, observed, steps, hashlib.sha256(expected).hexdigest())
        print("fresh", measure(fresh, 101, expected))
        if "--baseline" not in sys.argv:
            plan = prepare()
            assert encoded(observed_result(plan.run)) == expected
            print("prepare", measure(prepare, 51))
            print("run", measure(plan.run, 101, expected))


if __name__ == "__main__":
    main()
