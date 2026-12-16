"""Check portable z-transport snapshots and proposals. Use --baseline on the prior build."""

import hashlib
import json
import statistics
import sys
import time

from antecedent import Admg
from antecedent.transport import advanced as transport


def fixture():
    names = ["w", "z", "x", "y"]
    graph = Admg.from_edges(
        names,
        [("w", "z"), ("z", "x"), ("x", "y"), ("w", "y")],
        [("w", "y"), ("z", "y"), ("z", "x")],
    )
    query = transport.ZTransportQuery(
        transport.SelectionDiagram("source", "target", []),
        outcomes=["y"],
        treatments=["x"],
        controllable=["z"],
        experiment_assignment={"z": 0.0},
    )
    stage = transport.identify_z_transport(graph=graph, query=query)
    assert stage.outcome == "identified"

    coordinates = tuple(transport.VariableCoordinate(name, "binary") for name in names)
    regimes = (
        transport.EvidenceRegime(
            "do_z_0",
            "source",
            kind="experimental",
            interventions=["z"],
            intervention_values={"z": 0.0},
            measured=names,
        ),
        transport.EvidenceRegime(
            "do_z_1",
            "source",
            kind="experimental",
            interventions=["z"],
            intervention_values={"z": 1.0},
            measured=names,
        ),
    )
    catalog = transport.EvidenceCatalog(
        environments=(transport.Environment("source", coordinates),),
        regimes=regimes,
        bindings=(
            transport.RegimeBinding(
                "do_z_0",
                "snapshot_z0",
                schema_names=names,
                sampling="independent",
                dependence="independent_studies",
            ),
            transport.RegimeBinding(
                "do_z_1",
                "snapshot_z1",
                schema_names=names,
                sampling="independent",
                dependence="independent_studies",
            ),
        ),
    )
    base = transport.EvidenceCatalog(
        environments=(transport.Environment("source", coordinates),),
        regimes=catalog.regimes[1:],
        bindings=catalog.bindings[1:],
    )
    proposed = transport.EvidenceRegime(
        "do_z_0",
        "source",
        kind="experimental",
        evidence_kind="proposed",
        interventions=["z"],
        intervention_values={"z": 0.0},
        measured=names,
    )
    hypothetical = transport.EvidenceCatalog(
        environments=base.environments,
        regimes=(*base.regimes, proposed),
        bindings=base.bindings,
    )
    candidates = [
        transport.ZTransportCandidate(
            f"study-{i}",
            hypothetical,
            "intervene",
            targets=["z"],
            cost=1.0 + i,
            sample_budget=100,
        )
        for i in range(8)
    ]
    return stage, base, candidates


def signature(result):
    if isinstance(result, bytes):
        return hashlib.sha256(result).hexdigest()
    report, proposals = result
    digest = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    )
    for item in proposals:
        digest.update(bytes(item.export()))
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


def compare(name, fresh, prepare):
    expected = signature(fresh())
    print(name, expected)
    print("fresh", measure(fresh, 31, expected))
    if "--baseline" not in sys.argv:
        plan = prepare()
        assert signature(plan.run()) == expected
        print("prepare", measure(prepare, 15))
        print("run", measure(plan.run, 31, expected))


def main():
    stage, base, candidates = fixture()
    snapshot = stage.failure_snapshot(base)
    compare(
        "snapshot",
        lambda: stage.failure_snapshot(base),
        lambda: transport.prepare(stage.failure_snapshot, base),
    )
    operation = transport.plan_z_transport_evidence
    for count, limit, supplied in [(1, None, False), (8, 1, True), (8, None, True)]:
        args = (stage, base, candidates[:count])
        options = {
            "max_evaluated": limit,
            "failure_snapshot": snapshot if supplied else None,
        }
        compare(
            f"candidates={count},limit={limit},snapshot={supplied}",
            lambda a=args, k=options: operation(*a, **k),
            lambda a=args, k=options: transport.prepare(operation, *a, **k),
        )


if __name__ == "__main__":
    main()
