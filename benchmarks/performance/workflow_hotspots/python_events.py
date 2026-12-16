"""Repeated continuations with a fixed fitted challenge. Include python/tests on PYTHONPATH."""

import json
from statistics import median
from time import perf_counter_ns

from antecedent import Dag, Execution, events
from test_events import _provenance, event_question, marked_question

policy = Execution(threads=1)


def snapshot(result):
    return json.dumps(result.paths(), sort_keys=True, allow_nan=False)


for marked in (False, True):
    q = marked_question() if marked else event_question()
    names = ["prototype-0", "prototype-1"] if marked else ["release", "activity"]
    graph = Dag.from_edges(names, [tuple(names)])
    declared = {"graph": graph, "provenance": _provenance(), "execution": policy}
    together = events.prepare(q, **declared)
    reference = together.run(execution=policy)
    expected = snapshot(reference)
    operation = reference.report()["operation"]
    setup = []
    for _ in range(5):
        start = perf_counter_ns()
        retained = events.prepare(
            {
                "operation": "marked_challenge" if marked else "challenge",
                "request": q["challenge"],
                "retain_kernel": True,
            },
            execution=policy,
        ).run(execution=policy)
        accepted = events.prepare(
            {"operation": "excitation_bridge", "bridge": q["bridge"]},
            source=retained,
            **declared,
        ).run(execution=policy)
        law = events.prepare(
            {
                "operation": "marked_release_law" if marked else "release_law",
                "history": q["challenge"]["history"],
                "action": q["action"],
                "draw": q["draw"],
            },
            source=accepted,
            execution=policy,
        )
        setup.append((perf_counter_ns() - start) / 1000)
        assert retained.report() == operation["reading"]
        assert accepted.report() == {
            k: v for k, v in operation.items() if k != "reading"
        }
    pairs = [[], []]
    for i in range(12):
        for j in (i % 2, 1 - i % 2):
            program = law if j else together
            start = perf_counter_ns()
            outcome = program.run(execution=policy)
            pairs[j].append((perf_counter_ns() - start) / 1000)
            assert snapshot(outcome) == expected
            del outcome
    a, b = map(median, pairs)
    print(f"| {names[0]} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")
