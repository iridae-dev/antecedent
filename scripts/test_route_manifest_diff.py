"""Route manifest diff against the published predecessor: tests on synthetic registries.

The tests are module-level functions so a scenario cell can cite one by name; `load_tests` hands
them to the unittest discovery that scripts/run_script_tests.py uses.
"""

from __future__ import annotations

import unittest

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import route_manifest_diff as rmd  # noqa: E402

AXES = {
    "queries": ["AverageEffect", "PulseEffect"],
    "graph_classes": ["Dag", "TemporalDag"],
    "structures": ["explicit"],
    "inferences": ["Frequentist"],
    "validations": ["none"],
}


def cell(query: str, graph: str) -> dict:
    return {
        "query": query, "graph_class": graph, "structure": "explicit",
        "inference": "Frequentist", "validation": "none",
    }


def registries(supported=(), closed=(), n_a=(), graphless=()) -> dict:
    return {
        "axes": AXES,
        "supported": {"cell": [cell(*c) for c in supported]},
        "closed": {"closed": list(closed)},
        "n_a": {"n_a": list(n_a)},
        "graphless": {"support": [{"family": f, "design": d, "method": m} for f, d, m in graphless]},
    }


def test_diff_classifies_lost_gained_and_changed_coordinates():
    # A supported coordinate that stops running is a lost capability.
    result = rmd.diff(registries(supported=[("AverageEffect", "Dag")]), registries())
    assert [e["coordinate"][:2] for e in result["lost"]] == [("AverageEffect", "Dag")], "stopped-running coordinate"
    assert result["lost"][0]["before"] == "supported" and result["lost"][0]["after"] == "not_supported"

    # A refusal that becomes a capability is gained, and a refusal class change is listed.
    old = registries(n_a=[{"queries": ["PulseEffect"], "graph_classes": ["Dag"], "reason": "a"}])
    new = registries(
        supported=[("AverageEffect", "Dag")],
        closed=[{"queries": ["PulseEffect"], "graph_classes": ["Dag"], "reason": "b"}],
    )
    result = rmd.diff(old, new)
    assert result["lost"] == [], "refusal turned capability"
    assert [(e["before"], e["after"]) for e in result["changed_refusals"]] == [("n_a", "not_supported")]
    assert [e["coordinate"][:2] for e in result["gained"]] == [("AverageEffect", "Dag")]

    # A dropped graphless support is a lost capability.
    result = rmd.diff(registries(graphless=[("interference", "cluster", "m")]), registries())
    assert [e["before"] for e in result["lost"]] == ["graphless_support"], "dropped graphless support"


def test_the_working_tree_loses_no_capability_the_published_predecessor_had():
    result = rmd.build()
    assert result["coordinates"] > 4000
    assert result["lost"] == [], result["lost"][:3]
    # Combinations the matrix no longer lists as impossible are refused as not supported; a
    # refusal never turns into another class that runs, and none moves the other way.
    changed = result["changed_refusals"]
    assert all(e["before"] == "n_a" and e["after"] == "not_supported" for e in changed), changed[:3]


_CASES = [
    test_diff_classifies_lost_gained_and_changed_coordinates,
    test_the_working_tree_loses_no_capability_the_published_predecessor_had,
]


def load_tests(loader, tests, pattern):  # noqa: ARG001
    suite = unittest.TestSuite()
    suite.addTests(unittest.FunctionTestCase(case) for case in _CASES)
    return suite


if __name__ == "__main__":
    unittest.main()
