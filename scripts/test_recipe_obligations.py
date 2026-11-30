#!/usr/bin/env python3
"""A type-compatible recipe does not open a route, and support matches the matrix."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import unittest
from pathlib import Path
from unittest.mock import patch

from _repo import REPO_ROOT, ensure_scripts_on_path

ensure_scripts_on_path()
import gate_recipe_obligations as gate  # noqa: E402

CLOSED = [
    {
        "queries": ["Counterfactual"],
        "graph_classes": ["Admg"],
        "reason": "Counterfactual requires a supplied static Dag.",
    }
]
NOT_APPLICABLE = [
    {
        "queries": ["Counterfactual"],
        "graph_classes": ["Admg"],
        "reason": "typed impossibility that must not replace the closed reason",
    }
]
AXES = {
    "query": ["AverageEffect", "Counterfactual", "PulseEffect"],
    "graph_class": ["Dag", "Admg"],
    "structure": ["explicit"],
    "inference": ["Frequentist"],
    "validation": ["none"],
}


def route(**extra) -> dict:
    cell = {
        "query": "AverageEffect",
        "graph_class": "Dag",
        "structure": "explicit",
        "inference": "Frequentist",
        "validation": "none",
    }
    cell.update(extra)
    return cell


def supported_row(**extra) -> dict:
    row = route(
        estimators=["linear.adjustment.ate"],
        checked_execution=[
            {
                "estimator": "linear.adjustment.ate",
                "test": "crates/antecedent/tests/example.rs",
                "assertion": "retains_the_plan",
            }
        ],
        evidence_kind="internal_known_truth",
        evidence_test="crates/antecedent/tests/example.rs",
        evidence_assertion="known_truth",
        known_truth_fixture="assurance/verification/conformance/estimate/example",
        calibration_reason="no_interval_reported",
    )
    row.update(extra)
    return row


def matrix_cell(**extra) -> dict:
    cell = route(
        route_estimator="linear.adjustment.ate",
        estimators=["linear.adjustment.ate"],
    )
    cell.update(extra)
    return cell


class RecipeObligationTest(unittest.TestCase):
    def test_a_type_compatible_recipe_does_not_open_a_route(self) -> None:
        compatible = route()
        self.assertEqual(gate.standing(compatible, [], [], set()), "unsupported")
        self.assertNotEqual(gate.standing(compatible, [], [], set()), "not_applicable")
        obligations = gate.emit_obligations(compatible)
        self.assertEqual(obligations["routes"], [])
        self.assertEqual(obligations["tests"], [])
        self.assertFalse(set(obligations) & set(gate.IDENTIFICATION))
        self.assertFalse(set(obligations) & set(gate.CALIBRATION))
        self.assertEqual(gate.cross_check([], [], [], [], axes=AXES), [])

    def test_a_refusal_explanation_cannot_veto_earned_support_or_applicability(self) -> None:
        cell = route(query="Counterfactual", graph_class="Admg")
        self.assertEqual(gate.standing(cell, CLOSED, [], set()), "closed")
        self.assertEqual(gate.standing(cell, CLOSED, NOT_APPLICABLE, set()), "not_applicable")
        supported = supported_row(query="Counterfactual", graph_class="Admg")
        matrix = matrix_cell(query="Counterfactual", graph_class="Admg")
        self.assertEqual(gate.standing(cell, CLOSED, [], {gate.coordinate(cell)}), "supported")
        self.assertEqual(gate.cross_check([supported], [matrix], CLOSED, []), [])

    def test_exhaustive_independent_standing_probes(self) -> None:
        na = [{"queries": ["PulseEffect"], "graph_classes": ["Dag"]}]
        original = gate.standing
        mutations = [
            (route(query="Counterfactual", graph_class="Admg"), "not_applicable", "closed"),
            (route(query="PulseEffect", graph_class="Dag"), "supported", "not_applicable"),
            # This is not the first unsupported coordinate in AXES.
            (route(query="PulseEffect", graph_class="Admg"), "supported", "unsupported"),
        ]
        for target, wrong, expected in mutations:
            with self.subTest(target=target):
                def defective(cell, closed, applicable, supported, target=target, wrong=wrong):
                    if cell == target:
                        return wrong
                    return original(cell, closed, applicable, supported)
                with patch.object(gate, "standing", side_effect=defective):
                    problems = gate.cross_check([], [], CLOSED, na, axes=AXES)
                self.assertTrue(any(gate.coordinate(target) in problem and
                                    f"expected {expected}" in problem for problem in problems))

    def test_rule_matcher_cannot_verify_itself(self) -> None:
        with patch.object(gate, "rule_matches", return_value=False):
            problems = gate.cross_check([], [], CLOSED, NOT_APPLICABLE, axes=AXES)
        self.assertTrue(any("expected not_applicable" in problem for problem in problems))

    def test_a_support_cannot_override_not_applicable(self) -> None:
        supported = supported_row()
        matrix = matrix_cell()
        rule = {"queries": [supported["query"]]}
        self.assertEqual(gate.standing(supported, [], [rule], {gate.coordinate(supported)}), "not_applicable")
        problems = gate.cross_check([supported], [matrix], [], [rule])
        self.assertTrue(any("not_applicable and is not support" in problem for problem in problems))

    def test_supported_obligations_match_the_matrix_and_leave_calibration_on_the_support(
        self,
    ) -> None:
        supported = supported_row()
        matrix = matrix_cell(estimators=["linear.adjustment.ate", "cell.aipw"])
        self.assertEqual(gate.cross_check([supported], [matrix], [], []), [])
        obligations = gate.emit_obligations(supported)
        self.assertEqual(
            [item["estimator"] for item in obligations["routes"]],
            ["linear.adjustment.ate"],
        )
        self.assertNotIn("cell.aipw", [item["estimator"] for item in obligations["routes"]])
        self.assertNotIn("evidence_kind", obligations)
        self.assertNotIn("calibration_reason", obligations)
        self.assertEqual(supported["evidence_kind"], "internal_known_truth")
        self.assertEqual(supported["calibration_reason"], "no_interval_reported")

        invented = supported_row(estimators=["other.estimator"])
        invented["checked_execution"][0]["estimator"] = "other.estimator"
        problems = gate.cross_check([invented], [matrix_cell()], [], [])
        self.assertTrue(any("AverageEffect" in problem for problem in problems))
        self.assertTrue(all("not_applicable" not in problem for problem in problems))

    def test_an_unreachable_citation_fails_the_cross_check(self) -> None:
        def cite(test: str, assertion: str) -> list[str]:
            return [f"evidence assertion {assertion!r} is not reachable"]

        problems = gate.cross_check([supported_row()], [matrix_cell()], [], [], cite=cite)
        self.assertTrue(
            any("AverageEffect" in problem and "not reachable" in problem for problem in problems)
        )

    def test_recorded_supports_match_the_support_matrix(self) -> None:
        problems = gate.matrix_alignment_problems(Path(REPO_ROOT), cite=_path_exists)
        self.assertEqual(problems, [])


def _path_exists(test: str, assertion: str) -> list[str]:
    path = Path(REPO_ROOT) / test
    if not path.is_file():
        return [f"test {test!r} does not exist"]
    if not assertion.strip():
        return ["assertion is blank"]
    return []


if __name__ == "__main__":
    unittest.main()
