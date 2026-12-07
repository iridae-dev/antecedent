"""Finite shared-budget allocation checked against an independent enumeration."""

import importlib.util
from pathlib import Path

import pytest


def _example():
    path = Path(__file__).resolve().parents[2] / "examples/python/shared_budget_allocation.py"
    spec = importlib.util.spec_from_file_location("shared_budget_allocation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shared_budget_matches_enumeration_and_excludes_expensive_actions():
    module = _example()
    compiled, result, oracle = module.evaluate()
    assert compiled.inspect()["joint_law"]["dependence"] == "distinct_evidence"
    assert len(result.actions) == len(oracle) == 9
    for action in result.actions:
        reference = oracle[action.id]
        assert action.admissible == reference["feasible"]
        # The independent oracle is a pooled OLS fit; the compiled decision reads a finite
        # conjugate posterior, so allow its small prior and Monte Carlo differences.
        assert action.expected_utility == pytest.approx(reference["utility"], abs=0.03)
        if not reference["feasible"]:
            assert action.exclusions and action.exclusions[0].constraint_id == "shared_budget"
    best = max(
        (key for key, value in oracle.items() if value["feasible"]),
        key=lambda key: oracle[key]["utility"],
    )
    assert best == "a1-b1" and result.selected == (best,)
    assert oracle["a2-b2"]["utility"] > oracle[best]["utility"]


def test_no_allocation_is_acceptable_when_every_action_exceeds_budget():
    _, result, oracle = _example().evaluate(budget=0.0, alternatives=((1, 0), (0, 1)))
    assert all(not row["feasible"] for row in oracle.values())
    assert result.verdict.kind == "no_admissible_action"
    assert result.selected == ()
    assert all(not action.admissible for action in result.actions)
