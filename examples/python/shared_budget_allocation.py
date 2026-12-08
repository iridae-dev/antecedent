#!/usr/bin/env python3
"""Compare a bounded menu of allocations under one shared budget.

Two independently sampled response studies inform two named outcomes. Each action
is an entire allocation (one dose per outcome), with a fixed total cost and an
additive value. The decision compiler checks the sources and excludes allocations
whose cost exceeds the budget. This is a declared finite menu, not a continuous
allocation solver or a model of interactions between the two interventions.

Run: python examples/python/shared_budget_allocation.py
"""

from __future__ import annotations

from itertools import product

import antecedent as ant
import numpy as np
from antecedent import decision
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

DOSES = (0, 1, 2)
COST_A = 2.0
COST_B = 1.0
BUDGET = 3.0


def _study(name: str, slope: float, prefix: str):
    treatment = np.tile(np.array(DOSES, dtype=float), 40)
    response = 1.0 + slope * treatment + 0.1 * np.sin(np.arange(len(treatment)) * 1.7)
    data = {
        "t": treatment,
        name: response,
        "unit": np.array(
            [f"{prefix}-{i}" for i in range(len(treatment))], dtype=object
        ),
    }
    prepared = ant.prepare(
        data,
        graph=[("t", name)],
        query=ant.ResponseCurve("t", name, grid=list(DOSES)),
        inference=ant.Bayesian(backend="conjugate", n_draws=128),
        refute="none",
        unit_key=ant.UnitKey("unit", namespace="unit"),
        execution=ant.Execution(seed=11),
    )
    # Independent least-squares reference, not a second invocation of the decision engine.
    coef = np.linalg.lstsq(
        np.column_stack((np.ones(len(treatment)), treatment)), response, rcond=None
    )[0]
    return prepared, tuple(float(coef[0] + coef[1] * dose) for dose in DOSES)


def _coordinate(name: str, dose: int) -> ScientificQuantity:
    return ScientificQuantity(
        name, name, "outcome", "points", "target", f"do(t={dose})", 0, "mean"
    )


def evaluate(*, budget: float = BUDGET, alternatives=None):
    """Compile and execute the declared menu; return its independent enumerated reference."""
    study_a, means_a = _study("outcome_a", 2.0, "a")
    study_b, means_b = _study("outcome_b", 1.5, "b")
    pairs = (
        tuple(product(DOSES, repeat=2)) if alternatives is None else tuple(alternatives)
    )
    a = decision.attribute("outcome_a", units="points")
    b = decision.attribute("outcome_b", units="points")
    spend = decision.attribute("total_cost", units="usd")
    actions = tuple(
        decision.Action(
            f"a{ia}-b{ib}",
            inputs={
                "outcome_a": _coordinate("outcome_a", ia),
                "outcome_b": _coordinate("outcome_b", ib),
                "total_cost": COST_A * ia + COST_B * ib,
            },
        )
        for ia, ib in pairs
    )
    contract = decision.Contract(
        actions,
        value=decision.Value(a + b + 0.0 * spend, units="points"),
        constraints=(decision.Constraint("shared_budget", spend, budget, units="usd"),),
        target_population="target",
    )
    compiled = require_success(contract.compile([study_a, study_b], draws=256, seed=7))
    result = require_success(compiled.execute())
    oracle = {
        f"a{ia}-b{ib}": {
            "cost": COST_A * ia + COST_B * ib,
            "utility": means_a[ia] + means_b[ib],
            "feasible": COST_A * ia + COST_B * ib <= budget,
        }
        for ia, ib in pairs
    }
    return compiled, result, oracle


def main() -> None:
    compiled, result, oracle = evaluate()
    print("Compiled dependence:", compiled.inspect()["joint_law"]["dependence"])
    for row in result.actions:
        print(
            row.id,
            "cost",
            oracle[row.id]["cost"],
            "value",
            row.expected_utility,
            "feasible",
            row.admissible,
        )
    print("Selected allocation:", result.selected)

    # The enumerated reference is built from independent least-squares fits.
    feasible = {name: row for name, row in oracle.items() if row["feasible"]}
    best = max(row["utility"] for row in feasible.values())
    assert {row.id for row in result.actions if row.admissible} == set(feasible)
    for row in result.actions:
        assert abs(row.expected_utility - oracle[row.id]["utility"]) < 0.1
    assert len(result.selected) == 1
    assert feasible[result.selected[0]]["utility"] >= best - 0.1


if __name__ == "__main__":
    main()
