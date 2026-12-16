"""A declared law is built in Python and passed to each compiled consumer."""

from __future__ import annotations

import pytest
from antecedent import decision
from antecedent.declared_law import DeclaredLaw
from antecedent.joint_distribution import ScientificQuantity
from antecedent.nowcast import ReconciliationPlan, StructureRow

OUTCOMES = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0]


def quantity(name: str) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id=name,
        variable_name=name,
        role="outcome",
        units="units",
        population_id="target",
        regime_id="do(a=1)",
        horizon=0,
        functional_id="outcome",
    )


def law() -> DeclaredLaw:
    return DeclaredLaw([0.0], [1.0], [quantity("y")], reading="interventional")


def test_a_declared_law_is_read_stored_and_passed_to_each_consumer() -> None:
    declared = law()
    description = declared.declaration()
    assert description["reading"] == "interventional"
    assert description["subject"] == "outcome"
    assert description["basis"] == "predictive"
    assert "sample" in description["operations"]
    assert description["evidence_declared"] is False

    stored, identity = declared.to_distribution(8, 1)
    loaded = DeclaredLaw.from_distribution(stored, identity)
    assert loaded["dimension"] == 1
    assert loaded["reading"] == "interventional"

    assert declared.as_set() == {"kind": "set", "members": 2}
    family = declared.state_family()
    assert family["kind"] == "state_indexed" and family["dimension"] == 1

    interval = declared.conformal(OUTCOMES, alpha=0.2)
    assert interval["width"] == pytest.approx(8.0, abs=1e-9)
    assert interval["lower"] == pytest.approx(-8.0, abs=1e-9)
    assert interval["upper"] == pytest.approx(8.0, abs=1e-9)

    assessed = declared.assess([0.0, 1.0])
    assert assessed["cases"] == 2 and assessed["score"] > 0

    contract = decision.Contract(
        actions=(
            decision.Action("keep", inputs=(quantity("y"),), utility=decision.x(0)),
            decision.Action(
                "drop", inputs=(quantity("y"),), utility=decision.x(0) - decision.const(1.0)
            ),
        ),
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
    )
    verdict = declared.decide(contract, draws=32, seed=1)
    assert verdict["unit"] == "capability:propagation_chain.declared_law_decision"
    assert verdict["verdict"] == "keep"

    eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    joint = DeclaredLaw(
        [1.0, 0.4, 0.6],
        eye,
        [quantity("total"), quantity("a"), quantity("b")],
        reading="interventional",
    )
    reconciled = joint.reconcile(
        ReconciliationPlan(["a", "b"], [StructureRow.sum_of("total", ["a", "b"])], draws=16, seed=2)
    )
    assert reconciled["unit"] == "capability:propagation_chain.law_reconciliation"
    assert reconciled["dimension"] == 3


def test_outcome_conversion_preserves_python_float_semantics() -> None:
    import numpy as np

    declared = law()
    expected = declared.conformal(OUTCOMES, alpha=0.2), declared.assess(OUTCOMES)
    calls = []

    class Converted(float):
        def __float__(self) -> float:
            calls.append(self)
            return -super().__float__()

    for values in (
        np.asarray(OUTCOMES),
        np.asarray(OUTCOMES, dtype=">f8"),
        np.repeat(OUTCOMES, 2)[::2],
        np.asarray(OUTCOMES[::-1])[::-1],
        tuple(map(str, OUTCOMES)),
        [Converted(-v) for v in OUTCOMES],
    ):
        assert (declared.conformal(values, alpha=0.2), declared.assess(values)) == expected
    assert len(calls) == 2 * len(OUTCOMES)
    with pytest.raises(ValueError, match="bad"):
        declared.assess(["bad"])

    class Extending(float):
        def __float__(self) -> float:
            growing.append(OUTCOMES[-1])
            return super().__float__()

    growing = [Extending(OUTCOMES[0]), *OUTCOMES[1:-1]]
    assert declared.assess(growing) == expected[1]
