"""Stacking on rows observed under declared interventions, through the Python facade.

Two structures of ``(X, Y)`` share one observational law: ``A`` has ``X ~ N(0, 1)`` and
``Y = X + N(0, 1)``; ``B`` has ``Y ~ N(0, 2)`` and ``X = Y / 2 + N(0, 1/2)``. Under
``do(X = x0)`` ``A`` gives ``Y ~ N(x0, 1)`` and ``B`` gives ``Y ~ N(0, 2)``. Two rows under
``do(X = 1)`` with ``y = 1`` and ``y = -0.5`` put the stacking weight of ``A`` at
``w = -(d1 b3 + d3 b1) / (2 d1 d3)`` with ``d = a - b`` the density difference of each row.
"""

from __future__ import annotations

import math

import pytest
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent import mechanism_composition as mc
from antecedent import mechanism_revision as mr
from antecedent.outcomes import require_success

DETAIL = reason_details.mechanism_revision


def quantity(variable: str) -> mc.Quantity:
    return mc.Quantity(
        variable, units="u", population_id="pop", role="treatment" if variable == "X" else "outcome"
    )


def linear(variable, evidence, parent, sigma, artifact) -> mc.Mechanism:
    parents = () if parent is None else (parent[0],)
    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity(variable),
            parents=tuple(quantity(p) for p in parents),
            artifact_id=artifact,
            evidence_id=evidence,
        ),
        intercept=0.0,
        sigma=sigma,
        coefficients={} if parent is None else {parent[0]: parent[1]},
    )


class World:
    def __init__(self) -> None:
        self.ledger = el.EvidenceLedger()
        add = lambda label, a, b: self.ledger.add_source(  # noqa: E731
            el.SourceDeclaration(
                label, "observation_set", observations=el.rows("unit", range(a, b))
            )
        )
        self.fit_a, self.fit_b, self.valid = (
            add("A", 0, 100),
            add("B", 100, 200),
            add("V", 200, 300),
        )
        self.fit_a_y, self.fit_b_y = add("A for Y", 300, 400), add("B for Y", 400, 500)
        session = mr.introduce(
            mc.compose_mechanisms(
                [
                    linear("X", self.fit_a, None, 1.0, "A:X"),
                    linear("Y", self.fit_a_y, ("X", 1.0), 1.0, "A:Y"),
                ],
                target_population_id="pop",
                dependence=mc.Dependence.independent_by_design("estimated from disjoint evidence"),
                admit_declared_mechanisms=True,
            )
        )
        live = session.version_of("X")
        vx = session.add_alternative(
            "X", linear("X", self.fit_b, ("Y", 0.5), math.sqrt(0.5), "B:X")
        ).versions[0]
        vy = session.add_alternative(
            "Y", linear("Y", self.fit_b_y, None, math.sqrt(2.0), "B:Y")
        ).versions[0]
        self.session = session
        self.candidates = [
            mr.StackCandidate("A", session.composition(), live),
            mr.StackCandidate("B", session.composition_with([vx, vy]), vx),
        ]
        self.memberships = [
            mr.EvidenceMembership("fit", [self.fit_a, self.fit_b, self.fit_a_y, self.fit_b_y]),
            mr.EvidenceMembership("validation", [self.valid]),
        ]

    def stack(self, validation: mr.StackValidation) -> mr.StackedMechanismComposition:
        return self.session.stack(
            self.candidates,
            validation,
            memberships=self.memberships,
            ledger=self.ledger,
            replicates=0,
        )


def pdf(y: float, mean: float, variance: float) -> float:
    return math.exp(-((y - mean) ** 2) / (2 * variance)) / math.sqrt(2 * math.pi * variance)


def test_rows_under_an_intervention_separate_structures_with_one_observational_law():
    world = World()
    rows = {"X": [1.0, 1.0], "Y": [1.0, -0.5]}
    stacked = world.stack(mr.StackValidation.gaussian(rows, regimes=[{"X": 1.0}, {"X": 1.0}]))
    a1, b1 = pdf(1.0, 1.0, 1.0), pdf(1.0, 0.0, 2.0)
    a3, b3 = pdf(-0.5, 1.0, 1.0), pdf(-0.5, 0.0, 2.0)
    d1, d3 = a1 - b1, a3 - b3
    expected = -(d1 * b3 + d3 * b1) / (2 * d1 * d3)
    assert stacked.weights.of("A") == pytest.approx(expected, abs=1e-5)


def test_a_missing_or_degenerate_regime_is_refused_by_name():
    rows = {"X": [1.0, 1.0], "Y": [1.0, -0.5]}
    with pytest.raises(mr.MechanismRevisionRefusal) as missing:
        require_success(World().stack(mr.StackValidation.gaussian(rows, regimes=[{"X": 1.0}])))
    assert DETAIL.INTERVENTIONAL_REGIME_MISSING in missing.value.details
    with pytest.raises(mr.MechanismRevisionRefusal) as degenerate:
        require_success(
            World().stack(
                mr.StackValidation.gaussian(rows, regimes=[{"X": 1.0, "Y": 0.0}, {"X": 1.0}])
            )
        )
    assert DETAIL.INTERVENTIONAL_DEGENERATE_ROW in degenerate.value.details
