"""An original terminal constraint is reapplied to each attainable study posterior."""

import math

import numpy as np
import pytest
from antecedent import decision, design
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success


def _problem(good_mass, *, fallback=True):
    q = ScientificQuantity.outcome(
        "risk",
        units="probability",
        population="target",
        regime="active",
        functional="mean",
    )
    probabilities = (0.25, 0.75)
    weights = (good_mass, 1 - good_mass)
    joint = JointDistributionArtifact(
        DistributionIdentity(
            semantic="causal_functional_posterior",
            quantities=(q,),
            alignment="joint",
            source_id="risk",
            provider_id="fixture",
            rng_id="exact",
            snapshot_id="risk-v1",
            causal_contract_id="risk-contract",
        ),
        np.array(probabilities).reshape(2, 1),
        weights=weights,
    )
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (q,), decision.x(0) * 0),
            decision.Action("act", (q,), decision.x(0) * 0 + 1),
        ),
        target_population="target",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
        constraints=(
            decision.Constraint(
                "safety",
                decision.x(0),
                0.5,
                "probability",
                min_probability=0.65,
                applies_to=("act",) if fallback else (),
            ),
        ),
    )
    valuation = design.DesignDecision.from_contract(terminal, prior=joint, state=q)
    prior_id = valuation.retained_prior_identity
    assert prior_id is not None
    signal = design.SignalSpec(prior_id, q, q, ("risk-follow-up",))
    sizes = (1, 2)
    candidates = [
        design.Candidate(f"n{n}", n, design.BinomialSignal(), cost=0, cost_unit="utility")
        for n in sizes
    ]
    return valuation, signal, candidates, probabilities, weights


def _enumerated_value(probabilities, weights, n):
    prior = float(weights[0] >= 0.65)
    after = 0.0
    for k in range(n + 1):
        masses = [
            w * math.comb(n, k) * p**k * (1 - p) ** (n - k)
            for w, p in zip(weights, probabilities, strict=True)
        ]
        total = sum(masses)
        if masses[0] / total >= 0.65:
            after += total
    return after - prior, weights[0] - prior


@pytest.mark.parametrize("good_mass", [0.55, 0.7])
def test_original_constraint_is_rechecked_after_each_study_signal(good_mass):
    valuation, signal, candidates, p, weights = _problem(good_mass)
    ranking = design.rank_designs(candidates, decision=valuation, signal=signal)
    expected = {f"n{n}": _enumerated_value(p, weights, n) for n in (1, 2)}
    for row in ranking.candidates:
        assert (row.evsi, row.evpi) == pytest.approx(expected[row.id])
    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data, expected_identity=ranking.expectation(), retained_identity=artifact_identity(data)
        )
    )
    for row in replay.entries:
        assert (row.evsi, row.evpi) == pytest.approx(expected[row.id])


def test_a_possible_outcome_with_no_feasible_action_refuses():
    valuation, signal, candidates, _, _ = _problem(0.7, fallback=False)
    with pytest.raises(CausalError):
        design.rank_designs(candidates, decision=valuation, signal=signal)
