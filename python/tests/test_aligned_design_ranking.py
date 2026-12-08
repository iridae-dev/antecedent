"""A signal updates a joint prior without rearranging the terminal utilities."""

from dataclasses import replace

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


@pytest.mark.parametrize("weights", [None, (0.3, 0.2, 0.4, 0.1), (0.0, 0.4, 0.6, 0.0)])
def test_study_ranking_replays_the_full_joint_utility_on_repeated_signal_states(weights):
    measured = ScientificQuantity(
        variable_id="response",
        variable_name="Response",
        role="outcome",
        units="probability",
        population_id="target",
        regime_id="active",
        horizon=0,
        functional_id="mean",
        transform_id="identity",
    )
    consequential = replace(
        measured, variable_id="benefit", variable_name="Benefit", units="points"
    )
    identity = DistributionIdentity(
        semantic="causal_functional_posterior",
        quantities=(measured, consequential),
        alignment="joint",
        source_id="prior-evidence",
        provider_id="declared-prior",
        rng_id="deterministic_exact",
        snapshot_id="baseline",
        causal_contract_id="declared-joint-contract",
    )
    law = JointDistributionArtifact(
        identity,
        np.array([[0.25, -8], [0.25, 0], [0.75, 4], [0.75, 0]], dtype=float),
        weights=weights,
    )
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", (measured,), decision.x(0) * 0),
            decision.Action("act", (measured, consequential), decision.x(0) * decision.x(1)),
        ),
        target_population="target",
        utility_units="points",
        criterion=decision.Criterion.expected_utility(),
    )
    prospective = design.DesignDecision.from_contract(terminal, prior=law, state=measured)
    retained = prospective.retained_prior_identity
    assert retained is not None
    signal = design.SignalSpec(retained, measured, measured, ("binary-study",))
    candidate = design.Candidate("study", 1, design.BinomialSignal(), cost=0, cost_unit="points")
    ranking = design.rank_designs([candidate], decision=prospective, signal=signal)

    # Prior row utilities are (-2, 0, 3, 0), so act is worth 1/4 ex ante.
    # A success leads to act with probability-weighted value 7/16. A failure
    # leads to hold. Perfect information instead yields 3/4.
    row = ranking.candidates[0]
    prior = np.array(weights if weights is not None else (0.25,) * 4)
    utility = np.array([-2.0, 0.0, 3.0, 0.0])
    p = np.array([0.25, 0.25, 0.75, 0.75])
    current = max(0.0, float(prior @ utility))
    after = sum(max(0.0, float((prior * likelihood) @ utility)) for likelihood in (p, 1 - p))
    perfect = float(prior @ np.maximum(utility, 0.0))
    assert row.evsi == pytest.approx(after - current)
    assert row.evpi == pytest.approx(perfect - current)
    data = bytes(ranking.export())
    replay = require_success(
        design.consume(
            data,
            expected_identity=ranking.expectation(),
            retained_identity=artifact_identity(data),
        )
    )
    assert replay.entries[0].evsi == pytest.approx(row.evsi)
    assert replay.entries[0].evpi == pytest.approx(row.evpi)
    with pytest.raises(CausalError, match="retained aligned prior"):
        design.rank_designs(
            [candidate], decision=prospective, signal=replace(signal, prior_id="other-prior")
        )
    with pytest.raises(CausalError, match="joint draws"):
        design.DesignDecision.from_contract(
            terminal,
            prior=JointDistributionArtifact(
                replace(identity, alignment="independent_marginals"), np.asarray(law)
            ),
            state=measured,
        )
