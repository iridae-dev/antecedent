"""A fixed randomized study changes the decision whose proposal valued it."""

from dataclasses import replace

import pytest
from antecedent import Admg, decision, design, propagation_chain, proposals, repair
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.proposal_arrival import consume_arrival

from test_proposal_arrival import EXPECTED, arrived_study
from test_proposals import experiment, semantic_ids


def test_fixed_trial_recomputes_the_original_point_decision():
    graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
    study = arrived_study(graph, "hedge")
    failure = repair.HedgeContract(study.graph, "x", "y", "source", ["x", "y"])
    candidate = replace(
        experiment(), experiment_assignment="independent_fixed", host_design_id="host:fixed-ab"
    )
    repaired = repair.repair(failure, [candidate])
    assert repaired.classification(candidate.label) == "verified_sufficient"
    identifier = semantic_ids(repaired)[candidate.label]
    effect = failure.trial_contrast_quantity(outcome_units="rate")
    assert effect.regime_id == "contrast:do(x=1)-do(x=0)"
    assert effect.functional_id == "mean_difference"
    terminal = decision.Contract(
        actions=(
            decision.Action("launch", (effect,), decision.x(0) * 0.0),
            decision.Action("delay", (effect,), decision.x(0) - 0.3),
        ),
        target_population="source",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    prospective = design.DesignDecision.from_contract(
        terminal, prior=design.StatePrior.normal(0.2, 0.04)
    )
    signal = design.SignalSpec("baseline", effect, effect, ("host-training",))
    # The prospective model approximates the future contrast as Gaussian.
    # Arrival still evaluates the two actual binary count tables.
    provider = design.GaussianMeanSignal(noise_variance=1.0)
    ranked_candidate = design.Candidate(
        identifier,
        candidate.sample_size,
        provider,
        cost=candidate.cost,
        cost_unit=candidate.cost_unit,
    )
    wrong_horizon = replace(signal, state=replace(effect, horizon=14))
    with pytest.raises(CausalUnsupportedError, match="signal state"):
        design.rank_designs([ranked_candidate], decision=prospective, signal=wrong_horizon)
    ranked = design.rank_designs(
        [ranked_candidate],
        decision=prospective,
        signal=signal,
    )
    assert ranked.bayes_action == "launch"
    repair_bytes, ranking_bytes = bytes(repaired.export()), bytes(ranked.export())
    bundle = proposals.ProposalBundle.build(repair_bytes, ranking_bytes, contract=failure)
    declared = proposals.ArrivedEvidence.regimes(
        [proposals.ArrivedRegime("source", ["y"], interventions=["x"])],
        snapshot_id="trial-snapshot",
        sample_size=candidate.sample_size,
    )
    assert isinstance(bundle.on_arrival(candidate, declared), proposals.Verified)

    with pytest.raises(CausalValueError, match="trial outcome units"):
        bundle.recompute_decision(identifier, study, terminal)
    environment = study.catalog.environments[0]
    study = replace(
        study,
        catalog=replace(
            study.catalog,
            environments=(
                replace(
                    environment,
                    variables=tuple(
                        replace(v, unit="rate") if v.name == "y" else v
                        for v in environment.variables
                    ),
                ),
            ),
        ),
    )
    updated = bundle.recompute_decision(identifier, study, terminal)
    assert updated.active.mean == pytest.approx(EXPECTED["active_mean"])
    assert updated.control.mean == pytest.approx(EXPECTED["control_mean"])
    assert updated.contrast == pytest.approx(EXPECTED["contrast"])
    assert updated.decision.choice == "delay"
    assert updated.decision.source.evidence == (updated.active.identity, updated.control.identity)
    for arm in (updated.active, updated.control):
        stored = bytes(arm.export())
        replay = consume_arrival(
            stored,
            expected_proposal=bundle.identity,
            retained_identity=artifact_identity(stored),
        )
        assert replay.identity == arm.identity
    replayed_contrast = require_success(
        propagation_chain.consume_propagation_chain(
            bytes(updated.contrast_program.export()),
            expected_identity=updated.contrast_program.identity,
        )
    )
    assert replayed_contrast.answer.value("mean") == updated.contrast

    loaded = proposals.ProposalBundle.from_dict(bundle.to_dict())
    recomputed = loaded.recompute_decision(
        identifier,
        study,
        terminal,
        failure=failure,
        repair_artifact=repair_bytes,
        ranking_artifact=ranking_bytes,
    )
    assert recomputed.decision.choice == "delay"
    with pytest.raises(CausalValueError, match="differs from the proposal's valuation"):
        bundle.recompute_decision(identifier, study, replace(terminal, utility_units="usd"))
