"""An adaptive participant result replays into the decision it was proposed for."""

import math
from dataclasses import replace

import numpy as np
import pytest
from antecedent import Admg, decision, design, proposal_arrival, proposals, repair
from antecedent import adaptive_inference as ai
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.joint_distribution import DistributionIdentity, JointDistributionArtifact

from test_adaptive_binary_family import (
    RHO,
    TRUTH,
    arm_log_density,
    declaration,
    exact_moments,
    histograms,
)
from test_adaptive_participant_source import proof
from test_proposals import experiment, semantic_ids


def shared_correlation_oracle(procedure, counts):
    """Integrate the beta-binomial likelihood over all arms and the shared rho."""
    log_weights, conditional = [], []
    for rho in (np.arange(200) + 0.5) / 200:
        total, per_arm = 0.0, []  # uniform Beta(1, 1) prior on rho
        for arm in range(3):
            p, log_density = arm_log_density(procedure.priors[arm], counts[arm], float(rho), 2001)
            peak = log_density.max()
            weight = np.exp(log_density - peak)
            total += peak + math.log(weight.sum() / len(p))
            weight /= weight.sum()
            per_arm.append((float(weight @ p), float(weight @ (p * p))))
        log_weights.append(total)
        conditional.append(per_arm)
    weights = np.exp(np.array(log_weights) - max(log_weights))
    weights /= weights.sum()
    conditional = np.array(conditional)
    means = weights @ conditional[:, :, 0]
    seconds = weights @ conditional[:, :, 1]
    cross = weights @ (conditional[:, 0, 0] * conditional[:, 1, 0])
    return means, seconds, float(cross)


def adaptive_arrival_fixture(
    early_stop=False,
    sample_count="exact",
    representation="mean",
    correlation=RHO,
    joint_arms=False,
    correlated_case=False,
):
    # Zero delay makes every participant's follow-up available at the final look.
    cap = 30 if correlated_case else (300 if early_stop else 200)
    rho_prior = ai.CorrelationPrior(alpha=1.0, beta=1.0) if correlation is None else None
    procedure = ai.ParticipantProcedure.declare(
        declaration(
            lag_looks=0,
            correlation=correlation,
            **({"correlation_prior": rho_prior} if rho_prior else {}),
            **(
                {"enrolment": (15, 15), "borrowing": (ai.ArmPrior(),) * 3}
                if correlated_case
                else {}
            ),
            **({"enrolment": (150, 150)} if early_stop else {}),
            decisions=ai.ParticipantDecisions(
                loss_threshold=0.01 if early_stop else 1e-12, participant_cap=cap
            ),
        )
    )
    history = procedure.simulate_history(
        (0.2, 0.8, 0.5) if correlated_case else ((0.1, 0.9, 0.1) if early_stop else TRUTH),
        seed=2 if correlated_case else 12,
        **({"true_correlation": 0.65} if correlation is None else {}),
    )
    enrolled = 150 if early_stop else cap
    assert len(history.arms) == enrolled
    assert all(value is not None for value in history.successes)
    source = proof(history, [f"participant-{i}" for i in range(enrolled)])
    session = procedure.prepare_session("trial", ("control", "low", "high"), history, source=source)
    artifact = session.export(paradigm="bayesian_posterior", procedure=procedure)
    final = procedure.read_history(history).looks[-1]
    posterior = final["posterior"]["mean"]
    contrast = posterior[1] - posterior[0]

    # Independent quadrature over the declared beta-binomial likelihood checks
    # the numerical value, rather than merely copying the replayed reading.
    counts = histograms(history, len(history.batches) - 1, 0)
    if correlation is None:
        truth, second, cross = shared_correlation_oracle(procedure, counts)
        moments = [(truth[i], math.sqrt(second[i] - truth[i] ** 2)) for i in (0, 1)]
    else:
        moments = [exact_moments(procedure.priors[arm], counts[arm], correlation) for arm in (0, 1)]
        truth = [moment[0] for moment in moments]
        cross = truth[0] * truth[1]
    assert contrast == pytest.approx(truth[1] - truth[0], abs=2e-5)

    graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
    failure = repair.HedgeContract(graph, "x", "y", "source", ["x", "y"])
    quantity = failure.trial_contrast_quantity(outcome_units="probability")
    active = replace(quantity, regime_id="do(x=1)", functional_id="mean")
    control = replace(quantity, regime_id="do(x=0)", functional_id="mean")
    plan = proposal_arrival.AdaptiveArrivalPlan(
        procedure_identity=procedure.identity,
        participant_namespace="trial-cohort",
        participant_cap=cap,
        control_arm=0,
        active_arm=1,
        quantity=quantity,
        active_quantity=active if joint_arms else None,
        control_quantity=control if joint_arms else None,
        include_contrast=not joint_arms,
    )
    requirement = replace(
        plan.requirement(sample_count=sample_count), representation=representation
    )
    candidate = replace(experiment(), sample_size=cap, arrival_requirement=requirement)
    repaired = repair.repair(failure, [candidate])
    assert repaired.classification(candidate.label) == "verified_sufficient"
    identifier = semantic_ids(repaired)[candidate.label]
    inputs = (active, control) if joint_arms else (quantity,)
    utility = (
        (decision.x(0) - truth[1]) * (decision.x(1) - truth[0])
        if correlated_case
        else (decision.x(0) * decision.x(1) + decision.x(0) * decision.x(0))
    )
    terminal = decision.Contract(
        actions=(
            decision.Action("hold", inputs, decision.x(0) * 0.0),
            decision.Action(
                "act",
                inputs,
                utility if joint_arms else decision.x(0),
            ),
        ),
        target_population="source",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    if joint_arms:
        prior_identity = DistributionIdentity(
            semantic="causal_functional_posterior",
            quantities=inputs,
            alignment="joint",
            source_id="prior",
            provider_id="prior",
            rng_id="prior",
            snapshot_id="prior",
            causal_contract_id="prior",
        )
        prior = JointDistributionArtifact(
            prior_identity, np.array([[0.2, 0.3], [0.4, 0.6], [0.7, 0.5]])
        )
        prospective = design.DesignDecision.from_contract(terminal, prior=prior, state=active)
        signal = design.SignalSpec(prospective.retained_prior_identity, active, active, ("prior",))
        expected = (
            (cross - truth[0] * truth[1])
            if correlated_case
            else (truth[1] * truth[0] + truth[1] ** 2 + moments[1][1] ** 2)
        )
    else:
        prospective = design.DesignDecision.from_contract(
            terminal, prior=design.StatePrior.normal(0.2, 0.04)
        )
        signal = design.SignalSpec("baseline", quantity, quantity, ("host-training",))
        expected = contrast
    ranked = design.rank_designs(
        [
            design.Candidate(
                identifier,
                cap,
                design.BinomialSignal()
                if joint_arms
                else design.GaussianMeanSignal(noise_variance=1.0),
                cost=candidate.cost,
                cost_unit=candidate.cost_unit,
            )
        ],
        decision=prospective,
        signal=signal,
    )
    repair_bytes = bytes(repaired.export())
    ranking_bytes = bytes(ranked.export())
    bundle = proposals.ProposalBundle.build(repair_bytes, ranking_bytes, contract=failure)
    assert bundle.proposal(identifier).arrival_requirement == requirement
    arrived = proposal_arrival.AdaptiveArrivedStudy(
        plan=plan,
        artifact=bytes(artifact.data),
        monitoring_identity=artifact.expectation.identity,
        source_identity=session.participant_source_identity,
        retained_artifact=artifact_identity(artifact.data),
    )
    return (
        bundle,
        identifier,
        arrived,
        terminal,
        repair_bytes,
        ranking_bytes,
        expected,
        plan,
        cap,
        enrolled,
    )


@pytest.mark.parametrize(
    ("early_stop", "sample_count", "representation", "refusal"),
    [
        pytest.param(False, "exact", "mean", None, id="exact-cap"),
        pytest.param(True, "up_to_planned", "mean", None, id="replayed-early-stop"),
        pytest.param(True, "exact", "mean", "planned enrollment", id="exact-requires-cap"),
    ],
)
def test_adaptive_posterior_arrival_recomputes_and_replays_original_decision(
    early_stop, sample_count, representation, refusal
):
    (
        bundle,
        identifier,
        arrived,
        terminal,
        repair_bytes,
        ranking_bytes,
        contrast,
        plan,
        cap,
        _enrolled,
    ) = adaptive_arrival_fixture(early_stop, sample_count, representation)
    if refusal is not None:
        with pytest.raises(CausalError, match=refusal):
            bundle.recompute_decision(identifier, arrived, terminal)
        return
    updated = bundle.recompute_decision(identifier, arrived, terminal)
    assert updated.decision.choice == ("act" if contrast > 0 else "hold")
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    assert values["act"] == pytest.approx(contrast, abs=1e-12)
    assert values["hold"] == pytest.approx(0.0, abs=1e-12)
    assert updated.currentness == "not_checked"

    receipt = bytes(updated.export())
    replay = proposal_arrival.consume_arrival_decision(
        receipt,
        expected_proposal=bundle.identity,
        retained_identity=artifact_identity(receipt),
    )
    assert replay.verdict == updated.decision.verdict
    assert replay.source == updated.decision.source
    assert replay.contract.identity == terminal.identity
    loaded = proposals.ProposalBundle.from_dict(bundle.to_dict())
    originals = {"repair_artifact": repair_bytes, "ranking_artifact": ranking_bytes}
    loaded.verify(repair_bytes, ranking_bytes)
    with pytest.raises(CausalError, match="retained proposal identity"):
        loaded.recompute_decision(identifier, arrived, terminal, **originals)
    reopened = loaded.recompute_decision(
        identifier, arrived, terminal, expected_proposal=bundle.identity, **originals
    )
    assert reopened.decision.source == updated.decision.source

    # These are independently retained identities and proposal-bound premises;
    # changing any of them must not produce a decision.
    for invalid in (
        replace(arrived, source_identity="0" * 64),
        replace(arrived, monitoring_identity="0" * 64),
        replace(arrived, retained_artifact="0" * 64),
        replace(arrived, artifact=arrived.artifact + b"x"),
        replace(arrived, plan=replace(plan, active_arm=2)),
        replace(arrived, plan=replace(plan, participant_namespace="other")),
        replace(arrived, plan=replace(plan, participant_cap=cap + 1)),
    ):
        with pytest.raises(CausalError):
            bundle.recompute_decision(identifier, invalid, terminal)


def test_independent_adaptive_joint_posterior_replays():
    bundle, identifier, arrived, terminal, _, _, contrast, _, _, _ = adaptive_arrival_fixture(
        representation="joint_draws", correlation=0.0
    )
    updated = bundle.recompute_decision(identifier, arrived, terminal)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    # Finite product midpoint quadrature approximates the continuous posterior.
    assert values["act"] == pytest.approx(contrast, abs=0.002)
    receipt = bytes(updated.export())
    replay = proposal_arrival.consume_arrival_decision(
        receipt, expected_proposal=bundle.identity, retained_identity=artifact_identity(receipt)
    )
    assert bytes(replay.source.export("adaptive")) == bytes(
        updated.decision.source.export("adaptive")
    )


@pytest.mark.parametrize("correlation", [0.0, RHO, None], ids=["zero", "fixed", "estimated"])
def test_adaptive_aligned_arm_rates_support_nonlinear_decision_and_replay(correlation):
    from antecedent import arrival_ledger
    from antecedent import evidence_ledger as el
    from antecedent.outcomes import require_success

    (
        bundle,
        identifier,
        arrived,
        terminal,
        repair_bytes,
        ranking_bytes,
        oracle,
        plan,
        _,
        enrolled,
    ) = adaptive_arrival_fixture(
        representation="joint_draws",
        correlation=correlation,
        joint_arms=True,
        correlated_case=correlation != 0.0,
    )
    assert plan.requirement(representation="joint_draws").quantities == (
        plan.active_quantity,
        plan.control_quantity,
    )
    with_contrast = replace(plan, include_contrast=True)
    assert with_contrast.identity != plan.identity
    assert with_contrast.requirement(representation="joint_draws").quantities == (
        plan.active_quantity,
        plan.control_quantity,
        plan.quantity,
    )
    updated = bundle.recompute_decision(identifier, arrived, terminal)
    values = {row.id: row.expected_utility for row in updated.decision.actions}
    if correlation is None:
        # Independent marginal pairing would have zero centered cross moment.
        assert oracle < -0.00015
        assert updated.decision.choice == "hold"
        assert values["act"] == pytest.approx(oracle, abs=0.00006)
    elif correlation == 0.0:
        assert values["act"] == pytest.approx(oracle, abs=0.002)
    else:
        assert values["act"] == pytest.approx(oracle, abs=0.00006)
    receipt = bytes(updated.export())
    replay = proposal_arrival.consume_arrival_decision(
        receipt, expected_proposal=bundle.identity, retained_identity=artifact_identity(receipt)
    )
    assert bytes(replay.source.export("adaptive")) == bytes(
        updated.decision.source.export("adaptive")
    )
    ledger = el.EvidenceLedger()
    binding, delivered = arrival_ledger.register_arrival_decision(
        ledger,
        bundle,
        identifier,
        arrived,
        terminal,
        repair_artifact=repair_bytes,
        ranking_artifact=ranking_bytes,
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(repair_bytes),
        retained_ranking=artifact_identity(ranking_bytes),
        observations=el.rows("trial-cohort", (f"participant-{i}" for i in range(enrolled))),
    )
    assert (
        arrival_ledger.current_arrival_decision(
            ledger,
            binding,
            delivered,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        ).verdict
        == replay.verdict
    )
    require_success(ledger.revise_source(el.SourceRevision.withdraw(binding.source, "withdrawn")))
    with pytest.raises(CausalError, match="no longer current"):
        arrival_ledger.current_arrival_decision(
            ledger,
            binding,
            delivered,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        )
    historical = proposal_arrival.consume_arrival_decision(
        receipt,
        expected_proposal=bundle.identity,
        retained_identity=artifact_identity(receipt),
    )
    assert historical.verdict == replay.verdict


def test_adaptive_arm_coordinates_refuse_realized_outcome_demand():
    _, _, _, _, _, _, _, plan, _, _ = adaptive_arrival_fixture(
        representation="joint_draws", correlation=0.0, joint_arms=True
    )
    predictive = replace(
        plan, active_quantity=replace(plan.active_quantity, functional_id="outcome")
    )
    with pytest.raises(CausalError, match="arm-rate quantity"):
        _ = predictive.identity
