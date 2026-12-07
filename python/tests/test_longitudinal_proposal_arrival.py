"""A proposed full-history study arrives as its actual aligned posterior law."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from antecedent import (
    Dag,
    decision,
    design,
    evidence_ledger,
    joint_panel,
    proposal_arrival,
    proposals,
    repair,
)
from antecedent.arrival_ledger import (
    ArrivalLedgerBinding,
    current_arrival_decision,
    register_arrival_decision,
)
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success

from test_proposals import observation, semantic_ids


def test_longitudinal_joint_arrival_replays_original_nonlinear_decision():
    design_spec = {
        "worlds": [["control", [0, 0]], ["active", [1, 1]]],
        "sequential_exchangeability": "observed full history suffices for both assignments",
        "consistency": "assignment codes identify the declared treatment versions",
        "sampling_population": "source",
    }
    prior = {
        "covariate_states": [[0, 1], [0, 1]],
        "outcome_values": [0.0, 1.0],
        "concentration": 1.0,
        "draws": 256,
        "seed": 31,
    }
    episodes = [
        {
            "id": f"{l0}-{a0}-{l1}-{a1}-{r}",
            "covariates": [l0, l1],
            "assignments": [a0, a1],
            "outcome": float((a0 + a1 + l1 + r) % 2),
        }
        for l0, a0, l1, a1, r in product(range(2), range(2), range(2), range(2), range(4))
    ]
    quantities = tuple(
        ScientificQuantity(
            variable_id="y",
            variable_name="y",
            role="outcome",
            units="probability",
            population_id="source",
            regime_id=f"schedule:{world}",
            horizon=2,
            functional_id="mean",
        )
        for world in ("control", "active")
    )
    plan = proposal_arrival.LongitudinalArrivalPlan(
        treatment_variable="x",
        history_variables=("z", "z"),
        design=design_spec,
        prior=prior,
        quantities=quantities,
        observation_namespace="episodes",
    )
    graph = Dag.from_edges(["x", "y", "z", "w"], [("z", "x"), ("z", "y"), ("x", "y")])
    failure = repair.BackdoorContract(
        graph=graph, treatment="x", outcome="y", population="source", observed=["x", "y"]
    )
    candidate = replace(
        observation("cohort", ["x", "y", "z"], 3, population="source"),
        sample_size=len(episodes),
        arrival_requirement=plan.requirement(),
    )
    repaired = repair.repair(failure, [candidate])
    assert repaired.classification(candidate.label) == "verified_sufficient"
    identifier = semantic_ids(repaired)[candidate.label]
    contract = decision.Contract(
        actions=(
            decision.Action("hold", quantities, decision.x(0) * 0.0),
            decision.Action("act", quantities, decision.x(0) * decision.x(1) - 0.2),
        ),
        target_population="source",
        horizon=2,
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    prior_identity = DistributionIdentity(
        semantic="causal_functional_posterior",
        quantities=quantities,
        alignment="joint",
        source_id="prospective-prior",
        provider_id="prior-provider",
        rng_id="prior-rng",
        snapshot_id="prior-snapshot",
        causal_contract_id="prior-contract",
    )
    joint_prior = JointDistributionArtifact(
        prior_identity, np.array([[0.2, 0.7], [0.3, 0.5], [0.6, 0.2], [0.7, 0.8]], dtype=np.float64)
    )
    valuation = design.DesignDecision.from_contract(
        contract, prior=joint_prior, state=quantities[0]
    )
    assert valuation.retained_prior_identity is not None
    signal = design.SignalSpec(
        valuation.retained_prior_identity, quantities[0], quantities[0], ("prior",)
    )
    ranked = design.rank_designs(
        [
            design.Candidate(
                identifier,
                len(episodes),
                design.BinomialSignal(),
                cost=candidate.cost,
                cost_unit=candidate.cost_unit,
            )
        ],
        decision=valuation,
        signal=signal,
    )
    bundle = proposals.ProposalBundle.build(
        bytes(repaired.export()), bytes(ranked.export()), contract=failure
    )

    recipe = {"kind": "longitudinal", "design": design_spec, "episodes": episodes}
    compiled = joint_panel.prepare_native_joint_design(recipe)
    native = require_success(
        compiled.execute({"inference": "longitudinal_dirichlet", "prior": prior})
    )
    rows = np.asarray(native.report()["law"]["Moments"]["Bayesian"]["draws"], dtype=np.float64)
    expected_utility = float(np.mean(rows[:, 0] * rows[:, 1] - 0.2))
    artifact = bytes(native.export())
    arrival = proposal_arrival.LongitudinalArrivedStudy(
        plan=plan, artifact=artifact, retained_artifact=artifact_identity(artifact)
    )
    result = bundle.recompute_decision(identifier, arrival, contract)
    utilities = {row.id: row.expected_utility for row in result.decision.actions}
    assert utilities["act"] == pytest.approx(expected_utility, abs=1e-12)
    assert utilities["hold"] == pytest.approx(0.0, abs=1e-12)
    assert result.decision.choice == ("act" if expected_utility > 0 else "hold")
    assert np.asarray(result.decision.source) == pytest.approx(rows)
    assert result.currentness == "not_checked"

    ledger = evidence_ledger.EvidenceLedger()
    keys = evidence_ledger.rows("episodes", [episode["id"] for episode in episodes])
    ledger_args = dict(
        repair_artifact=bytes(repaired.export()),
        ranking_artifact=bytes(ranked.export()),
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(bytes(repaired.export())),
        retained_ranking=artifact_identity(bytes(ranked.export())),
    )
    with pytest.raises(CausalError, match="replayed episodes"):
        register_arrival_decision(
            ledger,
            bundle,
            identifier,
            arrival,
            contract,
            observations=keys[:-1] + (("episodes", "wrong"),),
            **ledger_args,
        )
    assert not ledger.sources
    binding, registered = register_arrival_decision(
        ledger, bundle, identifier, arrival, contract, observations=keys, **ledger_args
    )
    restored = ArrivalLedgerBinding.from_dict(binding.to_dict())
    head = ledger.head
    current = current_arrival_decision(
        ledger, restored, registered, retained_binding=binding.identity, expected_head=head
    )
    assert current.verdict == result.decision.verdict
    require_success(
        ledger.revise_source(evidence_ledger.SourceRevision.withdraw(binding.source, "withdrawn"))
    )
    with pytest.raises(CausalError, match="no longer current"):
        current_arrival_decision(
            ledger,
            binding,
            registered,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        )
    historical = proposal_arrival.consume_arrival_decision(
        bytes(registered.export()),
        expected_proposal=bundle.identity,
        retained_identity=binding.receipt_artifact,
    )
    assert historical.verdict == current.verdict

    receipt = bytes(result.export())
    replay = proposal_arrival.consume_arrival_decision(
        receipt, expected_proposal=bundle.identity, retained_identity=artifact_identity(receipt)
    )
    assert replay.verdict == result.decision.verdict
    assert np.asarray(replay.source) == pytest.approx(rows)
    reloaded = proposals.ProposalBundle.from_dict(bundle.to_dict())
    again = reloaded.recompute_decision(
        identifier,
        arrival,
        contract,
        failure=failure,
        repair_artifact=bytes(repaired.export()),
        ranking_artifact=bytes(ranked.export()),
        expected_proposal=bundle.identity,
    )
    assert again.decision.verdict == result.decision.verdict
    for invalid in (
        replace(arrival, retained_artifact="0" * 64),
        replace(arrival, artifact=artifact + b"x"),
        replace(arrival, plan=replace(plan, quantities=tuple(reversed(quantities)))),
        replace(arrival, plan=replace(plan, treatment_variable="other")),
        replace(arrival, plan=replace(plan, prior={**prior, "seed": 32})),
        replace(
            arrival,
            plan=replace(plan, quantities=(quantities[0], replace(quantities[1], units="rate"))),
        ),
    ):
        with pytest.raises(CausalError):
            bundle.recompute_decision(identifier, invalid, contract)

    # A fully replayable producer with one fewer independent episode is still
    # not the study with the exact enrollment bound in the original proposal.
    shorter = joint_panel.prepare_native_joint_design({**recipe, "episodes": episodes[:-1]})
    shorter_result = require_success(
        shorter.execute({"inference": "longitudinal_dirichlet", "prior": prior})
    )
    shorter_bytes = bytes(shorter_result.export())
    with pytest.raises(CausalError):
        bundle.recompute_decision(
            identifier,
            replace(
                arrival, artifact=shorter_bytes, retained_artifact=artifact_identity(shorter_bytes)
            ),
            contract,
        )

    # A scalar prospective prior is not an aligned joint ranking, even when
    # this other contract happens to read just one of the delivered coordinates.
    scalar_contract = decision.Contract(
        actions=(
            decision.Action("hold", (quantities[0],), decision.x(0) * 0.0),
            decision.Action("act", (quantities[0],), decision.x(0) - 0.2),
        ),
        target_population="source",
        horizon=2,
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    scalar = design.DesignDecision.from_contract(
        scalar_contract, prior=design.StatePrior.normal(0.5, 0.1)
    )
    scalar_rank = design.rank_designs(
        [
            design.Candidate(
                identifier,
                len(episodes),
                design.GaussianMeanSignal(noise_variance=1.0),
                cost=candidate.cost,
                cost_unit=candidate.cost_unit,
            )
        ],
        decision=scalar,
        signal=design.SignalSpec("scalar", quantities[0], quantities[0], ("prior",)),
    )
    scalar_bundle = proposals.ProposalBundle.build(
        bytes(repaired.export()), bytes(scalar_rank.export()), contract=failure
    )
    with pytest.raises(CausalError, match="aligned"):
        scalar_bundle.recompute_decision(identifier, arrival, scalar_contract)

    # Candidate fields may name an additional history, yet their explicitly
    # declared deliverable can omit it. A sufficient static repair must not
    # turn that missing history into a joint longitudinal source.
    omitted_plan = replace(plan, history_variables=("w", "w"))
    omitted_candidate = replace(
        candidate,
        measured=("x", "y", "z", "w"),
        evidence=(repair.ExpectedEvidence("source", ("x", "y", "z")),),
        arrival_requirement=omitted_plan.requirement(),
    )
    omitted_repair = repair.repair(failure, [omitted_candidate])
    assert omitted_repair.classification(omitted_candidate.label) == "verified_sufficient"
    omitted_id = semantic_ids(omitted_repair)[omitted_candidate.label]
    omitted_rank = design.rank_designs(
        [
            design.Candidate(
                omitted_id,
                len(episodes),
                design.BinomialSignal(),
                cost=omitted_candidate.cost,
                cost_unit=omitted_candidate.cost_unit,
            )
        ],
        decision=valuation,
        signal=signal,
    )
    omitted_bundle = proposals.ProposalBundle.build(
        bytes(omitted_repair.export()), bytes(omitted_rank.export()), contract=failure
    )
    with pytest.raises(CausalError):
        omitted_bundle.recompute_decision(omitted_id, replace(arrival, plan=omitted_plan), contract)
