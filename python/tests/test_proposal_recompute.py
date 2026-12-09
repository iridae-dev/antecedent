"""A fixed randomized study changes the decision whose proposal valued it."""

import asyncio
from dataclasses import replace

import pytest
from antecedent import (
    Admg,
    CancellationToken,
    Execution,
    ResourceLimits,
    aio,
    decision,
    design,
    propagation_chain,
    proposals,
    repair,
)
from antecedent.artifacts import artifact_identity
from antecedent.errors import (
    CausalCancelledError,
    CausalError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.outcomes import require_success
from antecedent.proposal_arrival import consume_arrival, consume_arrival_decision

from test_proposal_arrival import EXPECTED, arrived_study
from test_proposals import experiment, semantic_ids


def test_arrival_artifact_is_admitted_against_the_memory_limit_not_a_byte_count():
    from antecedent import Execution, ResourceLimits
    from antecedent.errors import CausalResourceError, CausalValueError

    starved = Execution(limits=ResourceLimits(memory_bytes=1024))
    with pytest.raises((CausalResourceError, CausalValueError)):
        consume_arrival(b"x" * 4096, expected_proposal="bad", execution=starved)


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
    joined = bytes(updated.export())
    joined_id = artifact_identity(joined)
    replay = consume_arrival_decision(
        joined, expected_proposal=bundle.identity, retained_identity=joined_id
    )
    assert replay.verdict == updated.decision.verdict
    assert replay.contract.identity == terminal.identity
    assert replay.source == updated.decision.source
    assert updated.currentness == "not_checked"
    with pytest.raises(CausalValueError):
        consume_arrival_decision(joined, expected_proposal="wrong", retained_identity=joined_id)
    with pytest.raises(CausalError):
        consume_arrival_decision(
            joined + b"x", expected_proposal=bundle.identity, retained_identity=joined_id
        )

    async def stream_recomputation():
        # Replay must admit the original repair's declared memory bound.
        execution = Execution(threads=1, limits=ResourceLimits(memory_bytes=256 * 1024 * 1024))
        events = [
            event
            async for event in aio.stream_operation(
                bundle.recompute_decision,
                identifier,
                study,
                terminal,
                execution=execution,
                stages=True,
            )
        ]
        stages = [event for event in events if isinstance(event, aio.Stage)]
        assert [event.name for event in stages] == [
            "proposal_arrival.validated",
            "proposal_arrival.estimated",
            "proposal_arrival.contrast",
            "proposal_arrival.decision",
        ]
        assert stages[0].payload == {"proposal_identity": bundle.identity}
        assert any(isinstance(event, aio.Progress) and event.fraction == 1 for event in events)
        assert isinstance(events[-1], aio.OperationResult)
        assert events[-1].value.contrast == updated.contrast
        assert events[-1].value.decision.choice == updated.decision.choice

        token = CancellationToken()

        def cancel_after_estimation(name, payload):
            if name == "proposal_arrival.estimated":
                assert payload["active_identity"] == updated.active.identity
                token.cancel()

        cancelled = []
        cancelling = Execution(
            cancel=token, limits=execution.limits, on_stage=cancel_after_estimation
        )
        available = cancelling._handle.available_memory_bytes
        with pytest.raises(CausalCancelledError):
            async for event in aio.stream_operation(
                bundle.recompute_decision,
                identifier,
                study,
                terminal,
                execution=cancelling,
            ):
                cancelled.append(event)
        assert not any(isinstance(event, aio.OperationResult) for event in cancelled)
        assert cancelling._handle.available_memory_bytes == available

    asyncio.run(stream_recomputation())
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


def test_fallback_to_arrived_decision_across_workers(tmp_path):
    """The serialized failure and retained producer artifacts survive worker boundaries."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import antecedent as ant
    import numpy as np
    from antecedent.fallback import described

    graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
    data = {
        "x": np.tile([0.0, 1.0], 125),
        "y": np.tile([0.0, 1.0, 1.0, 0.0], 62).tolist() + [0.0, 1.0],
    }
    outcome = ant.analyze(
        data, graph=graph, query=ant.AverageEffect("x", "y"), on_refusal="describe"
    )
    assert outcome.refusal is not None
    needs = described(outcome).evidence_plan
    handoff = needs.to_dict()
    failure_identity = needs.contract.contract_id
    assert handoff["handoff_version"] == 1
    (tmp_path / "handoff.json").write_text(json.dumps(handoff), encoding="utf-8")
    paths = [str(Path(__file__).parent)]
    if existing_path := os.environ.get("PYTHONPATH"):
        paths.append(existing_path)
    worker_env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}

    producer = r"""
import json, sys
from pathlib import Path
from antecedent import decision, design, proposals, repair
from antecedent.outcomes import require_success
from antecedent.artifacts import artifact_identity

root = Path(sys.argv[1])
wire = json.loads((root / "handoff.json").read_text())
frozen = repair.FailureContract.from_dict(wire["contract"])
assert frozen.contract_id == sys.argv[2]
generation = repair.CandidateGeneration.from_dict(wire["candidate_generation"])
assert generation == repair.generate_candidates(frozen)
template = next(
    t
    for t in generation.templates
    if t.kind == "experiment" and t.interventions == ("x",) and "y" in t.measured
)
candidate = template.complete(
    label="trial",
    sample_size=500,
    recruitment="consecutive patients",
    timing="baseline",
    unit="patient",
    cost=3,
    cost_unit="USD",
    sample_budget=500,
    feasible=True,
    experiment_assignment="independent_fixed",
    host_design_id="host:fixed-ab",
)
plan = require_success(design.evidence_plan(frozen, [candidate]))
assert any(o.gate == "verified_sufficient" for o in plan.options)
hedge = repair.HedgeContract(
    frozen.graph, frozen.treatment, frozen.outcome, frozen.population, frozen.observed
)
repaired = repair.repair(hedge, [candidate])
assert repaired.classification("trial") == "verified_sufficient"
identifier = next(row.candidates[0] for row in repaired.table if row.labels == ("trial",))
effect = hedge.trial_contrast_quantity(outcome_units="rate")
terminal = decision.Contract(
    actions=(
        decision.Action("launch", (effect,), decision.x(0) * 0.0),
        decision.Action("delay", (effect,), decision.x(0) - 0.3),
    ),
    target_population=frozen.population,
    utility_units="utility",
    criterion=decision.Criterion.expected_utility(),
)
prospective = design.DesignDecision.from_contract(
    terminal, prior=design.StatePrior.normal(0.2, 0.04)
)
signal = design.SignalSpec("baseline", effect, effect, ("host-training",))
ranked = design.rank_designs(
    [
        design.Candidate(
            identifier,
            candidate.sample_size,
            design.GaussianMeanSignal(noise_variance=1.0),
            cost=candidate.cost,
            cost_unit=candidate.cost_unit,
        )
    ],
    decision=prospective,
    signal=signal,
)
assert ranked.bayes_action == "launch"
repair_bytes, ranking_bytes = bytes(repaired.export()), bytes(ranked.export())
bundle = proposals.ProposalBundle.build(repair_bytes, ranking_bytes, contract=hedge)
(root / "repair.bin").write_bytes(repair_bytes)
(root / "ranking.bin").write_bytes(ranking_bytes)
(root / "bundle.json").write_text(json.dumps(bundle.to_dict()))
print(
    json.dumps(
        {
            "proposal": bundle.identity,
            "candidate": identifier,
            "repair": artifact_identity(repair_bytes),
            "ranking": artifact_identity(ranking_bytes),
            "decision": terminal.identity,
        }
    )
)
"""
    first = subprocess.run(
        [sys.executable, "-c", producer, str(tmp_path), failure_identity],
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    trusted = json.loads(first.stdout)
    trusted["failure"] = failure_identity

    arrival = r"""
import json, sys
from pathlib import Path
from dataclasses import replace
from antecedent import decision, proposals, repair
from antecedent.artifacts import artifact_identity
from test_proposal_arrival import arrived_study

root = Path(sys.argv[1])
trusted = json.loads(sys.argv[2])
wire = json.loads((root / "handoff.json").read_text())
frozen = repair.FailureContract.from_dict(wire["contract"])
assert frozen.contract_id == trusted["failure"]
hedge = repair.HedgeContract(
    frozen.graph, frozen.treatment, frozen.outcome, frozen.population, frozen.observed
)
repair_bytes, ranking_bytes = (
    (root / "repair.bin").read_bytes(),
    (root / "ranking.bin").read_bytes(),
)
assert (
    artifact_identity(repair_bytes) == trusted["repair"]
    and artifact_identity(ranking_bytes) == trusted["ranking"]
)
bundle = proposals.ProposalBundle.from_dict(json.loads((root / "bundle.json").read_text()))
assert bundle.identity == trusted["proposal"]
bundle.verify(repair_bytes, ranking_bytes)
study = arrived_study(frozen.graph, "hedge")
env = study.catalog.environments[0]
env = replace(
    env,
    identity=frozen.population,
    variables=tuple(replace(v, unit="rate") if v.name == "y" else v for v in env.variables),
)
catalog = replace(
    study.catalog,
    environments=(env,),
    regimes=tuple(replace(r, population=frozen.population) for r in study.catalog.regimes),
)
study = replace(
    study,
    catalog=catalog,
    arrived_laws=tuple(replace(law, population=frozen.population) for law in study.arrived_laws),
)
effect = hedge.trial_contrast_quantity(outcome_units="rate")
terminal = decision.Contract(
    actions=(
        decision.Action("launch", (effect,), decision.x(0) * 0.0),
        decision.Action("delay", (effect,), decision.x(0) - 0.3),
    ),
    target_population=frozen.population,
    utility_units="utility",
    criterion=decision.Criterion.expected_utility(),
)
updated = bundle.recompute_decision(
    trusted["candidate"],
    study,
    terminal,
    failure=hedge,
    repair_artifact=repair_bytes,
    ranking_artifact=ranking_bytes,
)
assert updated.decision.choice == "delay"
for name, arm in (("active", updated.active), ("control", updated.control)):
    (root / (name + ".bin")).write_bytes(bytes(arm.export()))
(root / "contrast.bin").write_bytes(bytes(updated.contrast_program.export()))
(root / "joined.bin").write_bytes(bytes(updated.export()))
retained = {
    name: artifact_identity((root / (name + ".bin")).read_bytes())
    for name in ("active", "control", "contrast", "joined")
}
print(
    json.dumps(
        {
            "choice": updated.decision.choice,
            "contrast": updated.contrast,
            "active": updated.active.identity,
            "control": updated.control.identity,
            "program": updated.contrast_program.identity,
            "retained": retained,
        }
    )
)
"""
    second = subprocess.run(
        [sys.executable, "-c", arrival, str(tmp_path), json.dumps(trusted)],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=30,
        env=worker_env,
    )
    delivered = json.loads(second.stdout)
    assert delivered["choice"] == "delay"
    assert delivered["contrast"] == pytest.approx(EXPECTED["contrast"])
    identities = delivered["retained"]
    replay = r"""
import json, sys
from pathlib import Path
from antecedent.proposal_arrival import consume_arrival, consume_arrival_decision
from antecedent.propagation_chain import consume_propagation_chain
from antecedent.outcomes import require_success
from antecedent import decision, repair
from antecedent.results.sources import MeanSource

root = Path(sys.argv[1])
trusted = json.loads(sys.argv[2])
retained = json.loads(sys.argv[3])
expected = json.loads(sys.argv[4])
arms = {}
for name in ("active", "control"):
    arms[name] = consume_arrival(
        (root / (name + ".bin")).read_bytes(),
        expected_proposal=trusted["proposal"],
        retained_identity=retained[name],
    )
    assert arms[name].identity == expected[name]
program = require_success(
    consume_propagation_chain(
        (root / "contrast.bin").read_bytes(),
        expected_identity=expected["program"],
        retained_identity=retained["contrast"],
    )
)
frozen = repair.FailureContract.from_dict(
    json.loads((root / "handoff.json").read_text())["contract"]
)
assert frozen.contract_id == trusted["failure"]
hedge = repair.HedgeContract(
    frozen.graph, frozen.treatment, frozen.outcome, frozen.population, frozen.observed
)
effect = hedge.trial_contrast_quantity(outcome_units="rate")
terminal = decision.Contract(
    actions=(
        decision.Action("launch", (effect,), decision.x(0) * 0.0),
        decision.Action("delay", (effect,), decision.x(0) - 0.3),
    ),
    target_population=frozen.population,
    utility_units="utility",
    criterion=decision.Criterion.expected_utility(),
)
assert terminal.identity == trusted["decision"]
from antecedent.errors import CausalError
joined = (root / "joined.bin").read_bytes()
result = consume_arrival_decision(joined, expected_proposal=trusted["proposal"], retained_identity=retained["joined"])
assert result.contract.identity == terminal.identity
for data, proposal in ((joined + b"x", trusted["proposal"]), (joined, "wrong")):
    try:
        consume_arrival_decision(data, expected_proposal=proposal, retained_identity=retained["joined"])
    except CausalError:
        pass
    else:
        raise AssertionError("modified arrival receipt was accepted")
choice = result.choice
print(json.dumps({"contrast": program.answer.value("mean"), "choice": choice}))
"""
    third = subprocess.run(
        [
            sys.executable,
            "-c",
            replay,
            str(tmp_path),
            json.dumps(trusted),
            json.dumps(identities),
            json.dumps(delivered),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    replayed = json.loads(third.stdout)
    assert replayed["contrast"] == pytest.approx(delivered["contrast"])
    assert replayed["choice"] == delivered["choice"]
    identities["active"] = identities["control"]
    rejected = subprocess.run(
        [
            sys.executable,
            "-c",
            replay,
            str(tmp_path),
            json.dumps(trusted),
            json.dumps(identities),
            json.dumps(delivered),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert rejected.returncode != 0
    assert "retained" in rejected.stderr.lower()
