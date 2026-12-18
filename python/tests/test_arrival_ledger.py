"""Current use is tied to native ledger standing, while historical replay remains available."""

from dataclasses import replace

import pytest
from antecedent import Admg, Execution, decision, design, evidence_ledger, proposals, repair
from antecedent.arrival_ledger import (
    ArrivalLedgerBinding,
    current_arrival_decision,
    register_arrival_decision,
)
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalSerializationError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.proposal_arrival import consume_arrival, consume_arrival_decision

from container_edit import edit_family
from test_proposal_arrival import arrived_study
from test_proposals import experiment, semantic_ids


def trial(*, tie=False):
    graph = Admg.from_edges(["x", "y"], [("x", "y")], [("x", "y")])
    study = arrived_study(graph, "hedge")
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
    failure = repair.HedgeContract(graph, "x", "y", "source", ["x", "y"])
    candidate = replace(
        experiment(), experiment_assignment="independent_fixed", host_design_id="fixed"
    )
    repaired = repair.repair(failure, [candidate])
    identifier = semantic_ids(repaired)[candidate.label]
    effect = failure.trial_contrast_quantity(outcome_units="rate")
    delay_utility = decision.x(0) * 0.0 if tie else decision.x(0) - 0.3
    contract = decision.Contract(
        actions=(
            decision.Action("launch", (effect,), decision.x(0) * 0.0),
            decision.Action("delay", (effect,), delay_utility),
        ),
        target_population="source",
        utility_units="utility",
        criterion=decision.Criterion.expected_utility(),
    )
    prospective = design.DesignDecision.from_contract(
        contract, prior=design.StatePrior.normal(0.2, 0.04)
    )
    signal = design.SignalSpec("baseline", effect, effect, ("training",))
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
    repair_bytes, ranking_bytes = bytes(repaired.export()), bytes(ranked.export())
    bundle = proposals.ProposalBundle.build(repair_bytes, ranking_bytes, contract=failure)
    return bundle, identifier, study, contract, failure, repair_bytes, ranking_bytes


def test_current_arrival_checks_retained_identity_and_ledger_standing():
    bundle, identifier, study, contract, failure, repaired, ranked = trial()
    ledger = evidence_ledger.EvidenceLedger()
    args = dict(
        failure=failure,
        repair_artifact=repaired,
        ranking_artifact=ranked,
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(repaired),
        retained_ranking=artifact_identity(ranked),
        observations=evidence_ledger.rows("trial-snapshot", range(500)),
        execution=Execution(seed=7),
    )
    binding, arrived = register_arrival_decision(
        ledger, bundle, identifier, study, contract, **args
    )
    retained, head = binding.identity, ledger.head
    restored = ArrivalLedgerBinding.from_dict(binding.to_dict())
    assert restored.receipt_artifact == artifact_identity(bytes(arrived.export()))
    legacy = replace(restored, receipt_artifact=None)
    assert "receipt_artifact" not in legacy.to_dict()
    assert ArrivalLedgerBinding.from_dict(legacy.to_dict()).identity == legacy.identity
    current = current_arrival_decision(
        ledger, restored, arrived, retained_binding=retained, expected_head=head
    )
    assert current.choice == "delay"
    assert current.source == arrived.decision.source
    assert current.source_digest == arrived.decision.source_digest
    assert (
        current_arrival_decision(
            ledger, legacy, arrived, retained_binding=legacy.identity, expected_head=head
        ).choice
        == current.choice
    )
    with pytest.raises(CausalValueError, match="retained identity"):
        current_arrival_decision(
            ledger,
            replace(restored, source="wrong"),
            arrived,
            retained_binding=retained,
            expected_head=head,
        )
    wrong = replace(restored, source="wrong")
    with pytest.raises(CausalValueError, match="lineage"):
        current_arrival_decision(
            ledger, wrong, arrived, retained_binding=wrong.identity, expected_head=head
        )
    with pytest.raises(CausalValueError, match="producer artifact"):
        register_arrival_decision(
            ledger,
            bundle,
            identifier,
            study,
            contract,
            **{**args, "retained_repair": artifact_identity(ranked)},
        )
    # A receipt whose family bytes carry a trailing byte, sealed again in a valid container.
    forged = replace(
        arrived, _receipt=edit_family(bytes(arrived.export()), lambda family: family + b"\x00")
    )
    with pytest.raises(CausalSerializationError):
        current_arrival_decision(
            ledger, binding, forged, retained_binding=retained, expected_head=head
        )
    historical = bytes(arrived.active.export())
    retained_active = artifact_identity(historical)
    require_success(
        ledger.revise_source(evidence_ledger.SourceRevision.withdraw(binding.source, "retracted"))
    )
    with pytest.raises(CausalValueError, match="current revision"):
        current_arrival_decision(
            ledger, binding, arrived, retained_binding=retained, expected_head=head
        )
    with pytest.raises(CausalValueError, match="no longer current"):
        current_arrival_decision(
            ledger, binding, arrived, retained_binding=retained, expected_head=ledger.head
        )
    replay = consume_arrival(
        historical, expected_proposal=bundle.identity, retained_identity=retained_active
    )
    assert replay.identity == arrived.active.identity
    assert binding.receipt_artifact is not None
    historical_decision = consume_arrival_decision(
        bytes(arrived.export()),
        expected_proposal=bundle.identity,
        retained_identity=binding.receipt_artifact,
    )
    assert historical_decision.choice == current.choice
    assert historical_decision.source == current.source


def test_current_arrival_retains_a_tied_decision():
    bundle, identifier, study, contract, failure, repaired, ranked = trial(tie=True)
    ledger = evidence_ledger.EvidenceLedger()
    binding, arrived = register_arrival_decision(
        ledger,
        bundle,
        identifier,
        study,
        contract,
        failure=failure,
        repair_artifact=repaired,
        ranking_artifact=ranked,
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(repaired),
        retained_ranking=artifact_identity(ranked),
        observations=evidence_ledger.rows("trial-snapshot", range(500)),
    )
    assert binding.choice is None
    current = current_arrival_decision(
        ledger, binding, arrived, retained_binding=binding.identity, expected_head=ledger.head
    )
    assert current.kind == "indistinguishable"
    assert set(current.selected) == {"launch", "delay"}


def test_generic_generation_checks_authority_and_lineage():
    from antecedent.evidence_generation import (
        EvidenceGenerationBinding,
        check_evidence_generation,
        register_evidence_generation,
    )

    ledger = evidence_ledger.EvidenceLedger()
    authority = "a" * 64
    binding = register_evidence_generation(
        ledger,
        authority_identity=authority,
        source_kind="observation_set",
        observations=evidence_ledger.rows("cohort", range(3)),
        expected_count=3,
    )
    restored = EvidenceGenerationBinding.from_dict(binding.to_dict())
    check_evidence_generation(
        ledger,
        restored,
        retained_binding=binding.identity,
        expected_authority=authority,
        expected_head=ledger.head,
    )
    with pytest.raises(CausalValueError, match="authority"):
        check_evidence_generation(
            ledger,
            restored,
            retained_binding=binding.identity,
            expected_authority="b" * 64,
            expected_head=ledger.head,
        )
    wrong = replace(restored, source="b" * 64)
    with pytest.raises(CausalValueError, match="lineage"):
        check_evidence_generation(
            ledger,
            wrong,
            retained_binding=wrong.identity,
            expected_authority=authority,
            expected_head=ledger.head,
        )
    require_success(
        ledger.revise_source(evidence_ledger.SourceRevision.withdraw(binding.source, "withdrawn"))
    )
    with pytest.raises(CausalValueError, match="no longer current"):
        check_evidence_generation(
            ledger,
            restored,
            retained_binding=binding.identity,
            expected_authority=authority,
            expected_head=ledger.head,
        )


def test_generation_registration_retries_after_partial_failure(monkeypatch):
    from antecedent.evidence_generation import register_evidence_generation

    ledger = evidence_ledger.EvidenceLedger()
    authority = "c" * 64
    rows = evidence_ledger.rows("cohort", range(3))
    original = evidence_ledger.EvidenceLedger.repeat_observations

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted before result")

    monkeypatch.setattr(evidence_ledger.EvidenceLedger, "repeat_observations", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        register_evidence_generation(
            ledger,
            authority_identity=authority,
            source_kind="experiment",
            observations=rows,
            expected_count=3,
        )
    assert len(ledger.sources) == 1 and not ledger.results
    monkeypatch.setattr(evidence_ledger.EvidenceLedger, "repeat_observations", original)
    with pytest.raises(CausalValueError, match="aliases"):
        register_evidence_generation(
            ledger,
            authority_identity=authority,
            source_kind="experiment",
            observations=evidence_ledger.rows("other", range(3)),
            expected_count=3,
        )
    binding = register_evidence_generation(
        ledger,
        authority_identity=authority,
        source_kind="experiment",
        observations=rows,
        expected_count=3,
    )
    head = ledger.head
    again = register_evidence_generation(
        ledger,
        authority_identity=authority,
        source_kind="experiment",
        observations=rows,
        expected_count=3,
    )
    assert again == binding and ledger.head == head


def test_generation_registration_refuses_existing_result_alias():
    from antecedent.evidence_generation import register_evidence_generation

    ledger = evidence_ledger.EvidenceLedger()
    authority = "d" * 64
    label = "evidence-generation-v1:" + authority
    rows = evidence_ledger.rows("cohort", range(3))
    source = ledger.add_source(
        evidence_ledger.SourceDeclaration(label, "experiment", observations=rows)
    )
    ledger.repeat_observations(label, [source], "different-stage")
    with pytest.raises(CausalValueError, match="result aliases"):
        register_evidence_generation(
            ledger,
            authority_identity=authority,
            source_kind="experiment",
            observations=rows,
            expected_count=3,
        )
