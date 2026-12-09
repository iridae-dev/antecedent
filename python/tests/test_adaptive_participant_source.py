"""Participant aggregate source proof binds replay and stable row identities."""

from dataclasses import replace

import pytest
from antecedent import adaptive_inference as ai
from antecedent import evidence_ledger
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError
from antecedent.outcomes import require_success

from test_adaptive_binary_family import RESPONSES, TRUTH, declaration


def proof(history, ids, snapshot="source-v1"):
    return ai.ParticipantAggregateSource(
        namespace="trial-cohort",
        snapshot=snapshot,
        responses=RESPONSES,
        rows=tuple(
            ai.ParticipantSourceRow(ids[i], i, arm, history.successes[i])
            for i, arm in enumerate(history.arms)
        ),
    )


def test_source_proof_replays_and_keeps_stable_observation_ids():
    procedure = ai.ParticipantProcedure.declare(declaration())
    history = procedure.simulate_history(TRUTH, seed=12)
    ids = [f"participant-{i}" for i in range(len(history.arms))]
    source = proof(history, ids)
    session = procedure.prepare_session("trial", ("control", "low", "high"), history, source=source)
    source_id = session.participant_source_identity
    observations = session.participant_observation_ids
    assert source_id is not None and observations is not None
    assert observations == tuple(evidence_ledger.observation_id("trial-cohort", key) for key in ids)
    with pytest.raises(CausalError):
        session.export(paradigm="bayesian_posterior")
    artifact = session.export(paradigm="bayesian_posterior", procedure=procedure)
    restored = require_success(
        ai.consume_adaptive_monitoring_contract_artifact(
            artifact.data,
            artifact.expectation.identity,
            expected_source_identity=source_id,
            retained_identity=artifact_identity(artifact.data),
        )
    )
    assert restored.participant_source["identity"] == source_id
    assert tuple(restored.participant_source["observation_ids"]) == observations
    with pytest.raises(CausalError):
        require_success(
            ai.consume_adaptive_monitoring_contract_artifact(
                artifact.data, artifact.expectation.identity
            )
        )
    with pytest.raises(CausalError):
        require_success(
            ai.consume_adaptive_monitoring_contract_artifact(
                artifact.data, artifact.expectation.identity, expected_source_identity="0" * 64
            )
        )
    with pytest.raises(CausalError):
        require_success(
            ai.consume_adaptive_monitoring_contract_artifact(
                artifact.data, "0" * 64, expected_source_identity=source_id
            )
        )

    # Enrolment order may change within one batch; the per-person observations still overlap.
    a, b = 0, 1

    def swap(values):
        changed = list(values)
        changed[a], changed[b] = changed[b], changed[a]
        return changed

    changed = replace(
        history,
        arms=swap(history.arms),
        successes=swap(history.successes),
        assignment=swap(history.assignment),
    )
    swapped_ids = swap(ids)
    sibling = procedure.prepare_session(
        "trial", ("control", "low", "high"), changed, source=proof(changed, swapped_ids)
    )
    sibling_ids = sibling.participant_observation_ids
    assert sibling_ids is not None and set(sibling_ids) == set(observations)
    first_observed = [
        observations[i] for i, count in enumerate(history.successes) if count is not None
    ]
    second_observed = [
        sibling_ids[i] for i, count in enumerate(changed.successes) if count is not None
    ]
    ledger = evidence_ledger.EvidenceLedger()
    first_source = ledger.add_source(
        evidence_ledger.SourceDeclaration("first", "experiment", observation_ids=first_observed)
    )
    second_source = ledger.add_source(
        evidence_ledger.SourceDeclaration("second", "experiment", observation_ids=second_observed)
    )
    assert ledger.account_observations([first_source, second_source]).pairs[0].shared == len(
        first_observed
    )
    assert sibling.participant_source_identity != source_id
    with pytest.raises(CausalError):
        require_success(
            ai.consume_adaptive_monitoring_contract_artifact(
                artifact.data,
                artifact.expectation.identity,
                expected_source_identity=sibling.participant_source_identity,
            )
        )


def test_source_rejects_duplicate_and_unmatched_rows():
    procedure = ai.ParticipantProcedure.declare(declaration())
    history = procedure.simulate_history(TRUTH, seed=12)
    ids = [f"participant-{i}" for i in range(len(history.arms))]
    source = proof(history, ids)
    duplicate = replace(
        source,
        rows=(source.rows[0], replace(source.rows[1], participant_id=ids[0]), *source.rows[2:]),
    )
    with pytest.raises(CausalError):
        procedure.prepare_session("trial", ("control", "low", "high"), history, source=duplicate)
    wrong = replace(
        source, rows=(replace(source.rows[0], arm=(source.rows[0].arm + 1) % 3), *source.rows[1:])
    )
    with pytest.raises(CausalError):
        procedure.prepare_session("trial", ("control", "low", "high"), history, source=wrong)
    wrong_order = replace(
        source, rows=(replace(source.rows[0], enrolment_index=1), *source.rows[1:])
    )
    with pytest.raises(CausalError):
        procedure.prepare_session("trial", ("control", "low", "high"), history, source=wrong_order)
    completed = next(i for i, row in enumerate(source.rows) if row.successes is not None)
    altered = list(source.rows)
    altered[completed] = replace(
        altered[completed], successes=(altered[completed].successes + 1) % (RESPONSES + 1)
    )
    with pytest.raises(CausalError):
        procedure.prepare_session(
            "trial", ("control", "low", "high"), history, source=replace(source, rows=altered)
        )
    pending = next(i for i, row in enumerate(source.rows) if row.successes is None)
    altered = list(source.rows)
    altered[pending] = replace(altered[pending], successes=0)
    with pytest.raises(CausalError):
        procedure.prepare_session(
            "trial", ("control", "low", "high"), history, source=replace(source, rows=altered)
        )
    with pytest.raises(CausalError):
        procedure.prepare_session(
            "trial",
            ("control", "low", "high"),
            history,
            source=replace(source, responses=RESPONSES + 1),
        )


def test_direct_native_source_intake_refuses_oversized_json_before_parse():
    from antecedent import Execution, ResourceLimits
    from antecedent.errors import CausalResourceError

    procedure = ai.ParticipantProcedure.declare(declaration())
    starved = Execution(limits=ResourceLimits(memory_bytes=1024))
    with pytest.raises(CausalResourceError, match="participant source declaration is too large"):
        starved._call(
            procedure._handle.prepare_session,
            "trial",
            ["control", "low", "high"],
            "invalid history",
            None,
            " " * 4096,
        )
