"""Adaptive current decisions use replay-verified participant membership."""

from dataclasses import replace

import pytest
from antecedent import evidence_ledger, proposal_arrival
from antecedent.arrival_ledger import (
    ArrivalLedgerBinding,
    current_arrival_decision,
    register_arrival_decision,
)
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalError, CausalSerializationError, CausalValueError
from antecedent.outcomes import require_success

from test_adaptive_proposal_arrival import adaptive_arrival_fixture


def test_adaptive_current_arrival_replays_membership_and_respects_withdrawal():
    (
        bundle,
        identifier,
        arrived,
        terminal,
        repair_bytes,
        ranking_bytes,
        _contrast,
        _plan,
        _cap,
        enrolled,
    ) = adaptive_arrival_fixture()
    ledger = evidence_ledger.EvidenceLedger()
    rows = evidence_ledger.rows("trial-cohort", (f"participant-{i}" for i in range(enrolled)))
    kwargs = dict(
        repair_artifact=repair_bytes,
        ranking_artifact=ranking_bytes,
        expected_proposal=bundle.identity,
        retained_repair=artifact_identity(repair_bytes),
        retained_ranking=artifact_identity(ranking_bytes),
        observations=rows,
    )
    with pytest.raises(CausalValueError, match="identities differ"):
        register_arrival_decision(
            ledger,
            bundle,
            identifier,
            arrived,
            terminal,
            **{**kwargs, "observations": (*rows[:-1], ("trial-cohort", "wrong"))},
        )
    with pytest.raises(CausalError):
        register_arrival_decision(
            ledger,
            bundle,
            identifier,
            replace(arrived, source_identity="0" * 64),
            terminal,
            **kwargs,
        )
    assert not ledger.sources
    binding, result = register_arrival_decision(
        ledger, bundle, identifier, arrived, terminal, **kwargs
    )
    restored = ArrivalLedgerBinding.from_dict(binding.to_dict())
    assert restored.identity == binding.identity
    head = ledger.head
    current = current_arrival_decision(
        ledger,
        restored,
        result,
        retained_binding=binding.identity,
        expected_head=head,
    )
    assert current.source == result.decision.source
    assert current.verdict == result.decision.verdict
    with pytest.raises(CausalValueError, match="retained identity"):
        current_arrival_decision(
            ledger,
            restored,
            result,
            retained_binding="0" * 64,
            expected_head=head,
        )
    with pytest.raises(CausalSerializationError):
        current_arrival_decision(
            ledger,
            restored,
            replace(result, _receipt=bytes(result.export()) + b"x"),
            retained_binding=binding.identity,
            expected_head=head,
        )
    wrong = replace(restored, source="0" * 64)
    with pytest.raises(CausalValueError, match="lineage"):
        current_arrival_decision(
            ledger,
            wrong,
            result,
            retained_binding=wrong.identity,
            expected_head=head,
        )
    historical = bytes(result.export())
    require_success(
        ledger.revise_source(evidence_ledger.SourceRevision.withdraw(binding.source, "withdrawn"))
    )
    with pytest.raises(CausalValueError, match="current revision"):
        current_arrival_decision(
            ledger,
            binding,
            result,
            retained_binding=binding.identity,
            expected_head=head,
        )
    with pytest.raises(CausalValueError, match="no longer current"):
        current_arrival_decision(
            ledger,
            binding,
            result,
            retained_binding=binding.identity,
            expected_head=ledger.head,
        )
    replay = proposal_arrival.consume_arrival_decision(
        historical,
        expected_proposal=bundle.identity,
        retained_identity=binding.receipt_artifact,
    )
    assert replay.verdict == current.verdict
    assert replay.source == current.source
