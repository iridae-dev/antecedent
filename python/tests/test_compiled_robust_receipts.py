"""External callback receipts ride the explicit joint source into every compiled readout."""

from __future__ import annotations

import antecedent as ant
from antecedent import decision_robust as robust
from antecedent.outcomes import require_success

from test_compiled_robust import fixture


def _receipt(atom_id: str = "s") -> robust.ExternalReceipt:
    return robust.ExternalReceipt(
        atom_id=atom_id,
        provider_id="provider",
        snapshot_id="snapshot",
        request_fingerprint="fingerprint",
        attested_value=0.5,
        trust="externally_attested",
        attestor="caller",
    )


def _carrier(**kwargs):
    study, contract, claims = fixture()
    source = require_success(
        robust.joint_scenario_carrier(
            study,
            contract,
            claims,
            joint_structure="paired common states",
            exhaustive=True,
            **kwargs,
        )
    )
    return study, contract, source


def test_a_source_without_receipts_keeps_its_identity_and_summary() -> None:
    _, _, plain = _carrier()
    _, _, empty = _carrier(receipts=())
    assert plain.identity == empty.identity
    assert plain.receipts == ()
    assert "n_receipts" not in plain.to_dict()


def test_receipts_enter_the_source_identity_and_survive_export() -> None:
    _, _, plain = _carrier()
    _, _, attested = _carrier(receipts=[_receipt()])
    assert attested.identity != plain.identity
    assert attested.receipts == (_receipt(),)
    loaded = require_success(ant.load(attested.export(), expected=attested.identity))
    assert loaded.receipts == attested.receipts


def test_the_compiled_readout_lists_the_receipts_and_is_not_natively_verified() -> None:
    study, contract, source = _carrier(receipts=[_receipt()])
    compiled = require_success(robust.compile_robust_decision(study, contract, source))
    result = require_success(compiled.evaluate())
    assert result.receipts == (_receipt(),)
    assert result.native_verified is False
    plain_study, plain_contract, plain_source = _carrier()
    plain = require_success(
        robust.compile_robust_decision(plain_study, plain_contract, plain_source)
    )
    assert compiled.program_identity != plain.program_identity
    assert require_success(plain.evaluate()).receipts == ()


def test_a_receipt_naming_no_scenario_is_refused() -> None:
    study, contract, claims = fixture()
    outcome = robust.joint_scenario_carrier(
        study,
        contract,
        claims,
        joint_structure="paired common states",
        exhaustive=True,
        receipts=[_receipt("absent")],
    )
    assert outcome.accepted is False
