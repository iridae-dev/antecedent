"""An obligation of a bound scope carries its coordinate as read-only fields."""

from __future__ import annotations

import dataclasses

import pytest
from antecedent import evidence_ledger as el
from antecedent.repair import EvidenceObligation, ObligationCoordinate

DIGEST = "ab" * 32


def native(scope: str, coordinate):
    return {
        "id": "obligation:1",
        "kind": "measure",
        "scope": scope,
        "coordinate": coordinate,
        "variables": ["x"],
        "population": None,
        "regime": {"interventions": [], "conditioned_on": [], "joint": False},
        "reason": "the quantity is not measured",
        "required_slots": [],
        "min_additional_samples": None,
        "provenance": {"family": "backdoor", "source": "contract", "proof_step": None},
        "satisfiable_by_study": True,
        "quantities": {},
    }


def test_a_bound_scope_carries_its_coordinate_and_components():
    components = {
        "population": "01" * 32,
        "regime": "02" * 32,
        "quantity": "03" * 32,
        "units": "04" * 32,
        "horizon": 3,
        "step": "05" * 32,
    }
    obligation = EvidenceObligation._from_native(
        native("bound", {"digest": DIGEST, "components": components})
    )
    assert obligation.scope == "bound"
    assert obligation.coordinate == ObligationCoordinate(DIGEST, **components)
    assert obligation.to_dict()["coordinate"] == {"digest": DIGEST, "components": components}
    with pytest.raises(dataclasses.FrozenInstanceError):
        obligation.coordinate.digest = "other"  # type: ignore[misc]


def test_a_coordinate_an_operation_passed_on_has_its_digest_alone():
    obligation = EvidenceObligation._from_native(
        native("bound", {"digest": DIGEST, "components": None})
    )
    assert obligation.coordinate == ObligationCoordinate(DIGEST)
    assert obligation.to_dict()["coordinate"] == {"digest": DIGEST, "components": None}


@pytest.mark.parametrize(
    "scope", ["program", "factor", "atom", "horizon", "horizon:0", "horizon:37"]
)
def test_other_scopes_carry_no_coordinate(scope):
    obligation = EvidenceObligation._from_native(native(scope, None))
    assert obligation.scope == scope and obligation.coordinate is None
    assert obligation.to_dict()["scope"] == scope
    assert obligation.to_dict()["coordinate"] is None


def test_a_bound_coordinate_and_the_per_origin_sources_are_readable():
    components = {
        "population": "01" * 32,
        "regime": "02" * 32,
        "quantity": "03" * 32,
        "units": "04" * 32,
        "horizon": 4,
        "step": "05" * 32,
    }
    obligation = EvidenceObligation._from_native(
        native("bound", {"digest": DIGEST, "components": components})
    )
    assert obligation.coordinate == ObligationCoordinate(DIGEST, **components)
    assert obligation.coordinate is not None
    assert obligation.coordinate.horizon == 4

    ledger = el.EvidenceLedger()

    def source(name: str, rows: list[int]) -> str:
        return ledger.add_source(
            el.SourceDeclaration(name, "observation_set", el.rows("cohort", rows))
        )

    training = source("fit", [0])
    held_out = source("score", [1])
    declared = el.Lineage.rolling_errors(((training, held_out),), "61" * 32)
    assert declared.origins() == (el.RollingErrorOrigin(training, held_out),)
    rolling = ledger.add_source(
        el.SourceDeclaration("validation", "observation_set", lineage=declared)
    )
    record = next(item for item in ledger.sources if item.id == rolling)
    assert record.lineage == "rolling_errors"
    assert record.origins == (el.RollingErrorOrigin(training, held_out),)
    plain = next(item for item in ledger.sources if item.id == training)
    assert plain.origins == ()


def test_rolling_error_origins_keep_order_pairing_and_repeats_through_the_native_ledger():
    ledger = el.EvidenceLedger()
    sources = [
        ledger.add_source(el.SourceDeclaration(name, "observation_set", el.rows("cohort", [row])))
        for name, row in (("fit-a", 0), ("test-a", 1), ("fit-b", 2), ("test-b", 3))
    ]
    fit_a, test_a, fit_b, test_b = sources
    first = (fit_a, test_a)
    second = (fit_b, test_b)
    variants = (
        (first, second),
        (second, first),
        ((fit_a, test_b), (fit_b, test_a)),
        (first, second, first),
    )
    ids = []
    for pairs in variants:
        lineage = el.Lineage.rolling_errors(pairs, "61" * 32)
        expected = tuple(el.RollingErrorOrigin(training, test) for training, test in pairs)
        assert lineage.origins() == expected, "rolling_error_declared_origin_rows"
        source_id = ledger.add_source(
            el.SourceDeclaration("errors", "observation_set", lineage=lineage)
        )
        ids.append(source_id)
        record = next(item for item in ledger.sources if item.id == source_id)
        assert record.lineage == "rolling_errors"
        assert record.origins == expected, "rolling_error_native_origin_rows"
    assert len(set(ids)) == len(variants), "rolling_error_identity_binds_order_pairing_and_repeats"
