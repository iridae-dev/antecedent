"""An obligation of a bound scope carries its coordinate as read-only fields."""

from __future__ import annotations

import dataclasses

import pytest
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
