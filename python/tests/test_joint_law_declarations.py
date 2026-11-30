"""Joint-law declarations refuse wrongly typed members instead of defaulting them."""

from __future__ import annotations

import json

import pytest
from antecedent import _native
from antecedent import _reason_details as reason_details


def _mixture(**changes):
    component = {"id": "a", "evidence_id": "e", "weight": 1.0, "mean": 0.0, "variance": 1.0}
    component.update(changes)
    return json.dumps([component])


def _mixture_refusal(**changes):
    return _native.joint_law_mixture(_mixture(**changes))


def _linear_role_refusal():
    inputs = json.dumps([{"id": "a", "evidence_id": "e", "role": 3, "mean": 1.0}])
    return _native.joint_law_linear_moments("sum", inputs, [1.0], [1.0], "declared_independent")


@pytest.mark.parametrize(
    ("call", "field", "expected"),
    [
        pytest.param(
            lambda: _mixture_refusal(weight="1.0"), "detail", "INVALID_REQUEST", id="weight"
        ),
        pytest.param(lambda: _mixture_refusal(mean="0"), "detail", "INVALID_REQUEST", id="mean"),
        pytest.param(
            lambda: _mixture_refusal(variance=[1.0]), "detail", "INVALID_REQUEST", id="variance"
        ),
        pytest.param(lambda: _mixture_refusal(id=5), "detail", "INVALID_REQUEST", id="id"),
        pytest.param(
            lambda: _mixture_refusal(evidence_id=7), "detail", "INVALID_REQUEST", id="evidence-id"
        ),
        pytest.param(
            _linear_role_refusal,
            "message",
            "`role` must be a string",
            id="linear-input-role",
        ),
    ],
)
def test_a_wrongly_typed_native_declaration_is_refused_not_defaulted(call, field, expected):
    claim, refusal = call()
    assert claim is None
    value = json.loads(refusal)[field]
    if field == "detail":
        assert value == getattr(reason_details.joint_law_propagation, expected)
    else:
        assert expected in value
