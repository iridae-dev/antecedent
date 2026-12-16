"""Supplied distribution preparation retains support and artifact semantics."""

import pytest
from antecedent import composition as comp
from antecedent.outcomes import require_success

from test_composition import joint, joint_contract


@pytest.mark.parametrize(
    "functional",
    [
        comp.Functional.expectation(),
        comp.Functional.variance(),
        comp.Functional.probability(1.0),
        comp.Functional.quantile(0.75),
        comp.Functional.tail_expectation(0.5),
    ],
)
def test_direct_distribution_keeps_functional_artifact(functional):
    law = joint(supported=(True, True, True))
    args = (joint_contract(), "treat", functional)
    expected = require_success(
        comp.evaluate_functional(*args, comp.DecisionInput.from_distribution("law", law))
    )
    program = comp.prepare_distribution_functional(*args, law)
    for _ in range(2):
        actual = require_success(program.run())
        assert actual.value.hex() == expected.value.hex()
        assert repr(actual.standard_error) == repr(expected.standard_error)
        assert actual.source_mode == expected.source_mode
        assert bytes(actual.source_artifact.export()) == bytes(expected.source_artifact.export())


@pytest.mark.parametrize("mask", [None, (False, False, False)])
def test_supplied_distribution_cannot_skip_support(mask):
    law = joint(supported=mask)
    args = (joint_contract(), "treat", comp.Functional.expectation())
    expected = comp.evaluate_functional(
        *args, comp.DecisionInput.from_distribution("law", law)
    ).refusal
    assert expected is not None
    with pytest.raises(comp.CompositionRefusal) as refused:
        comp.prepare_distribution_functional(*args, law)
    assert refused.value.reason_code == expected.code
    assert refused.value.detail == expected.detail
