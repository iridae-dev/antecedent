"""Supplied means retain their input snapshot, scientific namespace and precision."""

import antecedent as ant
import pytest
from antecedent import posterior_point as point
from antecedent.errors import CausalCancelledError, CausalTypeError, CausalValueError

from test_msm_sensitivity import _two_strata


def declarations():
    x = [-3.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0]
    y = [2.0, 4.0, 3.0, 7.0, 6.0, 8.0, 11.0, 14.0]
    yield point.NormalMean(x, "refresh")
    yield point.KnownVariance(-0.0, 1.0, "constancy")
    yield point.CovarianceEntries(x, y)
    yield point.DirichletMean(y, "decision")
    yield point.DirichletSupported([0.25, 0.0, 0.75], "decision")
    yield point.LocalQuadratic(x, y, 2.0, 10.0, "quadratic_dose")
    yield point.ScoreContrast(x, y, "penalized")
    yield point.LearnedContinuous(y)
    yield point.SmoothedDose([x, y])
    yield point.MarginalStructuralModel(_two_strata())
    design = point.DesignSummary(8, 1, [8.0, 4.0, 4.0, 4.0], [12.0, 8.0], 4.0)
    other = design._replace(xty=[8.0, 1.0])
    yield point.LatentClass([design, other])
    yield point.MediationCoefficients(design, other)
    yield point.MechanismCoefficients(
        "study", "Y", "u", [("X", "u")], "v1", 8, design.gram, design.xty, 24.0
    )
    outcome = [1.0, 2.0, 3.0, 2.0, 3.0, 6.0, 4.0, 5.0]
    yield point.VectorTreatment(
        outcome,
        "same",
        [],
        [
            point.Treatment("a", [0.0] * 4 + [1.0] * 4, [], "same"),
            point.Treatment("b", [0.0, 1.0] * 4, [], "same"),
        ],
    )
    yield point.CategoricalTreatment(
        outcome, "same", [], ["a"] * 4 + ["b"] * 4, ["a", "b"], False, "a"
    )


def bits(x):
    if isinstance(x, float):
        return x.hex()
    return tuple(bits(item) for item in x)


@pytest.mark.parametrize("declaration", list(declarations()), ids=lambda d: type(d).__name__)
def test_repeated_calculations(declaration):
    program = point.prepare(declaration, scale=2)
    result = program.run()
    assert bits(result) == bits(program.run())
    assert bits(result) == bits(point.prepare(declaration, scale=2).run())
    if isinstance(result, list):
        result.clear()
        assert program.run()


def test_supplied_prior_and_input_snapshot():
    values = [1.0, 2.0, 3.0]
    plan = point.prepare(point.NormalMean(values, "refresh"), scale=1)
    values.clear()
    assert plan.run().hex() == (1.5).hex()
    assert point.prepare(point.DirichletMean([1, 2, 3], "decision"), scale=2).run() == [
        3 / 12,
        4 / 12,
        5 / 12,
    ]
    assert point.prepare(point.DirichletSupported([0.5, 0, 0.5], "decision"), scale=2).run() == [
        0.5,
        0.0,
        0.5,
    ]
    token = ant.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        plan.run(execution=ant.Execution(cancel=token))
    assert plan.run().hex() == (1.5).hex()


def test_invalid_declarations_do_not_silently_change_route():
    with pytest.raises(CausalTypeError):
        point.prepare((1.0, 2.0), scale=1)
    with pytest.raises(CausalValueError):
        point.prepare(point.NormalMean([1.0, 2.0], "decision"), scale=1)
    with pytest.raises(CausalTypeError):
        point.prepare(point.NormalMean([1.0, 2.0], "refresh"), scale=True)
