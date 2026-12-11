"""Query dataclass construction contract: identifier prefix stays positional,
everything after is keyword-only (``KW_ONLY``), and ``kind`` is a read-only
discriminator (``init=False``) on every query type.
"""

from __future__ import annotations

import dataclasses

import pytest
from antecedent.errors import CausalTypeError, CausalValueError
from antecedent.query import (
    AverageDerivative,
    AverageEffect,
    ConditionalEffect,
    Counterfactual,
    DirectionalDerivative,
    Elasticity,
    InterventionalDistribution,
    InterventionResponse,
    MediationEffect,
    PathSpecificEffect,
    PointDerivative,
    PulseEffect,
    ResponseCurve,
    ResponseJacobian,
    SemiElasticity,
    SustainedEffect,
    TemporalMediationEffect,
    temporal_response_spec,
)

# (class, positional identifier args, expected kind, extra required kwargs)
_CASES = [
    (AverageEffect, ("t", "y"), "average", {}),
    (PulseEffect, ("t", "y"), "pulse", {}),
    (SustainedEffect, ("t", "y"), "sustained", {}),
    (InterventionalDistribution, ("y",), "distribution", {}),
    (PathSpecificEffect, ("t", "y"), "path_specific", {}),
    (ConditionalEffect, ("t", "y", "m"), "conditional", {}),
    (MediationEffect, ("t", "y"), "mediation", {"mediators": ["m1"]}),
    (Counterfactual, ("t", "y"), "counterfactual", {}),
    (TemporalMediationEffect, ("t", "m", "y"), "temporal_mediation", {}),
    (ResponseCurve, ("t", "y"), "response_curve", {"grid": [0.0, 1.0]}),
    (AverageDerivative, ("t", "y"), "average_derivative", {}),
    (PointDerivative, ("t", "y"), "point_derivative", {"at": 0.0}),
    (Elasticity, ("t", "y"), "elasticity", {"at": 1.0}),
    (SemiElasticity, ("t", "y"), "semi_elasticity", {"at": 1.0}),
    (
        DirectionalDerivative,
        (["t1", "t2"], ["y"]),
        "directional_derivative",
        {"at": [0.0, 1.0], "direction": [1.0, 0.0]},
    ),
    (
        ResponseJacobian,
        (["t1", "t2"], ["y1", "y2"]),
        "response_jacobian",
        {"at": [0.0, 1.0]},
    ),
    (
        InterventionResponse,
        ("y",),
        "intervention_response",
        {"intervention": {"t": 1.0}},
    ),
]
_IDS = [c[0].__name__ for c in _CASES]


@pytest.mark.parametrize("cls, positional, kind, extra", _CASES, ids=_IDS)
def test_positional_prefix_still_works(cls, positional, kind, extra):
    """The identifier prefix (treatment/outcome/mediator/modifier/…) stays positional."""
    instance = cls(*positional, **extra)
    assert instance.kind == kind


@pytest.mark.parametrize("cls, positional, kind, extra", _CASES, ids=_IDS)
def test_extra_positional_raises_type_error(cls, positional, kind, extra):
    """Anything past the identifier prefix is keyword-only: one extra positional arg fails."""
    del kind, extra
    with pytest.raises(TypeError, match="positional argument"):
        cls(*positional, "unexpected_extra_positional")


@pytest.mark.parametrize("cls, positional, kind, extra", _CASES, ids=_IDS)
def test_kind_not_accepted_as_init_kwarg(cls, positional, kind, extra):
    """``kind`` is a discriminator (``init=False``); a caller can never set it."""
    with pytest.raises(TypeError, match="unexpected keyword argument .kind."):
        cls(*positional, kind=kind, **extra)


def test_mediation_effect_requires_mediators():
    with pytest.raises(TypeError, match="missing 1 required .*argument: .mediators."):
        MediationEffect("t", "y")  # mediators is required, no default


def test_temporal_mediation_effect_three_identifier_prefix():
    q = TemporalMediationEffect("t", "m", "y", contrast="direct", control_level=0.1)
    assert (q.treatment, q.mediator, q.outcome) == ("t", "m", "y")
    assert q.contrast == "direct"
    assert q.control_level == 0.1
    assert list(q.horizons) == [1]
    assert list(TemporalMediationEffect("t", "m", "y", horizons=[1, 2]).horizons) == [1, 2]
    with pytest.raises(CausalValueError, match="non-empty"):
        TemporalMediationEffect("t", "m", "y", horizons=())
    with pytest.raises(CausalValueError, match="strictly increasing"):
        TemporalMediationEffect("t", "m", "y", horizons=[2, 2])


@pytest.mark.parametrize("cls, positional, kind, extra", _CASES, ids=_IDS)
def test_query_dataclasses_are_frozen(cls, positional, kind, extra):
    del kind
    instance = cls(*positional, **extra)
    with pytest.raises(dataclasses.FrozenInstanceError, match="cannot assign to field 'kind'"):
        instance.kind = "tampered"  # type: ignore[misc]


def test_derivative_coordinates_accept_aligned_mappings():
    DirectionalDerivative(
        ["a", "b"],
        ["y"],
        at={"a": 1.0, "b": 0.0},
        direction={"b": 2.0, "a": 0.0},
    )
    ResponseJacobian(["a", "b"], ["y"], at={"b": 0.5, "a": 1.5})
    with pytest.raises(CausalValueError, match="exactly match treatments"):
        ResponseJacobian(["a", "b"], ["y"], at={"a": 1.0})
    with pytest.raises(CausalValueError, match="one value per treatment"):
        ResponseJacobian(["a", "b"], ["y"], at=[1.0])


_T = ("t", "y")
_GRID = {"grid": [0.0, 1.0]}
_REJECTIONS = {
    "sustained_window_not_integers": (
        ValueError,
        "pair of integer",
        lambda: SustainedEffect(*_T, window=(0.0, 1.0)),
    ),
    "sustained_window_reversed": (
        ValueError,
        "from <= until",
        lambda: SustainedEffect(*_T, window=(1, 0)),
    ),
    "curve_single_grid_point": (
        CausalValueError,
        "at least two",
        lambda: ResponseCurve(*_T, grid=[0.0]),
    ),
    "curve_nonfinite_grid": (
        CausalValueError,
        "finite",
        lambda: ResponseCurve(*_T, grid=[0.0, float("nan")]),
    ),
    "blank_variable": (
        CausalValueError,
        "non-empty variable",
        lambda: AverageDerivative(" ", "y"),
    ),
    "derivative_order": (
        CausalValueError,
        "order must be 1 or 2",
        lambda: PointDerivative(*_T, at=0.0, order=3),
    ),
    "elasticity_nonpositive_point": (
        CausalValueError,
        "positive",
        lambda: Elasticity(*_T, at=0.0),
    ),
    "semi_elasticity_unknown_log_scale": (
        CausalValueError,
        "log_scale",
        lambda: SemiElasticity(*_T, at=1.0, log_scale="both"),
    ),
    "semi_elasticity_nonpositive_log_treatment": (
        CausalValueError,
        "positive",
        lambda: SemiElasticity(*_T, at=0.0, log_scale="treatment"),
    ),
    "intervention_none": (
        CausalValueError,
        "must not be None",
        lambda: InterventionResponse("y", intervention=None),
    ),
    "directional_no_treatments": (
        CausalValueError,
        "at least one",
        lambda: DirectionalDerivative([], ["y"], at=[], direction=[]),
    ),
    "horizons_empty": (
        CausalValueError,
        "non-empty",
        lambda: ResponseCurve(*_T, **_GRID, horizons=()),
    ),
    "horizons_bool": (
        CausalTypeError,
        r"horizons\[0\]",
        lambda: ResponseCurve(*_T, **_GRID, horizons=[True]),
    ),
    "horizons_not_increasing": (
        CausalValueError,
        "strictly increasing",
        lambda: ResponseCurve(*_T, **_GRID, horizons=[2, 2]),
    ),
    "horizon_policy_unknown": (
        CausalValueError,
        "policy",
        lambda: ResponseCurve(*_T, **_GRID, horizons=[1], policy="unknown"),
    ),
    "negative_treatment_lag": (
        CausalValueError,
        "treatment_lag",
        lambda: ResponseCurve(*_T, **_GRID, horizons=[1], treatment_lag=-1),
    ),
    "negative_max_history_lag": (
        CausalValueError,
        "max_history_lag",
        lambda: ResponseCurve(*_T, **_GRID, horizons=[1], max_history_lag=-1),
    ),
}


@pytest.mark.parametrize(
    ("error", "match", "build"), list(_REJECTIONS.values()), ids=list(_REJECTIONS)
)
def test_query_value_guards_refuse_invalid_values(error, match, build):
    with pytest.raises(error, match=match):
        build()


def test_boundary_query_values_construct():
    SustainedEffect(*_T, window=(-2, -1))
    SemiElasticity(*_T, at=-1.0, log_scale="outcome")


def test_a_query_with_horizons_is_temporal():
    assert ResponseCurve(*_T, **_GRID, horizons=[1, 2]).is_temporal
    assert InterventionResponse("y", intervention={"t": 1.0}, horizons=[1]).is_temporal
    assert not ResponseCurve(*_T, **_GRID).is_temporal


def test_the_query_contract_has_no_fixed_horizon_count():
    # The execution memory budget bounds materialization, so the native spec reports
    # usize::MAX and long horizon lists construct.
    spec = temporal_response_spec
    with pytest.deprecated_call():
        assert spec.max_horizons == spec.max_cells == 2**64 - 1
    long = ResponseCurve(*_T, **_GRID, horizons=list(range(1, 1025)))
    assert len(long.horizons) == 1024
