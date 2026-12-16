"""Constructor contracts for response result views (no native calls)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from antecedent.errors import CausalValueError
from antecedent.estimation import _structural_unevaluable_mass
from antecedent.results import IdentificationView
from antecedent.results.response import (
    CausalResponseView,
    ResponseEnvelopeView,
    ResponseUncertainty,
    ResponseValidationCheck,
    ResponseValidationView,
    ResponseView,
    SupportDiagnostic,
    SupportReport,
)


def test_native_structural_mass_must_be_reported_when_envelope_exists():
    assert _structural_unevaluable_mass(SimpleNamespace(identified_mass=None)) is None
    for raw in [SimpleNamespace(identified_mass=1.0), SimpleNamespace(identified_mass=1.0, unevaluable_mass=None)]:
        with pytest.raises(RuntimeError, match="omitted unevaluable mass"):
            _structural_unevaluable_mass(raw)
    assert _structural_unevaluable_mass(SimpleNamespace(identified_mass=1.0, unevaluable_mass=0.0)) == 0.0
    assert _structural_unevaluable_mass(SimpleNamespace(identified_mass=0.75, unevaluable_mass=0.25)) == 0.25


def _ident() -> IdentificationView:
    return IdentificationView(
        status="NonparametricallyIdentified",
        method="response.backdoor",
        adjustment_set=["z"],
        assumption_count=1,
        derivation_step_count=1,
    )


_NAN = float("nan")
_INF = float("inf")


@pytest.mark.parametrize(
    ("args", "match"),
    [
        pytest.param(([], ["y"], [[0.0]], [[1.0]]), "must not be empty", id="empty_treatments"),
        pytest.param(
            (["a"], ["y"], [[0.0]], [[1.0], [2.0]]), "same number of rows", id="row_mismatch"
        ),
        pytest.param(
            (["a"], ["y"], [[]], [[1.0]]), "at least one value per treatment", id="empty_point"
        ),
        pytest.param(
            (["a", "b"], ["y"], [[0.0]], [[1.0]]), "one value per treatment", id="short_point"
        ),
        pytest.param(
            (["a"], ["y"], [[_NAN]], [[1.0]]), "points must be finite", id="nonfinite_point"
        ),
        pytest.param(
            (["a"], ["y", "v"], [[0.0]], [[1.0]]), "one value per outcome", id="short_value"
        ),
        pytest.param(
            (["a"], ["y"], [[0.0]], [[_INF]]), "values must be finite", id="nonfinite_value"
        ),
    ],
)
def test_response_view_rejects_empty_and_nonfinite_geometry(args, match):
    with pytest.raises(CausalValueError, match=match):
        ResponseView(*args)


def test_response_view_repr_counts_points():
    view = ResponseView(["a"], ["y"], [[0.0], [1.0]], [[2.0], [3.0]])
    assert "2 points" in repr(view)


_ENV = (["a"], ["y"], [[0.0]], [[0.0]], [[1.0]])
_ENVELOPE_REJECTIONS = {
    "row_mismatch": (
        lambda: ResponseEnvelopeView(["a"], ["y"], [[0.0]], [[0.0]], [], 1.0, 0.0, 1),
        "same number of rows",
    ),
    "identified_mass": (lambda: ResponseEnvelopeView(*_ENV, 1.5, -0.5, 1), "identified_mass"),
    "unidentified_mass": (lambda: ResponseEnvelopeView(*_ENV, 0.4, 1.2, 1), "unidentified_mass"),
    "masses_not_one": (lambda: ResponseEnvelopeView(*_ENV, 0.4, 0.4, 1), "sum to one"),
    "unevaluable_mass": (
        lambda: ResponseEnvelopeView(*_ENV, 0.6, 0.0, 1, unevaluable_mass=1.5),
        "unevaluable_mass",
    ),
    "subsampled_out_mass": (
        lambda: ResponseEnvelopeView(*_ENV, 0.6, 0.0, 1, subsampled_out_mass=-0.1),
        "subsampled_out_mass",
    ),
    "no_completion": (lambda: ResponseEnvelopeView(*_ENV, 1.0, 0.0, 0), "completion"),
    "capped_without_examined": (
        lambda: ResponseEnvelopeView(*_ENV, 1.0, 0.0, 1, enumeration_capped=True),
        "examined completions",
    ),
    "short_bound": (
        lambda: ResponseEnvelopeView(["a"], ["y"], [[0.0]], [[0.0, 1.0]], [[1.0]], 1.0, 0.0, 1),
        "one value per outcome",
    ),
    "lower_above_upper": (
        lambda: ResponseEnvelopeView(["a"], ["y"], [[0.0]], [[2.0]], [[1.0]], 1.0, 0.0, 1),
        "must not exceed",
    ),
    "invalid_completion": (
        lambda: ResponseEnvelopeView(*_ENV, 1.0, 0.0, 1, 2),
        "invalid PAG completion",
    ),
}


@pytest.mark.parametrize(
    ("build", "match"), list(_ENVELOPE_REJECTIONS.values()), ids=list(_ENVELOPE_REJECTIONS)
)
def test_response_envelope_rejects_inconsistent_masses_and_bounds(build, match):
    with pytest.raises(CausalValueError, match=match):
        build()


def test_response_envelope_keeps_split_masses():
    split = ResponseEnvelopeView(*_ENV, 0.6, 0.0, 2, unevaluable_mass=0.4)
    assert split.unevaluable_mass == 0.4 and split.unidentified_mass == 0.0
    subsampled = ResponseEnvelopeView(*_ENV, 0.5, 0.1, 3, subsampled_out_mass=0.4)
    assert subsampled.subsampled_out_mass == 0.4 and subsampled.unidentified_mass == 0.1
    assert len(ResponseEnvelopeView(*_ENV, 0.7, 0.3, 2)) == 1


_SUPPORT_REJECTIONS = {
    "unknown_status": (lambda: SupportReport("maybe", {"a": (0.0, 1.0)}), "unknown support status"),
    "unknown_point_status": (
        lambda: SupportReport("supported", {"a": (0.0, 1.0)}, point_status=["maybe"]),
        "unknown support status",
    ),
    "empty_region_name": (
        lambda: SupportReport("supported", {"": (0.0, 1.0)}),
        "invalid support query region",
    ),
    "reversed_region": (
        lambda: SupportReport("supported", {"a": (1.0, 0.0)}),
        "invalid support query region",
    ),
    "blank_diagnostic_name": (lambda: SupportDiagnostic("  ", [1.0], "x"), "non-empty string"),
    "nonfinite_diagnostic": (lambda: SupportDiagnostic("ess", [_NAN], "x"), "must be finite"),
}


@pytest.mark.parametrize(
    ("build", "match"), list(_SUPPORT_REJECTIONS.values()), ids=list(_SUPPORT_REJECTIONS)
)
def test_support_report_and_diagnostic_guards(build, match):
    with pytest.raises(CausalValueError, match=match):
        build()


def test_support_report_truthiness_follows_its_status():
    supported = SupportReport(
        "supported",
        {"a": (0.0, 1.0)},
        point_status=["supported", "extrapolative"],
    )
    assert supported
    assert "cells=2" in repr(supported)
    assert not SupportReport("extrapolative", {"a": (0.0, 1.0)})


_BAND = {"lower": [[0.0]], "upper": [[1.0]]}
_UNCERTAINTY_REJECTIONS = {
    "unknown_kind": (lambda: ResponseUncertainty("bootstrap"), "unknown uncertainty kind"),
    "one_bound": (lambda: ResponseUncertainty("pointwise", lower=[[0.0]]), "both be provided"),
    "row_mismatch": (
        lambda: ResponseUncertainty("pointwise", lower=[[0.0]], upper=[[0.0], [1.0]]),
        "same number of rows",
    ),
    "level_one": (lambda: ResponseUncertainty("pointwise", **_BAND, level=1.0), "strictly between"),
    "none_with_standard_error": (
        lambda: ResponseUncertainty("none", standard_error=0.1),
        "cannot carry",
    ),
    "negative_standard_error": (
        lambda: ResponseUncertainty("pointwise", **_BAND, standard_error=-1.0),
        "non-negative",
    ),
    "zero_replicates": (
        lambda: ResponseUncertainty("pointwise", **_BAND, replicates=0),
        "at least 1",
    ),
    "unknown_interpretation": (
        lambda: ResponseUncertainty("pointwise", **_BAND, interpretation="bootstrap"),
        "unknown interval interpretation",
    ),
    "none_with_interpretation": (
        lambda: ResponseUncertainty("none", interpretation="credible"),
        "carries no interval",
    ),
}


@pytest.mark.parametrize(
    ("build", "match"), list(_UNCERTAINTY_REJECTIONS.values()), ids=list(_UNCERTAINTY_REJECTIONS)
)
def test_response_uncertainty_guards(build, match):
    with pytest.raises(CausalValueError, match=match):
        build()


def test_response_uncertainty_reports_its_level_and_interpretation():
    band = ResponseUncertainty("pointwise", **_BAND, level=0.9)
    assert "level=90.0%" in repr(band)
    assert band.interpretation is None
    for interpretation in ("confidence", "credible"):
        tagged = ResponseUncertainty("pointwise", **_BAND, interpretation=interpretation)
        assert tagged.interpretation == interpretation


def test_validation_and_causal_response_repr_branches():
    failed = ResponseValidationCheck("placebo", "failed", 0.01, 0.05, "too close")
    skipped = ResponseValidationCheck("rcc", "skipped", None, None, "n/a")
    view = ResponseValidationView(checks=(failed, skipped))
    assert view.passed is False
    assert view.skipped == [skipped]
    assert ResponseValidationView().passed is True

    response = ResponseView(["a"], ["y"], [[0.0]], [[2.0]])
    support = SupportReport("supported", {"a": (0.0, 1.0)}, warnings=("thin overlap",))
    none = ResponseUncertainty("none")
    scalar = CausalResponseView(
        estimand="curve",
        response=response,
        estimate=2.0,
        uncertainty=none,
        support=support,
        identification=_ident(),
        evidence_status="not_supported",
    )
    text = repr(scalar)
    assert "estimate=2.000" in text
    assert "unsupported" in text
    assert "warnings=1" in text

    structured = CausalResponseView(
        estimand="curve",
        response=response,
        estimate=None,
        uncertainty=none,
        support=support,
        identification=_ident(),
    )
    assert "1 response points" in repr(structured)

    no_curve = CausalResponseView(
        estimand="curve",
        response=None,
        estimate=[1.0, 2.0],
        uncertainty=none,
        support=support,
        identification=_ident(),
    )
    assert "structured" in repr(no_curve)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"standard_error": _NAN}, "finite", id="nan_standard_error"),
        pytest.param({"standard_error": _INF}, "finite", id="inf_standard_error"),
        pytest.param(
            {"lower": [[0.0, 1.0]], "upper": [[2.0]]},
            "same width|ordered and cannot contain NaN",
            id="bounds_width",
        ),
        pytest.param(
            {"lower": [[2.0]], "upper": [[1.0]]},
            "same width|ordered and cannot contain NaN",
            id="bounds_reversed",
        ),
        pytest.param(
            {"lower": [[_NAN]], "upper": [[1.0]]},
            "same width|ordered and cannot contain NaN",
            id="bounds_nan",
        ),
    ],
)
def test_uncertainty_rejects_nonfinite_standard_error_and_malformed_bounds(
    kwargs: dict, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ResponseUncertainty("pointwise", **kwargs)


def test_identified_set_keeps_unbounded_intervals() -> None:
    uncertainty = ResponseUncertainty(
        "identified_set", lower=[[-float("inf")]], upper=[[float("inf")]]
    )
    assert uncertainty.lower == ((-float("inf"),),)
