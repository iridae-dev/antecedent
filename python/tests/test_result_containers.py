"""Container dunders on the views that are conceptually collections.

Covers ``ValidationView`` (len/iter/getitem/.failed/.to_columns),
``PosteriorView`` (__array__/.interval), and ``IdentificationView.__bool__``
edge cases beyond the happy path already covered in test_result_repr.py.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent.results import (
    IdentificationView,
    PosteriorView,
    RefutationReport,
    ValidationView,
)


def _refutation(refuter: str, passed: bool) -> RefutationReport:
    return RefutationReport(
        refuter=refuter,
        original_ate=1.0,
        refuted_ate=0.01 if passed else 0.9,
        comparison=0.1,
        informative=True,
        passed=passed,
        failure_condition=None if passed else "too close",
        replicates=50,
    )


# --- IdentificationView.__bool__ -----------------------------------------------------


def test_identification_view_bool_is_an_exact_status_lookup():
    """Padded or re-cased status strings are not native statuses: warn, not identified."""
    for status in ("  NonparametricallyIdentified  ", "nonparametricallyidentified"):
        view = IdentificationView(
            status=status,
            method="m",
            adjustment_set=[],
            assumption_count=0,
            derivation_step_count=0,
        )
        with pytest.warns(RuntimeWarning, match="unrecognized identification status"):
            assert not bool(view)


# --- ValidationView -----------------------------------------------------


def _validation_view(*reports):
    passed = all(r.passed for r in reports)
    return ValidationView(
        passed=passed, ran=bool(reports), count=len(reports), reports=list(reports)
    )


def test_validation_view_container_behaviours():
    reports = [_refutation("placebo", True), _refutation("bootstrap", False)]
    view = ValidationView(passed=False, ran=True, count=2, reports=reports)

    assert len(view) == 2
    assert list(view) == reports
    assert view[0] is reports[0]
    assert view[-1] is reports[1]
    assert view["bootstrap"] is reports[1]
    assert view.failed == [reports[1]]

    empty = ValidationView(passed=False, ran=False, count=0)
    assert len(empty) == 0
    assert list(empty) == []

    all_passed = _validation_view(_refutation("placebo", True), _refutation("bootstrap", True))
    assert all_passed.failed == []


@pytest.mark.parametrize(
    ("key", "error", "match"),
    [
        ("does_not_exist", KeyError, "does_not_exist"),
        (5, IndexError, "tuple index out of range"),
    ],
    ids=["missing-key", "out-of-range"],
)
def test_validation_view_getitem_error_types(key, error, match):
    view = ValidationView(passed=True, ran=True, count=1, reports=[_refutation("placebo", True)])
    with pytest.raises(error, match=match):
        view[key]


def test_validation_view_to_columns():
    reports = [_refutation("placebo", True), _refutation("bootstrap", False)]
    view = ValidationView(passed=False, ran=True, count=2, reports=reports)
    cols = view.to_columns()
    assert cols["refuter"] == ["placebo", "bootstrap"]
    assert cols["passed"] == [True, False]
    assert not hasattr(view, "to_pandas")
    assert not hasattr(view, "to_arrow")


# --- PosteriorView.__array__ -----------------------------------------------------


def test_posterior_view_array_raises_without_artifact():
    view = PosteriorView(
        effect_mean=1.0,
        effect_sd=0.1,
        q025=0.8,
        q975=1.2,
        n_draws=5,
        p_below_zero=0.1,
        backend="conjugate",
        artifact=None,
    )
    with pytest.raises(ValueError, match="artifact"):
        np.asarray(view)


def test_posterior_view_array_decodes_real_artifact():
    from antecedent import _native as native

    artifact = native.PosteriorArtifact.from_moments(
        n_draws=5,
        mean=[1.0],
        sd=[0.1],
        q025=[0.8],
        q975=[1.2],
        backend_id="conjugate",
        identification="NonparametricallyIdentified",
        quantity_names=["ate"],
    )
    encoded = native.encode_posterior_artifact(artifact)
    view = PosteriorView(
        effect_mean=1.0,
        effect_sd=0.1,
        q025=0.8,
        q975=1.2,
        n_draws=5,
        p_below_zero=0.1,
        backend="conjugate",
        artifact=encoded,
    )
    arr = np.asarray(view)
    # Consistency check: the view returns exactly what the native decoder yields for its artifact.
    # A moments-only artifact carries no draws, so the decoded array is legitimately empty.
    assert np.isfinite(arr).all()
    np.testing.assert_array_equal(arr, np.asarray(native.decode_posterior_artifact(encoded)))


# --- PosteriorView.interval -----------------------------------------------------


def test_posterior_view_interval_levels_and_missing_quantiles():
    view = PosteriorView(
        effect_mean=1.0,
        effect_sd=0.1,
        q025=0.8,
        q975=1.2,
        n_draws=5,
        p_below_zero=0.1,
        backend="x",
    )
    assert view.interval() == (0.8, 1.2)
    assert view.interval(level=0.95) == (0.8, 1.2)
    with pytest.raises(ValueError, match="0.95"):
        view.interval(level=0.90)

    missing = PosteriorView(
        effect_mean=None,
        effect_sd=None,
        q025=None,
        q975=None,
        n_draws=None,
        p_below_zero=None,
        backend=None,
    )
    with pytest.raises(ValueError, match="no scalar-effect quantiles"):
        missing.interval()
