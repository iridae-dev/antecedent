"""Python facade known-truth pin for temporal ResponseCurve / InterventionResponse."""

from __future__ import annotations

from typing import Any

import antecedent
import numpy as np
import pytest
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.intervention import Sequence, Set, Soft
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT, load_json

_ROOT = REPO_ROOT
_FIXTURE = load_json(
    _ROOT
    / "assurance/verification/conformance"
    / "response"
    / "temporal_dose_horizon"
    / "expected.json"
)


def _fixture_data() -> dict[str, np.ndarray]:
    n = int(_FIXTURE["generation"]["n"])
    t = np.array([0.0 if i % 4 in (0, 2) else (1.0 if i % 4 == 1 else -1.0) for i in range(n)])
    y = np.zeros(n)
    for i in range(n):
        y[i] = 1.0 + 2.0 * (t[i - 1] if i >= 1 else 0.0) + 3.0 * (t[i - 2] if i >= 2 else 0.0)
    return {"t": t, "y": y}


_EDGES = [("t", 1, "y", 0), ("t", 2, "y", 0)]
_ATOL = float(_FIXTURE["tolerance"]["atol"])
_MEAN = np.asarray(_FIXTURE["contract"]["surface"]["mean"], dtype=float)
_SET_PATH = np.asarray(_FIXTURE["contract"]["intervention_paths"]["set_1"], dtype=float)
_SOFT_CONST = np.asarray(_FIXTURE["contract"]["intervention_paths"]["soft_constant_1"], dtype=float)


def _response_means(result: Any) -> np.ndarray:
    assert result.response is not None
    return np.asarray([row[0] for row in result.response.values], dtype=float)


def test_temporal_response_curve_matches_fixture_and_prepared_reuse():
    data = _fixture_data()
    query = antecedent.ResponseCurve(
        "t",
        "y",
        grid=[0.0, 1.0],
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    direct = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=21),
        )
    )
    np.testing.assert_allclose(_response_means(direct), _MEAN, atol=_ATOL)
    assert direct.support.status == "supported"
    assert list(direct.support.point_status) == ["supported"] * 4

    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=query,
        refute=False,
        execution=antecedent.Execution(seed=21),
    )
    click = require_success(antecedent.estimate(prepared))
    np.testing.assert_allclose(_response_means(click), _MEAN, atol=_ATOL)
    assert prepared.structure_source == "explicit"
    # Reuse: a rebound branch on the same data reproduces the surface, and the
    # original preparation is unchanged and still estimable.
    rebound = antecedent.rebind(prepared, data=data)
    np.testing.assert_allclose(
        _response_means(require_success(antecedent.estimate(rebound))), _MEAN, atol=_ATOL
    )
    np.testing.assert_allclose(
        _response_means(require_success(antecedent.estimate(prepared))), _MEAN, atol=_ATOL
    )


def test_temporal_intervention_set_and_single_step_sequence_match_fixture():
    data = _fixture_data()
    set_query = antecedent.InterventionResponse(
        "y",
        intervention=Set("t", 1.0),
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    seq_query = antecedent.InterventionResponse(
        "y",
        intervention=Sequence([Set("t", 1.0)]),
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    soft_query = antecedent.InterventionResponse(
        "y",
        intervention=Soft("t", "constant", parameters=[1.0]),
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    set_result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=set_query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=22),
        )
    )
    seq_result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=seq_query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=22),
        )
    )
    soft_result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=soft_query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=22),
        )
    )
    np.testing.assert_allclose(_response_means(set_result), _SET_PATH, atol=_ATOL)
    np.testing.assert_allclose(_response_means(seq_result), _SET_PATH, atol=_ATOL)
    np.testing.assert_allclose(_response_means(soft_result), _SOFT_CONST, atol=_ATOL)

    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=seq_query,
        refute=False,
        execution=antecedent.Execution(seed=22),
    )
    click = require_success(antecedent.estimate(prepared))
    np.testing.assert_allclose(_response_means(click), _SET_PATH, atol=_ATOL)


def test_multi_step_sequence_matches_two_step_truth_and_does_not_collapse():
    data = _fixture_data()
    two_step = np.asarray(
        _FIXTURE["contract"]["intervention_paths"]["sequence_two_step_set_1"], dtype=float
    )
    last_step = _SET_PATH
    np.testing.assert_raises(AssertionError, np.testing.assert_allclose, two_step, last_step)
    query = antecedent.InterventionResponse(
        "y",
        intervention=Sequence([Set("t", 1.0), Set("t", 1.0)]),
        horizons=[1, 2],
        policy="pulse",
        treatment_lag=1,
    )
    result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=22),
        )
    )
    np.testing.assert_allclose(_response_means(result), two_step, atol=_ATOL)
    np.testing.assert_raises(
        AssertionError, np.testing.assert_allclose, _response_means(result), last_step
    )
    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=query,
        refute=False,
        execution=antecedent.Execution(seed=22),
    )
    click = require_success(antecedent.estimate(prepared))
    np.testing.assert_allclose(_response_means(click), two_step, atol=_ATOL)


def test_nested_sequence_refuses():
    data = _fixture_data()
    query = antecedent.InterventionResponse(
        "y",
        intervention=Sequence([Sequence([Set("t", 1.0)])]),
        horizons=[1],
        policy="pulse",
        treatment_lag=1,
    )
    with pytest.raises(CausalUnsupportedError, match="nested Sequence"):
        require_success(
            antecedent.analyze(
                data,
                graph=_EDGES,
                query=query,
                refute=False,
                inference=antecedent.Frequentist(bootstrap=0),
            )
        )


def test_pulse_projection_matches_surface_contrast():
    data = _fixture_data()
    surface = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=antecedent.ResponseCurve(
                "t",
                "y",
                grid=[0.0, 1.0],
                horizons=[1, 2],
                policy="pulse",
                treatment_lag=1,
            ),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=23),
        )
    )
    pulse = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=antecedent.PulseEffect("t", "y", treatment_lag=1, horizon_steps=1),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=23),
        )
    )
    means = _response_means(surface)
    # dose-major: mean[dose=1,h=1] - mean[dose=0,h=1] == index 2 - index 0
    contrast = float(means[2] - means[0])
    expected = float(_FIXTURE["contract"]["pulse_effect_projection"]["contrast"])
    assert contrast == pytest.approx(expected, abs=_ATOL)
    assert pulse.ate == pytest.approx(expected, abs=_ATOL)


_SURFACE_QUERY = antecedent.ResponseCurve(
    "t",
    "y",
    grid=[0.0, 1.0],
    horizons=[1, 2],
    policy="pulse",
    treatment_lag=1,
)
_NO_BAND_METHOD = "estimate.temporal_response.no_band_method"


def _column(rows: Any) -> np.ndarray:
    return np.asarray([row[0] for row in rows], dtype=float)


def _assert_band_withheld(result: Any) -> None:
    """Zero replicates: point surface only, with the withheld band diagnosed."""
    np.testing.assert_allclose(_response_means(result), _MEAN, atol=_ATOL)
    assert result.uncertainty.kind == "none"
    assert result.uncertainty.lower is None and result.uncertainty.upper is None
    assert result.simultaneous_band is None
    assert any("no pointwise or simultaneous band" in w for w in result.support.warnings)
    assert any(d.startswith(f"{_NO_BAND_METHOD}: ") for d in result.diagnostics)


def _assert_block_bands(result: Any, replicates: int) -> None:
    """Replicates: positive-width pointwise band inside the simultaneous band."""
    means = _response_means(result)
    np.testing.assert_allclose(means, _MEAN, atol=_ATOL)
    assert result.uncertainty.kind == "pointwise"
    assert result.uncertainty.level == pytest.approx(0.95)
    assert result.uncertainty.lower is not None and result.uncertainty.upper is not None
    lower = _column(result.uncertainty.lower)
    upper = _column(result.uncertainty.upper)
    widths = upper - lower
    assert np.all(widths >= 0.0)
    # Retired |dose|-scaled analytic band vanished only at dose zero.
    if np.any(widths[2:] > 1e-8):
        assert np.all(widths[:2] > 1e-8)
    assert np.all(lower <= means) and np.all(means <= upper)
    band = result.simultaneous_band
    assert band is not None
    assert band.level == pytest.approx(0.95)
    assert band.replicates == replicates
    assert band.critical >= 1.959
    assert len(band) == len(means)
    sim_lower = _column(band.lower)
    sim_upper = _column(band.upper)
    assert np.all(sim_lower <= lower) and np.all(upper <= sim_upper)
    assert not any(d.startswith(f"{_NO_BAND_METHOD}: ") for d in result.diagnostics)


def _diagnostic_values(result: Any, diagnostic_id: str) -> np.ndarray:
    for diagnostic in result.support.diagnostics:
        if diagnostic.id == diagnostic_id:
            return np.asarray(diagnostic.values, dtype=float)
    raise AssertionError(f"support diagnostic {diagnostic_id} must be published")


def _assert_pinned_block_bands(result: Any) -> None:
    """The seeded run pinned in ``block_band``: every band value to ``band_rtol``.

    A determinism pin of the circular-block bootstrap, not a coverage claim
    (coverage is the ``temporal_response_measurement`` calibration gate).
    """
    pin = _FIXTURE["contract"]["block_band"]
    rtol = float(_FIXTURE["tolerance"]["band_rtol"])

    def close(actual: Any, expected: Any, label: str) -> None:
        np.testing.assert_allclose(
            actual, np.asarray(expected, dtype=float), rtol=rtol, atol=0.0, err_msg=label
        )

    assert result.uncertainty.level == pytest.approx(pin["level"], rel=rtol)
    close(_column(result.uncertainty.lower), pin["pointwise_lower"], "pointwise_lower")
    close(_column(result.uncertainty.upper), pin["pointwise_upper"], "pointwise_upper")
    band = result.simultaneous_band
    assert band is not None
    assert band.replicates == pin["replicates"]
    assert band.critical == pytest.approx(pin["simultaneous_critical"], rel=rtol)
    close(_column(band.lower), pin["simultaneous_lower"], "simultaneous_lower")
    close(_column(band.upper), pin["simultaneous_upper"], "simultaneous_upper")
    block = pin["block_length"]
    close(
        _diagnostic_values(result, "response.temporal.block_length"),
        [block[key] for key in ("length", "rule", "testing", "rows", "dispersion_factor")],
        "block_length",
    )
    close(
        _diagnostic_values(result, "response.temporal.kernel_bias_factor"),
        pin["kernel_bias_factor"],
        "kernel_bias_factor",
    )
    close(
        _diagnostic_values(result, "response.temporal.effective_rows"),
        pin["effective_rows"],
        "effective_rows",
    )


def test_temporal_dose_horizon_point_and_block_bands_match_fixture():
    """Point surface at ``atol`` and every seeded block-band value at ``band_rtol``."""
    pin = _FIXTURE["contract"]["block_band"]
    data = _fixture_data()
    result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=_SURFACE_QUERY,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=int(pin["replicates"])),
            execution=antecedent.Execution(seed=int(pin["seed"])),
        )
    )
    _assert_block_bands(result, int(pin["replicates"]))
    _assert_pinned_block_bands(result)
    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=_SURFACE_QUERY,
        refute=False,
        inference=antecedent.Frequentist(bootstrap=int(pin["replicates"])),
        execution=antecedent.Execution(seed=int(pin["seed"])),
    )
    _assert_pinned_block_bands(require_success(antecedent.estimate(prepared)))


def test_temporal_response_zero_bootstrap_withholds_band():
    """The withheld analytic band treated lag-aligned rows as independent.

    The fixture no longer carries it; with ``bootstrap=0`` the surface keeps its
    point values and publishes no band.
    """
    data = _fixture_data()
    result = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=_SURFACE_QUERY,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=21),
        )
    )
    _assert_band_withheld(result)
    assert result.identification.method == "temporal.backdoor.unfolded"
    assert "identify.temporal_backdoor" in result.provenance["operation_ids"]
    assert result.validation is not None
    assert any(check.id == "refute.temporal_response.skipped" for check in result.validation.checks)

    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=_SURFACE_QUERY,
        refute=False,
        inference=antecedent.Frequentist(bootstrap=0),
        execution=antecedent.Execution(seed=21),
    )
    _assert_band_withheld(require_success(antecedent.estimate(prepared)))


@pytest.mark.parametrize("bootstrap", [None, 60])
def test_temporal_response_bootstrap_publishes_block_bands(bootstrap: int | None):
    data = _fixture_data()
    replicates = 199 if bootstrap is None else bootstrap
    kwargs: dict[str, Any] = {} if bootstrap is None else {"bootstrap": bootstrap}
    inference = antecedent.Frequentist(**kwargs)
    direct = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=_SURFACE_QUERY,
            refute=False,
            inference=inference,
            execution=antecedent.Execution(seed=21),
        )
    )
    _assert_block_bands(direct, replicates)
    again = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=_SURFACE_QUERY,
            refute=False,
            inference=inference,
            execution=antecedent.Execution(seed=21),
        )
    )
    assert again.uncertainty.lower == direct.uncertainty.lower
    assert again.uncertainty.upper == direct.uncertainty.upper

    if bootstrap is None:
        # Prepared temporal responses follow the latency tier like Pulse /
        # Sustained: interactive publishes no band, standard runs the omitted
        # replicate count (199), which an omitted tier also uses.
        interactive = antecedent.prepare(
            data,
            graph=_EDGES,
            query=_SURFACE_QUERY,
            refute=False,
            inference=antecedent.Frequentist(profile="interactive"),
            execution=antecedent.Execution(seed=21),
        )
        _assert_band_withheld(require_success(antecedent.estimate(interactive)))
        inference = antecedent.Frequentist(profile="standard")
    prepared = antecedent.prepare(
        data,
        graph=_EDGES,
        query=_SURFACE_QUERY,
        refute=False,
        inference=inference,
        execution=antecedent.Execution(seed=21),
    )
    click = require_success(antecedent.estimate(prepared))
    _assert_block_bands(click, replicates)


def test_temporal_intervention_path_bootstrap_publishes_block_bands():
    data = _fixture_data()
    query = antecedent.InterventionResponse(
        "y", intervention=Set("t", 1.0), horizons=[1, 2], policy="pulse", treatment_lag=1
    )
    withheld = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
        )
    )
    assert withheld.uncertainty.kind == "none"
    assert any(d.startswith(f"{_NO_BAND_METHOD}: ") for d in withheld.diagnostics)
    banded = require_success(
        antecedent.analyze(
            data,
            graph=_EDGES,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=60),
        )
    )
    np.testing.assert_allclose(_response_means(banded), _SET_PATH, atol=_ATOL)
    assert banded.uncertainty.kind == "pointwise"
    assert banded.simultaneous_band is not None
    assert banded.simultaneous_band.replicates == 60


def test_temporal_default_lag_matches_pulse():
    curve = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1])
    path = antecedent.InterventionResponse("y", intervention=Set("t", 1.0), horizons=[1])
    assert curve.treatment_lag == 1
    assert path.treatment_lag == 1
    assert antecedent.PulseEffect("t", "y").treatment_lag == 1


def test_temporal_horizons_reject_bool_and_dynamic_policy():
    with pytest.raises(antecedent.errors.CausalTypeError, match=r"horizons\[0\]"):
        antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[True])
    with pytest.raises(CausalValueError, match="pulse"):
        antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1], policy="dynamic")


def test_prepared_temporal_rejects_wrong_identifier_and_refute_click():
    data = _fixture_data()
    query = antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], horizons=[1], policy="pulse")
    with pytest.raises(CausalValueError, match="temporal.backdoor.unfolded"):
        antecedent.prepare(data, graph=_EDGES, query=query, identifier="response.backdoor")
    prepared = antecedent.prepare(data, graph=_EDGES, query=query, refute=False)
    completed = antecedent.estimate(prepared)
    require_success(completed)
    assert completed.study is not None
    with pytest.raises(CausalUnsupportedError, match="ResponseCurve cheap/full/placebo"):
        require_success(completed.study.refute())


def _feedback(**changes: Any) -> antecedent.FeedbackMechanism:
    fields: dict[str, Any] = {
        "delay": 1,
        "level": 1.0,
        "autoregression": 0.5,
        "input_gain": 2.0,
        "innovation_variance": 1.0,
    }
    fields.update(changes)
    return antecedent.FeedbackMechanism(**fields)


@pytest.mark.parametrize("policy", ["pulse", "sustained"])
def test_declared_feedback_reaches_the_response(policy: str):
    query = antecedent.ResponseCurve(
        "t",
        "y",
        grid=[0.0, 1.0],
        horizons=[1],
        policy=policy,
        treatment_lag=1,
        feedback=_feedback(initial_law="origin", initial_state=0.25),
    )
    assert query.feedback is not None
    assert query.feedback.initial_law == "origin"
    result = require_success(
        antecedent.analyze(
            _fixture_data(),
            graph=_EDGES,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=21),
        )
    )
    assert result.response is not None
    # One step of the declared transition x1 = autoregression * x0 + input_gain * level, with
    # x0 = 0.25, autoregression 0.5, gain 2.0 and the held level 1.0: 0.5 * 0.25 + 2 * 1 = 2.125.
    np.testing.assert_allclose(_response_means(result), [0.5 * 0.25 + 2.0 * 1.0], atol=1e-12)
    # Each declared coefficient reaches the response (a gain of zero leaves only the carried state).
    for changes, expected in (
        ({"initial_state": 0.0}, 2.0),
        ({"input_gain": 0.0}, 0.5 * 0.25),
        ({"autoregression": 0.0}, 2.0),
        ({"input_gain": 3.0, "autoregression": 0.2}, 0.2 * 0.25 + 3.0),
    ):
        varied = require_success(
            antecedent.analyze(
                _fixture_data(),
                graph=_EDGES,
                query=antecedent.ResponseCurve(
                    "t",
                    "y",
                    grid=[0.0, 1.0],
                    horizons=[1],
                    policy=policy,
                    treatment_lag=1,
                    feedback=_feedback(
                        **{"initial_law": "origin", "initial_state": 0.25, **changes}
                    ),
                ),
                refute=False,
                inference=antecedent.Frequentist(bootstrap=0),
                execution=antecedent.Execution(seed=21),
            )
        )
        np.testing.assert_allclose(
            _response_means(varied), [expected], atol=1e-12, err_msg=str(changes)
        )


def test_feedback_is_keyword_only_and_validated():
    with pytest.raises(TypeError, match="positional"):
        antecedent.FeedbackMechanism(1, 1.0, 0.5, 2.0, 1.0)  # type: ignore[misc]
    for changes in (
        {"delay": 0},
        {"level": float("nan")},
        {"autoregression": float("inf")},
        {"innovation_variance": -1.0},
        {"initial_law": " "},
    ):
        with pytest.raises(CausalValueError):
            _feedback(**changes)
    with pytest.raises(CausalValueError, match="feedback requires horizons"):
        antecedent.ResponseCurve("t", "y", grid=[0.0, 1.0], feedback=_feedback())
    with pytest.raises(CausalValueError, match="feedback requires horizons"):
        antecedent.InterventionResponse("y", intervention=Set("t", 1.0), feedback=_feedback())
