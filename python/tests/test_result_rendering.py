"""Live executions render their identification state honestly.

One verdict renderer (banner, reprs, statement), nested views that never show a lone
point and interval for a set-identified claim, one ``answer`` vocabulary across live
and loaded results, readable report targets, and a calibration row with no ``None``.
"""

from __future__ import annotations

import html as html_text
import math
import re
import warnings

import antecedent as ant
import numpy as np
import pytest
from antecedent._verdict import describe_status
from antecedent.outcomes import require_success
from antecedent.results import Answer, CalibrationInfo
from antecedent.results._execution import ANSWER_KINDS, CLAIM_KIND_ANSWERS

from _loaded_results import assert_answer_kept

GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]
# z - t undirected: both completions identify the effect with different adjustment sets.
PARTIAL = ant.Cpdag.from_directed_undirected(
    ["t", "y", "z"], [("t", "y"), ("z", "y")], [("z", "t")]
)
# Fully undirected triangle: one completion leaves the effect unidentified.
GRAPH_DEPENDENT = ant.Cpdag.from_directed_undirected(
    ["t", "y", "z"], [], [("z", "t"), ("t", "y"), ("z", "y")]
)


def _summary(result) -> str:
    """``repr(result)`` without the note a development build adds for a route a release build
    would refuse: whether a route would be refused follows the support records, not this code."""
    text = repr(result)
    if text.startswith("development build: would have refused ("):
        text = text.split("\n", 1)[1]
    return text


def _continuous(n: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = 0.8 * z + rng.normal(size=n)
    y = 1.5 * t + z + rng.normal(size=n)
    return {"t": t, "y": y, "z": z}


def _run(graph, *, bayesian: bool):
    inference = (
        ant.Bayesian(n_draws=64, backend="conjugate") if bayesian else ant.Frequentist(bootstrap=20)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return require_success(
            ant.analyze(
                _continuous(),
                graph=graph,
                query=ant.AverageEffect("t", "y"),
                inference=inference,
                refute="none",
            )
        )


def _banner(html: str) -> tuple[str, str]:
    match = re.search(r'antecedent-ar-banner (ar-[a-z]+)"><span>([^<]*)</span>', html)
    assert match is not None, html[:400]
    return match.group(1), match.group(2)


@pytest.fixture(scope="module")
def partial_frequentist():
    return _run(PARTIAL, bayesian=False)


@pytest.fixture(scope="module")
def partial_bayesian():
    return _run(PARTIAL, bayesian=True)


@pytest.fixture(scope="module")
def graph_dependent():
    return _run(GRAPH_DEPENDENT, bayesian=False)


@pytest.fixture(scope="module")
def identified():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return require_success(
            ant.analyze(
                _continuous(),
                graph=GRAPH,
                query=ant.AverageEffect("t", "y"),
                refute="none",
                inference=ant.Frequentist(bootstrap=0),
            )
        )


# --- one verdict renderer ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fixture", "status", "banner", "repr_prefix"),
    [
        (
            "partial_frequentist",
            "PartiallyIdentified",
            ("ar-caution", "Partially identified"),
            "<AnalysisResult partially identified ",
        ),
        (
            "partial_bayesian",
            "PartiallyIdentified",
            ("ar-caution", "Partially identified"),
            "<AnalysisResult partially identified ",
        ),
        (
            "graph_dependent",
            "GraphDependent",
            ("ar-caution", "Graph-dependent"),
            "<AnalysisResult graph-dependent ",
        ),
        (
            "identified",
            None,
            ("ar-ok", "Identified"),
            "<AnalysisResult identified effect=",
        ),
    ],
)
def test_banner_and_repr_say_the_identification_status(
    fixture, status, banner, repr_prefix, request
):
    result = request.getfixturevalue(fixture)
    html = result._repr_html_()
    if status is not None:
        assert result.identification.status == status
    assert _banner(html) == banner
    if status == "PartiallyIdentified":
        assert "Not identified" not in html
    assert _summary(result).startswith(repr_prefix)


def test_a_noncausal_status_is_neither_identified_nor_a_failed_identification():
    from antecedent._claim import identification_statement, result_claim
    from antecedent._verdict import verdict_for, verdict_tone

    assert verdict_for("NotClaimed") == "not claimed"
    assert describe_status("NotClaimed") == "not claimed"
    assert verdict_tone("NotClaimed") == "noncausal"
    statement = identification_statement("effect", "NotClaimed", "regression", ["z"])
    assert "noncausal association" in statement
    assert "identification is not claimed" in statement
    assert "adjusting" not in statement
    sentence = result_claim(
        query="effect",
        status="NotClaimed",
        method=None,
        adjustment_set=(),
        answer=Answer("associational", detail="noncausal_association"),
        calibration=None,
    )
    assert "not an effect of any intervention" in sentence


def test_parametric_identification_keeps_its_qualifier():
    rng = np.random.default_rng(1)
    z = rng.normal(size=300)
    t = (rng.uniform(size=300) < 1 / (1 + np.exp(-z))).astype(float)
    y = t + z + rng.normal(scale=0.2, size=300)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = require_success(
            ant.analyze(
                {"t": t, "y": y, "z": z},
                graph=GRAPH,
                query=ant.Counterfactual("t", "y"),
                refute="none",
                inference=ant.Frequentist(bootstrap=0),
            )
        )
    assert result.identification.status == "IdentifiedUnderParametricRestrictions"
    assert _summary(result).startswith("<AnalysisResult identified under parametric restrictions ")
    assert "identified under parametric restrictions" in repr(result.identification)
    assert _banner(result._repr_html_()) == ("ar-ok", "Identified under parametric restrictions")
    staged = ant.Identification.from_view(result.identification, graph=GRAPH, query=result.query)
    assert "is identified under parametric restrictions by gcm.parametric" in staged.statement
    assert staged.to_dict()["qualified_verdict"] == "identified under parametric restrictions"
    assert staged.verdict == "identified"


def test_supported_design_routes_are_nonparametric():
    from test_transport_interference_lifecycle import (
        _interference_design,
        _interference_query,
        _transport_data,
        _transport_graph,
        _transport_query,
    )

    transport_result = require_success(
        ant.analyze(_transport_data(80, 1), graph=_transport_graph(), query=_transport_query())
    )
    assignment, data = _interference_design()
    interference_result = require_success(
        ant.analyze(data, graph=[], query=_interference_query(assignment))
    )
    for result, method_prefix in (
        (transport_result, "transport.sid"),
        (interference_result, "interference.design"),
    ):
        assert result.identification.status == "NonparametricallyIdentified"
        assert result.identification.method.startswith(method_prefix)
        assert _banner(result._repr_html_()) == ("ar-ok", "Identified")
        assert _summary(result).startswith("<AnalysisResult identified ")
        assert "parametric restrictions" not in repr(result)
        assert "parametric restrictions" not in repr(result.identification)


# --- nested views of a set-identified result -----------------------------------------------


def test_nested_views_withhold_or_show_the_point_by_limitation(
    partial_frequentist, partial_bayesian, identified
):
    for name, result in (
        ("partial_frequentist", partial_frequentist),
        ("partial_bayesian", partial_bayesian),
    ):
        assert result.estimate.limitation == "identified_set", name
        text = repr(result.estimate)
        assert "(identified_set)" in text, name
        assert "ate=" not in text and "se=" not in text, name

    posterior = partial_bayesian.posterior
    assert posterior is not None and posterior.limitation == "identified_set"
    text = repr(posterior)
    assert "(identified_set)" in text
    assert "mean=" not in text and "ci95" not in text
    html = posterior._repr_html_()
    assert "identified_set" in html
    assert "95% CI" not in html and "±" not in html

    assert identified.estimate.limitation is None
    assert "ate=" in repr(identified.estimate)


def test_posterior_unidentified_mass_is_never_negative_zero(partial_bayesian):
    mass = partial_bayesian.posterior.unidentified_mass
    assert mass == 0.0
    assert math.copysign(1.0, mass) == 1.0


# --- one answer vocabulary -------------------------------------------------------------------


def test_answer_kind_is_closed():
    assert set(CLAIM_KIND_ANSWERS.values()) <= set(ANSWER_KINDS)
    with pytest.raises(ValueError, match="Answer.kind"):
        Answer("mixture")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("fixture", "kind", "detail"),
    [
        ("identified", "point", None),
        # A partially identified static class answer carries the identified set
        # over its completions, so it is bounds, not an unquantified partial.
        ("partial_frequentist", "bounds", "identified_set"),
        ("partial_bayesian", "bounds", "identified_set"),
        ("graph_dependent", "bounds", "unidentified_mass"),
    ],
)
def test_live_and_loaded_answers_agree(fixture, kind, detail, request):
    result = request.getfixturevalue(fixture)
    loaded = require_success(ant.load(bytes(result.export())))
    assert_answer_kept(loaded)
    assert result.answer.kind == kind
    assert loaded.answer.kind == kind
    assert loaded.answer.detail == result.answer.detail == detail
    assert loaded.answer.bounds == result.answer.bounds
    if kind == "point":
        assert loaded.answer.value == result.answer.value


def test_bounds_answer_carries_the_identified_set_live_and_loaded():
    from test_temporal_class_bayesian_envelope import _PIN, _cpdag, _pulse, _series

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = require_success(
            ant.analyze(
                _series(_PIN),
                graph=_cpdag(),
                query=_pulse(_PIN),
                inference=ant.Bayesian(n_draws=64, backend="conjugate"),
                refute=False,
                execution=ant.Execution(seed=7),
            )
        )
    loaded = require_success(ant.load(bytes(result.export())))
    assert result.answer.kind == loaded.answer.kind == "bounds"
    assert result.answer.bounds is not None
    assert loaded.answer.bounds == result.answer.bounds
    assert result.answer.bounds == result.structural_identified_set
    assert "bounds=[" in repr(result)


def test_function_valued_answers_agree_live_and_loaded():
    rng = np.random.default_rng(3)
    z = rng.normal(size=200)
    t = z + rng.normal(scale=0.35, size=200)
    y = t + z + rng.normal(scale=0.2, size=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = require_success(
            ant.analyze(
                {"t": t, "y": y, "z": z},
                graph=GRAPH,
                query=ant.ResponseJacobian(["t"], ["y"], at={"t": 0.5}),
                estimator_config={"bandwidth": 0.45},
                refute="none",
                inference=ant.Frequentist(bootstrap=0),
            )
        )
    assert result.answer.kind == "response"
    assert require_success(ant.load(bytes(result.export()))).answer.kind == "response"


def test_limited_function_valued_answer_is_partial_live_and_loaded():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = require_success(
            ant.analyze(
                _continuous(n=300),
                graph=PARTIAL,
                query=ant.ResponseCurve("t", "y", grid=[0.0, 0.5, 1.0]),
                inference=ant.Frequentist(bootstrap=0),
                refute="none",
            )
        )
    loaded = require_success(ant.load(bytes(result.export())))
    assert result.answer.kind == loaded.answer.kind == "partial"
    assert result.answer.detail == loaded.answer.detail
    assert result.answer.detail is not None
    verdict = describe_status(result.identification.status)
    assert verdict in {"partially identified", "graph-dependent"}
    assert repr(result).startswith(f"<CausalResponseView {verdict} answer=partial limitation=")


# --- readable report target ------------------------------------------------------------------


def test_report_target_query_uses_variable_names_live_and_loaded(identified):
    for report in (
        identified.inspect().to_dict(),
        require_success(ant.load(bytes(identified.export()))).inspect().to_dict(),
    ):
        query = report["target"]["query"]
        assert query["kind"] == "average_effect"
        assert (query["treatment"], query["outcome"]) == ("t", "y")
        assert (query["treatment_id"], query["outcome_id"]) == (0, 1)
        assert query["target_population"] == "all_observed"


# --- calibration row ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("slot", "expected"),
    [
        (
            {"status": "calibrated", "record_id": "cov.a"},
            "calibrated · record cov.a",
        ),
        (
            {"status": "outside_measured_scope", "record_id": "cov.b"},
            "outside_measured_scope · record cov.b",
        ),
        (
            {"status": "not_measured", "reason": "estimator_grid_not_measured"},
            "not_measured · reason estimator_grid_not_measured",
        ),
        (
            {
                "status": "measured_below_nominal",
                "record_id": "cov.c",
                "reason": "boundary_record",
                "level": 0.95,
                "observed_coverage": 0.912,
                "replicates": 400,
            },
            "measured_below_nominal · reason boundary_record · record cov.c · level 0.95"
            " · observed coverage 0.912 · 400 replicates",
        ),
        (
            {"status": "calibrated", "record_id": "cov.d", "new_field": "x"},
            "calibrated · record cov.d · new_field x",
        ),
    ],
)
def test_calibration_describe_renders_every_status(slot, expected):
    info = CalibrationInfo.from_contract({"claim": {"calibration": slot}})
    assert info.status == slot["status"]
    assert info.describe() == expected
    assert "None" not in info.describe()


def test_synthetic_control_inspection_agrees_for_live_and_saved_panel_evidence():
    functional = "synthetic_control/posterior_average+donors=40+post_periods=5"
    slot = {
        "status": "measured_below_nominal",
        "nominal": 0.95,
        "observed": 1828 / 1993,
        "basis": {"key": {"functional": functional}, "scope": {"row_count": 40}},
        "interval_counts": {"attempted": 2000, "returned": 1993, "covered": 1828},
    }
    live = {
        "calibration_status": "measured_below_nominal",
        "calibration_level": "0.95",
        "calibration_observed_coverage": str(1828 / 1993),
        "calibration_panel_functional": functional,
        "calibration_pre_treatment_periods": "40",
        "calibration_attempted_panels": "2000",
        "calibration_returned_intervals": "1993",
        "calibration_covered_intervals": "1828",
    }
    for contract in ({"claim": {"calibration": slot}}, live):
        view = CalibrationInfo.from_contract(contract)
        assert (view.donor_count, view.pre_treatment_periods, view.post_treatment_periods) == (
            40,
            40,
            5,
        )
        assert view.level == 0.95
        assert view.observed_coverage == 1828 / 1993
        assert (
            "1828/1993 returned intervals covered across 2000 simulated panels" in view.describe()
        )


def test_calibration_status_outside_the_four_codes_is_refused():
    for old in ("scope_not_assessed", "unavailable", "boundary"):
        with pytest.raises(ValueError, match="unknown calibration status"):
            CalibrationInfo.from_contract({"claim": {"calibration": {"status": old}}})


def test_calibration_row_in_notebook_card_has_no_none(partial_bayesian, identified):
    for result in (partial_bayesian, identified):
        html = result._repr_html_()
        row = re.search(r"Calibration</span><span>([^<]*)</span>", html)
        assert row is not None
        assert "None" not in row.group(1)
        # The card is HTML: its text is the described line after entity escaping.
        shown = html_text.unescape(row.group(1))
        assert shown == result.calibration.describe()
        assert shown.startswith(result.calibration.status)
