"""Python-only semantic surface for the causal-response primitives."""

from __future__ import annotations

import dataclasses
import math

import antecedent
import numpy as np
import pytest
from antecedent import interference, intervention, observation
from antecedent.errors import CausalUnsupportedError, CausalValueError
from antecedent.outcomes import require_success
from antecedent.results import (
    CausalResponseView,
    IdentificationView,
    ResponseUncertainty,
    ResponseView,
    SupportDiagnostic,
    SupportReport,
)
from antecedent.transport import advanced as transport

from _repo_text import REPO_ROOT


def test_only_queries_are_reexported_at_root():
    for name in (
        "ResponseCurve",
        "AverageDerivative",
        "PointDerivative",
        "Elasticity",
        "SemiElasticity",
        "DirectionalDerivative",
        "ResponseJacobian",
        "InterventionResponse",
    ):
        assert name in antecedent.__all__
    for name in ("SelectionDiagram", "RightCensored", "NeighborFraction"):
        assert name not in antecedent.__all__
        assert not hasattr(antecedent, name)


def test_response_query_validation_and_repr():
    curve = antecedent.ResponseCurve("a", "y", grid=[0.0, 0.5, 1.0])
    assert curve.treatment == "a"
    assert curve.outcome == "y"
    with pytest.raises(CausalValueError, match="strictly increasing"):
        antecedent.ResponseCurve("a", "y", grid=[0.0, 0.0])
    with pytest.raises(CausalValueError, match="positive"):
        antecedent.Elasticity("a", "y", at=0.0)
    with pytest.raises(CausalValueError, match="one value per treatment"):
        antecedent.ResponseJacobian(["a", "b"], ["y"], at=[0.0])
    with pytest.raises(CausalValueError, match="non-zero"):
        antecedent.DirectionalDerivative(["a", "b"], ["y"], at=[0.0, 0.0], direction=[0.0, 0.0])


def test_stage_specs_are_frozen_and_keep_assumptions_separate():
    intervention_spec = intervention.Set("dose", 1.0)
    assert intervention_spec.variable == "dose"
    with pytest.raises(dataclasses.FrozenInstanceError, match="cannot assign to field 'value'"):
        intervention_spec.value = 2.0  # type: ignore[misc]

    mechanism = observation.RightCensored("event_time", "time", "censor_time", "event")
    assumption = observation.IndependentGiven(["age", "group"])
    assert mechanism.censoring == "censor_time"
    assert assumption.variables == ["age", "group"]
    with pytest.raises(dataclasses.FrozenInstanceError, match="cannot assign to field 'latent'"):
        mechanism.latent = "changed"  # type: ignore[misc]

    diagram = transport.SelectionDiagram("trial", "target", ["age"])
    query = transport.TransportQuery(antecedent.AverageEffect("a", "y"), diagram)
    assert query.diagram.source == "trial"
    assert list(query.diagram.selections) == ["age"]

    exposure = interference.NeighborFraction()
    interference_query = interference.InterferenceQuery(
        interference.BernoulliAssignment(0.5),
        exposure,
        interference.ExposureContrast(
            "y",
            interference.ExposureLevel(0.0, 0.0),
            interference.ExposureLevel(0.0, 1.0),
        ),
    )
    assert type(interference_query.exposure) is interference.NeighborFraction


def test_response_result_views_validate_shape_and_report_orthogonal_axes():
    response = ResponseView(
        treatments=["a"],
        outcomes=["y"],
        points=[[0.0], [1.0]],
        values=[[2.0], [3.0]],
    )
    support = SupportReport(
        "extrapolative",
        {"a": (0.0, 1.0)},
        diagnostics=[SupportDiagnostic("local_ess", [18.0], "below the configured threshold")],
        warnings=["upper grid point depends on extrapolation"],
    )
    uncertainty = ResponseUncertainty(
        "pointwise", lower=[[1.5], [2.4]], upper=[[2.5], [3.6]], level=0.95
    )
    result = CausalResponseView(
        estimand=antecedent.ResponseCurve("a", "y", grid=[0.0, 1.0]),
        response=response,
        estimate=None,
        uncertainty=uncertainty,
        support=support,
        identification=IdentificationView(
            status="NonparametricallyIdentified",
            method="response.backdoor",
            adjustment_set=[],
            assumption_count=0,
            derivation_step_count=0,
        ),
    )
    assert len(response) == 2
    assert not support
    mixed = SupportReport(
        "extrapolative",
        {"a": (0.0, 1.0)},
        point_status=("supported", "outside_empirical_support"),
    )
    assert mixed.point_status == ("supported", "outside_empirical_support")
    assert "cells=2" in repr(mixed)
    with pytest.raises(CausalValueError, match="unknown support status"):
        SupportReport("supported", {"a": (0.0, 1.0)}, point_status=("nope",))
    assert "extrapolative" in repr(result)
    assert "warnings=1" in repr(result)
    assert "95.0%" in repr(uncertainty)

    with pytest.raises(CausalValueError, match="same number of rows"):
        ResponseView(["a"], ["y"], [[0.0]], [])
    with pytest.raises(CausalValueError, match="both be provided"):
        ResponseUncertainty("pointwise", lower=[[0.0]], upper=None)


def test_response_curve_runs_through_public_analyze_api():
    rng = np.random.default_rng(17)
    confounder = rng.normal(size=400)
    treatment = 0.7 * confounder + rng.normal(size=400)
    outcome = 2.0 * treatment + confounder + rng.normal(scale=0.2, size=400)
    query = antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5])

    result = require_success(
        antecedent.analyze(
            {"x": confounder, "a": treatment, "y": outcome},
            query=query,
            graph=[("x", "a"), ("x", "y"), ("a", "y")],
        )
    )

    assert result.estimand is not query
    assert result.estimand.treatment == query.treatment
    assert result.estimand.outcome == query.outcome
    assert tuple(result.estimand.grid) == tuple(query.grid)
    assert result.response is not None
    assert [list(point) for point in result.response.points] == [[-0.5], [0.0], [0.5]]
    # Structural truth E[Y | do(a)] = 2 a + E[x] for y = 2 a + x + e (observed error 0.015).
    np.testing.assert_allclose(
        np.asarray(result.response.values).ravel(),
        [2.0 * g + confounder.mean() for g in (-0.5, 0.0, 0.5)],
        atol=0.05,
    )
    assert result.provenance["operation_id"] == "estimate.response.kennedy_dr"
    assert result.identification.status == "NonparametricallyIdentified"
    tail = next(d for d in result.support.diagnostics if d.id == "response.outcome_tail_ratio")
    assert tail.values[0] < tail.values[1]
    assert not any("least-squares Kennedy nuisances" in w for w in result.support.warnings)


def test_static_curve_labels_each_coordinate_and_scopes_its_diagnostics():
    rng = np.random.default_rng(17)
    treatment = rng.normal(size=400)
    outcome = 2.0 * treatment + rng.normal(scale=0.2, size=400)
    query = antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5])

    result = require_success(
        antecedent.analyze({"a": treatment, "y": outcome}, query=query, graph=[("a", "y")])
    )

    cells = list(result.support.point_status)
    assert len(cells) == 3
    assert cells == ["supported"] * 3
    # ``status`` stays the worst-label summary for old consumers.
    assert result.support.status == "supported"
    by_id = {d.id: d for d in result.support.diagnostics}
    assert by_id["response.local_ess"].scope == "per_coordinate"
    assert len(by_id["response.local_ess"].values) == 3
    assert by_id["response.outcome_tail_ratio"].scope == "global"
    assert by_id["response.conditional_density_floor_rows"].scope == "global"


def test_heavy_tailed_outcome_warns_without_demoting_support():
    rng = np.random.default_rng(17)
    n = 400
    confounder = rng.normal(size=n)
    treatment = 0.7 * confounder + rng.normal(size=n)
    outcome = 2.0 * treatment + confounder + rng.normal(scale=0.2, size=n)
    outcome[:3] = [1_000.0, -1_000.0, 800.0]
    result = require_success(
        antecedent.analyze(
            {"x": confounder, "a": treatment, "y": outcome},
            query=antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=[("x", "a"), ("x", "y"), ("a", "y")],
        )
    )
    assert result.evidence_status == "supported"
    assert result.support.status == "supported"
    tail = next(d for d in result.support.diagnostics if d.id == "response.outcome_tail_ratio")
    assert tail.values[0] > tail.values[1]
    assert any("least-squares Kennedy nuisances" in w for w in result.support.warnings)
    assert "warnings=" in repr(result)
    by_id = {d.id: d for d in result.support.diagnostics}
    assert "response.pseudo_outcome_winsor_shift" in by_id
    assert len(by_id["response.pseudo_outcome_winsor_shift"].values) == 3


# Truth for y = 1 + 2 a + 0.8 x + e: E[Y | do(a ~ spec)] = 1 + 2 E[a under spec] + 0.8 E[x],
# with the sample means of x and a standing in for the population means (observed error 0.007).
@pytest.mark.parametrize(
    ("spec", "mean_a"),
    [
        (intervention.Set("a", 0.25), lambda a_bar: 0.25),
        (intervention.Shift("a", 0.25), lambda a_bar: a_bar + 0.25),
        (intervention.Bernoulli("a", 0.4), lambda a_bar: 0.4),
        (intervention.Gaussian("a", 0.25, 0.01), lambda a_bar: 0.25),
        (intervention.Categorical("a", [0.2, 0.8]), lambda a_bar: 0.8),
    ],
)
def test_intervention_response_runs_through_public_analyze_api(spec, mean_a):
    rng = np.random.default_rng(1701)
    x = rng.normal(size=400)
    a = 0.7 * x + rng.normal(size=400)
    y = 1.0 + 2.0 * a + 0.8 * x + rng.normal(scale=0.1, size=400)
    query = antecedent.InterventionResponse("y", intervention=spec)
    result = require_success(
        antecedent.analyze(
            {"x": x, "a": a, "y": y},
            query=query,
            graph=[("x", "a"), ("x", "y"), ("a", "y")],
        )
    )
    truth = 1.0 + 2.0 * mean_a(a.mean()) + 0.8 * x.mean()
    assert result.estimate == pytest.approx(truth, abs=0.03)
    assert result.provenance["operation_id"] == "estimate.response.intervention_gcomp"


def test_response_curve_graph_posterior_retains():
    n = 80
    z = np.linspace(0.0, 1.0, n, dtype=np.float64)
    t = z + 0.1
    y = 1.0 + 2.0 * t + z
    columns = {"t": t, "y": y, "z": z}
    result = require_success(
        antecedent.analyze(
            columns,
            discovery=antecedent.discovery.ExactDagPosterior().run(
                columns, execution=antecedent.Execution(seed=1)
            ),
            query=antecedent.ResponseCurve("t", "y", grid=[0.0, 0.5, 1.0]),
            inference=antecedent.Bayesian(n_draws=32, prior_scale=100.0, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.study is not None
    loaded = antecedent.artifacts.loads(bytes(result.export()))
    assert loaded.payload_kind == "analysis_result"


def test_intervention_response_checks_strategy_and_fails_closed():
    data = {"a": np.arange(40, dtype=float), "y": np.arange(40, dtype=float)}
    query = antecedent.InterventionResponse("y", intervention=intervention.Set("a", 1.0))
    with pytest.raises(ValueError, match="requires estimator"):
        require_success(
            antecedent.analyze(
                data,
                query=query,
                graph=[("a", "y")],
                estimator="response.kennedy_dr",
            )
        )
    with pytest.raises(CausalUnsupportedError, match="temporal response cell"):
        require_success(
            antecedent.analyze(
                data,
                query=antecedent.InterventionResponse(
                    "y", intervention=intervention.Soft("a", "replacement")
                ),
                graph=[("a", "y")],
            )
        )


def test_response_strategy_options_are_checked_not_silently_ignored():
    rng = np.random.default_rng(18)
    treatment = rng.normal(size=240)
    outcome = 2.0 * treatment + rng.normal(scale=0.2, size=240)
    query = antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5])
    data = {"a": treatment, "y": outcome}

    accepted = require_success(
        antecedent.analyze(
            data,
            query=query,
            graph=[("a", "y")],
            identifier=antecedent.Identifier.RESPONSE_BACKDOOR,
            estimator=antecedent.Estimator.RESPONSE_KENNEDY_DR,
        )
    )
    assert accepted.response is not None
    with pytest.raises(ValueError, match="requires identifier"):
        require_success(
            antecedent.analyze(
                data,
                query=query,
                graph=[("a", "y")],
                identifier=antecedent.Identifier.FRONTDOOR,
            )
        )
    with pytest.raises(ValueError, match="requires estimator"):
        require_success(
            antecedent.analyze(
                data,
                query=query,
                graph=[("a", "y")],
                estimator=antecedent.Estimator.AIPW,
            )
        )


def test_accepted_discovery_dag_is_an_artifact_first_response_input():
    rng = np.random.default_rng(170)
    a = rng.normal(size=320)
    y = 1.8 * a + rng.normal(scale=0.25, size=320)
    accepted = antecedent.AcceptedGraph.from_graph(
        antecedent.Dag.from_edges(["a", "y"], [("a", "y")]),
        algorithm_id="ges",
    )
    query = antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5])

    result = require_success(antecedent.analyze({"a": a, "y": y}, query=query, graph=accepted))

    assert result.response is not None
    assert result.identification.status == "NonparametricallyIdentified"
    assert accepted.version == 1
    with pytest.raises(CausalUnsupportedError, match="already accepted"):
        require_success(
            antecedent.analyze(
                {"a": a, "y": y},
                query=query,
                graph=accepted,
                discovery=antecedent.discovery.PC().run({"a": a, "y": y}),
            )
        )


def test_pag_mean_curve_is_supported_mass_weighted_envelope():
    rng = np.random.default_rng(171)
    a = rng.normal(size=360)
    y = 2.0 * a + rng.normal(scale=0.3, size=360)
    r = rng.normal(size=len(a))
    s = rng.normal(size=len(a))
    v = rng.normal(size=len(a))
    pag = antecedent.Pag.from_marked_edges(
        ["a", "y", "r", "s", "v"],
        [("r", "a", "tail", "arrow"), ("a", "y", "tail", "arrow"), ("s", "v", "circle", "circle")],
    )

    result = require_success(
        antecedent.analyze(
            {"a": a, "y": y, "r": r, "s": s, "v": v},
            query=antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=pag,
        )
    )
    assert result.response is not None
    # y = 2 a + e with a unconfounded: E[Y | do(a)] = 2 a (observed error 0.024).
    np.testing.assert_allclose(
        np.asarray(result.response.values).ravel(), [-1.0, 0.0, 1.0], atol=0.08
    )
    assert result.evidence_status == "supported"
    assert any("identify.pag.envelope" in diagnostic for diagnostic in result.diagnostics)


def test_curve_cheap_refute_is_not_applicable():
    rng = np.random.default_rng(172)
    a = rng.normal(size=300)
    y = 1.4 * a + rng.normal(scale=0.2, size=300)
    with pytest.raises(CausalUnsupportedError, match="not_applicable:"):
        require_success(
            antecedent.analyze(
                {"a": a, "y": y},
                query=antecedent.ResponseCurve("a", "y", grid=[-0.4, 0.0, 0.4]),
                graph=[("a", "y")],
                refute="cheap",
                execution=antecedent.Execution(seed=9),
            )
        )


def test_response_analyze_derivative_and_jacobian_shapes():
    rng = np.random.default_rng(29)
    x = rng.normal(size=500)
    a = 0.4 * x + rng.normal(size=500)
    b = -0.2 * x + rng.normal(size=500)
    y = 8.0 + 1.5 * a - 0.75 * b + x + rng.normal(scale=0.15, size=500)
    data = {"x": x, "a": a, "b": b, "y": y}
    graph = [("x", "a"), ("x", "b"), ("x", "y"), ("a", "y"), ("b", "y")]
    point = require_success(
        antecedent.analyze(
            data,
            query=antecedent.PointDerivative("a", "y", at=0.5),
            graph=graph,
            estimator_config={"bandwidth": 0.4},
        )
    )
    average = require_success(
        antecedent.analyze(
            data,
            query=antecedent.AverageDerivative("a", "y"),
            graph=graph,
        )
    )
    jacobian = require_success(
        antecedent.analyze(
            data,
            query=antecedent.ResponseJacobian(["a", "b"], ["y"], at=[0.0, 0.0]),
            graph=graph,
        )
    )

    # y = 8 + 1.5 a - 0.75 b + x + e is linear: dy/da = 1.5 everywhere and the Jacobian
    # row is (1.5, -0.75) (observed errors 0.04, 0.04, 0.03).
    assert point.estimate == pytest.approx(1.5, abs=0.08)
    assert average.estimate == pytest.approx(1.5, abs=0.08)
    assert np.asarray(jacobian.estimate).ravel() == pytest.approx([1.5, -0.75], abs=0.08)


def test_response_analyze_refuses_unwired_semantic_options():
    data = {"a": np.arange(20, dtype=float), "y": np.arange(20, dtype=float)}
    graph = [("a", "y")]
    with pytest.raises(ValueError, match="target_population"):
        require_success(
            antecedent.analyze(
                data,
                query=antecedent.ResponseCurve(
                    "a", "y", grid=[1.0, 2.0], target_population="target"
                ),
                graph=graph,
            )
        )


def test_response_returns_standard_identification_view_and_adjustment_set():
    rng = np.random.default_rng(61)
    z = rng.normal(size=320)
    a = 0.5 * z + rng.normal(size=320)
    y = 2.0 * a + z + rng.normal(scale=0.1, size=320)
    result = require_success(
        antecedent.analyze(
            {"z": z, "a": a, "y": y},
            query=antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=[("z", "a"), ("z", "y"), ("a", "y")],
        )
    )
    assert isinstance(result.identification, antecedent.results.IdentificationView)
    assert result.identification.method == "response.backdoor"
    assert result.identification.adjustment_set == tuple(["z"])
    assert result.identification


def test_response_simultaneous_band_is_public_and_requires_explicit_bandwidth():
    rng = np.random.default_rng(67)
    a = rng.normal(size=360)
    y = 1.0 + 1.5 * a + rng.normal(scale=0.2, size=360)
    query = antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5])
    with pytest.raises(ValueError, match="explicit.*bandwidth"):
        require_success(
            antecedent.analyze(
                {"a": a, "y": y},
                query=query,
                graph=[("a", "y")],
                estimator_config={"simultaneous_replicates": 100},
            )
        )
    result = require_success(
        antecedent.analyze(
            {"a": a, "y": y},
            query=query,
            graph=[("a", "y")],
            estimator_config={
                "bandwidth": 0.35,
                "simultaneous_replicates": 100,
                "multiplier_seed": 19,
            },
        )
    )
    assert result.uncertainty.kind == "simultaneous"
    assert result.uncertainty.interpretation == "confidence"
    assert result.uncertainty.replicates == 100
    assert result.provenance["operation_id"] == "estimate.response.kennedy_dr_simultaneous"


def test_response_row_diagnostics_export_is_opt_in():
    rng = np.random.default_rng(73)
    confounder = rng.normal(size=300)
    treatment = 0.6 * confounder + rng.normal(size=300)
    outcome = 2.0 * treatment + confounder + rng.normal(scale=0.2, size=300)
    data = {"x": confounder, "a": treatment, "y": outcome}
    graph = [("x", "a"), ("x", "y"), ("a", "y")]
    grid = [-0.5, 0.0, 0.5]
    query = antecedent.ResponseCurve("a", "y", grid=grid)

    plain = require_success(antecedent.analyze(data, query=query, graph=graph))
    assert not any(d.id.startswith("response.row_") for d in plain.support.diagnostics)

    result = require_success(
        antecedent.analyze(
            data,
            query=query,
            graph=graph,
            estimator_config={"bandwidth": 0.35, "export_row_diagnostics": True},
        )
    )
    by_id = {diagnostic.id: diagnostic for diagnostic in result.support.diagnostics}
    row_index = by_id["response.row_index"]
    pseudo = by_id["response.row_pseudo_outcome"]
    influence = by_id["response.row_influence"]
    n = len(row_index.values)
    assert n == 300
    assert list(row_index.values) == list(range(300))
    assert len(pseudo.values) == n
    assert len(influence.values) == len(grid) * n
    assert "grid_len=3" in influence.detail


def test_response_honors_explicit_threads():
    result = require_success(
        antecedent.analyze(
            {"a": np.arange(30.0), "y": np.arange(30.0) * 0.5},
            query=antecedent.ResponseCurve("a", "y", grid=[1.0, 2.0]),
            graph=[("a", "y")],
            execution=antecedent.Execution(threads=2),
            inference=antecedent.Frequentist(bootstrap=0),
            refute="none",
        )
    )
    assert result.study is not None


def test_response_admg_intervention_cheap_runs_plugin_level():
    from _repo_text import load_json

    pin = load_json(
        REPO_ROOT / "assurance/verification/conformance" / "estimate" / "admg_frontdoor_functional" / "expected.json"
    )
    values = {name: [] for name in pin["columns"]}
    for cell in pin["contingency_table"]:
        count = int(cell["count"])
        for name in pin["columns"]:
            values[name].extend([float(cell[name])] * count)
    data = {name: np.asarray(column, dtype=np.float64) for name, column in values.items()}
    spec = pin["graph"]
    admg = antecedent.Admg.from_edges(
        pin["columns"],
        [tuple(edge) for edge in spec["directed_edges"]],
        bidirected=[tuple(edge) for edge in spec["bidirected_edges"]],
    )
    result = require_success(
        antecedent.analyze(
            data,
            query=antecedent.InterventionResponse(
                "y", intervention=antecedent.intervention.Set("t", 1.0)
            ),
            graph=admg,
            refute="cheap",
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.evidence_status == "supported"
    assert any(
        "refute.evalue.not_a_contrast" in diagnostic and "overlap" in diagnostic
        for diagnostic in result.diagnostics
    )


def test_response_cpdag_mean_curve_is_supported():
    rng = np.random.default_rng(174)
    a = rng.normal(size=240)
    y = 1.5 * a + rng.normal(scale=0.2, size=240)
    cpdag = antecedent.Cpdag.from_directed_undirected(
        ["a", "y"], directed=[("a", "y")], undirected=[]
    )
    result = require_success(
        antecedent.analyze(
            {"a": a, "y": y},
            query=antecedent.ResponseCurve("a", "y", grid=[-0.5, 0.0, 0.5]),
            graph=cpdag,
        )
    )
    assert result.response is not None
    # y = 1.5 a + e: E[Y | do(a)] = 1.5 a (observed error 0.026).
    np.testing.assert_allclose(
        np.asarray(result.response.values).ravel(), [-0.75, 0.0, 0.75], atol=0.06
    )
    assert result.evidence_status == "supported"


def test_elasticity_and_semi_elasticity_analyze_execute():
    rng = np.random.default_rng(91)
    a = np.exp(rng.normal(size=400) * 0.25)
    y = np.exp(0.5 * np.log(a) + rng.normal(scale=0.15, size=400))
    data = {"a": a, "y": y}
    graph = [("a", "y")]
    elasticity = require_success(
        antecedent.analyze(
            data,
            query=antecedent.Elasticity("a", "y", at=float(np.median(a))),
            graph=graph,
            estimator_config={"bandwidth": 0.25},
        )
    )
    semi = require_success(
        antecedent.analyze(
            data,
            query=antecedent.SemiElasticity(
                "a", "y", at=float(np.median(a)), log_scale="treatment"
            ),
            graph=graph,
            estimator_config={"bandwidth": 0.25},
        )
    )

    # y = a^0.5 exp(e): the elasticity d log y / d log a is 0.5 everywhere (observed 0.454),
    # and dE[y]/d log a at the median is 0.5 sqrt(a) E[exp(e)] (observed 0.464).
    assert elasticity.estimate == pytest.approx(0.5, abs=0.1)
    median = float(np.median(a))
    assert semi.estimate == pytest.approx(
        0.5 * math.sqrt(median) * math.exp(0.15**2 / 2.0), abs=0.1
    )


def test_response_refuses_discovery_and_runs_bayesian():
    data = {"a": np.arange(40.0), "y": np.arange(40.0)}
    query = antecedent.ResponseCurve("a", "y", grid=[1.0, 2.0])
    with pytest.raises(ValueError, match="discovery="):
        require_success(
            antecedent.analyze(
                data,
                query=query,
                graph=[("a", "y")],
                discovery=antecedent.discovery.PC(alpha=0.05).run(
                    {"a": np.sin(np.arange(60.0)), "y": np.cos(np.arange(60.0) ** 1.3)}
                ),
            )
        )
    result = require_success(
        antecedent.analyze(
            data,
            query=query,
            graph=[("a", "y")],
            inference=antecedent.Bayesian(backend="conjugate", n_draws=512),
        )
    )
    assert np.asarray(result.response.values).flatten() == pytest.approx([1, 2], abs=0.1)
    # Posterior draws publish credible bands, and the response says so.
    assert result.uncertainty.kind == "pointwise"
    assert result.uncertainty.interpretation == "credible"
