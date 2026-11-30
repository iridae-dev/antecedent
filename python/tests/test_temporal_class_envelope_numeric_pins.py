"""Numeric evidence for supported TemporalCpdag/Pag Pulse cells."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success

from _repo_text import REPO_ROOT, load_json

_ROOT = REPO_ROOT
_PIN = load_json(_ROOT / "assurance/verification/conformance" / "estimate" / "temporal_class_envelope" / "expected.json")


def _series(pin: dict) -> dict[str, np.ndarray]:
    n = int(pin["n"])
    z = np.array([0.0 if i % 2 == 0 else 1.0 for i in range(n)], dtype=np.float64)
    t = 0.3 + 0.4 * z + 0.05 * np.sin(np.arange(n, dtype=np.float64) * 0.017)
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 1.0 + 2.0 * t[:-1] + 0.5 * z[:-1]
    return {"t": t, "y": y, "z": z}


def _pulse(pin: dict) -> antecedent.PulseEffect:
    spec = pin["query"]
    return antecedent.PulseEffect(
        treatment=spec["treatment"],
        outcome=spec["outcome"],
        treatment_lag=abs(int(spec["treatment_offset"])),
        horizon_steps=int(spec["horizon_steps"]),
        active_level=float(spec["active_level"]),
    )


def _sustained(pin: dict) -> antecedent.SustainedEffect:
    spec = pin["query"]
    offset = int(spec["treatment_offset"])
    return antecedent.SustainedEffect(
        treatment=spec["treatment"],
        outcome=spec["outcome"],
        window=(offset, offset),
        treatment_lag=abs(offset),
        horizon_steps=int(spec["horizon_steps"]),
        active_level=float(spec["active_level"]),
    )


def _cpdag(*, accepted: bool):
    graph = antecedent.graph.TemporalCpdag.from_lagged_edges(
        _PIN["columns"],
        [tuple(edge) for edge in _PIN["cpdag"]["directed"]],
        [tuple(edge) for edge in _PIN["cpdag"]["undirected"]],
    )
    if not accepted:
        return graph
    return antecedent.AcceptedGraph.from_graph(graph, algorithm_id="fixture.temporal-cpdag")


def _pag(*, accepted: bool):
    directed = [(a, la, b, lb, "tail", "arrow") for a, la, b, lb in _PIN["pag"]["directed"]]
    circles = [(a, la, b, lb, "circle", "circle") for a, la, b, lb in _PIN["pag"]["circle_circle"]]
    graph = antecedent.graph.TemporalPag.from_marked_lagged_edges(
        _PIN["columns"], directed + circles
    )
    if not accepted:
        return graph
    return antecedent.AcceptedGraph.from_graph(graph, algorithm_id="fixture.temporal-pag")


@pytest.mark.parametrize("accepted", [False, True], ids=["explicit", "accepted"])
@pytest.mark.parametrize(
    "class_name,graph_fn,diag",
    [
        ("cpdag", _cpdag, "identify.temporal_cpdag.envelope"),
        ("pag", _pag, "identify.temporal_pag.envelope"),
    ],
)
def test_temporal_class_pulse_pin(accepted: bool, class_name: str, graph_fn, diag: str) -> None:
    data = _series(_PIN)
    graph = graph_fn(accepted=accepted)
    query = _pulse(_PIN)
    if class_name == "pag":
        identified = antecedent.identify(graph=graph, query=query)
        assert identified.status == "NotIdentified"
        assert len(identified.certificate["cases"]) == 3
        with pytest.raises(antecedent.errors.CausalCompileError, match="no identified mass"):
            require_success(
                antecedent.analyze(
                    data,
                    graph=graph,
                    query=query,
                    refute=False,
                    inference=antecedent.Frequentist(bootstrap=0),
                )
            )
        return
    section = _PIN[class_name]
    expected = float(section["pulse"]["ate"])
    tol = float(section["pulse"]["absolute_tolerance"])

    fresh = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=query,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    prepared = antecedent.prepare(
        data,
        graph=graph,
        query=query,
        refute=False,
        inference=antecedent.Frequentist(bootstrap=0, profile="interactive"),
        execution=antecedent.Execution(seed=1),
    )
    click = require_success(antecedent.estimate(prepared))

    expected_source = "accepted" if accepted else "explicit"
    assert prepared.structure_source == expected_source
    assert fresh.plan.identifier == click.plan.identifier == section["identification"]["identifier"]
    assert fresh.plan.estimator == click.plan.estimator == section["pulse"]["estimator"]
    assert fresh.identification.status == click.identification.status == "PartiallyIdentified"
    assert fresh.ate == pytest.approx(expected, abs=tol)
    assert click.ate == pytest.approx(expected, abs=tol)
    assert any(diag in diagnostic for diagnostic in fresh.diagnostics)
    assert any(diag in diagnostic for diagnostic in click.diagnostics)
    assert any(diagnostic.startswith("exec.identify.cached") for diagnostic in fresh.diagnostics)
    assert any(diagnostic.startswith("exec.identify.cached") for diagnostic in click.diagnostics)
    assert any(
        "estimate.envelope.se_omits_between_atom_variance" in diagnostic
        for diagnostic in fresh.diagnostics
    )

    cheap = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=query,
            refute="cheap",
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert cheap.validation.ran
    assert any("refute.envelope.effect_mixture" in diagnostic for diagnostic in cheap.diagnostics)
    assert cheap.ate == pytest.approx(expected, abs=tol)


@pytest.mark.parametrize("class_name,graph_fn", [("cpdag", _cpdag), ("pag", _pag)])
def test_temporal_class_single_step_sustained_matches_pulse(class_name: str, graph_fn) -> None:
    data = _series(_PIN)
    graph = graph_fn(accepted=False)
    if class_name == "pag":
        for query in (_pulse(_PIN), _sustained(_PIN)):
            with pytest.raises(antecedent.errors.CausalCompileError, match="no identified mass"):
                require_success(
                    antecedent.analyze(
                        data,
                        graph=graph,
                        query=query,
                        refute=False,
                        inference=antecedent.Frequentist(bootstrap=0),
                    )
                )
        return
    pulse = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=_pulse(_PIN),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    sustained = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=_sustained(_PIN),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert pulse.ate == pytest.approx(sustained.ate, abs=1e-10)
    # Both equal the pinned closed-form envelope mean, not only each other.
    assert pulse.ate == pytest.approx(
        float(_PIN[class_name]["pulse"]["ate"]),
        abs=float(_PIN[class_name]["pulse"]["absolute_tolerance"]),
    )


@pytest.mark.parametrize("class_name,graph_fn", [("cpdag", _cpdag), ("pag", _pag)])
def test_temporal_class_bayesian_builds(class_name: str, graph_fn) -> None:
    data = _series(_PIN)
    graph = graph_fn(accepted=False)
    if class_name == "pag":
        with pytest.raises(antecedent.errors.CausalCompileError, match="no identified mass"):
            require_success(
                antecedent.analyze(
                    data,
                    graph=graph,
                    query=_pulse(_PIN),
                    inference=antecedent.Bayesian(n_draws=16, backend="conjugate"),
                    refute=False,
                    execution=antecedent.Execution(seed=1),
                )
            )
        return
    result = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=_pulse(_PIN),
            inference=antecedent.Bayesian(n_draws=16, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.structural_weight_basis == "completion_enumeration"
    assert any(
        "estimate.temporal_class.enumeration_not_probability" in diagnostic
        for diagnostic in result.diagnostics
    )


def test_temporal_cpdag_bayesian_identified_set_matches_the_closed_form_completions() -> None:
    """The two completions' effects are exactly 2 and 2 + 0.5 Cov(z, t) / Var(t) = 3.2136
    on this noise-free series; the Bayesian identified set is their posterior means."""
    result = require_success(
        antecedent.analyze(
            _series(_PIN),
            graph=_cpdag(accepted=False),
            query=_pulse(_PIN),
            inference=antecedent.Bayesian(n_draws=64, backend="conjugate"),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    lower, upper = result.answer.bounds
    expected_upper = 2.0 * float(_PIN["cpdag"]["pulse"]["ate"]) - 2.0
    assert lower == pytest.approx(2.0, abs=0.05)
    assert upper == pytest.approx(expected_upper, abs=0.05)


def test_temporal_cpdag_frequentist_answer_is_the_identified_set_not_the_pinned_mean() -> None:
    """The pinned 2.6068 is the enumeration-weighted summary of two disagreeing completions
    (2 and 3.2136, closed form). The safe answer is their identified set; the scalar is only
    the weighted summary."""
    result = require_success(
        antecedent.analyze(
            _series(_PIN),
            graph=_cpdag(accepted=False),
            query=_pulse(_PIN),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    mean = float(_PIN["cpdag"]["pulse"]["ate"])
    assert result.answer.kind == "bounds"
    assert result.answer.detail == "identified_set"
    lower, upper = result.answer.bounds
    assert lower == pytest.approx(2.0, abs=1e-9)
    assert upper == pytest.approx(2.0 * mean - 2.0, abs=1e-8)
    assert lower < mean < upper
