"""AcceptedGraph session: estimate clicks never rediscover (backlog D)."""

from __future__ import annotations

import math

import antecedent
import numpy as np
import pytest
from antecedent.execution import Execution
from antecedent.execution_attempt import observe_native_attempts
from antecedent.graph import TemporalCpdag, TemporalPag
from antecedent.inference import Bayesian, Frequentist
from antecedent.outcomes import Outcome, require_success

from _scm import confounded_scm


def _patch_discovery(monkeypatch, name, fn):
    """Patch a dispatcher at every name that resolves it.

    ``accepted_graph`` does ``from .discovery import run_static_discovery`` at
    import time, so patching only ``antecedent.discovery.<name>`` leaves
    ``rediscover``'s call untouched — and a "discovery must not run" assertion
    against that patch passes vacuously. Patch both bindings.
    """
    monkeypatch.setattr(f"antecedent.discovery.{name}", fn)
    monkeypatch.setattr(f"antecedent.accepted_graph.{name}", fn)


def test_from_discovery_estimates_without_rediscover(monkeypatch):
    data, _edges = confounded_scm(n=500, seed=19)
    calls = {"n": 0}
    real = antecedent.discovery.run_static_discovery

    def spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    # `discover_pc` (a free function) is gone; `run_static_discovery` is the
    # stable dispatch point `AcceptedGraph.rediscover` itself calls, and the
    # one this test actually needs to prove is never re-entered.
    _patch_discovery(monkeypatch, "run_static_discovery", spy)

    result, algo = antecedent.discovery.run_static_discovery(
        data,
        antecedent.discovery.PC(alpha=0.5, fdr=False, max_cond_size=0),
        execution=antecedent.Execution(seed=1),
    )
    assert calls["n"] == 1
    assert algo == "pc"
    accepted = antecedent.AcceptedGraph.from_discovery(result, algorithm_id=algo)
    assert accepted.version == 1
    assert accepted.algorithm_id == "pc"
    # PC may leave undirected marks — hold as Cpdag, or Dag when fully oriented.
    assert isinstance(accepted.graph, (antecedent.Dag, antecedent.Cpdag))

    # Estimate clicks use a reviewed/accepted DAG (spreadsheet: accept then click).
    # Spy still proves rediscovery does not run when knobs change.
    estimate_handle = antecedent.AcceptedGraph.from_graph(
        [("z", "t"), ("z", "y"), ("t", "y")],
        algorithm_id=accepted.algorithm_id,
        version=accepted.version,
    )
    q = antecedent.AverageEffect(treatment="t", outcome="y")
    first = require_success(estimate_handle.analyze(data, query=q, execution=Execution(seed=1)))
    second = require_success(
        estimate_handle.analyze(
            data, query=q, execution=Execution(seed=1), inference=Frequentist(bootstrap=0)
        )
    )
    assert calls["n"] == 1, "estimate clicks must not re-enter discovery"
    assert estimate_handle.version == 1
    assert math.isfinite(first.ate)
    assert math.isfinite(second.ate)
    assert abs(first.ate - 2.0) < 4.0 * first.estimate.se_analytic
    assert first.identification.status == second.identification.status


def test_bootstrap_tweak_does_not_bump_version_or_rediscover(monkeypatch):
    data, _edges = confounded_scm(n=500, seed=23)
    dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
    accepted = antecedent.AcceptedGraph.from_graph(dag, algorithm_id=None)
    calls = {"n": 0}

    def boom(*_a, **_k):
        calls["n"] += 1
        raise AssertionError("discovery must not run on estimate knobs")

    _patch_discovery(monkeypatch, "run_static_discovery", boom)

    q = antecedent.AverageEffect(treatment="t", outcome="y")
    study = accepted.prepare(
        data,
        query=q,
        execution=Execution(seed=1),
        inference=Frequentist(bootstrap=0),
        refute=False,
    )
    first = study.estimate()
    branch = study.reconfigure(inference=Frequentist(bootstrap=10))
    a = require_success(first)
    b = require_success(branch.estimate())
    assert branch is not study
    assert study._declarations["inference"].bootstrap == 0
    assert branch._declarations["inference"].bootstrap == 10
    assert study.inspect().stage == "prepared"
    assert require_success(first).ate == a.ate
    assert calls["n"] == 0
    assert accepted.version == 1
    assert math.isfinite(a.ate) and math.isfinite(b.ate)


def test_accepted_graph_prepare_records_accepted_structure():
    data, _edges = confounded_scm(n=200, seed=31)
    dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
    accepted = antecedent.AcceptedGraph.from_graph(dag, algorithm_id="hand")
    q = antecedent.AverageEffect(treatment="t", outcome="y")
    prepared = accepted.prepare(data, query=q, refute=False, execution=Execution(seed=1))
    assert prepared.structure_source == "accepted"
    click = require_success(prepared.estimate())
    assert math.isfinite(click.ate)
    edges_prepared = antecedent.prepare(
        data,
        query=q,
        graph=[("z", "t"), ("z", "y"), ("t", "y")],
        refute=False,
        execution=Execution(seed=1),
    )
    assert edges_prepared.structure_source == "explicit"


def _rediscover_case(kind):
    if kind == "static":
        data, _edges = confounded_scm(n=500, seed=29)
        dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
        accepted = antecedent.AcceptedGraph.from_graph(dag, algorithm_id="hand")
        config = antecedent.discovery.PC(alpha=0.5, fdr=False, max_cond_size=0)
        return (
            data,
            accepted,
            "run_static_discovery",
            config,
            "pc",
            (antecedent.Dag, antecedent.Cpdag),
        )
    data = _lag1_series(seed=11)
    tdag = antecedent.TemporalDag.from_lagged_edges(["x", "y"], [("x", 1, "y", 0)])
    accepted = antecedent.AcceptedGraph.from_graph(tdag, algorithm_id="hand")
    config = antecedent.discovery.PCMCI(max_lag=2, alpha=0.05, fdr=False)
    return data, accepted, "run_temporal_discovery", config, "pcmci", (antecedent.TemporalDag,)


@pytest.mark.parametrize("kind", ["static", "temporal"])
def test_rediscover_bumps_version_and_calls_discovery_once(monkeypatch, kind):
    data, accepted, dispatcher, config, algorithm_id, graph_types = _rediscover_case(kind)
    calls = {"n": 0}
    real = getattr(antecedent.discovery, dispatcher)

    def spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    _patch_discovery(monkeypatch, dispatcher, spy)

    refreshed = accepted.rediscover(data, config, execution=antecedent.Execution(seed=1))
    assert calls["n"] == 1, kind
    assert refreshed.version == accepted.version + 1, kind
    assert refreshed.algorithm_id == algorithm_id, kind
    assert accepted.version == 1, kind  # original handle unchanged
    assert isinstance(refreshed.graph, graph_types), kind


@pytest.mark.parametrize("method", ["analyze", "prepare"])
def test_accepted_graph_refuses_discovery_kwarg_on_analyze_and_prepare(method):
    data, _edges = confounded_scm(n=200, seed=3)
    accepted = antecedent.AcceptedGraph.from_graph(
        [("z", "t"), ("z", "y"), ("t", "y")], algorithm_id=None
    )
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match="rejects discovery="):
        outcome = getattr(accepted, method)(
            data,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            discovery=antecedent.discovery.PC(),
        )
        require_success(outcome)


def _roundtrip_cases():
    dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
    cpdag = antecedent.Cpdag.from_directed_undirected(
        ["z", "t", "y"], [("z", "t"), ("z", "y")], [("t", "y")]
    )
    tdag = antecedent.TemporalDag.from_lagged_edges(
        ["pressure", "defect"], [("pressure", 1, "defect", 0)]
    )
    oriented = TemporalCpdag.from_lagged_edges(["x", "y"], [("x", 1, "y", 0)], None)
    return {
        "dag": (dag, "pc", 3, antecedent.Dag, lambda g: set(g.edges()), set(dag.edges())),
        "cpdag": (cpdag, "pc", 1, antecedent.Cpdag, lambda g: set(g.nodes()), {"z", "t", "y"}),
        "temporal_dag": (
            tdag,
            "pcmci",
            2,
            antecedent.TemporalDag,
            lambda g: set(g.edges()),
            set(tdag.edges()),
        ),
        "oriented_temporal_cpdag": (
            oriented,
            "lpcmci",
            1,
            antecedent.TemporalDag,
            lambda g: set(g.edges()),
            {("x", 1, "y", 0)},
        ),
    }


@pytest.mark.parametrize("case", ["dag", "cpdag", "temporal_dag", "oriented_temporal_cpdag"])
def test_json_roundtrip_preserves_version_algorithm_and_graph(case):
    graph, algorithm_id, version, graph_type, observe, expected = _roundtrip_cases()[case]
    accepted = antecedent.AcceptedGraph.from_graph(
        graph, algorithm_id=algorithm_id, version=version
    )
    restored = antecedent.AcceptedGraph.from_json(accepted.to_json())
    assert restored.version == version, case
    assert restored.algorithm_id == algorithm_id, case
    assert isinstance(restored.graph, graph_type), case
    assert observe(restored.graph) == expected, case


@pytest.mark.parametrize("case", ["unoriented_temporal_cpdag", "temporal_pag"])
def test_temporal_graphs_without_an_edge_accessor_refuse_to_json(case):
    """Neither may serialize as an edgeless graph; both must refuse.

    The native layer exposes no edge accessor for an unoriented temporal CPDAG or for
    any temporal PAG, so ``to_json()`` would otherwise invent names and drop real edges.
    """
    if case == "unoriented_temporal_cpdag":
        graph = TemporalCpdag.from_lagged_edges(["x", "y"], [], [("x", 1, "y", 0)])
        match = "has undirected or conflict marks but exposes no edge accessor"
    else:
        graph = TemporalPag.from_marked_lagged_edges(
            ["x", "y"], [("x", 1, "y", 0, "tail", "arrow")]
        )
        match = "TemporalPag exposes no edge accessor"
    accepted = antecedent.AcceptedGraph.from_graph(graph, algorithm_id="lpcmci")
    with pytest.raises(antecedent.errors.CausalUnsupportedError, match=match):
        accepted.to_json()


def _lag1_series(n: int = 300, seed: int = 9):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    x = np.sin(t * 0.01) + 0.05 * rng.normal(size=n)
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 0.8 * x[:-1] + 0.05 * rng.normal(size=n - 1)
    return {"x": x, "y": y}


def test_temporal_accepted_graph_estimates_without_rediscover(monkeypatch):
    data = _lag1_series()
    calls = {"n": 0}
    real = antecedent.discovery.run_temporal_discovery

    def spy(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    _patch_discovery(monkeypatch, "run_temporal_discovery", spy)

    result, algo = antecedent.discovery.run_temporal_discovery(
        data,
        antecedent.discovery.PCMCI(max_lag=2, alpha=0.05, fdr=False),
        execution=antecedent.Execution(seed=9),
    )
    assert calls["n"] == 1
    assert algo == "pcmci"
    accepted = antecedent.AcceptedGraph.from_discovery(result, algorithm_id=algo)
    assert accepted.version == 1
    assert accepted.algorithm_id == "pcmci"
    assert isinstance(accepted.graph, antecedent.TemporalDag)

    # Estimate clicks on a known TemporalDag; spy proves rediscovery does not run.
    estimate_handle = antecedent.AcceptedGraph.from_graph(
        antecedent.TemporalDag.from_lagged_edges(["x", "y"], [("x", 1, "y", 0)]),
        algorithm_id=accepted.algorithm_id,
        version=accepted.version,
    )
    q = antecedent.PulseEffect(treatment="x", outcome="y", treatment_lag=1, horizon_steps=1)
    first = require_success(
        estimate_handle.analyze(
            data,
            query=q,
            execution=Execution(seed=1),
            inference=Frequentist(bootstrap=0),
            refute=False,
        )
    )
    second = require_success(
        estimate_handle.analyze(
            data,
            query=q,
            execution=Execution(seed=1),
            inference=Frequentist(bootstrap=10),
            refute=False,
        )
    )
    assert calls["n"] == 1, "temporal estimate clicks must not re-enter discovery"
    assert estimate_handle.version == 1
    # The generating law is y_t = 0.8 x_{t-1} + noise(0.05), so a unit pulse at lag 1 moves y
    # by 0.8 one step on (observed deviation 0.005).
    assert abs(first.ate - 0.8) < 0.02
    assert abs(second.ate - 0.8) < 0.02


# --- one spelling per constructor ---


def test_retired_constructor_spellings_are_absent():
    assert not hasattr(antecedent.AcceptedGraph, "asserted")
    assert not hasattr(antecedent.AcceptedGraph, "accepted")


# --- .pending / .review() ---


def test_cpdag_pending_and_review_orients_edge():
    cpdag = antecedent.Cpdag.from_directed_undirected(
        ["z", "t", "y"], [("z", "t"), ("z", "y")], [("t", "y")]
    )
    accepted = antecedent.AcceptedGraph.from_graph(cpdag, algorithm_id="pc")
    pending = accepted.pending
    assert len(pending) == 1
    edge = pending[0]
    assert {edge.source, edge.target} == {"t", "y"}
    assert edge.at_source == "tail"
    assert edge.at_target == "tail"

    reviewed = accepted.review({(edge.source, edge.target): ("tail", "arrow")})
    assert reviewed.version == accepted.version + 1
    assert accepted.version == 1  # original handle unchanged
    assert reviewed.pending == ()
    # Fully resolved Cpdag collapses to a Dag.
    assert isinstance(reviewed.graph, antecedent.Dag)
    assert (edge.source, edge.target) in set(reviewed.graph.edges())


def test_review_rejects_non_pending_edge():
    dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
    accepted = antecedent.AcceptedGraph.from_graph(dag, algorithm_id="hand")
    assert accepted.pending == ()
    with pytest.raises(ValueError, match="not a pending edge"):
        accepted.review({("t", "y"): ("tail", "arrow")})


def test_review_rejects_cycle():
    # z - t, z - y, t - y all undirected: orienting z->t, t->y, y->z is a cycle.
    cpdag = antecedent.Cpdag.from_directed_undirected(
        ["z", "t", "y"], [], [("z", "t"), ("t", "y"), ("y", "z")]
    )
    accepted = antecedent.AcceptedGraph.from_graph(cpdag, algorithm_id="hand")
    assert len(accepted.pending) == 3
    with pytest.raises(ValueError, match="cycle"):
        accepted.review(
            {
                ("z", "t"): ("tail", "arrow"),
                ("t", "y"): ("tail", "arrow"),
                ("y", "z"): ("tail", "arrow"),
            }
        )


def test_pag_pending_marks_circle_edges():
    pag = antecedent.Pag.from_marked_edges(
        ["x", "y", "z"],
        [
            ("x", "y", "circle", "arrow"),
            ("y", "z", "tail", "arrow"),
        ],
    )
    accepted = antecedent.AcceptedGraph.from_graph(pag, algorithm_id="fci")
    pending = accepted.pending
    assert len(pending) == 1
    assert (pending[0].source, pending[0].target) == ("x", "y")
    assert pending[0].at_source == "circle"
    assert pending[0].at_target == "arrow"

    reviewed = accepted.review({("x", "y"): ("tail", "arrow")})
    assert reviewed.pending == ()
    assert isinstance(reviewed.graph, antecedent.Pag)


# --- dunders ---


def test_dunders_on_dag():
    dag = antecedent.Dag.from_edges(["z", "t", "y"], [("z", "t"), ("z", "y"), ("t", "y")])
    accepted = antecedent.AcceptedGraph.from_graph(dag, algorithm_id="hand", version=2)
    assert len(accepted) == 3
    assert set(iter(accepted)) == {("z", "t"), ("z", "y"), ("t", "y")}
    assert ("z", "t") in accepted
    assert "z" in accepted
    assert "q" not in accepted
    assert ("t", "z") not in accepted  # direction matters for containment via edges
    text = repr(accepted)
    assert "Dag" in text
    assert "nodes=3" in text
    assert "version=2" in text
    assert "pending=0" in text


def _convenience_setup():
    data, _ = confounded_scm(n=300, seed=71)
    owned = antecedent.data.table(data)
    accepted = antecedent.AcceptedGraph.from_graph(
        [("z", "t"), ("z", "y"), ("t", "y")], algorithm_id="hand"
    )
    return owned, accepted, antecedent.AverageEffect("t", "y"), Execution(seed=19, threads=1)


def test_convenience_preparation_is_fit_free():
    owned, accepted, query, execution = _convenience_setup()
    observed = observe_native_attempts(
        lambda: accepted.prepare(owned, query=query, execution=execution, refute=False)
    )
    study = observed.unwrap()
    assert observed.report.is_complete
    for operation in (
        "glm_fit",
        "adjusted_fit",
        "learner_fit",
        "posterior_fit",
        "posterior_draw",
        "score_construction",
        "factor_construction",
        "integration",
        "decision",
    ):
        assert observed.report.operations[operation].attempted == 0, operation
    assert isinstance(study, antecedent.PreparedAnalysis)
    assert study.inspect().stage == "prepared"


def test_convenience_entry_points_match_canonical_lifecycle():
    owned, accepted, query, execution = _convenience_setup()
    study = accepted.prepare(owned, query=query, execution=execution, refute=False)
    canonical = antecedent.prepare(
        owned,
        graph=accepted,
        query=query,
        execution=execution,
        refute=False,
        inference=Frequentist(profile="interactive"),
    )
    assert study.inspect().contract == canonical.inspect().contract
    assert study.inspect().stage == canonical.inspect().stage == "prepared"
    outcomes = (
        study.estimate(),
        canonical.estimate(),
        accepted.analyze(owned, query=query, execution=execution, refute=False),
        antecedent.analyze(
            owned,
            graph=accepted,
            query=query,
            execution=execution,
            refute=False,
            inference=Frequentist(profile="interactive"),
        ),
    )
    assert all(isinstance(outcome, Outcome) for outcome in outcomes)
    results = [require_success(outcome) for outcome in outcomes]
    for outcome, result in zip(outcomes, results, strict=True):
        assert result.ate == results[0].ate
        assert result.identification.status == results[0].identification.status
        assert result.performance.latency_mode == "interactive"
        assert result.performance.bootstrap_replicates_requested == 0
        assert outcome.inspect().claim_id == outcomes[0].inspect().claim_id
    assert accepted.version == 1


@pytest.mark.parametrize("method", ["prepare", "analyze"])
@pytest.mark.parametrize("legacy_argument", ["seed", "threads", "bootstrap", "latency"])
def test_convenience_methods_reject_superseded_loose_controls(method, legacy_argument):
    data, _ = confounded_scm(n=80, seed=7)
    accepted = antecedent.AcceptedGraph.from_graph([("t", "y")])
    with pytest.raises(TypeError, match=legacy_argument):
        getattr(accepted, method)(
            data, query=antecedent.AverageEffect("t", "y"), **{legacy_argument: 1}
        )


@pytest.mark.parametrize("profile", ["interactive", "standard", "report"])
def test_explicit_inference_profile_and_budget_override_click_defaults(profile):
    data, _ = confounded_scm(n=200, seed=31)
    accepted = antecedent.AcceptedGraph.from_graph([("z", "t"), ("z", "y"), ("t", "y")])
    inference = Frequentist(profile=profile, bootstrap=3)
    query = antecedent.AverageEffect("t", "y")
    execution = Execution(seed=19, threads=1)
    study = accepted.prepare(
        data, query=query, inference=inference, execution=execution, refute=False
    )
    assert study._declarations["inference"] == inference
    assert inference == Frequentist(profile=profile, bootstrap=3)
    result = require_success(study.estimate())
    assert result.performance.latency_mode == profile
    assert result.performance.bootstrap_replicates_requested == 3


@pytest.mark.parametrize(
    "inference", [Frequentist(bootstrap=7), Bayesian(n_draws=37, prior_scale=2.5)]
)
@pytest.mark.parametrize("method", ["prepare", "analyze"])
def test_convenience_adds_only_missing_profile_and_delegates(monkeypatch, inference, method):
    from dataclasses import replace

    from antecedent import prepared as lifecycle

    accepted = antecedent.AcceptedGraph.from_graph([("t", "y")])
    query = antecedent.AverageEffect("t", "y")
    data = {"t": [0.0, 1.0], "y": [1.0, 2.0]}
    execution = Execution(seed=17, threads=1)
    calls = []
    sentinel = object()

    def canonical(received, **declarations):
        calls.append((received, declarations))
        return sentinel

    monkeypatch.setattr(lifecycle, method, canonical)
    result = getattr(accepted, method)(
        data, query=query, inference=inference, execution=execution, refute=False
    )
    assert result is sentinel
    assert inference.profile is None
    assert calls == [
        (
            data,
            {
                "graph": accepted,
                "query": query,
                "inference": replace(inference, profile="interactive"),
                "execution": execution,
                "refute": False,
            },
        )
    ]
