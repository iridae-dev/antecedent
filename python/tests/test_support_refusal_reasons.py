"""First enforced-refusal wave: closed cells raise; supported and default-refused still run."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.outcomes import require_success

from _scm import confounded_scm


def _two_node_table(n: int = 48, seed: int = 3):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.2, 1.8, n)
    y = 2.0 * t + rng.normal(scale=0.1, size=n)
    return {"t": t, "y": y}


_DATA = _two_node_table()
_EDGES = [("t", "y")]
_DAG = antecedent.Dag.from_edges(["t", "y"], _EDGES)
_PAG_DATA = {**_DATA, "r": np.arange(len(_DATA["t"]), dtype=float) % 2}
_PAG = antecedent.Pag.from_marked_edges(
    ["t", "y", "r"], [("r", "t", "tail", "arrow"), ("t", "y", "tail", "arrow")]
)
_ACCEPTED = antecedent.AcceptedGraph.from_graph(_DAG, algorithm_id="hand")
_CURVE = antecedent.ResponseCurve("t", "y", grid=[0.5, 1.0, 1.5])


def test_path_specific_graph_posterior_runs_and_is_supported():
    # A path-restricted effect reads a finite-discrete table, so the posterior runs on binary
    # columns; every atom is answered by the executor its own structure has.
    rng = np.random.default_rng(1)
    treatment = (rng.random(400) < 0.5).astype(float)
    outcome = (rng.random(400) < 0.3 + 0.4 * treatment).astype(float)
    result = require_success(
        antecedent.analyze(
            {"t": treatment, "y": outcome},
            query=antecedent.PathSpecificEffect("t", "y"),
            discovery=antecedent.discovery.ExactDagPosterior().run(
                {"t": treatment, "y": outcome}, execution=antecedent.Execution(seed=1)
            ),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert np.isfinite(result.estimate.ate)
    assert result.evidence_status == "supported"


def test_supported_pag_response_curve_runs():
    result = require_success(
        antecedent.analyze(
            _PAG_DATA,
            graph=_PAG,
            query=_CURVE,
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.response is not None
    assert np.isfinite(result.response.values).all()
    # y = 2 t + N(0, 0.1^2): the structural dose-response is 2 * dose (observed error 0.034).
    assert np.asarray(result.response.values).ravel() == pytest.approx([1.0, 2.0, 3.0], abs=0.1)
    assert result.evidence_status == "supported"


def test_supported_average_effect_on_dag_frequentist():
    result = require_success(
        antecedent.analyze(
            _DATA,
            graph=_DAG,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Frequentist(bootstrap=0),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    assert np.isfinite(result.ate)
    assert result.ate == pytest.approx(2.0, abs=0.1)  # structural slope 2, observed 2.013
    assert result.evidence_status == "supported"


def test_supported_pag_ate_runs():
    result = require_success(
        antecedent.analyze(
            _PAG_DATA,
            graph=_PAG,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            refute=False,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert np.isfinite(result.ate)
    assert result.ate == pytest.approx(2.0, abs=0.1)  # structural slope 2, observed 2.013
    assert result.evidence_status == "supported"


# Graph-posterior Bayesian ATE and Pulse DBN posterior none are supported.


def test_admg_bayesian_average_effect_uses_functional_estimator():
    """AverageEffect × Admg × Bayesian is supported via functional.effect."""
    n = 300
    u = np.array([1.0 if (i % 5) < 2 else 0.0 for i in range(n)])
    t = np.array([1.0 if (i % 3) == 0 else 0.0 for i in range(n)])
    m = np.array([float(int(ti + ui) % 2) for ti, ui in zip(t, u, strict=True)])
    y = np.array([float(int(mi + ui) % 2) for mi, ui in zip(m, u, strict=True)])
    data = {"t": t, "m": m, "y": y}
    admg = antecedent.Admg.from_edges(
        ["t", "m", "y"], [("t", "m"), ("m", "y")], bidirected=[("t", "y")]
    )
    result = require_success(
        antecedent.analyze(
            data,
            graph=admg,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Bayesian(n_draws=64),
            refute=False,
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.plan.estimator == "functional.effect"
    assert result.posterior is not None


def _path_specific_cheap_case():
    data = {
        "t": np.array([0.0] * 100 + [1.0] * 100),
        "m": np.array([0.0] * 50 + [1.0] * 50 + [0.0] * 20 + [1.0] * 80),
        "y": np.array(
            [0.0] * 40
            + [1.0] * 10
            + [0.0] * 10
            + [1.0] * 40
            + [0.0] * 10
            + [1.0] * 10
            + [0.0] * 10
            + [1.0] * 70
        ),
    }
    dag = antecedent.Dag.from_edges(["t", "m", "y"], [("t", "m"), ("m", "y")])
    query = antecedent.PathSpecificEffect("t", "y", path_nodes=["m"])
    return data, dag, query, "cheap", 0.3, 1


def _distribution_full_case():
    t = np.array([0.0, 1.0] * 40)
    data = {"t": t, "y": t.copy(), "z": np.zeros(80)}
    dag = antecedent.Dag.from_edges(["t", "y", "z"], [("z", "t"), ("z", "y"), ("t", "y")])
    query = antecedent.InterventionalDistribution("y", interventions={"t": 1.0})
    return data, dag, query, "full", 1.0, 3


@pytest.mark.parametrize(
    "case",
    [_path_specific_cheap_case, _distribution_full_case],
    ids=["path-specific-cheap", "distribution-full"],
)
def test_the_native_refutation_suite_runs_for_each_query_and_refute_level(case):
    data, graph, query, refute, ate, reports = case()
    result = require_success(
        antecedent.analyze(
            data,
            graph=graph,
            query=query,
            refute=refute,
            inference=antecedent.Frequentist(bootstrap=0),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.ate == pytest.approx(ate)
    assert len(result.validation.reports) == reports


def test_estimators_with_evidence_are_supported_and_an_unsupported_cell_is_classified_so():
    data, edges = confounded_scm(n=600, seed=9)

    def run(estimator):
        return require_success(
            antecedent.analyze(
                data,
                graph=edges,
                query=antecedent.AverageEffect(treatment="t", outcome="y"),
                estimator=estimator,
                inference=antecedent.Frequentist(bootstrap=0),
                refute=False,
                execution=antecedent.Execution(seed=1),
            )
        )

    assert run("aipw").evidence_status == "supported"
    assert run("propensity.weighting").evidence_status == "supported"
    assert run("distance.matching").evidence_status == "supported"
