"""Inference profiles must reach the typed-graph analyze paths (Cpdag / Pag / Admg).

``Frequentist(profile=...)`` selects the interactive, standard or report preset on
every graph kind. ``AcceptedGraph.analyze`` defaults to the interactive profile, so a
non-DAG accepted structure must run under it.
"""

from __future__ import annotations

import antecedent
import numpy as np
import pytest
from antecedent.graph import Admg, Cpdag
from antecedent.outcomes import require_success


def _binary_treatment_scm(seed: int = 5, n: int = 300):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (0.8 * z + rng.normal(size=n) * 0.4 > 0).astype(float)
    y = 2.0 * t + 1.2 * z + rng.normal(size=n) * 0.3
    return {"z": z, "t": t, "y": y}


_EDGES = [("z", "t"), ("z", "y"), ("t", "y")]


def _typed_graph(kind):
    if kind == "cpdag":
        return Cpdag.from_directed_undirected(["z", "t", "y"], _EDGES, [])
    return Admg.from_edges(["z", "t", "y"], _EDGES, [])


@pytest.mark.parametrize(
    ("kind", "mode"),
    [
        ("cpdag", "interactive"),
        ("cpdag", "standard"),
        ("cpdag", "report"),
        ("admg", "report"),
    ],
    ids=lambda value: str(value),
)
def test_non_dag_analyze_honours_every_latency_tier(kind, mode):
    data = _binary_treatment_scm()
    result = require_success(
        antecedent.analyze(
            data,
            graph=_typed_graph(kind),
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            inference=antecedent.Frequentist(profile=mode),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.performance.latency_mode == mode


def test_accepted_graph_analyze_on_cpdag_runs():
    """`AcceptedGraph.analyze` defaults to the interactive profile — it must not raise."""
    data = _binary_treatment_scm()
    cpdag = Cpdag.from_directed_undirected(["z", "t", "y"], _EDGES, [])
    accepted = antecedent.AcceptedGraph.from_graph(cpdag, algorithm_id="pc")
    result = require_success(
        accepted.analyze(
            data,
            query=antecedent.AverageEffect(treatment="t", outcome="y"),
            execution=antecedent.Execution(seed=1),
        )
    )
    assert result.performance.latency_mode == "interactive"
    assert abs(result.ate - 2.0) < 0.15
