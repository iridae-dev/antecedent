"""discover_pcmci_plus and CI name selection."""

from __future__ import annotations

import antecedent
import numpy as np
import pytest


def _series(n: int = 400):
    t = np.arange(n, dtype=np.float64)
    x = np.sin(t * 0.01)
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 0.8 * x[:-1] + 0.3 * x[1:] + 0.01 * np.cos(t[1:] * 0.03)
    return ["x", "y"], [x, y]


def test_discover_pcmci_plus_returns_cpdag_summary():
    names, cols = _series()
    result = antecedent.discovery.PCMCIPlus(max_lag=1, alpha=0.05, fdr=False, ci="parcorr").run(
        (names, cols), execution=antecedent.Execution(seed=9)
    )
    assert result.algorithm_id == "pcmci_plus"
    assert result.ci_name == "parcorr"
    assert result.cpdag_nodes >= 2
    assert result.cpdag_directed_edges + result.cpdag_undirected_edges >= 1
    assert result.graph_edges, "oriented CPDAG body must be returned"
    marks = {"tail", "arrow", "circle"}
    assert all(e.at_source in marks and e.at_target in marks for e in result.graph_edges)
    assert list(result.variable_names) == names
    assert any(
        {e.source, e.target} == {"x", "y"} or e.source == e.target for e in result.graph_edges
    )
    assert result.links, "scored links must be non-empty for this series"


@pytest.mark.parametrize(
    ("ci", "n", "seed", "weighted"),
    [
        # `gpdc_nystrom` is the separately identified GPDC construction without a row limit; it
        # is selected by name exactly like `gpdc`, and the result records which one ran.
        pytest.param("weighted_parcorr", 200, 2, True, id="weighted_parcorr"),
        pytest.param("gpdc_nystrom", 300, 4, False, id="gpdc_nystrom"),
    ],
)
def test_discover_pcmci_accepts_the_ci_name_and_records_it(ci, n, seed, weighted):
    names, cols = _series(n)
    extra = {"weights": np.ones(n, dtype=np.float64).tolist()} if weighted else {}
    result = antecedent.discovery.PCMCI(max_lag=1, alpha=0.05, fdr=False, ci=ci).run(
        (names, cols), execution=antecedent.Execution(seed=seed), **extra
    )
    assert result.ci_name == ci
    assert result.ci_tests >= 0
