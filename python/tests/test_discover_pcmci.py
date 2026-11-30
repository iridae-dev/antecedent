"""discover_pcmci schema stability and Exact lag-1 recovery.

Lag-1 dual: recovers the same parent set as Rust conformance
`discovery_pcmci_lag1_exact_parents` (`assurance/verification/conformance/discovery/pcmci_lag1`).
"""

from __future__ import annotations

import antecedent
import numpy as np

from _repo_text import REPO_ROOT

SCHEMA_FIELDS = {
    "links",
    "algorithm_id",
    "algorithm_config",
    "ci_tests",
    "links_retained",
    "pending_edge_count",
    "lagged_frame_bytes",
    "worker_threads",
    "ci_name",
    "cpdag_nodes",
    "cpdag_directed_edges",
    "cpdag_undirected_edges",
    "variable_names",
}

LINK_FIELDS = {
    "source",
    "source_lag",
    "target",
    "target_lag",
    "statistic",
    "p_value",
}

# Shared Exact edge set with Rust `discovery_pcmci_lag1_exact_parents`.
_PCMCI_LAG1_FIXTURE = REPO_ROOT / "assurance/verification/conformance" / "discovery" / "pcmci_lag1"
_TRUE_LAG1_PARENTS = {("x", 1, "y", 0)}


def _lag1_series(n: int = 400):
    # A purely deterministic sin(0.01t) barely moves between consecutive steps
    # (cos(0.01) ~ 0.99995), so x[t-1] and x[t-2] are nearly collinear and PCMCI's
    # conditional-independence tests cannot cleanly separate which lag drives y;
    # `0.05 * rng.normal(...)` on x breaks that collinearity (the same fix already
    # used by the sibling `_lag1_series` in test_accepted_graph.py) so the lag-1
    # parent is the one, well-identified link CI testing can recover.
    rng = np.random.default_rng(9)
    t = np.arange(n, dtype=np.float64)
    x = np.sin(t * 0.01) + 0.05 * rng.normal(size=n)
    y = np.zeros(n, dtype=np.float64)
    y[1:] = 0.8 * x[:-1] + 0.01 * np.cos(t[1:] * 0.03)
    return ["x", "y"], [x, y]


def _conformance_lag1_series():
    csv = _PCMCI_LAG1_FIXTURE / "data.csv"
    raw = np.loadtxt(csv, delimiter=",", skiprows=1)
    x = np.asarray(raw[:, 0], dtype=np.float64)
    y = np.asarray(raw[:, 1], dtype=np.float64)
    return ["x", "y"], [x, y]


def test_discover_pcmci_schema_fields():
    names, cols = _lag1_series()
    result = antecedent.discovery.PCMCI(max_lag=2, alpha=0.05, fdr=False).run(
        (names, cols), execution=antecedent.Execution(seed=9)
    )
    for name in SCHEMA_FIELDS:
        assert hasattr(result, name), name
    assert result.algorithm_id == "pcmci"
    assert list(result.variable_names) == names
    assert "fdr=" in result.algorithm_config
    assert "fdr=BH" not in result.algorithm_config  # fdr=False → no BH adjustment
    assert result.ci_tests > 0
    assert result.lagged_frame_bytes > 0
    assert result.worker_threads >= 1
    assert result.pending_edge_count == result.links_retained
    if result.links:
        link = result.links[0]
        for name in LINK_FIELDS:
            assert hasattr(link, name), name


def test_discover_pcmci_recovers_lag1_parent():
    names, cols = _lag1_series()
    result = antecedent.discovery.PCMCI(max_lag=2, alpha=0.05, fdr=False).run(
        (names, cols), execution=antecedent.Execution(seed=9)
    )
    recovered = {
        (link.source, link.source_lag, link.target, link.target_lag) for link in result.links
    }
    assert ("x", 1, "y", 0) in recovered, recovered


def test_discover_pcmci_conformance_exact_lag1_dual():
    """Python recovers the Exact parent set of the Rust pcmci_lag1 conformance fixture."""
    names, cols = _conformance_lag1_series()
    assert len(cols[0]) == 500
    result = antecedent.discovery.PCMCI(max_lag=2, alpha=0.05, fdr=False).run(
        (names, cols), execution=antecedent.Execution(seed=42)
    )
    recovered = {
        (link.source, link.source_lag, link.target, link.target_lag) for link in result.links
    }
    assert recovered == _TRUE_LAG1_PARENTS, recovered


def test_fci_and_rfci_count_circle_edges_not_cpdag_undirected_edges():
    rng = np.random.default_rng(4)
    z = rng.normal(size=400)
    x = z + 0.5 * rng.normal(size=400)
    y = x + z + 0.5 * rng.normal(size=400)
    for method in (antecedent.discovery.FCI, antecedent.discovery.RFCI):
        result = method(alpha=0.05, fdr=False).run({"x": x, "y": y, "z": z})
        circled = sum(
            1 for edge in result.graph_edges if "circle" in {edge.at_source, edge.at_target}
        )
        assert result.pag_circle_edges == circled
        assert result.cpdag_undirected_edges == 0
