"""Fresh and retained graph searches share the seed, diagnostics and claims."""

import struct

import antecedent as ant
import numpy as np
import pytest
from antecedent import discovery as d


def table(width=3):
    columns = np.random.default_rng(42).normal(size=(width, 128))
    columns[2] += columns[0] + columns[1]
    return {f"x{i}": col for i, col in enumerate(columns)}


def bits(column):
    return None if column is None else np.asarray(column, dtype="f8").tobytes()


@pytest.mark.parametrize(
    "method",
    [
        d.ExactDagPosterior(),
        d.ExactDagPosterior(max_parents=1),
        d.ExactPagPosterior(),
        d.PagMcmc(n_chains=2, n_warmup=50, n_draws=100),
        d.StructureMcmc(),
        d.OrderMcmc(),
        d.CiScreenedPosterior(n_draws=3000),
        d.DbnPosterior(max_lag=1),
        d.EquivalenceClassPosterior(d.ExactDagPosterior()),
    ],
)
def test_prepared_graph_posteriors(method):
    data = table()
    if isinstance(method, d.CiScreenedPosterior):
        data["x2"] = np.random.default_rng(42).normal(size=(3, 128))[2]
    search = d.prepare(data, method=method)
    for seed in (73, 91):
        policy = ant.Execution(seed=seed, threads=1)
        expected = method.run(data, execution=policy)
        result = search.run(execution=policy)
        assert_posterior(result, expected)


def assert_posterior(result, expected):
    for name in (
        "weights",
        "edge_marginals",
        "orientation_marginals",
        "lagged_edge_marginals",
        "edge_mcse",
        "edge_rhat",
        "edge_ess",
    ):
        assert bits(getattr(result, name)) == bits(getattr(expected, name))
    for name in (
        "algorithm",
        "names",
        "adjacency",
        "atom_kind",
        "lag_masks",
        "mark_masks",
        "lag_bidirected_masks",
        "converged",
        "rejected_invalid",
    ):
        assert getattr(result, name) == getattr(expected, name)
    for name in ("contract", "claim"):
        if expected.algorithm.startswith("pooled_imputations"):
            for value in (result, expected):
                with pytest.raises(ant.CausalError, match="has no contract"):
                    getattr(value, name)
        else:
            assert getattr(result, name) == getattr(expected, name)
    assert struct.pack("!d", result.ess) == struct.pack("!d", expected.ess)


@pytest.mark.parametrize(
    "method", [d.ExactDagPosterior(), d.ScreenedExactMarginals(focus=["x0", "x1"])]
)
def test_prepared_edge_marginals(method):
    data = table(7)
    expected = method.run(data)
    study = d.prepare(data, method=method)
    for col in data.values():
        col[:] = 0.0
    for _ in range(2):
        result = study.run()
        assert result == expected
        assert bits(result.edge_marginal_matrix()) == bits(expected.edge_marginal_matrix())
        assert result.log_evidence.hex() == expected.log_evidence.hex()


def test_retained_diagnostics_refusal():
    method = d.StructureMcmc(n_chains=2, n_warmup=50, n_draws=100)
    data = table()
    policy = ant.Execution(seed=73, threads=1)
    search = d.prepare(data, method=method)
    with pytest.raises(ant.CausalError, match="diagnostics gate") as error:
        method.run(data, execution=policy)
    with pytest.raises(type(error.value)) as retained:
        search.run(execution=policy)
    assert str(retained.value) == str(error.value)


def completed(seed, width=2):
    columns = np.random.default_rng(seed).normal(size=(width, 300))
    return {f"x{i}": col for i, col in enumerate(columns)}


@pytest.mark.parametrize(
    "method",
    [
        d.ExactDagPosterior(),
        d.OrderMcmc(),
        d.StructureMcmc(),
        d.CiScreenedPosterior(n_draws=3000),
        d.DbnPosterior(max_lag=1),
    ],
)
def test_prepared_pool(method):
    tables = [completed(i) for i in (11, 12)]
    study = d.prepare(method=method, imputations=tables)
    for table_ in tables:
        table_["x0"][:] = 0
    for seed in (73, 91):
        policy = ant.Execution(seed=seed, threads=1)
        expected = method.run(imputations=[completed(i) for i in (11, 12)], execution=policy)
        result = study.run(execution=policy)
        assert result.algorithm.startswith("pooled_imputations")
        assert_posterior(result, expected)


def test_pooled_marginals():
    tables = [completed(i, 7) for i in (11, 12)]
    method = d.ExactDagPosterior()
    study = d.prepare(method=method, imputations=tables)
    expected = method.run(imputations=tables)
    for _ in range(2):
        result = study.run()
        assert result == expected
        assert result.pooled_over_imputations == 2
        assert bits(result.edge_marginal_matrix()) == bits(expected.edge_marginal_matrix())
        assert result.log_evidence.hex() == expected.log_evidence.hex()


def test_prepared_pool_checks_inputs():
    tables = [completed(11), completed(12)]
    method = d.ExactDagPosterior()
    with pytest.raises(ant.CausalError, match="give data or imputations"):
        d.prepare(tables[0], method=method, imputations=tables)
    with pytest.raises(ant.CausalError, match="same variables"):
        d.prepare(method=method, imputations=[tables[0], completed(12, 3)])
    with pytest.raises(ant.CausalError, match="uncapped"):
        d.prepare(method=d.ExactDagPosterior(max_parents=1), imputations=tables)
    with pytest.raises(ant.CausalError, match="supporting pooling"):
        d.prepare(method=d.PC(), imputations=tables)
