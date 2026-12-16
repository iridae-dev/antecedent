"""Resampling and policy checks belong to each run of a prepared search."""

import numpy as np
import pytest
from antecedent import Execution
from antecedent import discovery as d
from antecedent.errors import CausalResourceError


def series(seed=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=240)
    return {"x": x, "y": 0.8 * np.roll(x, 1) + 0.2 * rng.uniform(-1, 1, size=240)}


def signature(table):
    def endpoints(edge):
        return edge.source, edge.source_lag, edge.target, edge.target_lag

    def marked(edge):
        return endpoints(edge), edge.at_source, edge.at_target

    return (
        table.contract,
        table.claim,
        table.inspect(),
        table.variable_names,
        table.base_algorithm,
        table.structure_class,
        table.replicates_requested,
        table.replicates_succeeded,
        table.replicates_failed,
        table.reference_frequency.hex(),
        [marked(edge) for edge in table.reference_edges],
        [
            (
                endpoints(edge),
                edge.frequency.hex(),
                edge.in_reference,
                [(m.at_source, m.at_target, m.frequency.hex()) for m in edge.marks],
            )
            for edge in table.edges
        ],
        [
            (s.count, s.frequency.hex(), [marked(edge) for edge in s.edges])
            for s in table.structures
        ],
    )


@pytest.mark.parametrize(
    "base",
    [
        d.PC(),
        d.GES(),
        d.LiNGAM(),
        d.NOTEARS(),
        d.FCI(fdr=False),
        d.RFCI(fdr=False),
        d.PCMCI(max_lag=1),
        d.PCMCIPlus(max_lag=1),
        d.LPCMCI(max_lag=1),
        d.JPCMCIPlus(max_lag=1),
        d.RPCMCI(max_lag=1),
    ],
)
def test_prepared_stability(base):
    data = series()
    options = {}
    if isinstance(base, d.JPCMCIPlus):
        data = (list(data), [list(data.values()), list(series(9).values())])
    if isinstance(base, d.RPCMCI):
        options["regimes"] = d.two_regime_half_split(240)
    method = d.BootstrapStability(base, replicates=8)
    study = d.prepare(data, method=method, **options)
    for seed in (1, 2):
        policy = Execution(seed=seed, threads=1)
        expected = method.run(data, execution=policy, **options)
        result = study.run(execution=policy)
        if isinstance(base, d.RPCMCI):
            assert result.regimes == expected.regimes
            assert list(map(signature, result.tables)) == list(map(signature, expected.tables))
        else:
            assert signature(result) == signature(expected)


@pytest.mark.parametrize(
    ("method", "pooled", "label"),
    [
        (d.PC(max_cond_size=8), False, "max_cond_size"),
        (d.BootstrapStability(d.PC(), replicates=8), False, "replicates"),
        (d.OrderMcmc(), False, "n_chains times steps"),
        (d.OrderMcmc(), True, "n_chains times steps"),
    ],
)
def test_recheck_search_limits(method, pooled, label):
    inputs = {"imputations": [series(), series(9)]} if pooled else {"data": series()}
    plan = d.prepare(method=method, **inputs)
    tight = Execution(fit_work_limit=4)
    for call in (lambda: method.run(**inputs, execution=tight), lambda: plan.run(execution=tight)):
        with pytest.raises(CausalResourceError, match=label) as error:
            call()
        assert error.value.reason_code == "execution_resource_limit"
    assert plan.run() is not None


def test_stability_accepts_the_same_environment_sequence_as_the_base_search():
    method = d.BootstrapStability(d.JPCMCIPlus(max_lag=1), replicates=8)
    tables = [series(), series(9)]
    study = d.prepare(tables, method=method)
    expected = method.run((list(tables[0]), [list(t.values()) for t in tables]))
    assert signature(study.run()) == signature(expected)
