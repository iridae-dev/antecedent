"""Fresh and retained searches must expose the same evidence and review gates."""

import struct

import antecedent as ant
import numpy as np
import pytest
from antecedent import discovery as d


def table(seed=17):
    x, y, z = np.random.default_rng(seed).uniform(-1, 1, (3, 400))
    y[1:] += x[:-1]
    return {"x": x, "y": y + x, "z": z + y}


def signature(result):
    def bits(x):
        return None if x is None else struct.pack("!d", x)

    return (
        result.contract,
        result.claim,
        result.inspect(),
        result.pending_edge_count,
        result.background_knowledge,
        result.row_accounting,
        result.ci_tests,
        [
            (e.source, e.source_lag, e.target, e.target_lag, e.at_source, e.at_target)
            for e in result.graph_edges
        ],
        [
            (
                e.source,
                e.source_lag,
                e.target,
                e.target_lag,
                bits(e.statistic),
                bits(e.p_value),
                bits(e.adjusted_p_value),
                e.conditioning_set,
            )
            for e in result.links
        ],
    )


@pytest.mark.parametrize(
    "config", [d.PC, d.FCI, d.RFCI, d.GES, d.LiNGAM, d.NOTEARS, d.PCMCI, d.PCMCIPlus, d.LPCMCI]
)
def test_prepared_search_is_a_snapshot(config):
    data = table()
    method = config(fdr=False) if config in (d.FCI, d.RFCI) else config()
    expected = method.run(data)
    search = d.prepare(data, method=method)
    data["x"][:] = 0
    first = search.run()
    second = search.run()
    assert first is not second
    assert signature(first) == signature(second) == signature(expected)
    if expected.pending_edge_count:
        with pytest.raises(ant.errors.ReviewRequired):
            first.accepted_graph(accept_discovered=False)


def test_prepared_multi_environment():
    envs = [table(1), table(2)]
    method = d.JPCMCIPlus(max_lag=1)
    expected = method.run(list(envs[0]), [list(env.values()) for env in envs])
    assert signature(d.prepare(envs, method=method).run()) == signature(expected)


def test_prepared_regimes():
    data = table()
    regimes = d.two_regime_half_split(400)
    method = d.RPCMCI(max_lag=1)
    expected = method.run(data, regimes=regimes)
    search = d.prepare(data, method=method, regimes=regimes)
    for result in (search.run(), search.run()):
        for name in (
            "marked_edges",
            "assignments",
            "program_identity",
            "data_identity",
            "diagnostics",
        ):
            assert getattr(result, name) == getattr(expected, name)


def test_cancelled_execution_does_not_consume_the_handle():
    token = ant.CancellationToken()
    token.cancel()
    search = d.prepare(table(), method=d.PC())
    with pytest.raises(ant.errors.CausalCancelledError):
        search.run(execution=ant.Execution(cancel=token))
    assert search.run().route is not None


@pytest.mark.parametrize("config", [d.FCI, d.RFCI])
def test_prepared_search_keeps_the_fdr_refusal(config):
    method = config(fdr=True)
    data = table()
    with pytest.raises(ant.errors.CausalDiscoveryError) as fresh:
        method.run(data)
    with pytest.raises(ant.errors.CausalDiscoveryError) as prepared:
        d.prepare(data, method=method).run()
    assert str(fresh.value) == str(prepared.value)


def test_prepare_never_calls_the_test_and_each_execution_runs_it_again():
    calls = []

    def ci(_columns, queries):
        calls.append(len(queries))
        return [(0.0, 1.0) for _ in queries]

    search = d.prepare(table(), method=d.PC(ci=ci, fdr=False))
    assert not calls
    assert search.run().ci_name == "python.callback"
    first = calls.copy()
    assert first
    assert search.run().ci_name == "python.callback"
    assert calls == first * 2
