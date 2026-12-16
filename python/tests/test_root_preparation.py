"""The root lifecycle must retain each family's evidence and refusal behavior."""

import inspect

import antecedent as ant
import pytest
from antecedent import discovery
from antecedent.outcomes import require_success

from test_prepared_discovery import signature, table


def test_study_run_preserves_estimate_and_signature():
    assert inspect.signature(ant.prepare).parameters == inspect.signature(ant.analyze).parameters
    study = ant.prepare(
        ant.Estimate(
            table(),
            graph=ant.Dag.from_edges(["x", "y", "z"], [("x", "y"), ("y", "z")]),
            query=ant.AverageEffect("x", "y"),
        )
    )
    expected = require_success(ant.estimate(study))
    actual = require_success(study.run())
    assert actual is not expected
    assert actual.effect.hex() == expected.effect.hex()
    assert bytes(actual.export()) == bytes(expected.export())


@pytest.mark.parametrize("method", [discovery.PC(), discovery.FCI(fdr=False), discovery.GES()])
def test_root_discovery_stops_before_review(method):
    data = table()
    direct = method.run(data)
    study = ant.prepare(ant.Discover(data, method=method))
    data["x"][:] = 0
    for _ in range(2):
        result = study.run()
        assert signature(result) == signature(direct)
        if result.pending_edge_count:
            with pytest.raises(ant.ReviewRequired):
                result.accepted_graph(accept_discovered=False)


def test_root_operation_and_declaration_share_family_compilers():
    from antecedent import nowcast
    from antecedent.law_plan import LawPlan, NowcastNode

    from test_nowcast import NAN, declaration, indicator

    forecast = declaration([indicator([1.0, 2.0, NAN])])
    graph = LawPlan([NowcastNode("forecast", forecast)], output="forecast")
    for question in (forecast, graph):
        study = ant.prepare(question)
        direct = nowcast.nowcast(question) if question is forecast else question.run()
        assert bytes(study.run().export()) == bytes(direct.export())


def test_unrecognized_callables_and_options_do_not_run():
    def unexpected():
        raise AssertionError("an unsupported callable must never execute")

    with pytest.raises(TypeError, match="query"):
        ant.prepare(unexpected)
    with pytest.raises(TypeError, match="accept_discovered"):
        ant.prepare(ant.Discover(table(), discovery.PC()), accept_discovered=True)
