"""Dynamic evidence belongs to execution even with immutable supplied requests."""

from dataclasses import replace

import antecedent as ant
import pytest
from antecedent import msm_sensitivity as msm
from antecedent import sensitivity_decision as sd
from antecedent.outcomes import require_success
from antecedent.recalc_composite import ConditionalStudyRankingRefusal

from test_joint_panel import declarations, request
from test_msm_sensitivity import _scientific, _treat_vs, _two_strata
from test_recalc_composite import conditional_policy, fixture


def test_msm_retains_strata_and_repeats_coordinates_and_tipping():
    strata = _two_strata()
    options = dict(grid_points=17, decision_threshold=0.0)
    expected = msm.msm_ate_sensitivity(strata, 3.0, **options)
    plan = msm.prepare(strata, 3.0, **options)
    coordinate = msm.prepare_point(strata, 2.0)
    strata.clear()
    for _ in range(2):
        actual = plan.run()
        assert actual == expected
        assert repr(actual) == repr(expected)
        assert repr(coordinate.run()) == repr(actual.grid[8])
    token = ant.CancellationToken()
    token.cancel()
    with pytest.raises(msm.MsmSensitivityRefusal) as failure:
        plan.run(execution=ant.Execution(cancel=token))
    assert failure.value.code == "execution_cancelled"
    with pytest.raises(ant.errors.CausalCancelledError):
        coordinate.run(execution=ant.Execution(cancel=token))
    assert plan.run() == expected


def test_msm_artifact_keeps_grid_and_assumption_identity():
    result = msm.prepare(_two_strata(), 2.0, grid_points=3).run()
    actual = result.to_sensitivity_artifact(
        effect=_scientific("ate"),
        point_quantities=[],
        actions=[
            sd.SensitivityAction("treat", sd.quantity("ate")),
            sd.SensitivityAction("skip", sd.const(0.0)),
        ],
        causal_contract_id="checked-contract",
    )
    assert bytes(actual.export()) == bytes(_treat_vs(2.0, 3, 0.0).export())


def test_prepared_ranking_uses_current_action_and_actual_sources():
    _, session, req, providers, calls = fixture(selected_providers=True)
    policy = conditional_policy()
    branches = dict(policy.branches)
    plan = session.prepare_ranking(replace(policy, branches=branches))
    branches.clear()
    with pytest.raises(ConditionalStudyRankingRefusal, match="source_unavailable"):
        require_success(plan.run())
    require_success(session.execute(req, providers=providers))
    token = ant.CancellationToken()
    token.cancel()
    with pytest.raises(ant.errors.CausalCancelledError):
        require_success(plan.run(execution=ant.Execution(cancel=token)))
    first = require_success(plan.run())
    assert first.selected_action == "wait"
    assert bytes(first.export()) == bytes(require_success(session.rank_studies(policy)).export())
    updated = list(req.externals)
    updated[0] = replace(updated[0], data={**updated[0].data, "y": updated[0].data["y"] + 8})
    require_success(session.execute(replace(req, externals=tuple(updated)), providers=providers))
    count = [len(c) for c in calls]
    second = require_success(plan.run())
    assert second.selected_action == "treat"
    assert second.identity != first.identity
    assert bytes(second.export()) == bytes(require_success(session.rank_studies(policy)).export())
    assert [len(c) for c in calls] == count


def test_panel_diagnostics_do_not_repeat_a_cached_fit():
    groups, worlds = declarations()
    policy = ant.Execution(seed=20261021)
    prepared = request(groups, worlds)
    result, diagnostics = prepared.estimate_with_nuts_diagnostics(execution=policy)
    reference = require_success(request(groups, worlds).estimate(execution=policy))
    assert result.report() == reference.report()
    cached, second = prepared.estimate_with_nuts_diagnostics(execution=policy)
    assert second is None
    assert cached.report()["point_parameters"] == reference.report()["point_parameters"]
    assert prepared.inspect()["fits_performed"] == 1
    if diagnostics is not None:
        assert diagnostics.chains
        for chain in diagnostics.chains:
            assert chain.sampling.transitions > 0
