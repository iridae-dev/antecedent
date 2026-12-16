"""The standalone reliability diagnostics reproduce the corresponding decision fields."""

import numpy as np
import pytest
from antecedent import Execution
from antecedent import decision_reliability as dr
from antecedent.errors import CausalCancelledError
from antecedent.outcomes import require_success
from antecedent.state import CancellationToken

from test_decision_reliability import _draws, _gaussian


def test_repeated_calculations_match_the_full_assessment():
    columns = _gaussian([0.0, 0.1, 0.2], 128, seed=39, rho=0.8)
    report = require_success(dr.assess(_draws(columns))).report
    estimates = []
    for item in report.monte_carlo_error.candidates:
        values = columns[item.id]
        operation = dr.sampled_decision_estimate
        direct = require_success(operation(values, dependence="independent"))
        assert direct.estimate == item.estimate
        plan = dr.prepare(operation, values, dependence="independent")
        values.fill(0)
        for _ in range(2):
            result = require_success(plan.run())
            assert result == direct
            assert result.estimate.standard_error.hex() == item.estimate.standard_error.hex()
            assert result.estimate.value.hex() == item.estimate.value.hex()
        estimates.append(direct.estimate)

    reference = report.selection_uncertainty.selected.winners_curse
    assert reference is not None
    options = dict(
        n_considered=len(estimates),
        noise_dependence=reference.noise_dependence,
        in_sample_value=reference.in_sample_value,
    )
    direct_bound = require_success(dr.selection_aware_winners_curse(estimates, **options))
    assert reference == direct_bound
    bound = dr.prepare(dr.selection_aware_winners_curse, estimates, **options)
    estimates.clear()
    for _ in range(2):
        result = require_success(bound.run())
        assert result == reference
        assert result.adjusted_value.hex() == reference.adjusted_value.hex()
        assert result.bound.hex() == reference.bound.hex()


@pytest.mark.parametrize(
    "options",
    [
        dict(dependence="independent", weights=np.linspace(1, 2, 128)),
        dict(dependence="autocorrelated", batch_plan=dr.BatchPlan(8)),
        dict(dependence="independent", functional=dr.Functional.threshold_probability(0.5)),
        dict(dependence="independent", functional=dr.Functional.quantile(0.5)),
        dict(dependence="independent", functional=dr.Functional.cvar(0.2)),
    ],
)
def test_functional_estimate_retains_the_batch_plan_and_can_retry(options):
    values = np.random.default_rng(59).random(128)
    expected = require_success(dr.sampled_decision_estimate(values, **options))
    plan = dr.prepare(dr.sampled_decision_estimate, values, **options)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        require_success(plan.run(execution=Execution(cancel=token)))
    assert require_success(plan.run()) == expected


def test_refusals_are_identical_for_direct_and_prepared_operations():
    estimate = require_success(
        dr.sampled_decision_estimate(list(range(32)), dependence="independent")
    ).estimate
    for operation, values, options in [
        (dr.sampled_decision_estimate, list(range(32)), dict(dependence="unknown")),
        (
            dr.selection_aware_winners_curse,
            [estimate, estimate],
            dict(n_considered=1, noise_dependence="unassessed", in_sample_value=1.5),
        ),
    ]:
        plan = dr.prepare(operation, values, **options)
        with pytest.raises(dr.DecisionReliabilityRefusal) as fresh:
            require_success(operation(values, **options))
        with pytest.raises(dr.DecisionReliabilityRefusal) as retained:
            require_success(plan.run())
        assert retained.value.reason_code == fresh.value.reason_code
        assert retained.value.detail == fresh.value.detail
