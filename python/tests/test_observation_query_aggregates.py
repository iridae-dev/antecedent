"""Aggregate and interval evidence through the Python facade.

Model: independent ``x1..x4`` with means (0, 1, 2, 3) and standard deviations (1, 1, 2, 2), and
``y = 0.5 x1 + 0.5 x4 + e`` with ``e ~ N(0, 1)``. The evidence ``S = x1 + x2 + x3 + x4`` has
``E S = 6`` and ``Var S = 10``. Hand-derived values:

* ``S = 10``: ``E[y | S] = 1.5 + 2.5 / 10 * 4 = 2.5``, ``Var(y | S) = 2.25 - 2.5**2 / 10 = 1.625``
  and ``E[x4 | S] = 3 + 4 / 10 * 4 = 4.6``.
* ``S >= 6``: ``E[x4 | S >= 6] = 3 + 0.4 * sqrt(10) * phi(0) / 0.5 = 4.009253008``.
* ``x1 = 1``: ``E[y | x1 = 1] = 2.0`` and ``Var(y | x1 = 1) = 2.0``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import mechanism_composition as mc
from antecedent import observation_query as oq
from antecedent.errors import CausalTypeError, CausalUnsupportedError
from antecedent.observation_query import ObservationQueryRefusal

from _refusal import assert_registered_refusal

TOL = 1e-9


def quantity(variable: str) -> mc.Quantity:
    return mc.Quantity(
        variable,
        units="u",
        population_id="pop",
        role="outcome" if variable == "y" else "covariate",
        variable_name=f"label of {variable}",
    )


def linear(variable, parents, *, intercept, sigma) -> mc.Mechanism:
    declaration = mc.MechanismDeclaration(
        output=quantity(variable),
        parents=tuple(quantity(p) for p in parents),
        artifact_id=f"declared:{variable}",
        evidence_id=f"assumed:{variable}",
    )
    return mc.Mechanism.declared_linear(
        declaration, intercept=intercept, sigma=sigma, coefficients=dict(parents)
    )


def model() -> mc.PreparedMechanismComposition:
    return mc.compose_mechanisms(
        [
            linear("x1", {}, intercept=0.0, sigma=1.0),
            linear("x2", {}, intercept=1.0, sigma=1.0),
            linear("x3", {}, intercept=2.0, sigma=2.0),
            linear("x4", {}, intercept=3.0, sigma=2.0),
            linear("y", {"x1": 0.5, "x4": 0.5}, intercept=0.0, sigma=1.0),
        ],
        target_population_id="pop",
        admit_declared_mechanisms=True,
    )


PERIODS = ["x1", "x2", "x3", "x4"]
TOTAL = oq.Aggregate.sum("S", PERIODS)


def test_an_exact_sum_gives_the_gaussian_conditional_law_and_its_moments():
    claim = oq.condition_on_aggregates(model(), "y", [oq.AggregateValue(TOTAL, 10.0)])
    law = claim.conditional_law
    assert claim.kind == "conditional_law"
    assert claim.operation == "conditioning"
    assert law.form == "gaussian" and law.draws == 0
    assert law.variables == ("x1", "x2", "x3", "x4", "y")
    assert law.mean[law.variables.index("x4")] == pytest.approx(4.6, abs=TOL)
    mean, variance = law.moments()
    assert mean == pytest.approx(2.5, abs=TOL)
    assert variance == pytest.approx(1.625, abs=TOL)
    assert law.covariance.shape == (5, 5)
    assert law.exact is not None and law.exact.rank == 1
    # An exact Gaussian law declares its CDF: y | S is N(2.5, 1.625), so its median is 2.5.
    assert law.cdf("y", 2.5) == pytest.approx(0.5, abs=1e-9)
    assert claim.gaussian is None


def test_interval_evidence_returns_draws_and_only_empirical_statements():
    claim = oq.condition_on_aggregates(
        model(),
        "y",
        [oq.AggregateInterval(TOTAL, lower=6.0, upper=100.0)],
        sampling=oq.AggregateSampling(draws=20_000, seed=11),
    )
    law = claim.conditional_law
    assert law.form == "draws" and law.draws == 20_000
    assert law.values.shape == (20_000, 5)
    assert law.weights.sum() == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < law.effective_sample_size <= 20_000
    assert law.evidence.kind == "probability"
    assert law.evidence.estimate == pytest.approx(0.5, abs=5 * law.evidence.standard_error)
    truth = 3.0 + 0.4 * 2.52313252
    estimate, standard_error = law.empirical_mean("x4")
    assert abs(estimate - truth) <= 5 * standard_error
    with pytest.raises(CausalUnsupportedError):
        law.cdf("x4", 4.0)


def test_an_open_bound_may_be_none_or_infinite_with_the_same_law_identity():
    open_ended = oq.condition_on_aggregates(
        model(),
        "y",
        [oq.AggregateInterval(TOTAL, lower=6.0)],
        sampling=oq.AggregateSampling(draws=500, seed=1),
    )
    assert open_ended.conditional_law.form == "draws"
    infinite = oq.condition_on_aggregates(
        model(),
        "y",
        [oq.AggregateInterval(TOTAL, lower=6.0, upper=math.inf)],
        sampling=oq.AggregateSampling(draws=500, seed=1),
    )
    assert infinite.conditional_law.identity == open_ended.conditional_law.identity


def test_the_law_identity_ignores_the_draw_count_and_the_seed_but_not_the_evidence():
    def at_least(lower, draws, seed):
        return oq.condition_on_aggregates(
            model(),
            "y",
            [oq.AggregateInterval(TOTAL, lower=lower, upper=100.0)],
            sampling=oq.AggregateSampling(draws=draws, seed=seed),
        )

    a, b, c = at_least(6.0, 500, 1), at_least(6.0, 800, 2), at_least(7.0, 500, 1)
    assert a.identity != b.identity
    assert a.conditional_law.identity == b.conditional_law.identity
    assert a.conditional_law.identity != c.conditional_law.identity
    assert a.conditional_law.base_identity == c.conditional_law.base_identity


def test_the_claim_is_a_replayable_artifact():
    claim = oq.condition_on_aggregates(
        model(),
        "y",
        [oq.AggregateInterval(TOTAL, lower=6.0, upper=100.0)],
        sampling=oq.AggregateSampling(draws=500, seed=1),
    )
    consumed = oq.consume_observation_query_artifact(bytes(claim.export()), claim.identity)
    reopened = consumed.claim.conditional_law
    assert reopened.identity == claim.conditional_law.identity
    assert np.array_equal(reopened.values, claim.conditional_law.values)
    assert reopened.outcome == "y"


def test_value_only_evidence_matches_the_single_variable_route():
    prepared = model()
    via_aggregate = oq.condition_on_aggregates(prepared, "y", observed={"x1": 1.0})
    direct = oq.condition_on_values(prepared, "y", {"x1": 1.0})
    mean, variance = via_aggregate.conditional_law.moments()
    assert mean == pytest.approx(direct.gaussian.mean, abs=TOL)
    assert variance == pytest.approx(direct.gaussian.variance, abs=TOL)
    assert mean == pytest.approx(2.0, abs=TOL) and variance == pytest.approx(2.0, abs=TOL)


def test_a_mean_and_a_weighted_aggregate_are_the_same_functional_up_to_scale():
    average = oq.Aggregate.mean("average", PERIODS)
    assert dict(average.terms) == {v: 0.25 for v in PERIODS}
    claim = oq.condition_on_aggregates(model(), "y", [oq.AggregateValue(average, 2.5)])
    assert claim.conditional_law.moments()[0] == pytest.approx(2.5, abs=TOL)
    weighted = oq.Aggregate("W", {"x1": 1.0, "x4": 1.0})
    noisy = oq.condition_on_aggregates(
        model(), "y", [oq.AggregateValue(weighted, 3.0, noise_variance=1.0)]
    )
    # W = x1 + x4 has mean 3 and variance 5; with noise variance 1 the evidence variance is 6 and
    # Cov(y, W) = 2.5, so E[y | W = 3] = 1.5 and Var = 2.25 - 2.5**2 / 6.
    mean, variance = noisy.conditional_law.moments()
    assert mean == pytest.approx(1.5, abs=TOL)
    assert variance == pytest.approx(2.25 - 6.25 / 6.0, abs=TOL)


def test_refusals_are_typed_with_a_reason_code_and_detail():
    prepared = model()
    empty = oq.AggregateInterval(TOTAL, lower=5.0, upper=5.0)
    with pytest.raises(ObservationQueryRefusal) as error:
        oq.condition_on_aggregates(prepared, "y", [empty])
    assert error.value.detail == reason_details.observation_query.INVALID_INTERVAL
    assert_registered_refusal(error.value)

    with pytest.raises(ObservationQueryRefusal) as needs_draws:
        oq.condition_on_aggregates(prepared, "y", [oq.AggregateInterval(TOTAL, lower=6.0)])
    assert_registered_refusal(needs_draws.value)

    unknown = oq.AggregateValue(oq.Aggregate.sum("Q", ["nope"]), 1.0)
    with pytest.raises(ObservationQueryRefusal) as missing:
        oq.condition_on_aggregates(prepared, "y", [unknown])
    assert_registered_refusal(missing.value)

    twice = [oq.AggregateValue(TOTAL, 10.0), oq.AggregateValue(TOTAL, 11.0)]
    with pytest.raises(ObservationQueryRefusal) as repeated:
        oq.condition_on_aggregates(prepared, "y", twice)
    assert repeated.value.detail == reason_details.observation_query.REPEATED_SLOT

    with pytest.raises(CausalTypeError):
        oq.condition_on_aggregates(prepared, "y", ["not evidence"])
