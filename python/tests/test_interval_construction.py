"""Declared interval constructions on the static average-effect estimators.

``interval_construction`` on ``Aipw``, ``DML``, ``DRLearner`` and ``PropensityWeighting`` asks
the study to publish the construction's own endpoints and the statement of what it assumes in
``result.estimate.published_interval``. ``DRLearner(pointwise_profiles=...)`` publishes the
pointwise linear inference at prespecified profiles in ``result.estimate.pointwise_profiles``.
"""

from __future__ import annotations

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalValueError
from antecedent.estimators import DML, Aipw, DRLearner, PropensityWeighting
from antecedent.outcomes import require_success
from antecedent.population import Untreated

EDGES = [("z", "t"), ("z", "y"), ("t", "y")]
QUERY = ant.AverageEffect(treatment="t", outcome="y")
ONE_SHOT = {
    "inference": ant.Frequentist(bootstrap=0),
    "refute": False,
    "execution": ant.Execution(seed=1),
}


def _survey(n: int = 400, seed: int = 11) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.2 + 0.8 * z)))).astype(float)
    y = 0.5 * z + (1.0 + 0.4 * z) * t + 0.6 * rng.normal(size=n)
    w = 0.5 + 2.0 * rng.uniform(size=n)
    return {"z": z, "t": t, "y": y, "w": w}


def _run(estimator):
    return require_success(
        ant.analyze(_survey(), graph=EDGES, query=QUERY, estimator=estimator, **ONE_SHOT)
    )


@pytest.mark.parametrize(
    ("estimator", "construction"),
    [
        (
            Aipw(bootstrap=0, weights="w", interval_construction="population_linear"),
            "population_linear",
        ),
        (DML(weights="w", interval_construction="population_linear"), "population_linear"),
        (DRLearner(weights="w", interval_construction="population_linear"), "population_linear"),
        (
            PropensityWeighting(
                bootstrap=0,
                weights="w",
                covariate_balance=True,
                interval_construction="population_linear_score",
            ),
            "population_linear_score",
        ),
        (
            PropensityWeighting(
                bootstrap=0,
                weights="w",
                covariate_balance=True,
                interval_construction="population_score",
            ),
            "population_score",
        ),
    ],
    ids=["aipw", "dml", "dr_learner", "ipw_linear_score", "ipw_score"],
)
def test_the_declared_construction_publishes_its_interval_and_statement(estimator, construction):
    declared = _run(estimator).estimate
    assert declared.published_interval is not None
    published = declared.published_interval
    assert published.construction == construction
    assert published.statement
    assert published.level == pytest.approx(0.95)
    assert published.lower < declared.ate < published.upper


def test_no_declared_construction_publishes_no_interval():
    plain = _run(Aipw(bootstrap=0)).estimate
    assert plain.published_interval is None
    assert plain.pointwise_profiles is None


def test_the_atc_construction_is_the_control_population_interval():
    result = require_success(
        ant.analyze(
            _survey(),
            graph=EDGES,
            query=ant.AverageEffect(treatment="t", outcome="y", target_population=Untreated()),
            estimator=Aipw(bootstrap=0, interval_construction="population_linear_atc"),
            **ONE_SHOT,
        )
    )
    published = result.estimate.published_interval
    assert published is not None
    assert published.construction == "population_linear_atc"
    assert published.lower < published.upper


def test_a_construction_the_estimator_does_not_form_is_refused():
    with pytest.raises(CausalValueError, match="does not form the interval construction"):
        _run(DML(interval_construction="population_score"))
    with pytest.raises(CausalValueError, match="does not form the interval construction"):
        _run(PropensityWeighting(interval_construction="population_linear"))


@pytest.mark.parametrize(
    "make",
    [
        lambda level: Aipw(
            bootstrap=0, interval_construction="population_linear", interval_level=level
        ),
        lambda level: DML(interval_construction="population_linear", interval_level=level),
        lambda level: DRLearner(interval_construction="population_linear", interval_level=level),
        lambda level: PropensityWeighting(
            bootstrap=0,
            covariate_balance=True,
            interval_construction="population_linear_score",
            interval_level=level,
        ),
        lambda level: PropensityWeighting(
            bootstrap=0,
            covariate_balance=True,
            interval_construction="population_score",
            interval_level=level,
        ),
    ],
    ids=["aipw", "dml", "dr_learner", "ipw_linear_score", "ipw_score"],
)
def test_a_declared_level_is_published_and_a_lower_level_is_narrower(make):
    wide = _run(make(0.95)).estimate.published_interval
    narrow = _run(make(0.9)).estimate.published_interval
    assert wide is not None
    assert narrow is not None
    assert wide.level == pytest.approx(0.95)
    assert narrow.level == pytest.approx(0.9)
    assert narrow.upper - narrow.lower < wide.upper - wide.lower


def test_an_invalid_declared_level_is_refused():
    with pytest.raises(CausalValueError):
        _run(Aipw(bootstrap=0, interval_construction="population_linear", interval_level=1.5))


@pytest.mark.parametrize(
    "make",
    [
        lambda level: Aipw(bootstrap=0, interval_level=level),
        lambda level: DML(interval_level=level),
        lambda level: DRLearner(interval_level=level),
        lambda level: PropensityWeighting(bootstrap=0, interval_level=level),
    ],
    ids=["aipw", "dml", "dr_learner", "propensity_weighting"],
)
@pytest.mark.parametrize("level", [0.0, 1.0, 1.5, float("nan")])
def test_an_invalid_declared_level_is_refused_without_a_construction(make, level):
    with pytest.raises(CausalValueError):
        _run(make(level))


def _discrete_survey(n: int = 900, seed: int = 3) -> dict[str, np.ndarray]:
    """A three-level covariate, so every profile is an exact design row seen in both arms."""
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 3, size=n).astype(float)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-(-0.2 + 0.5 * z)))).astype(float)
    y = 0.5 * z + (1.0 + 0.4 * z) * t + 0.6 * rng.normal(size=n)
    return {"z": z, "t": t, "y": y}


def test_pointwise_profiles_are_published_with_the_dr_learner_estimate():
    data = _discrete_survey()
    treated = set(data["z"][data["t"] == 1.0])
    control = set(data["z"][data["t"] == 0.0])
    shared = sorted(treated & control)
    assert shared, "the fixture must observe a covariate value under both arms"
    value = shared[0]
    result = require_success(
        ant.analyze(
            data,
            graph=EDGES,
            query=QUERY,
            estimator=DRLearner(pointwise_profiles=[[value]]),
            **ONE_SHOT,
        )
    )
    rows = result.estimate.pointwise_profiles
    assert rows is not None
    assert len(rows) == 1
    row = rows[0]
    assert row.profile == (value,)
    assert row.lower_95 < row.estimate < row.upper_95
    assert row.standard_error > 0
    assert row.control_count > 0
    assert row.treated_count > 0


def test_the_declared_level_applies_to_the_pointwise_profiles():
    data = _discrete_survey()
    shared = sorted(set(data["z"][data["t"] == 1.0]) & set(data["z"][data["t"] == 0.0]))
    value = shared[0]

    def row(level):
        result = _run_data(data, DRLearner(pointwise_profiles=[[value]], interval_level=level))
        return result.estimate.pointwise_profiles[0]

    wide = row(0.95)
    narrow = row(0.9)
    assert wide.level == pytest.approx(0.95)
    assert narrow.level == pytest.approx(0.9)
    assert wide.lower == pytest.approx(wide.lower_95)
    assert narrow.upper - narrow.lower < wide.upper - wide.lower
    assert narrow.lower_95 == pytest.approx(wide.lower_95)


def _run_data(data, estimator):
    return require_success(
        ant.analyze(data, graph=EDGES, query=QUERY, estimator=estimator, **ONE_SHOT)
    )
