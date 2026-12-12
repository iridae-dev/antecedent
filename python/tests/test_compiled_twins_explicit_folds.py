"""Caller-owned fold ids on the compiled declared-learner study reproduce the cross-fit.

``analyze_ate(..., fold_ids=...)`` cross-fits the declared learners on the caller's folds and
returns the out-of-fold control and treated outcome predictions. With deterministic learners
and the same folds its ``control``, ``treated``, ``propensity`` and ``fold_ids`` equal the
nuisances the deprecated ``cross_fit_aipw`` returns.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.extensibility import ProviderRegistry
from antecedent.external_learners import (
    ExternalLearner,
    Learners,
    analyze_ate,
    cross_fit_aipw,
)

from test_external_learners import MeanProvider

GRAPH = [("z", "t"), ("z", "y"), ("t", "y")]


def _learners():
    registry = ProviderRegistry()
    registry.register("outcome", MeanProvider())
    registry.register("treatment", MeanProvider())
    outcome = ExternalLearner(registry, "outcome", "regression", supports_weights=True)
    treatment = ExternalLearner(registry, "treatment", "binary_probability", supports_weights=True)
    return outcome, treatment


def _data(n: int = 240):
    arms = [float((i * 3 + i // 5) % 2) for i in range(n)]
    z = [float((i * 7) % 11) for i in range(n)]
    y = [
        1.0 + 2.0 * a + 0.3 * zi + 0.1 * ((i * 5) % 3)
        for i, (a, zi) in enumerate(zip(arms, z, strict=True))
    ]
    return {"z": z, "t": arms, "y": y}


@pytest.mark.parametrize("estimator", ["dml", "dr_learner"])
def test_explicit_folds_equal_the_deprecated_cross_fit_nuisances(estimator):
    outcome, treatment = _learners()
    data = _data()
    fold_ids = np.arange(len(data["y"])) % 4
    compiled = analyze_ate(
        data,
        GRAPH,
        "t",
        "y",
        learners=Learners(outcome, treatment),
        fold_ids=fold_ids,
        estimator=estimator,
    )
    assert compiled.fold_ids == tuple(int(v) for v in fold_ids)
    assert compiled.control is not None and compiled.treated is not None
    assert compiled.propensity is not None
    rows = list(compiled.row_ids)
    design = np.column_stack([np.ones(len(rows)), np.asarray(data["z"])[rows]])
    with pytest.warns(AntecedentDeprecationWarning, match="cross_fit_aipw"):
        direct = cross_fit_aipw(
            outcome,
            treatment,
            design,
            np.asarray(data["y"])[rows],
            np.asarray(data["t"])[rows],
            fold_ids[rows],
        )
    assert compiled.control == direct.control
    assert compiled.treated == direct.treated
    assert compiled.propensity == direct.propensity
    assert compiled.fold_ids == direct.fold_ids
    assert compiled.control != compiled.treated


def test_explicit_folds_replace_the_study_plan():
    outcome, treatment = _learners()
    data = _data()
    learners = Learners(outcome, treatment)
    seeded = analyze_ate(data, GRAPH, "t", "y", learners=learners, folds=4)
    explicit = analyze_ate(
        data, GRAPH, "t", "y", learners=learners, fold_ids=np.arange(240) % 4
    )
    assert explicit.fold_ids == tuple(i % 4 for i in range(240))
    assert explicit.fold_ids != seeded.fold_ids


def test_explicit_folds_are_refused_when_they_conflict_or_do_not_fit():
    outcome, treatment = _learners()
    data = _data()
    learners = Learners(outcome, treatment)
    ids = np.arange(240) % 4
    with pytest.raises(ValueError, match="folds and fold_ids") as raised:
        analyze_ate(data, GRAPH, "t", "y", learners=learners, folds=4, fold_ids=ids)
    assert raised.value.reason_code == "invalid_argument"
    with pytest.raises(ValueError, match="aligned with rows") as raised:
        analyze_ate(data, GRAPH, "t", "y", learners=learners, fold_ids=ids[:-1])
    assert raised.value.reason_code == "invalid_argument"
    with pytest.raises(ValueError, match="aligned with rows"):
        analyze_ate(data, GRAPH, "t", "y", learners=learners, fold_ids=ids - 1)
    with pytest.raises(ValueError, match="dml and dr_learner"):
        analyze_ate(data, GRAPH, "t", "y", learners=learners, fold_ids=ids, estimator="aipw")
    gap = np.where(ids == 1, 0, ids)
    with pytest.raises(Exception, match="at least one analysed row"):
        analyze_ate(data, GRAPH, "t", "y", learners=learners, fold_ids=gap)


@pytest.mark.parametrize("estimator", ["dml", "dr_learner"])
def test_weighted_explicit_folds_keep_the_out_of_fold_propensity(estimator):
    outcome, treatment = _learners()
    data = _data()
    n = len(data["y"])
    fold_ids = np.arange(n) % 4
    # Mean exactly one, so the study's weight normalisation leaves the values unchanged.
    weights = 0.5 + 0.5 * (np.arange(n) % 3)
    compiled = analyze_ate(
        data,
        GRAPH,
        "t",
        "y",
        learners=Learners(outcome, treatment),
        fold_ids=fold_ids,
        weights=weights,
        estimator=estimator,
    )
    rows = list(compiled.row_ids)
    design = np.column_stack([np.ones(len(rows)), np.asarray(data["z"])[rows]])
    with pytest.warns(AntecedentDeprecationWarning, match="cross_fit_aipw"):
        direct = cross_fit_aipw(
            outcome,
            treatment,
            design,
            np.asarray(data["y"])[rows],
            np.asarray(data["t"])[rows],
            fold_ids[rows],
            weights=weights[rows],
        )
    assert compiled.propensity is not None
    assert compiled.control == direct.control
    assert compiled.treated == direct.treated
    assert compiled.propensity == direct.propensity
    assert compiled.fold_ids == direct.fold_ids
